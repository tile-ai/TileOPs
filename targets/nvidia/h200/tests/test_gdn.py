"""The H200 kernels behind gdn calls: selection, tuning and internals."""

import functools

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.ops.linear_attention_helpers import QWEN_FLAGS
from tests.state_pool_guard import (
    check_strided_pool_in_place,
    pooled_call,
)
from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops._utils.utils import device_facts
from tileops.backend import BUILTIN, OpNotAvailableError
from tileops.contracts.linear_attention import GDNCall
from tileops.linear_attention import GDNFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.linear_attention.gdn import GDNFwdCall, GDNFwdWorkload
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.linear_attention.gdn.decode import GDNDenseDecodeFwdKernel
from tileops_nvidia_h200.linear_attention.gdn.prefill import GDNDensePrefillFwdKernel


@pytest.mark.smoke
@pytest.mark.sm89
@pytest.mark.in_tree_kernels
def test_gdn_split_prefill_preserves_tail_state() -> None:
    """A sparse long scan must exercise the split implementation, including its tail."""
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    torch.manual_seed(42)
    workload = GDNFwdWorkload(
        1, 16385, 1, 128, torch.bfloat16, value_heads=2, has_initial_state=True
    )
    op = GDNFwdOp()
    check(workload, op, *workload.gen_inputs())
    expected = "GDNSplitPrefillFwdKernel" if sm_count >= 64 else "GDNChunkPrefillFwdKernel"
    assert [type(kernel).__name__ for kernel in op.iter_kernels()] == [expected]


@pytest.mark.smoke
@pytest.mark.sm90
def test_gdn_prefill_packs_many_sequences_shorter_than_a_chunk(monkeypatch) -> None:
    """The warp-group solve over bfloat16 sequences of one length, each a chunk whose last
    rows lie past the sequence, with grouped value heads and the step size from raw logits
    doubled."""
    from tileops_nvidia_h200.linear_attention.gdn import prefill

    solves = []
    solve = prefill.prefill_solve_warpgroup
    monkeypatch.setattr(
        prefill, "prefill_solve_warpgroup", lambda *a, **kw: solves.append(1) or solve(*a, **kw)
    )
    torch.manual_seed(42)
    workload = GDNFwdWorkload(
        1,
        0,
        1,
        64,
        torch.bfloat16,
        value_heads=4,
        sequence_lengths=(40,) * 264,
        beta_sigmoid=True,
        allow_neg_eigval=True,
    )
    op = GDNFwdOp(use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True)
    check(workload, op, *workload.gen_inputs())
    assert solves


@pytest.mark.smoke
@pytest.mark.sm90
def test_gdn_prefill_keeps_busy_packed_sequences_whole(monkeypatch) -> None:
    """Packed sequences whose walks hold more than half the SMs run the one-kernel prefill."""
    from tileops_nvidia_h200.linear_attention.gdn import prefill

    calls = []
    fused = prefill.fused_gdr_prefill
    monkeypatch.setattr(
        prefill, "fused_gdr_prefill", lambda *a, **kw: calls.append(1) or fused(*a, **kw)
    )
    torch.manual_seed(42)
    workload = GDNFwdWorkload(
        1, 0, 8, 128, torch.bfloat16, value_heads=32, sequence_lengths=(128, 128, 128, 100)
    )
    check(workload, GDNFwdOp(), *workload.gen_inputs())
    assert calls


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("dtype", "params", "flags", "grouped"),
    [
        pytest.param(
            torch.bfloat16,
            dict(l2norm=True, raw_gate=True, beta_sigmoid=True, allow_neg_eigval=True),
            dict(
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=True,
            ),
            True,
            marks=pytest.mark.smoke,
            id="bf16-in-kernel-transforms",
        ),
        pytest.param(
            torch.float16,
            dict(seq_len=130, has_initial_state=True, state_v_first=True),
            dict(state_v_first=True),
            False,
            marks=pytest.mark.smoke,
            id="fp16-value-major-state",
        ),
        pytest.param(
            torch.float16,
            dict(seq_len=0, sequence_lengths=(100, 70), has_initial_state=True, l2norm=True),
            dict(use_qk_l2norm_in_kernel=True),
            False,
            marks=pytest.mark.full,
            id="fp16-packed",
        ),
    ],
)
def test_gdn_prefill_walks_few_heads_in_value_halves(
    dtype: torch.dtype, params: dict, flags: dict, grouped: bool, monkeypatch
) -> None:
    """Walks of 128-wide heads too few to hold the SMs split each head's value rows over two
    CTAs, fed by a pass that forms every chunk's products first: a row ending inside a chunk
    with every transform taken in kernel, long enough that one products CTA serves all the
    value heads of a key head, a float16 call continuing a value-major state, and packed
    float16 sequences with the Q/K norms taken in kernel. The queries run at four times the
    keys' scale, so their norms differ and a kernel scaling by the wrong one fails. Each cell
    takes its head count, and the first its length, from the device's SM count, so dispatch
    walks it in value halves on any SM90 part of 64 SMs or more."""
    from tileops_nvidia_h200.linear_attention.gdn import prefill

    calls, per_cta = [], []
    fused, products_program = prefill.fused_gdr_prefill, prefill.chunk_products_program
    monkeypatch.setattr(
        prefill,
        "fused_gdr_prefill",
        lambda *a, **kw: calls.append(kw.get("products")) or fused(*a, **kw),
    )
    monkeypatch.setattr(
        prefill,
        "chunk_products_program",
        lambda *a, **kw: per_cta.append(kw["heads_per_cta"]) or products_program(*a, **kw),
    )
    torch.manual_seed(42)
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    sequences = len(params.get("sequence_lengths", ())) or 1
    heads = 2 * (sm_count // (16 * sequences))
    seq_len = params.pop("seq_len", 64 * (2 * sm_count // heads + 1) + 12)
    workload = GDNFwdWorkload(1, seq_len, heads, 128, dtype, value_heads=3 * heads, **params)
    q, *rest = workload.gen_inputs()
    check(workload, GDNFwdOp(**flags), q * 4, *rest)
    assert calls and all(products is not None for products in calls)
    assert per_cta and all(count == (3 if grouped else 1) for count in per_cta)


_pooled = functools.partial(pooled_call, "GDNFwdOp", GDNFwdCall)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gdn_value_major_decode_reads_lane_rows_from_a_pool() -> None:
    """A pooled value-major step reads lane rows, two vectors a lane in four warps, and holds
    its query and key in the input dtype."""
    torch.manual_seed(42)
    flags = {"state_v_first": True, "use_qk_l2norm_in_kernel": True}
    workload = _pooled(torch.float16, B=5, S=1, H=2, HV=4, K=128, V=128, P=16, **flags)
    op = GDNFwdOp(**flags, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    [kernel] = op.iter_kernels()
    assert kernel.config == {"threads": 128, "lane_group": 16}


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("layout", ["strided-heads", "unaligned-pitch"])
def test_gdn_decode_copies_back_to_incompatible_pool(layout) -> None:
    """Decode on a packed temporary and update the original view in place."""
    torch.manual_seed(42)
    op = GDNFwdOp()
    check_strided_pool_in_place(
        _pooled(torch.bfloat16, B=4, S=1, H=2, HV=4, K=128, V=128, P=8), op, layout=layout
    )
    [kernel] = op.iter_kernels()
    assert kernel.slot_stride == 0


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="GDNFwdOp")
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gdn_graph_switches_padded_slots(monkeypatch) -> None:
    """Use the page pitch of a 27B vLLM recurrent pool, with a different slot on replay."""
    workload = _pooled(
        torch.bfloat16,
        some=("A_log", "dt_bias"),
        B=1,
        S=1,
        H=16,
        HV=48,
        K=128,
        V=128,
        P=3,
        state_v_first=True,
        **QWEN_FLAGS,
    )
    op = GDNFwdOp(**workload.call.arguments())
    inputs = list(workload.gen_inputs())
    storage = inputs[5].new_full((3, 52, 128, 128), 7)
    inputs[5] = storage[:, :48].copy_(inputs[5])
    inputs[10].fill_(1)

    # Copying the whole pool in and out would also produce correct values.
    # Check that the graph captures the original storage at the kernel boundary.
    seen = []
    forward = GDNDenseDecodeFwdKernel.forward

    def record(kernel, q, k, v, g, beta, initial_state, *rest):
        seen.append(initial_state.data_ptr())
        return forward(kernel, q, k, v, g, beta, initial_state, *rest)

    monkeypatch.setattr(GDNDenseDecodeFwdKernel, "forward", record)
    graph = CapturedGraph((op, inputs))
    assert inputs[5].data_ptr() in seen
    fresh = workload.gen_inputs()
    fresh[10].fill_(2)
    graph.renew(fresh)
    graph.replay()
    check(workload, op, *fresh, runs=lambda *args, **kwargs: graph.outputs[0])
    assert (storage[:, 48:] == 7).all()


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gdn_refuses_a_pooled_call_no_kernel_serves():
    """Dispatch on SM89 facts refuses the pooled prefill before a build: the SM89 chunk
    prefill reads and writes the states in batch order."""
    (in_tree,) = Kernel.devices
    call = GDNCall(
        arch=89,
        sm_count=128,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[89],
        batch=1,
        seq_len=256,
        heads=2,
        value_heads=4,
        dim_k=128,
        dim_v=128,
        dtype=torch.bfloat16,
        scale=128**-0.5,
        has_initial_state=True,
        varlen=True,
        num_sequences=2,
        pooled=True,
        device=torch.device(in_tree),
    )
    with pytest.raises(OpNotAvailableError, match="a state pool is not served"):
        GDNFwdOp().key_for("gdn", call)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch,heads,allow_neg_eigval",
    [
        pytest.param(1, 8, False, marks=pytest.mark.smoke, id="one-request-eight-heads"),
        pytest.param(4, 2, True, marks=pytest.mark.full, id="four-requests-two-heads"),
    ],
)
def test_gdn_column_decode_uses_the_call_gate_and_beta_shapes(batch, heads, allow_neg_eigval):
    """The Hopper decode reads the given gate and beta for each request and head."""
    from tileops_nvidia_h200.linear_attention.gdn.decode import GDNColumnDecodeKernel

    workload = GDNFwdWorkload(
        batch,
        1,
        heads,
        128,
        torch.bfloat16,
        has_initial_state=True,
        l2norm=True,
        beta_sigmoid=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    op = GDNFwdOp(
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
        target=BUILTIN,
    )
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    [kernel] = op.iter_kernels()
    assert type(kernel) is GDNColumnDecodeKernel
    expected, state = op(*inputs)
    dest = torch.full_like(expected, float("nan"))
    actual, updated = op(*inputs, out=dest)
    assert actual is dest
    assert torch.equal(actual, expected)
    assert torch.equal(updated, state)
    with pytest.raises(ValueError, match="runs on"):
        kernel.forward(*(tensor.cpu() for tensor in inputs[:6]))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gdn_mixed_checks_prefill_before_updating_decode():
    _check_mixed_refusal(GDNFwdOp().mixed)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.usefixtures("isolated_dynamo")
def test_gdn_mixed_compiled_refusal_preserves_decode():
    op = GDNFwdOp()
    _check_mixed_refusal(torch.compile(op.mixed, fullgraph=True))


def _check_mixed_refusal(mixed):
    """A valid decode must not advance when no default kernel serves the prompt."""
    device = run_device()
    pool = torch.randn(4, 2, 64, 64, device=device)
    before = pool.clone()
    v = torch.zeros(1, 3, 2, 64, dtype=torch.bfloat16, device=device)
    g = v[..., 0].contiguous().fill_(-1)
    # A rectangular state passes the manifest but has no prefill implementation.
    q = v.new_zeros((1, 3, 2, 128))
    host = torch.tensor([0, 3], device="cpu")
    with pytest.raises(OpNotAvailableError):
        mixed(
            tuple(x[:, :1] for x in (v, v, v, g, g)),
            (q, q, v, g, g),
            decode_state=pool,
            decode_indices=torch.tensor([1], dtype=torch.int32, device=device),
            prefill_state=None,
            cu_seqlens=host.to(device),
            cu_seqlens_cpu=host,
        )
    assert torch.equal(pool, before)


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.cuda_graph(op="GDNFwdOp")
@pytest.mark.parametrize("pooled,offset", [(False, 0), (True, 0), (True, 1)])
def test_gdn_mixed_writes_disjoint_output_views(monkeypatch, pooled, offset):
    """The two kernels write adjacent slices, including on replay with new slot IDs."""
    device = run_device()
    rng = torch.Generator(device=device).manual_seed(77)
    op = GDNFwdOp(state_v_first=True, use_qk_l2norm_in_kernel=True)

    def inputs(rows, length):
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device=device, generator=rng) * 0.1

        return (
            rand(rows, length, 2, 128),
            rand(rows, length, 2, 128),
            rand(rows, length, 4, 128),
            -rand(rows, length, 4).abs(),
            rand(rows, length, 4).sigmoid(),
        )

    decode, prompts = inputs(2, 1), inputs(1, 68)
    # Shifting a padded FP32 pool by one element forces the executor to realign it.
    storage = torch.randn(6 * 5 * 128 * 128 + offset, device=device, generator=rng)
    backing = storage[offset:].view(6, 5, 128, 128)
    pool = backing[:, :4]
    indices = torch.tensor([3, 0], device=device, dtype=torch.int32)
    host = torch.tensor([0, 3, 68], dtype=torch.int64, device="cpu")
    cu = host.to(device)
    initial = None if pooled else torch.randn(2, 4, 128, 128, device=device, generator=rng)
    slots = torch.tensor([2, 5], device=device, dtype=torch.int32) if pooled else None
    history = torch.tensor([False, True], device=device) if pooled else None
    flat = (*decode, *prompts, pool, indices, initial, cu, host, slots, history)

    def mixed(*args):
        state, dec_ids, start, offsets, cpu, pf_ids, mask = args[10:]
        return op.mixed(
            args[:5],
            args[5:10],
            decode_state=state,
            decode_indices=dec_ids,
            prefill_state=state if pooled else start,
            cu_seqlens=offsets,
            cu_seqlens_cpu=cpu,
            prefill_indices=pf_ids,
            prefill_has_initial_state=mask,
        )

    def reference():
        if pooled:
            pool[slots[~history].long()] = float("nan")
        ref = backing.clone()
        prefix, _ = op(*decode, ref[:, :4], state_indices=indices)
        start = (
            pool[slots.long()].masked_fill_(~history[:, None, None, None], 0) if pooled else initial
        )
        suffix, final = op(*prompts, start, cu, host)
        if pooled:
            ref[slots.long(), :4] = final
            final = ref[:, :4]
        return torch.cat((prefix[:, 0], suffix[0])), final, ref

    want, final, states = reference()
    seen = []
    pool_clones = 0
    clone = torch.Tensor.clone

    def record_clone(tensor, *args, **kwargs):
        nonlocal pool_clones
        if tensor is pool:
            pool_clones += 1
        return clone(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", record_clone)
        for cls in (GDNDenseDecodeFwdKernel, GDNDensePrefillFwdKernel):
            original = cls.forward

            def record(kernel, *args, forward=original, **kwargs):
                destination = args[12]
                seen.append(destination.data_ptr())
                return forward(kernel, *args, **kwargs)

            patch.setattr(cls, "forward", record)
        out, actual = mixed(*flat)
    # Only the two launches need the unaligned pool's values.
    assert pool_clones == (2 if offset else 0)
    assert seen == [out.data_ptr(), out[2:].data_ptr()]
    assert torch.equal(out, want)
    assert torch.equal(actual, final)
    assert torch.equal(backing, states)

    graph = CapturedGraph((mixed, flat))
    for x in (*decode, *prompts, backing):
        x.mul_(0.5)
    indices.copy_(torch.tensor([1, 4], device=device, dtype=torch.int32))
    if pooled:
        slots.copy_(torch.tensor([0, 3], device=device, dtype=torch.int32))
        history.logical_not_()
    else:
        initial.mul_(0.5)
    want, final, states = reference()
    # Keep the same packed sequence boundaries for this replay.
    graph.replay(held=[cu, host])
    out, actual = graph.outputs[0]
    assert torch.equal(out, want)
    assert torch.equal(actual, final)
    assert torch.equal(backing, states)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.cuda_graph(op="GDNFwdOp")
@pytest.mark.parametrize(
    "heads,length,state_v_first",
    [
        pytest.param(4, 37, True, marks=pytest.mark.smoke),
        pytest.param(4, 37, False, marks=pytest.mark.full),
        pytest.param(2, 512, True, marks=pytest.mark.full),
        pytest.param(2, 512, False, marks=pytest.mark.full),
        pytest.param(24, 127, True, marks=pytest.mark.full),
        pytest.param(64, 127, True, marks=pytest.mark.full),
        pytest.param(64, 127, False, marks=pytest.mark.full),
    ],
)
def test_gdn_prefill_padded_pool_replay(monkeypatch, heads, length, state_v_first):
    """Replay with new slots and history flags. No stale reads, repacking or padding writes."""
    torch.manual_seed(42)
    workload = _pooled(
        torch.bfloat16,
        B=2,
        S=length,
        H=2,
        HV=heads,
        K=128,
        V=128,
        P=5,
        some=("has_initial_state",),
        history=[1, 0],
        state_v_first=state_v_first,
    )
    q, k, v, g, beta, pool, *rest = workload.gen_inputs()
    op = GDNFwdOp(state_v_first=state_v_first)
    backing = pool.new_full((5, heads + 1, 128, 128), 7)
    view = backing[:, :heads]
    slots = torch.tensor([3, 0], dtype=torch.int32, device=q.device)
    history = torch.tensor([True, False], device=q.device)
    args = q, k, v, g * 1e-4, beta
    seen = []
    forward = GDNDensePrefillFwdKernel.forward

    def record(kernel, q, k, v, g, beta, initial_state, *rest):
        seen.append(initial_state.data_ptr())
        return forward(kernel, q, k, v, g, beta, initial_state, *rest)

    def run():
        dest = torch.full_like(v, float("nan"))
        result, updated = op(*args, view, state_indices=slots, has_initial_state=history, out=dest)
        assert result is dest
        return result, updated

    def check_step(launch):
        view.copy_(pool)
        view[slots[~history].long()] = float("nan")
        source = pool[slots.long()].masked_fill_(~history[:, None, None, None], 0)
        want, final = op(*args, source)
        expected = pool.clone()
        expected[slots.long()] = final
        result, updated = launch()
        assert updated.data_ptr() == view.data_ptr()
        torch.testing.assert_close(result, want, rtol=0, atol=0)
        torch.testing.assert_close(view, expected, rtol=0, atol=0)
        assert (backing[:, heads:] == 7).all()

    check_step(run)
    with monkeypatch.context() as patch:
        patch.setattr(GDNDensePrefillFwdKernel, "forward", record)
        inputs = (*args, view, None, None, None, None, slots, None, history)
        graph = CapturedGraph((op, inputs))
    assert seen[-1] == view.data_ptr()
    slots.copy_(torch.tensor([1, 4], dtype=torch.int32, device=q.device))
    history.logical_not_()
    for x in (*args, pool):
        x.mul_(0.5)

    def replay():
        graph.replay()
        return graph.outputs[0]

    check_step(replay)
