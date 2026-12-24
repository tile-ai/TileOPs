"""KDAFwdOp against the FP64 KDA recurrence in ``workloads/linear_attention/kda.py``."""

import functools
import math

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.ops.linear_attention_helpers import projection_columns
from tests.state_pool_guard import (
    DECODE_POOL_CASES,
    check_padded_slots_skipped,
    check_strided_pool_in_place,
    pooled_call,
)
from tests.workload_test_base import check
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention import (
    KDACall,
    chunk_prefill,
    chunk_programs,
    prepare_split,
)
from tileops._kernels.linear_attention.chunk_prefill import run_chunk_prefill
from tileops._kernels.linear_attention.kda import prefill as kda_prefill
from tileops._kernels.linear_attention.prepare_split import split_prepare_program
from tileops._utils.utils import device_facts
from tileops.backend import OpNotAvailableError
from tileops.linear_attention import KDAFwdOp
from workloads.linear_attention.kda import KDAFwdCall, KDAFwdWorkload
from workloads.workload_base import manifest_call


def _check(*args, **kwargs):
    workload = KDAFwdWorkload(*args, **kwargs)
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), *workload.gen_inputs())


@pytest.fixture
def chunk_prefill_runs(monkeypatch) -> list:
    """The calls the KDA chunked prefill makes to ``run_chunk_prefill``, one entry each."""
    runs = []

    def counted(*args, **kwargs):
        runs.append(1)
        return run_chunk_prefill(*args, **kwargs)

    monkeypatch.setattr(kda_prefill, "run_chunk_prefill", counted)
    return runs


@pytest.fixture
def fast_prepare_builds(monkeypatch) -> list:
    """The calls the split preparation makes to ``fast_prepare_program``, one entry each: the
    call's strides, its last operand."""
    builds = []
    fast = prepare_split.fast_prepare_program

    def counted(*args, **kwargs):
        builds.append(args[-1])
        return fast(*args, **kwargs)

    monkeypatch.setattr(prepare_split, "fast_prepare_program", counted)
    return builds


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_kda_prefill_matches_reference(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    _check(1, 256, 4, 128, dtype)


@pytest.mark.smoke
def test_kda_prefill_packs_a_batch_holding_an_empty_sequence() -> None:
    """A sequence with no token owns no chunk, applies no update and ends on its initial
    state; the ones around it keep their own chunks."""
    torch.manual_seed(42)
    _check(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(100, 0, 70, 130))


@pytest.mark.smoke
def test_kda_prefill_packs_sequences_that_fill_their_chunks() -> None:
    """The launch bound is loosest when every sequence ends on a chunk boundary.

    Four 64-token sequences need four chunks and the bound gives eight, so half the
    launch is the chunks past the last real one. They must leave the output alone.
    """
    torch.manual_seed(42)
    _check(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(64,) * 4)


@pytest.mark.smoke
def test_kda_prefill_reads_offsets_a_freed_buffer_left_behind() -> None:
    """Boundaries come from the offsets this call was handed, not the last ones.

    The caching allocator hands a freed block to the next tensor of the same size,
    so a second call can carry offsets at the address and version the first one had.
    """
    torch.manual_seed(42)
    _check(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(100, 100, 100))
    torch.cuda.empty_cache()
    _check(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(50, 120, 130))


@pytest.mark.smoke
def test_kda_prefill_serves_more_value_heads_than_query_heads() -> None:
    torch.manual_seed(42)
    _check(1, 256, 2, 128, torch.bfloat16, value_heads=4)


@pytest.mark.parametrize(
    ("heads", "sequence_lengths"),
    [
        pytest.param(16, (100, 130, 70, 64), marks=pytest.mark.smoke, id="four"),
        pytest.param(
            1, (2,) * 28000, marks=[pytest.mark.full, pytest.mark.sm90], id="past-state-walk"
        ),
    ],
)
def test_kda_prefill_packs_sequences(heads: int, sequence_lengths) -> None:
    """Packed sequences, most ending in a partial chunk. At 28,000 two-token sequences of
    width 128 their offsets beside the state walk's tiles pass the 227 KB of shared memory an
    SM90 block can opt into, so another kernel serves the call."""
    torch.manual_seed(42)
    _check(1, 0, heads, 128, torch.bfloat16, sequence_lengths=sequence_lengths)


@pytest.mark.smoke
def test_kda_prefill_serves_a_64_wide_state() -> None:
    torch.manual_seed(42)
    _check(1, 256, 4, 64, torch.bfloat16)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_kda_sm90_given_gate_lean_preparation_matches_reference(monkeypatch) -> None:
    """The referenced SM90 preparation in its lean form, which the plan picks only for tens of
    thousands of packed sequences, forced here on whole chunks and partial ones."""
    plan = chunk_prefill.launch_plan
    prepare = chunk_programs.chunk_prepare_program
    built = []

    def lean_plan(*args, **kwargs):
        found = plan(*args, **kwargs)
        return None if found is None else (True, found[1])

    def counted(*args, **kwargs):
        built.append((kwargs["lean"], kwargs.get("referenced")))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(chunk_prefill, "launch_plan", lean_plan)
    monkeypatch.setattr(chunk_programs, "chunk_prepare_program", counted)
    torch.manual_seed(42)
    _check(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(50, 120, 130))
    assert built == [(True, True)]


@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(8, marks=pytest.mark.smoke, id="b8"),
        pytest.param(1, marks=pytest.mark.full, id="b1"),
        # Enough (sequence, head) pairs for blocks that each own a whole state.
        pytest.param(32, marks=pytest.mark.full, id="b32-whole-state"),
        # Two 64-column blocks a state.
        pytest.param(16, marks=pytest.mark.full, id="b16-half-state"),
    ],
)
def test_kda_decode_matches_reference(batch: int) -> None:
    torch.manual_seed(42)
    _check(batch, 1, 4, 128, torch.bfloat16)


@pytest.mark.smoke
@pytest.mark.parametrize("state_v_first", [False, True], ids=["key-major", "value-major"])
def test_kda_decode_keeps_a_state_near_the_fp32_limit_finite(state_v_first: bool) -> None:
    """A 1e37 state, whose sums over the unnormalized rows pass the FP32 limit, gives a finite
    output and state in either layout, as the reference does."""
    flags = {"use_qk_l2norm_in_kernel": True, "state_v_first": state_v_first}
    call = manifest_call(
        "KDAFwdOp",
        {"T": "bfloat16"},
        some=["initial_state"],
        B=4,
        S=1,
        H=4,
        HV=4,
        K=128,
        V=128,
        **flags,
    )
    workload = KDAFwdCall(call)
    q, k, v, g, beta, state, *rest = workload.gen_inputs()
    q.fill_(1.0)
    k.fill_(1.0)
    v.zero_()
    g.zero_()
    beta.fill_(0.5)
    state.fill_(1e37)
    check(workload, KDAFwdOp(**flags), q, k, v, g, beta, state, *rest)


@pytest.mark.smoke
def test_kda_value_major_decode_keeps_a_scaled_output_finite_without_l2norm() -> None:
    """Without l2norm, a 1e37 state whose sum over the raw query row passes the FP32 limit,
    while the scaled sum does not, gives a finite output, as the reference does."""
    call = manifest_call(
        "KDAFwdOp",
        {"T": "bfloat16"},
        some=["initial_state"],
        B=4,
        S=1,
        H=4,
        HV=4,
        K=128,
        V=128,
        state_v_first=True,
    )
    workload = KDAFwdCall(call)
    q, k, v, g, beta, state, *rest = workload.gen_inputs()
    q.fill_(1.0)
    k.zero_()
    g.zero_()
    state.fill_(1e37)
    check(workload, KDAFwdOp(state_v_first=True), q, k, v, g, beta, state, *rest)


@pytest.mark.smoke
def test_kda_decode_runs_from_a_zero_state() -> None:
    torch.manual_seed(42)
    _check(4, 1, 4, 128, torch.bfloat16, has_initial_state=False)


@pytest.mark.smoke
@pytest.mark.sm89
def test_kda_prefill_in_99_kb_of_shared_memory() -> None:
    """SM89 gives a block 99 KB of opt-in shared memory, so a packed head dim 128 prefill
    runs on smaller programs than SM80 and SM90 build."""
    torch.manual_seed(7)
    _check(1, 0, 4, 128, torch.float16, sequence_lengths=(300, 1, 211))


@pytest.mark.smoke
@pytest.mark.sm89
def test_kda_prefill_scans_independent_value_tiles() -> None:
    """SM89 splits a long single-sequence scan with eight value heads into 16-column
    tiles, so every tile must read and write its own state and output columns.
    """
    torch.manual_seed(42)
    _check(1, 4096, 2, 128, torch.bfloat16, value_heads=8)


@pytest.mark.smoke
@pytest.mark.sm89
def test_kda_fused_prefill_reads_many_offsets_from_global_memory() -> None:
    """2048 sequences of four tokens: more boundaries than a block can stage."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(4,) * 2048)
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_prefill_refuses_what_no_kernel_serves() -> None:
    """A value axis wider than the key axis: the chunk-local half stages a value tile in
    buffers sized for a key tile."""
    call = KDACall(
        batch=1,
        seq_len=256,
        sequences=1,
        heads=4,
        value_heads=4,
        dim_k=64,
        dim_v=128,
        dtype=torch.bfloat16,
        scale=128**-0.5,
        sm_count=132,
        arch=90,
        calibration=None,
        smem_budget=0,
        device=torch.device(*Kernel.devices),
    )
    with pytest.raises(ValueError, match="K and V other than"):
        KDAFwdOp().key_for("kda", call)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("raw", "dtype", "split"),
    [
        pytest.param(False, torch.bfloat16, False, marks=pytest.mark.smoke, id="given-gate-bf16"),
        pytest.param(False, torch.float16, True, marks=pytest.mark.smoke, id="given-gate-fp16"),
        pytest.param(True, torch.bfloat16, True, marks=pytest.mark.full, id="raw-gate"),
    ],
)
def test_kda_sm90_chunk_prefill_splits_the_preparation_of_raw_and_fp16_gates(
    raw: bool, dtype: torch.dtype, split: bool, monkeypatch
) -> None:
    """On SM90 a bf16 given gate's chunks are prepared in the one centred launch; a raw gate's
    and an fp16 given gate's in the split FP32 launches. All match the recurrence."""
    torch.manual_seed(42)
    built = []

    def counted(*args, **kwargs):
        built.append(1)
        return split_prepare_program(*args, **kwargs)

    monkeypatch.setattr(prepare_split, "split_prepare_program", counted)
    flags = {"use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": raw}
    name = "bfloat16" if dtype == torch.bfloat16 else "float16"
    call = manifest_call(
        "KDAFwdOp",
        {"T": name},
        some=["A_log", "dt_bias"] if raw else [],
        B=1,
        S=256,
        H=4,
        HV=4,
        K=128,
        V=128,
        **flags,
    )
    workload = KDAFwdCall(call)
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())
    assert bool(built) == split


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
# Each architecture's budget at the wider state: the chunk plan's bytes grow with the width.
@pytest.mark.parametrize(
    "arch,budget", [(arch, BLOCK_SHARED_BYTES_OPT_IN[arch]) for arch in (80, 89, 90)]
)
def test_kda_raw_gate_prefill_uses_chunk_path(arch: int, budget: int) -> None:
    (in_tree,) = Kernel.devices
    dim = 128
    call = KDACall(
        batch=16,
        seq_len=256,
        sequences=16,
        heads=16,
        value_heads=16,
        dim_k=dim,
        dim_v=dim,
        dtype=torch.bfloat16,
        scale=dim**-0.5,
        gate_in_kernel=True,
        sm_count=132,
        arch=arch,
        smem_budget=budget,
        device=torch.device(in_tree),
    )
    assert KDAFwdOp().key_for("kda", call) == "kda_chunk_prefill"


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_raw_gate_prefill_refuses_more_sequences_than_its_state_walk_holds() -> None:
    """28,000 two-token sequences of a raw gate at width 128 on SM90: the chunk kernel's
    state walk does not fit and the one-CTA prefill takes no raw gate."""
    (in_tree,) = Kernel.devices
    call = KDACall(
        batch=1,
        seq_len=56000,
        sequences=28000,
        heads=1,
        value_heads=1,
        dim_k=128,
        dim_v=128,
        dtype=torch.bfloat16,
        scale=128**-0.5,
        gate_in_kernel=True,
        sm_count=132,
        arch=90,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=torch.device(in_tree),
    )
    with pytest.raises(OpNotAvailableError):
        KDAFwdOp().key_for("kda", call)


@pytest.mark.sm89
@pytest.mark.parametrize(
    ("dim", "dtype"),
    [
        pytest.param(64, torch.float16, marks=pytest.mark.smoke, id="64-fp16"),
        pytest.param(128, torch.bfloat16, marks=pytest.mark.smoke, id="128-bf16"),
    ],
)
def test_kda_fused_prefill_in_sm89_shared_memory(dim, dtype):
    """16 sequences of 256 tokens over 16 value heads: enough blocks to cover an SM89 device,
    with output and carried state checked at each width."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(16, 256, 16, dim, dtype)
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    "batch,heads",
    [
        pytest.param(1, 4, id="chunk"),
        pytest.param(16, 16, marks=pytest.mark.sm89, id="fused-sm89"),
    ],
)
def test_kda_prefill_correlated_keys(dtype, batch, heads):
    """Repeated keys must not destabilize the inverse, including a partial chunk."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(batch, 65, heads, 128, dtype)
    q, k, v, g, beta, state = workload.gen_inputs()
    inputs = (
        q,
        k[:, :1].expand_as(k).contiguous(),
        v,
        torch.full_like(g, -0.01),
        torch.full_like(beta, 0.95),
        state,
    )
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), *inputs)


def _raw_gate_workload(
    batch,
    seqlen,
    dim,
    lower_bound,
    some=(),
    dtype="bfloat16",
    heads=4,
    value_heads=None,
    l2norm=True,
    **shape,
):
    """A raw-gate workload and the op it checks."""
    call = manifest_call(
        "KDAFwdOp",
        {"T": dtype},
        B=batch,
        S=seqlen,
        H=heads,
        HV=value_heads or heads,
        K=dim,
        V=dim,
        use_qk_l2norm_in_kernel=l2norm,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        some=[*some, "A_log"],
        **shape,
    )
    return KDAFwdCall(call), KDAFwdOp(**call.arguments())


@pytest.mark.parametrize(
    "batch,seqlen,heads,value_heads,dim,dtype,lower_bound,packed",
    [
        pytest.param(
            1, 65, 2, 4, 64, "float16", None, False, marks=pytest.mark.smoke, id="grouped-fp16"
        ),
        pytest.param(
            1,
            65,
            4,
            4,
            128,
            "bfloat16",
            -5.0,
            True,
            marks=pytest.mark.smoke,
            id="bounded-packed-tail",
        ),
        pytest.param(
            1, 1100, 1, 2, 128, "bfloat16", -5.0, False, marks=pytest.mark.full, id="long-grouped"
        ),
        pytest.param(
            16,
            65,
            16,
            16,
            64,
            "float16",
            -0.25,
            False,
            marks=pytest.mark.full,
            id="bounded-many-sequences",
        ),
    ],
)
def test_kda_raw_gate_matches_reference(
    batch, seqlen, heads, value_heads, dim, dtype, lower_bound, packed
):
    """Raw gates preserve the recurrence across grouped heads, packed tails and saturation."""
    some = ["initial_state", "dt_bias"] + (["cu_seqlens", "cu_seqlens_cpu"] if packed else [])
    workload, op = _raw_gate_workload(
        batch,
        seqlen,
        dim,
        lower_bound,
        some,
        dtype=dtype,
        heads=heads,
        value_heads=value_heads,
        **({"seq_lens": [0, 1, 64]} if packed else {}),
    )
    inputs = list(workload.gen_inputs())
    inputs[3] = (
        torch.linspace(-100, 100, dim, device=inputs[3].device)
        .to(inputs[3])
        .expand_as(inputs[3])
        .contiguous()
    )
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="KDAFwdOp")
@pytest.mark.parametrize(
    "seqlen,lower_bound",
    [
        pytest.param(1, None, marks=pytest.mark.smoke, id="unbounded-decode"),
        pytest.param(65, -5.0, marks=pytest.mark.smoke, id="bounded-prefill"),
    ],
)
def test_kda_raw_gate_graph_replay(seqlen, lower_bound):
    """Replay reads changed gates, dt_bias and initial state and overwrites both returned
    tensors. The replay lowers dt_bias by 1, since two of its draws can agree within the
    tolerance."""
    workload, op = _raw_gate_workload(1, seqlen, 64, lower_bound, ["initial_state", "dt_bias"])
    check_replay(
        workload, op, [x - 1 if i == 9 else x for i, x in enumerate(workload.gen_inputs())]
    )


@pytest.mark.smoke
def test_kda_raw_gate_takes_large_softplus_arguments_as_identity() -> None:
    """A shifted gate past exp's FP32 range keeps the finite decay -exp(A_log) * shifted.

    softplus(100) is 100 within rounding, while exp(100) overflows FP32, so evaluating it as
    log1p(exp(100)) would give an infinite decay that zeroes the carried state.
    """
    torch.manual_seed(42)
    workload, op = _raw_gate_workload(1, 65, 64, None, ["initial_state"])
    inputs = list(workload.gen_inputs())
    inputs[3].fill_(100.0)
    # A decay of -0.25 per token keeps the carried state visible across the call.
    inputs[8].fill_(math.log(0.0025))
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_raw_gate_decode_reads_dt_bias() -> None:
    """Decode adds each channel's dt_bias to the raw gate before the softplus."""
    torch.manual_seed(42)
    workload, op = _raw_gate_workload(4, 1, 64, None, ["initial_state", "dt_bias"])
    inputs = list(workload.gen_inputs())
    inputs[3].zero_()
    inputs[8].zero_()
    # Channel decays from -softplus(-3) to -softplus(3) instead of -log(2) for every channel.
    inputs[9].copy_(torch.linspace(-3.0, 3.0, 64, device=inputs[9].device).repeat(4))
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_raw_gate_decode_keeps_state_when_factors_cross_fp32_range() -> None:
    """A finite decay retains the carried state when its raw factors cross FP32's range.

    exp(88) is near FP32's largest value and exp(-88) is subnormal, yet their product,
    the decay -1, is finite.
    """
    torch.manual_seed(42)
    workload, op = _raw_gate_workload(8, 1, 128, None, ["initial_state"])
    inputs = list(workload.gen_inputs())
    inputs[3].fill_(-88.0)
    inputs[8].fill_(88.0)
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_bounded_gate_zero_gate_survives_overflowing_rate() -> None:
    """A zero raw gate has decay lower_bound / 2 even when exp(A_log) overflows FP32."""
    torch.manual_seed(42)
    workload, op = _raw_gate_workload(
        1,
        65,
        128,
        -5.0,
        ["initial_state", "dt_bias", "cu_seqlens", "cu_seqlens_cpu"],
        seq_lens=[0, 1, 64],
    )
    inputs = list(workload.gen_inputs())
    inputs[3].zero_()
    inputs[8].fill_(100.0)
    inputs[9].zero_()
    check(workload, op, *inputs)


@pytest.mark.parametrize(
    "batch,seqlen,lower_bound,seq_lens",
    [
        pytest.param(2, 192, None, None, marks=pytest.mark.smoke, id="dense"),
        pytest.param(1, 300, -5.0, [1, 63, 100, 136], marks=pytest.mark.full, id="bounded-packed"),
        # The most sequences the SM90 one-launch preparation serves, and one more, which
        # keeps the split launches.
        pytest.param(255, 65, -5.0, None, marks=pytest.mark.full, id="many-sequences"),
        pytest.param(256, 65, -5.0, None, marks=pytest.mark.full, id="more-sequences"),
    ],
)
def test_kda_raw_gate_serves_many_chunk_heads(batch, seqlen, lower_bound, seq_lens) -> None:
    """Calls of many chunk-heads match the reference, dense and packed with partial chunks.

    64 chunk-heads dense and packed, and over 4000 chunk-heads of 255 and 256 sequences that
    each end in a partial chunk.
    """
    some = ["initial_state", "dt_bias"] + (["cu_seqlens", "cu_seqlens_cpu"] if seq_lens else [])
    shape = {"seq_lens": seq_lens} if seq_lens else {}
    workload, op = _raw_gate_workload(batch, seqlen, 128, lower_bound, some, heads=8, **shape)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "batch,seqlen,heads",
    [
        pytest.param(1, 65, 4, marks=pytest.mark.smoke),
        pytest.param(16, 2, 16, marks=pytest.mark.full),
        pytest.param(4, 1, 4, marks=pytest.mark.full),
    ],
)
def test_kda_gate_modes_and_operands_remain_call_local(batch, seqlen, heads):
    """Gate mode, bound, bias presence and operand values belong to the current call."""
    for raw, lower_bound, bias in [
        (True, -0.25, True),
        (True, -3.0, True),
        (True, None, True),
        (False, None, False),
    ]:
        call = manifest_call(
            "KDAFwdOp",
            {"T": "bfloat16"},
            B=batch,
            S=seqlen,
            H=heads,
            HV=heads,
            K=64,
            V=64,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=raw,
            lower_bound=lower_bound,
            some=["initial_state"] + (["dt_bias"] if bias else []) + (["A_log"] if raw else []),
        )
        workload = KDAFwdCall(call)
        inputs = list(workload.gen_inputs())
        op = KDAFwdOp(**call.arguments())
        check(workload, op, *inputs)
        if raw:
            inputs[8].add_(0.5)
            if bias:
                inputs[9].add_(0.75)
            check(workload, op, *inputs)
            if bias:
                inputs[9] = None
                check(workload, op, *inputs)


@pytest.mark.parametrize(
    "batch,heads",
    [
        pytest.param(1, 1, marks=pytest.mark.smoke, id="single-sequence"),
        pytest.param(32, 4, marks=pytest.mark.full, id="batched-sequences"),
    ],
)
def test_kda_raw_gate_preserves_each_channel_decay(batch, heads) -> None:
    """Zero beta and diagonal state expose each channel's accumulated decay in every output."""
    workload, op = _raw_gate_workload(
        batch, 64, 128, None, ["initial_state"], heads=heads, l2norm=False, scale=1.0
    )
    inputs = list(workload.gen_inputs())
    inputs[0].fill_(1.0)
    inputs[1].zero_()
    inputs[2].zero_()
    inputs[3].uniform_(-5.0, -3.0)
    inputs[4].zero_()
    inputs[5].copy_(torch.eye(128, device=inputs[5].device))
    inputs[8].zero_()
    check(workload, op, *inputs)


@pytest.mark.parametrize(
    "batch,heads",
    [
        pytest.param(1, 1, marks=pytest.mark.smoke, id="single-sequence"),
        pytest.param(32, 4, marks=pytest.mark.full, id="batched-sequences"),
    ],
)
def test_kda_bounded_gate_preserves_tiny_query_contributions(batch, heads) -> None:
    """A tiny normalized query component retains a finite contribution from a large value."""
    workload, op = _raw_gate_workload(batch, 64, 128, -5.0, heads=heads, scale=1.0)
    inputs = list(workload.gen_inputs())
    for index in (0, 1, 2, 4, 8):
        inputs[index].zero_()
    inputs[0][:, 15, :, 0] = 1e-30
    inputs[0][:, 15, :, 1] = 1.0
    inputs[1][:, 14, :, 0] = 1.0
    inputs[2][:, 14, :, 0] = 1e35
    inputs[3].fill_(100.0)
    inputs[4][:, 14, :] = 1.0
    check(workload, op, *inputs)


@pytest.mark.parametrize(
    "batch,heads",
    [
        pytest.param(1, 1, marks=pytest.mark.smoke, id="single-sequence"),
        pytest.param(32, 4, marks=pytest.mark.full, id="batched-sequences"),
    ],
)
def test_kda_bounded_gate_preserves_near_cancelling_contributions(batch, heads) -> None:
    """Small channelwise gate differences preserve the finite residual of cancelling projections."""
    workload, op = _raw_gate_workload(batch, 64, 128, -5.0, ["dt_bias"], heads=heads, scale=1.0)
    inputs = list(workload.gen_inputs())
    for index in (0, 1, 2, 3, 4, 8, 9):
        inputs[index].zero_()
    inputs[0][:, 16, :, :2] = 1.0
    inputs[1][:, 15, :, 0] = 1.0
    inputs[1][:, 15, :, 1] = -1.0
    inputs[2][:, 15, :, 0] = 1e6
    inputs[4][:, 15, :] = 1.0
    inputs[9].view(heads, -1)[:, 1] = 1e-3
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_raw_gate_preserves_finite_unnormalized_cancellation() -> None:
    """Large finite unnormalized operands retain a finite cancelling projection."""
    workload, op = _raw_gate_workload(1, 64, 128, None, heads=1, l2norm=False, scale=1.0)
    inputs = list(workload.gen_inputs())
    for index in (0, 1, 2, 4, 8):
        inputs[index].zero_()
    inputs[0][0, 0, 0, 0] = 2.0**-63
    inputs[1][0, 0, 0, :] = 2.0**63
    inputs[2][0, 0, 0, 0] = 1.0
    inputs[4][0, 0, 0] = 1.0
    inputs[0][0, 1, 0, 0::2] = 2.0**63
    inputs[0][0, 1, 0, 1::2] = -(2.0**63)
    inputs[3].fill_(-100.0)
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_raw_gate_preserves_finite_state_cancellation() -> None:
    """Large finite state contributions retain a finite cancelling output."""
    workload, op = _raw_gate_workload(32, 64, 128, None, scale=1.0)
    inputs = list(workload.gen_inputs())
    for index in (0, 1, 2, 4, 8):
        inputs[index].zero_()
    for token in range(16):
        inputs[1][:, token, :, token] = 2.0**32
        inputs[2][:, token, :, 0] = (-1.0 if token % 2 else 1.0) * (1.5 * 2.0**127)
        inputs[4][:, token, :] = 1.0
    inputs[0][:, 0, :, 0] = 2.0**32
    inputs[0][:, 16, :, :16] = 2.0**32
    inputs[3].fill_(-100.0)
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_raw_gate_preserves_finite_beta_correction() -> None:
    """A fractional beta retains a finite correction between large opposite values."""
    workload, op = _raw_gate_workload(32, 64, 128, None, scale=1.0)
    inputs = list(workload.gen_inputs())
    for index in (0, 1, 2, 4, 8):
        inputs[index].zero_()
    inputs[0][:, :2, :, 0] = 2.0**32
    inputs[1][:, :2, :, 0] = 2.0**32
    inputs[2][:, 0, :, 0] = -(1.5 * 2.0**127)
    inputs[2][:, 1, :, 0] = 1.5 * 2.0**127
    inputs[4][:, 0, :] = 1.0
    inputs[4][:, 1, :] = 0.5
    inputs[3].fill_(-100.0)
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_kda_bounded_gate_preserves_single_step_cancellation() -> None:
    """A single small gate difference retains the residual of two opposing channels."""
    workload, op = _raw_gate_workload(1, 64, 128, -5.0, ["dt_bias"], heads=1, scale=1.0)
    inputs = list(workload.gen_inputs())
    for index in (0, 1, 2, 4, 8, 9):
        inputs[index].zero_()
    inputs[0][0, 15, 0, 0] = 1.0
    inputs[0][0, 16, 0, :2] = 1.0
    inputs[1][0, 15, 0, 0] = 1.0
    inputs[1][0, 15, 0, 1] = -1.0
    inputs[2][0, 15, 0, 0] = 1e6
    inputs[4][0, 15, 0] = 1.0
    inputs[3].fill_(-100.0)
    inputs[3][0, 16, 0, 0] = 0.0
    inputs[3][0, 16, 0, 1] = 2.0**-19
    check(workload, op, *inputs)


def _strong_decays(dtype):
    """Uniform per-token log decays whose sum over a 16-row block overflows *dtype*."""
    return (-20.0, -12.0) if dtype == torch.bfloat16 else (-4.0, -2.0)


@pytest.mark.parametrize(
    "dtype,batch,heads,value_heads,dim,l2norm,boundary_decay",
    [
        pytest.param(
            torch.bfloat16,
            1,
            4,
            4,
            128,
            True,
            9.0,
            marks=pytest.mark.smoke,
            id="normalized-128-bf16",
        ),
        pytest.param(
            torch.float16,
            1,
            2,
            4,
            64,
            False,
            1.5,
            marks=pytest.mark.smoke,
            id="unnormalized-64-fp16",
        ),
        pytest.param(
            torch.bfloat16, 16, 16, 16, 128, False, 9.0, marks=pytest.mark.full, id="256-pairs-bf16"
        ),
        pytest.param(
            torch.float16, 16, 16, 16, 128, True, 1.5, marks=pytest.mark.full, id="256-pairs-fp16"
        ),
    ],
)
def test_kda_prefill_given_gate_mixes_ordinary_and_strong_chunks(
    dtype, batch, heads, value_heads, dim, l2norm, boundary_decay
):
    """Ordinary, strong, boundary-concentrated and steady decays in one call all stay accurate.

    The 64-token chunks rotate between the workload's decays, strong decays (also in the
    one-row tail), *boundary_decay* (log2) per token on every row of each 16-row block but its
    first and ninth, which puts the blocks' reference rows far apart, and a steady 6 (log2) per
    token, which bf16 rows centre within a 16-row block and which overflows them centred on a
    whole chunk. One sequence reaches the chunk program; 256 (sequence, head) pairs of six chunks
    reach the fused program on SM89 and the chunk program elsewhere.
    """
    torch.manual_seed(42)
    workload = KDAFwdWorkload(
        batch, 5 * 64 + 1, heads, dim, dtype, l2norm=l2norm, value_heads=value_heads
    )
    q, k, v, g, beta, state = workload.gen_inputs()
    chunk = torch.arange(g.shape[1], device=g.device) // 64 % 4
    row = torch.arange(g.shape[1], device=g.device) % 16
    concentrated = torch.where((row == 0) | (row == 8), 0.0, -boundary_decay * math.log(2))
    g = g.float()
    g[:, chunk == 1] = torch.empty_like(g[:, chunk == 1]).uniform_(*_strong_decays(dtype))
    g[:, chunk == 2] = concentrated[chunk == 2][None, :, None, None].expand_as(g[:, chunk == 2])
    g[:, chunk == 3] = -6.0 * math.log(2)
    g = g.to(dtype)
    if not l2norm:
        # Unit keys keep the delta rule contractive without the in-kernel normalization.
        q, k = (x / x.norm(dim=-1, keepdim=True) for x in (q, k))
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=l2norm), q, k, v, g, beta, state)


@pytest.mark.smoke
@pytest.mark.sm90
def test_kda_prefill_given_gate_centres_a_steady_decay_by_block() -> None:
    """A bf16 decay of 2.5 (log2) per token on half the key channels centres within each 16-row
    block and not within a whole chunk, while the other channels carry a large initial state
    through every row: the outputs and final states of its whole chunks, its 50-row sequence
    and its 56-row tail depend on ``w`` and on the step sizes it carries."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(50, 120, 130))
    q, k, v, g, beta, state, offsets, host_offsets = workload.gen_inputs()
    channel = torch.arange(g.shape[-1], device=g.device)
    g = torch.where(channel % 2 == 0, -2.5 * math.log(2), 0.0).expand_as(g).to(g.dtype)
    state = state * 50.0
    check(
        workload,
        KDAFwdOp(use_qk_l2norm_in_kernel=True),
        q,
        k,
        v,
        g,
        beta,
        state,
        offsets,
        host_offsets,
    )


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("dim", "l2norm", "heads", "period", "drop"),
    [
        pytest.param(128, True, 4, 16, 100.0, marks=pytest.mark.smoke, id="normalized-128"),
        pytest.param(
            128, True, 4, 64, 70.0 * math.log(2), marks=pytest.mark.full, id="once-a-chunk-128"
        ),
        pytest.param(64, True, 4, 16, 100.0, marks=pytest.mark.full, id="normalized-64"),
        pytest.param(
            128, False, 2, 16, 100.0, marks=pytest.mark.full, id="unnormalized-grouped-128"
        ),
    ],
)
def test_kda_prefill_given_gate_drops_inside_its_blocks(dim, l2norm, heads, period, drop):
    """A bf16 chunk whose decay drops *drop* nats on the fifth row of every *period* rows, and
    nowhere else, lies past the block bound while the entries inside each block stay of order
    one, so its per-pair diagonal blocks decide the output: at both supported widths, with
    unnormalized rows of key heads shared by two value heads, and with one drop a chunk, which
    passes the chunk-wide bound and still takes the per-pair diagonal blocks of normalized rows."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(1, 128, heads, dim, torch.bfloat16, l2norm=l2norm, value_heads=4)
    q, k, v, g, beta, state = workload.gen_inputs()
    if not l2norm:
        # Unit keys keep the delta rule contractive without the in-kernel normalization.
        q, k = (x / x.norm(dim=-1, keepdim=True) for x in (q, k))
    row = torch.arange(g.shape[1], device=g.device) % period
    g = torch.where(row == 4, -drop, 0.0)[None, :, None, None].expand_as(g).to(g.dtype)
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=l2norm), q, k, v, g, beta, state)


@pytest.mark.sm90
@pytest.mark.parametrize(
    "packed",
    [
        pytest.param(False, marks=pytest.mark.smoke, id="dense"),
        pytest.param(True, marks=pytest.mark.full, id="varlen"),
    ],
)
def test_kda_prefill_strong_decay_sequence_among_ordinary_sequences(packed):
    """One strongly decayed sequence leaves ordinary sequences unchanged."""
    heads = 32
    sm_count = device_facts().sm_count
    sequences = max(4, -(-sm_count // heads))
    length = 6144
    torch.manual_seed(42)
    if packed:
        lengths = tuple(length + (-200, 100, 200, -100)[i % 4] for i in range(sequences))
        workload = KDAFwdWorkload(1, 0, heads, 128, torch.bfloat16, sequence_lengths=lengths)
        start = lengths[0]
    else:
        workload = KDAFwdWorkload(sequences, length, heads, 128, torch.bfloat16)
        start = length
    inputs = list(workload.gen_inputs())
    g = inputs[3].clone()
    flat = g.view(-1, *g.shape[2:])
    strong = flat[start + 100 : start + 228]
    strong.copy_(torch.empty(strong.shape, device=g.device).uniform_(*_strong_decays(g.dtype)))
    inputs[3] = g
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), *inputs)


_pooled = functools.partial(pooled_call, "KDAFwdOp", KDAFwdCall)


@pytest.mark.parametrize(("dtype", "dim", "flags"), DECODE_POOL_CASES)
def test_kda_decode_updates_its_slots_of_a_state_pool(
    dtype: torch.dtype, dim: int, flags: dict
) -> None:
    """A decode step reads each sequence's state from its slot and writes it back in place,
    in either state layout; a 64-wide value-major row takes half the lanes of a 128-wide one."""
    torch.manual_seed(42)
    workload = _pooled(dtype, B=5, S=1, H=2, HV=4, K=dim, V=dim, P=16, **flags)
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())


@pytest.mark.smoke
def test_kda_raw_gate_decode_updates_its_slots_of_a_state_pool() -> None:
    """A pooled step forms each channel's decay from the raw gate, its rate and its bias."""
    torch.manual_seed(42)
    flags = {"state_v_first": True, "use_gate_in_kernel": True, "lower_bound": -5.0}
    workload = _pooled(
        torch.bfloat16,
        some=("A_log", "dt_bias"),
        B=3,
        S=1,
        H=2,
        HV=4,
        K=128,
        V=128,
        P=8,
        **flags,
    )
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())


@pytest.mark.smoke
def test_kda_decode_steps_a_value_major_state() -> None:
    """A value-major step in batch order."""
    torch.manual_seed(42)
    call = manifest_call(
        "KDAFwdOp",
        {"T": "bfloat16"},
        some=["initial_state"],
        B=3,
        S=1,
        H=2,
        HV=4,
        K=128,
        V=128,
        state_v_first=True,
    )
    workload = KDAFwdCall(call)
    check(workload, KDAFwdOp(state_v_first=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    ("dtype", "dim", "drafts", "flags", "row"),
    [
        # Packed full, partial, one-token and empty sequences over a value-major state.
        pytest.param(
            torch.bfloat16,
            128,
            8,
            {"state_v_first": True, "use_qk_l2norm_in_kernel": True},
            {"B": 1, "S": 21, "seq_lens": [8, 5, 0, 1, 7], "some": ("cu_seqlens",)},
            marks=pytest.mark.smoke,
            id="packed-value-major",
        ),
        # Equal lengths over a 64-wide key-major state.
        pytest.param(
            torch.float16,
            64,
            4,
            {},
            {"B": 3, "S": 3},
            marks=pytest.mark.smoke,
            id="fp16-key-major-64",
        ),
        # GLM-5.3-Flash's form: the bounded raw gate.
        pytest.param(
            torch.bfloat16,
            128,
            2,
            {"use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True, "lower_bound": -5.0},
            {"B": 2, "S": 2, "some": ("A_log", "dt_bias")},
            marks=pytest.mark.full,
            id="glm-bounded-gate",
        ),
        # Enough blocks for the full 128-wide key-major value tile.
        pytest.param(
            torch.bfloat16,
            128,
            4,
            {"use_qk_l2norm_in_kernel": True},
            {"B": 64, "S": 3},
            marks=pytest.mark.full,
            id="key-major-many-sequences",
        ),
    ],
)
def test_kda_decode_verifies_drafts_from_the_accepted_slot(
    dtype: torch.dtype, dim: int, drafts: int, flags: dict, row: dict
) -> None:
    """With num_accepted_tokens, each sequence starts from the slot of its last accepted token,
    a random one of its drafts, and leaves the state after each of its tokens in that token's
    slot; every other slot keeps its state."""
    torch.manual_seed(42)
    row = dict(row)
    some = ("num_accepted_tokens", *row.pop("some", ()))
    sequences = len(row["seq_lens"]) if "seq_lens" in row else row["B"]
    workload = _pooled(
        dtype, some=some, H=2, HV=4, K=dim, V=dim, P=sequences * drafts, L=drafts, **row, **flags
    )
    inputs = list(workload.gen_inputs())
    accepted = inputs[11]
    inputs[11] = torch.randint(
        1, drafts + 1, accepted.shape, dtype=accepted.dtype, device=accepted.device
    )
    check(workload, KDAFwdOp(**flags), *inputs)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.cuda_graph(op="KDAFwdOp")
def test_kda_draft_verification_graph_replay() -> None:
    """A captured verification reads the tokens, slots and accepted counts of the replay: each
    sequence starts from the slot its replayed count names and writes the replayed pool."""
    torch.manual_seed(42)
    flags = {"use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": True, "lower_bound": -5.0}
    workload = _pooled(
        torch.bfloat16,
        some=("num_accepted_tokens", "A_log", "dt_bias"),
        B=2,
        S=2,
        H=2,
        HV=4,
        K=128,
        V=128,
        P=8,
        L=2,
        **flags,
    )
    fresh = list(workload.gen_inputs())
    # The sequences trade their slot rows, and each resumes from its second draft.
    fresh[10] = fresh[10].flip(0).contiguous()
    fresh[11] = torch.full_like(fresh[11], 2)
    check_replay(workload, KDAFwdOp(**flags), fresh)


# Enough (sequence, value head) pairs for the one-kernel prefill on any SM89 device.
_FUSED_HEADS = 64
# SM89 builds the one-kernel prefill's compact program, SM90 its full one.
_FUSED_ARCHS = [
    pytest.param("sm89", marks=pytest.mark.sm89, id="sm89"),
    pytest.param("sm90", marks=pytest.mark.sm90, id="sm90"),
]


def _one_wave_heads(sequences: int) -> int:
    """Value heads, a multiple of four, that give *sequences* sequences as many (sequence,
    value head) pairs as the device has SMs, rounded down."""
    return 4 * (device_facts().sm_count // (4 * sequences))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("dtype", "batch", "seq_len", "sequences", "key"),
    [
        pytest.param(
            torch.float16, 132, 64, 132, "kda_fused_prefill", id="fp16-64-tokens-132-pairs"
        ),
        pytest.param(torch.float16, 132, 65, 132, "kda_chunk_prefill", id="fp16-65-tokens"),
        pytest.param(torch.float16, 133, 64, 133, "kda_chunk_prefill", id="fp16-133-pairs"),
        pytest.param(
            torch.float16, 1, 132 * 64, 132, "kda_fused_prefill", id="fp16-packed-64-on-average"
        ),
        pytest.param(
            torch.float16, 1, 132 * 64 + 1, 132, "kda_chunk_prefill", id="fp16-packed-past-64"
        ),
        pytest.param(torch.bfloat16, 132, 64, 132, "kda_chunk_prefill", id="bf16"),
    ],
)
def test_kda_sm90_given_gate_prefill_walks_one_cta_for_one_chunk_in_one_wave(
    dtype: torch.dtype, batch: int, seq_len: int, sequences: int, key: str
) -> None:
    """On SM90 an fp16 given-gate prefill takes the one-CTA prefill only while its sequences
    average at most one 64-token chunk and its (sequence, value head) pairs fit one wave of the
    device's SMs; bf16 given gates take the chunk-parallel prefill. One value head makes the
    pairs the sequences."""
    call = KDACall(
        batch=batch,
        seq_len=seq_len,
        sequences=sequences,
        heads=1,
        value_heads=1,
        dim_k=128,
        dim_v=128,
        dtype=dtype,
        scale=128**-0.5,
        varlen=batch != sequences,
        l2norm=True,
        sm_count=132,
        arch=90,
        calibration=None,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=torch.device(*Kernel.devices),
    )
    assert KDAFwdOp(use_qk_l2norm_in_kernel=True).key_for("kda", call) == key


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_sm90_fp16_one_cta_prefill_forms_a_strong_chunk_per_pair(chunk_prefill_runs) -> None:
    """Sequences of one chunk in one wave of value heads take the SM90 fp16 one-CTA prefill; a
    chunk whose decay overflows fp16 rows centred on it takes per-pair entries beside centred
    ones."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(4, 64, _one_wave_heads(4), 128, torch.float16)
    q, k, v, g, beta, state = workload.gen_inputs()
    g = g.clone()
    g[1] = torch.empty_like(g[1]).uniform_(*_strong_decays(g.dtype))
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), q, k, v, g, beta, state)
    assert not chunk_prefill_runs


# Sequence lengths whose chunk counts differ (one is empty) and lengths of two chunks each.
_UNEVEN = [100, 0, 37, 64]
_EVEN = [100, 70, 120, 66]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("state_v_first", "dtype", "chunked"),
    [
        pytest.param(
            False,
            torch.bfloat16,
            False,
            marks=[pytest.mark.sm89, pytest.mark.smoke],
            id="uneven-chunks-sm89-key-major",
        ),
        pytest.param(
            False,
            torch.bfloat16,
            True,
            marks=[pytest.mark.sm90, pytest.mark.smoke],
            id="uneven-chunks-sm90-key-major",
        ),
        pytest.param(
            False,
            torch.float16,
            False,
            marks=[pytest.mark.sm90, pytest.mark.smoke],
            id="uneven-chunks-fp16-sm90-key-major",
        ),
        pytest.param(
            True,
            torch.bfloat16,
            False,
            marks=[pytest.mark.sm89, pytest.mark.full],
            id="uneven-chunks-sm89-value-major",
        ),
        pytest.param(
            True,
            torch.bfloat16,
            True,
            marks=[pytest.mark.sm90, pytest.mark.full],
            id="uneven-chunks-sm90-value-major",
        ),
        pytest.param(
            True,
            torch.float16,
            False,
            marks=[pytest.mark.sm90, pytest.mark.full],
            id="uneven-chunks-fp16-sm90-value-major",
        ),
    ],
)
def test_kda_prefill_updates_its_slots_of_a_state_pool(
    state_v_first: bool,
    dtype: torch.dtype,
    chunked: bool,
    chunk_prefill_runs,
) -> None:
    """Packed sequences start from and end in their slots, in either state layout; an empty
    sequence leaves its slot as it was. Enough (sequence, value head) pairs for the one-CTA
    walk of each sequence on SM89; on SM90 the chunk-parallel prefill serves bf16 given gates,
    and the one-CTA walk fp16 ones of at most one chunk a sequence on average in one wave,
    carrying the longest sequence's state across its two chunks."""
    torch.manual_seed(42)
    flags = {"state_v_first": state_v_first, "use_qk_l2norm_in_kernel": True}
    heads = _one_wave_heads(len(_UNEVEN)) if dtype == torch.float16 else _FUSED_HEADS
    workload = _pooled(
        dtype,
        some=("cu_seqlens", "cu_seqlens_cpu"),
        B=1,
        S=sum(_UNEVEN),
        seq_lens=_UNEVEN,
        H=4,
        HV=heads,
        K=128,
        V=128,
        P=12,
        **flags,
    )
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())
    assert bool(chunk_prefill_runs) == chunked


@pytest.mark.sm90
@pytest.mark.smoke
def test_kda_prefill_walks_equal_packed_lengths_in_the_interleaved_order() -> None:
    """Three packed sequences of one length over 64 value heads are 192 state walks, past one
    wave of the SM90's 132 SMs; with their lengths on the host, equal lengths take the
    interleaved walk, which reads the offsets alone."""
    torch.manual_seed(42)
    _check(1, 0, 64, 128, torch.bfloat16, sequence_lengths=(130, 130, 130))


@pytest.mark.smoke
def test_kda_raw_gate_prefill_updates_its_slots_of_a_value_major_pool() -> None:
    """Packed raw-gate sequences, which only the chunk-parallel prefill serves, start from and
    end in their slots of a value-major pool; an empty sequence leaves its slot as it was."""
    torch.manual_seed(42)
    flags = {"state_v_first": True, "use_gate_in_kernel": True, "lower_bound": -5.0}
    workload = _pooled(
        torch.bfloat16,
        some=("cu_seqlens", "cu_seqlens_cpu", "A_log", "dt_bias"),
        B=1,
        S=sum(_UNEVEN),
        seq_lens=_UNEVEN,
        H=4,
        HV=_FUSED_HEADS,
        K=128,
        V=128,
        P=12,
        **flags,
    )
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())


@pytest.mark.parametrize(
    ("length", "heads", "pooled"),
    [
        # Only the SM90 walk forms the outputs itself.
        pytest.param(
            65, 4, True, marks=[pytest.mark.sm90, pytest.mark.smoke], id="outputs-in-walk-pool"
        ),
        pytest.param(
            65,
            4,
            False,
            marks=[pytest.mark.sm90, pytest.mark.full],
            id="outputs-in-walk-batch-order",
        ),
        pytest.param(1200, 2, False, marks=pytest.mark.full, id="output-launch-batch-order"),
        pytest.param(1200, 2, True, marks=pytest.mark.full, id="output-launch-pool"),
    ],
)
def test_kda_chunk_prefill_walks_a_value_major_state(pooled: bool, length: int, heads: int) -> None:
    """A few value heads are too few for the one-CTA walk, so the chunk-parallel prefill
    starts from and returns value-major states. SM90 forms a short call's outputs in the
    walk and a longer call's in a launch of its own after it, as every call does elsewhere."""
    torch.manual_seed(42)
    flags = {"state_v_first": True, "use_qk_l2norm_in_kernel": True}
    shape = {"B": 1, "S": length, "H": heads, "HV": heads, "K": 128, "V": 128}
    if pooled:
        workload = _pooled(torch.bfloat16, P=6, **shape, **flags)
    else:
        call = manifest_call(
            "KDAFwdOp", {"T": "bfloat16"}, some=["initial_state"], **shape, **flags
        )
        workload = KDAFwdCall(call)
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())


_ROLLBACK = {"B": 3, "S": 3, "L": 4, "some": ("num_accepted_tokens",)}


@pytest.mark.parametrize(
    ("flags", "row", "padded"),
    [
        pytest.param({}, {"B": 5, "S": 1}, [1, 3], marks=pytest.mark.smoke),
        pytest.param({"state_v_first": True}, {"B": 5, "S": 1}, [1, 3], marks=pytest.mark.full),
        # Under rollback a padded start slot skips the sequence and a padded token slot skips
        # that token's store.
        pytest.param({}, _ROLLBACK, [0, (1, 2)], marks=pytest.mark.full),
        pytest.param({"state_v_first": True}, _ROLLBACK, [0, (1, 2)], marks=pytest.mark.full),
        pytest.param(
            {},
            {
                "B": 1,
                "S": sum(_UNEVEN),
                "seq_lens": _UNEVEN,
                "HV": _FUSED_HEADS,
                "some": ("cu_seqlens",),
            },
            [0, 2],
            marks=[pytest.mark.sm80, pytest.mark.full],
        ),
        pytest.param(
            {},
            {
                "B": 1,
                "S": sum(_UNEVEN),
                "seq_lens": _UNEVEN,
                "HV": _FUSED_HEADS,
                "some": ("cu_seqlens",),
            },
            [0, 2],
            marks=[pytest.mark.sm90, pytest.mark.full],
        ),
        pytest.param(
            {"state_v_first": True},
            {
                "B": 1,
                "S": sum(_UNEVEN),
                "seq_lens": _UNEVEN,
                "HV": _FUSED_HEADS,
                "some": ("cu_seqlens",),
            },
            [0, 2],
            marks=[pytest.mark.sm80, pytest.mark.full],
        ),
        pytest.param(
            {"state_v_first": True},
            {
                "B": 1,
                "S": sum(_UNEVEN),
                "seq_lens": _UNEVEN,
                "HV": _FUSED_HEADS,
                "some": ("cu_seqlens",),
            },
            [0, 2],
            marks=[pytest.mark.sm90, pytest.mark.full],
        ),
        pytest.param(
            {},
            {
                "B": 1,
                "S": sum(_EVEN),
                "seq_lens": _EVEN,
                "HV": _FUSED_HEADS,
                "some": ("cu_seqlens", "cu_seqlens_cpu"),
            },
            [0, 2],
            marks=[pytest.mark.sm89, pytest.mark.full],
        ),
        pytest.param(
            {},
            {
                "B": 1,
                "S": sum(_UNEVEN),
                "seq_lens": _UNEVEN,
                # The SM90 one-CTA walk serves fp16 calls of one chunk a sequence on average in
                # one wave.
                "HV": "one-wave",
                "some": ("cu_seqlens", "cu_seqlens_cpu"),
                "dtype": torch.float16,
            },
            [0, 2],
            marks=[pytest.mark.sm90, pytest.mark.full],
        ),
        pytest.param(
            {"state_v_first": True},
            {
                "B": 1,
                "S": sum(_EVEN),
                "seq_lens": _EVEN,
                "HV": _FUSED_HEADS,
                "some": ("cu_seqlens", "cu_seqlens_cpu"),
            },
            [0, 2],
            marks=[pytest.mark.sm89, pytest.mark.full],
        ),
        pytest.param(
            {"state_v_first": True},
            {
                "B": 1,
                "S": sum(_UNEVEN),
                "seq_lens": _UNEVEN,
                # The SM90 one-CTA walk serves fp16 calls of one chunk a sequence on average in
                # one wave.
                "HV": "one-wave",
                "some": ("cu_seqlens", "cu_seqlens_cpu"),
                "dtype": torch.float16,
            },
            [0, 2],
            marks=[pytest.mark.sm90, pytest.mark.full],
        ),
    ],
    ids=[
        "decode-key-major",
        "decode-value-major",
        "rollback-key-major",
        "rollback-value-major",
        "chunk-prefill-key-major-sm80",
        "chunk-prefill-key-major-sm90",
        "chunk-prefill-value-major-sm80",
        "chunk-prefill-value-major-sm90",
        "fused-prefill-key-major-sm89",
        "fused-prefill-key-major-sm90",
        "fused-prefill-value-major-sm89",
        "fused-prefill-value-major-sm90",
    ],
)
def test_kda_skips_the_states_of_negative_slots(flags: dict, row: dict, padded: list) -> None:
    """The decode, its draft verification and both packed prefills write no state for a slot
    of -1, in either layout: the pool's neighbours and the slots of the padded sequences keep
    their states, every other slot ends as in the unpadded call."""
    torch.manual_seed(42)
    row = {"H": 4, "HV": 4, "K": 128, "V": 128, "P": 12, **row}
    some = row.pop("some", ())
    dtype = row.pop("dtype", torch.bfloat16)
    if row["HV"] == "one-wave":
        row["HV"] = _one_wave_heads(len(row["seq_lens"]))
    inputs = _pooled(dtype, some=some, **row, **flags).gen_inputs()
    check_padded_slots_skipped(KDAFwdOp(**flags, validate_inputs=True), inputs, 5, 10, padded)


@pytest.mark.smoke
@pytest.mark.parametrize("arch", _FUSED_ARCHS)
def test_kda_fused_prefill_walks_a_value_major_state(arch) -> None:
    """Equal-length sequences of one chunk start from value-major states in batch order and
    return them. On SM90 their (sequence, value head) pairs run in one wave."""
    torch.manual_seed(42)
    heads = _FUSED_HEADS if arch == "sm89" else _one_wave_heads(4)
    call = manifest_call(
        "KDAFwdOp",
        {"T": "float16"},
        some=["initial_state"],
        B=4,
        S=64,
        H=4,
        HV=heads,
        K=128,
        V=128,
        state_v_first=True,
    )
    workload = KDAFwdCall(call)
    check(workload, KDAFwdOp(state_v_first=True), *workload.gen_inputs())


@pytest.mark.smoke
def test_kda_decode_updates_a_strided_pool_in_place() -> None:
    """A pool that is a strided view is advanced in place, the call returning that view."""
    torch.manual_seed(42)
    check_strided_pool_in_place(
        _pooled(torch.bfloat16, B=4, S=1, H=2, HV=4, K=128, V=128, P=8, state_v_first=True),
        KDAFwdOp(state_v_first=True),
    )


@pytest.mark.sm90
@pytest.mark.smoke
def test_kda_long_prefill_walks_a_value_major_pool() -> None:
    """A long value-major pooled prefill with one strongly decayed chunk."""
    torch.manual_seed(42)
    heads = 32
    sequences = max(4, -(-device_facts().sm_count // heads))
    length = 6144
    flags = {"state_v_first": True, "use_qk_l2norm_in_kernel": True}
    call = manifest_call(
        "KDAFwdOp",
        {"T": "bfloat16"},
        some=["initial_state", "state_indices"],
        B=sequences,
        S=length,
        H=heads,
        HV=heads,
        K=128,
        V=128,
        P=2 * sequences,
        **flags,
    )
    workload = KDAFwdCall(call)
    inputs = list(workload.gen_inputs())
    g = inputs[3].clone()
    strong = g[1, 100:228]
    strong.copy_(torch.empty(strong.shape, device=g.device).uniform_(*_strong_decays(g.dtype)))
    inputs[3] = g
    check(workload, KDAFwdOp(**flags), *inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_refuses_a_packed_token_over_an_empty_sequence() -> None:
    """One packed token over two sequences leaves one empty: the decode reads one token and one
    state a row, so the op refuses the call instead of pairing a slot with the wrong token."""
    torch.manual_seed(42)
    workload = _pooled(
        torch.bfloat16,
        some=("cu_seqlens",),
        B=1,
        S=1,
        seq_lens=[0, 1],
        H=2,
        HV=4,
        K=128,
        V=128,
        P=8,
        state_v_first=True,
    )
    inputs = workload.gen_inputs()
    with pytest.raises(OpNotAvailableError, match="one token a sequence"):
        KDAFwdOp(state_v_first=True)(*inputs[:10], state_indices=inputs[10])


def _check_strided_equals_packed(op: KDAFwdOp, strided) -> None:
    """*op* over *strided*, in signature order, returns bit for bit what it returns over the
    same inputs with ``q``, ``k``, ``v``, ``g`` and ``beta`` packed, each on a copy of the pool."""

    def run(inputs):
        *tensors, slots, accepted = inputs
        tensors[5] = tensors[5].clone()
        return op(*tensors, state_indices=slots, num_accepted_tokens=accepted)

    packed = (*(t.contiguous() for t in strided[:5]), *strided[5:])
    for got, want in zip(run(strided), run(packed), strict=True):
        assert torch.equal(got, want)


_GLM_FLAGS = {
    "use_qk_l2norm_in_kernel": True,
    "use_gate_in_kernel": True,
    "lower_bound": -5.0,
}


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("row", "flags", "dtype", "layout"),
    [
        # GLM-5.3-Flash at batch 1: q, k and v the 24576 columns of the convolution output, g
        # and beta packed.
        pytest.param(
            {"S": 1000, "H": 64, "HV": 64, "P": 2},
            _GLM_FLAGS,
            torch.bfloat16,
            "qkv",
            marks=pytest.mark.smoke,
            id="glm-5.3-flash",
        ),
        # Given fp16 gates on 256 chunk heads take the one-launch preparation.
        pytest.param(
            {"S": 1000, "H": 16, "HV": 16, "P": 2},
            {"use_qk_l2norm_in_kernel": True},
            torch.float16,
            "all",
            marks=pytest.mark.smoke,
            id="fp16-given-gate",
        ),
        # GLM-5.3-Flash in the fast tier: its one-launch preparation reads the columns in place.
        pytest.param(
            {"S": 1000, "H": 64, "HV": 64, "P": 2},
            {**_GLM_FLAGS, "precision": "fast"},
            torch.bfloat16,
            "qkv",
            marks=pytest.mark.full,
            id="glm-5.3-flash-fast",
        ),
        # Unnormalized grouped rows take the one-launch preparation, which reads q and k where
        # they lie.
        pytest.param(
            {"S": 1000, "H": 8, "HV": 16, "P": 2},
            {"use_gate_in_kernel": True},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="grouped-unnormalized",
        ),
        # Unnormalized 64-wide rows keep the split launches: the Gram and WY passes read q
        # and k where they lie, the off-diagonal pass in 128-thread CTAs on 128 chunk heads
        # and, on 256, in its concurrent form.
        pytest.param(
            {"S": 500, "H": 8, "HV": 16, "K": 64, "V": 64, "P": 2},
            {"use_gate_in_kernel": True},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="unnormalized-split",
        ),
        pytest.param(
            {"S": 1000, "H": 8, "HV": 16, "K": 64, "V": 64, "P": 2},
            {"use_gate_in_kernel": True},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="unnormalized-split-concurrent",
        ),
        # Packed sequences on 42 chunk heads, few enough that normalized rows keep the split
        # launches; 6 heads leave a staged norm block across two tokens.
        pytest.param(
            {
                "S": 302,
                "seq_lens": [200, 100, 2],
                "some": ("cu_seqlens", "cu_seqlens_cpu"),
                "H": 6,
                "HV": 6,
                "P": 4,
            },
            _GLM_FLAGS,
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="packed",
        ),
        # 2 heads over 1001 tokens: rows the staged norm does not tile. Their 32 chunk heads
        # keep the split launches, whose gate pass reads a given fp16 gate where it lies.
        pytest.param(
            {"S": 1001, "H": 2, "HV": 2, "P": 2},
            {"use_qk_l2norm_in_kernel": True},
            torch.float16,
            "all",
            marks=pytest.mark.full,
            id="unstaged-norm",
        ),
    ],
)
def test_kda_prefill_reads_projection_columns_in_place(
    row: dict, flags: dict, dtype: torch.dtype, layout: str, fast_prepare_builds
) -> None:
    """q, k and v as columns of one wide tensor, and with *layout* ``"all"`` g and beta of
    another: outputs and states match the reference and, bit for bit, the call on packed
    copies; neither wide tensor changes. A fast-tier call takes the fast preparation."""
    torch.manual_seed(42)
    row = dict(row)
    gate = ("A_log", "dt_bias") if flags.get("use_gate_in_kernel") else ()
    some = (*row.pop("some", ()), *gate)
    workload = _pooled(dtype, some=some, **{"B": 1, "K": 128, "V": 128, **row}, **flags)
    inputs = workload.gen_inputs()
    op = KDAFwdOp(**workload.call.arguments())
    q, k, v, g, beta, *rest = inputs
    q, k, v = projection_columns([q, k, v], 0)
    wide = [q._base]
    if layout == "all":
        beta, g = projection_columns([beta, g], 16)
        wide.append(beta._base)
    before = [t.clone() for t in wide]
    strided = (q, k, v, g, beta, *rest)
    _check_strided_equals_packed(op, strided)

    def run(*args, **keywords):
        out = op(*args, **keywords)
        assert all(torch.equal(t, b) for t, b in zip(wide, before, strict=True))
        return out

    check(workload, op, *strided, runs=run)
    # Only the fast tier builds the fast preparation, and then over the strided q.
    assert any(strides[0] is not None for strides in fast_prepare_builds) == (
        flags.get("precision") == "fast"
    )


@pytest.mark.parametrize(
    ("row", "flags", "dtype", "layout"),
    [
        # Tokens 1540 elements apart, off 16-byte alignment.
        pytest.param(
            {"B": 1, "S": 200, "P": 2},
            _GLM_FLAGS,
            torch.bfloat16,
            "unaligned",
            marks=(pytest.mark.smoke, pytest.mark.sm90),
            id="unaligned",
        ),
        # The SM90 one-CTA prefill reads packed copies.
        pytest.param(
            {"B": 4, "S": 64, "P": 4, "HV": "one-wave"},
            {"use_qk_l2norm_in_kernel": True},
            torch.float16,
            "columns",
            marks=(pytest.mark.smoke, pytest.mark.sm90),
            id="one-cta-prefill",
        ),
        # Given bf16 gates take the joint preparation, which reads packed copies.
        pytest.param(
            {"B": 1, "S": 200, "P": 2},
            {"use_qk_l2norm_in_kernel": True},
            torch.bfloat16,
            "columns",
            marks=(pytest.mark.full, pytest.mark.sm90),
            id="joint-preparation",
        ),
        # The SM89 chunk prefill reads packed copies.
        pytest.param(
            {"B": 1, "S": 200, "P": 2},
            _GLM_FLAGS,
            torch.bfloat16,
            "columns",
            marks=(pytest.mark.full, pytest.mark.sm89),
            id="sm89-prefill",
        ),
        # The decode reads packed copies.
        pytest.param(
            {"B": 3, "S": 1, "P": 4},
            _GLM_FLAGS,
            torch.bfloat16,
            "columns",
            marks=pytest.mark.full,
            id="decode",
        ),
    ],
)
def test_kda_copies_projection_columns_it_cannot_read_in_place(
    row: dict, flags: dict, dtype: torch.dtype, layout: str
) -> None:
    """Inputs a kernel does not read in place are copied first: outputs and states match the
    reference and, bit for bit, the call on packed copies."""
    torch.manual_seed(42)
    row = {"H": 4, "HV": 4, "K": 128, "V": 128, **row}
    if row["HV"] == "one-wave":
        row["HV"] = _one_wave_heads(row["B"])
    some = ("A_log", "dt_bias") if flags.get("use_gate_in_kernel") else ()
    workload = _pooled(dtype, some=some, **row, **flags)
    inputs = workload.gen_inputs()
    op = KDAFwdOp(**workload.call.arguments())
    q, k, v, g, beta, *rest = inputs
    pad = 4 if layout == "unaligned" else 0
    q, k, v = projection_columns([q, k, v], pad)
    beta, g = projection_columns([beta, g], 3 if layout == "unaligned" else 16)
    strided = (q, k, v, g, beta, *rest)
    _check_strided_equals_packed(op, strided)
    check(workload, op, *strided)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_fast_precision_serves_only_raw_gate_bfloat16_128_wide_calls() -> None:
    """precision="fast" takes the fast preparation only for SM90 raw-gate bfloat16 calls with
    128-wide keys and values and at most 255 sequences; any other call, a given gate included,
    is prepared as "exact"."""
    from types import SimpleNamespace

    from tileops._kernels.linear_attention import chunk_prefill

    def call(**changes):
        facts = dict(
            precision="fast",
            gate_in_kernel=True,
            arch=90,
            sequences=255,
            dim_k=128,
            dim_v=128,
            dtype=torch.bfloat16,
        )
        facts.update(changes)
        return SimpleNamespace(**facts)

    assert chunk_prefill.fast_prepare(call())
    declined = {
        "given gate": call(gate_in_kernel=False),
        "float16": call(dtype=torch.float16),
        "64-wide keys": call(dim_k=64),
        "64-wide values": call(dim_v=64),
        "256 sequences": call(sequences=256),
        "SM89": call(arch=89),
        "exact": call(precision="exact"),
    }
    for name, declined_call in declined.items():
        assert not chunk_prefill.fast_prepare(declined_call), name


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("lower_bound", "l2norm", "heads", "value_heads", "seq_lens", "dt_bias", "floor_blocks"),
    # seq_lens: a packed call's sequence lengths, or one sequence's length.
    [
        # 200 tokens: one sequence whose last chunk is partial.
        pytest.param(-5.0, True, 4, 4, 200, True, False, marks=pytest.mark.smoke, id="bounded"),
        pytest.param(
            -5.0,
            True,
            2,
            4,
            [0, 1, 64, 130, 61],
            True,
            False,
            marks=pytest.mark.full,
            id="packed-gqa",
        ),
        # No dt_bias: builds the program without a bias, which must add no bias to the gate.
        pytest.param(
            None, False, 4, 4, [65, 191], False, False, marks=pytest.mark.full, id="unbounded"
        ),
        pytest.param(
            None, True, 4, 4, 256, True, True, marks=pytest.mark.full, id="floor-decay-blocks"
        ),
    ],
)
def test_kda_fast_precision_prefill_matches_reference(
    lower_bound, l2norm, heads, value_heads, seq_lens, dt_bias, floor_blocks, fast_prepare_builds
) -> None:
    """precision="fast" prepares SM90 raw-gate chunks in the tensor-core program and stays
    within the recurrence's tolerance across packed tails, grouped heads, bounded and unbounded
    gates, with and without dt_bias.

    With *floor_blocks* the unbounded raw gate (A_log = dt_bias = 0, so a log decay of
    -softplus(g)) makes every token's log decay -20, which the fast tier floors at -9, except
    every 16th token from token 16, which does not decay: its entry with the token before it
    is O(1), although the two blocks' references lie more than 2^126 apart."""
    torch.manual_seed(7)
    flags = {
        "use_qk_l2norm_in_kernel": l2norm,
        "use_gate_in_kernel": True,
        "lower_bound": lower_bound,
    }
    some = ["initial_state", "A_log", *(["dt_bias"] if dt_bias else [])]
    shape = {"B": 1, "S": seq_lens}
    if isinstance(seq_lens, list):
        some += ["cu_seqlens", "cu_seqlens_cpu"]
        shape = {"B": 1, "S": sum(seq_lens), "seq_lens": seq_lens}
    call = manifest_call(
        "KDAFwdOp",
        {"T": "bfloat16"},
        some=some,
        H=heads,
        HV=value_heads,
        K=128,
        V=128,
        **shape,
        **flags,
    )
    workload = KDAFwdCall(call)
    q, k, v, g, beta, *rest = workload.gen_inputs()
    if floor_blocks:
        a_log, dt_bias = rest[3:5]
        a_log.zero_()
        dt_bias.zero_()
        # softplus(20) is 20 and softplus(-100) is 0, each to within 3e-9.
        g = torch.full_like(g, 20.0)
        g[:, 16::16] = -100.0
    check(workload, KDAFwdOp(**flags, precision="fast"), q, k, v, g, beta, *rest)
    assert fast_prepare_builds
