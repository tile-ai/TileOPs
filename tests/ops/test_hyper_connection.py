"""Public semantics of the manifold hyper-connection pre, post and head ops."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_pdl_replay, check_replay
from tests.workload_test_base import accepts, check, smoke_first
from tileops._kernels.kernel_base import Kernel
from tileops.backend import OpNotAvailableError
from tileops.backend._dispatch import device_facts_of
from tileops.contracts.sequence_modeling import (
    HyperConnectionPreCall as PreCallSpec,
)
from tileops.norm import RMSNormFwdOp
from tileops.sequence_modeling import (
    HyperConnectionHeadFwdOp,
    HyperConnectionPostFwdOp,
    HyperConnectionPostPreFwdOp,
    HyperConnectionPreFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.sequence_modeling import (
    HyperConnectionHeadWorkload,
    HyperConnectionPostPreCall,
    HyperConnectionPostWorkload,
    HyperConnectionPreCall,
)
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.sequence_modeling.hyper_connection.pre import (
    HyperConnectionPostPreKernel,
    HyperConnectionPreKernel,
)

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
_DSV4 = {
    "rms_eps": 1e-6,
    "hc_pre_eps": 1e-6,
    "hc_sinkhorn_eps": 1e-6,
    "hc_post_mult_value": 2.0,
    "sinkhorn_repeat": 20,
}


def _case(leading, mark, case_id, c=4096, **params):
    return pytest.param(leading, c, {**_DSV4, **params}, marks=mark, id=case_id)


def _call(leading, params, c=4096, n=4):
    return manifest_call("HyperConnectionPreFwdOp", S=leading, n=n, C=c, **params)


_CASES = (
    # One token: one launch.
    _case([1], _SMOKE, "decode"),
    _case([2], _FULL, "two-token-decode"),
    _case([1], _FULL, "decode-640-channels", c=640),
    # A leading shape of two axes over a partial 64-token tile.
    _case([2, 31], _FULL, "leading-dims"),
    # 128-token tiles, the last one partial.
    _case([300], _FULL, "128-token-tiles"),
    # Splits that do not divide the 256 steps, six on 132 SMs.
    _case([2500], _FULL, "uneven-splits"),
    # Tiles enough to fill the SMs unsplit.
    _case([8500], _FULL, "one-split"),
    # The softmax and one column normalization.
    _case([5], _FULL, "one-sinkhorn-iteration", sinkhorn_repeat=1),
    # Streams staged 128 channels at a time, and one step a split.
    _case([5], _FULL, "640-channels", c=640),
)


@pytest.mark.parametrize("leading, c, params", smoke_first(list(_CASES)))
def test_hyper_connection_pre(leading, c, params) -> None:
    call = _call(leading, params, c)
    workload = HyperConnectionPreCall(call)
    check(workload, HyperConnectionPreFwdOp(**call.arguments()), *workload.gen_inputs())


@pytest.mark.parametrize(
    "leading", [pytest.param([1], marks=_SMOKE), pytest.param([8500], marks=_FULL)]
)
def test_hyper_connection_pre_reads_a_broadcast_residual(leading) -> None:
    """The first block's residual, one stream expanded to all four along a stride-0 axis,
    gives what its materialized streams give."""
    call = _call(leading, _DSV4)
    workload = HyperConnectionPreCall(call)
    residual, fn, hc_scale, hc_base = workload.gen_inputs()
    residual = residual[..., :1, :].expand_as(residual)
    check(workload, HyperConnectionPreFwdOp(**call.arguments()), residual, fn, hc_scale, hc_base)


@_SMOKE
@pytest.mark.parametrize(
    "operand, index, bits",
    [
        pytest.param(0, (0, 0, 0), torch.int16, id="residual-element"),
        pytest.param(1, ..., torch.int32, id="all-of-fn"),
    ],
)
def test_hyper_connection_pre_returns_nan_for_all_bits_set(operand, index, bits) -> None:
    """One element of a token's streams, or every element of ``fn``, with every bit set, as an
    empty partial slot has, makes all the token's outputs NaN; the next call is unaffected."""
    call = _call([1], _DSV4)
    workload = HyperConnectionPreCall(call)
    op = HyperConnectionPreFwdOp(**call.arguments())
    inputs = workload.gen_inputs()
    poisoned = list(inputs)
    poisoned[operand] = inputs[operand].clone()
    poisoned[operand].view(bits)[index] = -1
    for output in op(*poisoned):
        assert output.isnan().all()
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "token_counts, program_sets",
    [
        pytest.param((3, 9), 1, marks=_SMOKE, id="one-program-set"),
        pytest.param((3, 70), 2, marks=_FULL, id="two-program-sets"),
    ],
)
def test_hyper_connection_pre_serves_new_token_counts_from_one_kernel(
    token_counts, program_sets
) -> None:
    """Token counts that take the same tile share its programs, and one of 128-token tiles adds
    its own to the same kernel."""
    op = HyperConnectionPreFwdOp(**_DSV4)
    for tokens in token_counts:
        workload = HyperConnectionPreCall(_call([tokens], _DSV4))
        check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert len(kernel._generation.programs) == program_sets


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionPreFwdOp")
@pytest.mark.smoke
@pytest.mark.parametrize("leading", [[1], [3]], ids=["one-launch", "projection-and-mix"])
def test_hyper_connection_pre_graph_replay(leading) -> None:
    """Two calls captured back to back consume changed inputs at their captured addresses:
    each reads only its own partials, whether one launch sums its blocks' partials or a
    projection writes the splits its mix reads."""
    call = _call(leading, _DSV4)
    workload = HyperConnectionPreCall(call)
    op = HyperConnectionPreFwdOp(**call.arguments())
    first, second = workload.gen_inputs(), workload.gen_inputs()
    graph = CapturedGraph((op, first), (op, second))
    graph.renew(workload.gen_inputs(), workload.gen_inputs())
    graph.replay()
    check(workload, op, *first, runs=lambda *args: graph.outputs[0])
    check(workload, op, *second, runs=lambda *args: graph.outputs[1])


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, c, params, reason",
    [
        (3, 4096, _DSV4, "serves four streams"),
        (4, 4000, _DSV4, "multiple of 128"),
        (4, 4096, {**_DSV4, "sinkhorn_repeat": 0}, "at least one Sinkhorn iteration"),
    ],
    ids=["three-streams", "4000-channels", "no-sinkhorn-iteration"],
)
def test_hyper_connection_pre_refuses_what_no_kernel_serves(n, c, params, reason) -> None:
    call = _call([2], params, c, n)
    op = HyperConnectionPreFwdOp(**call.arguments())
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*HyperConnectionPreCall(call).gen_inputs())
    assert not op._entries_built("hyper_connection_pre")


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_pre_fits_its_projection_ring_to_shared_memory() -> None:
    """A block that takes less shared memory than six 128-token projection slots need is
    still served, with the five it holds, and one that cannot hold two is refused before a
    build."""
    (in_tree,) = Kernel.devices

    def call(smem_budget):
        return PreCallSpec(
            arch=90,
            sm_count=132,
            smem_budget=smem_budget,
            n=4,
            c=4096,
            **_DSV4,
            device=torch.device(in_tree),
        )

    op = HyperConnectionPreFwdOp(**_DSV4)
    op.key_for("hyper_connection_pre", call(160 * 1024))
    _, build = HyperConnectionPreKernel.entry_for(call(160 * 1024))
    block_m, num_stages, *_ = build()._launch(4096)
    assert (block_m, num_stages) == (128, 5)
    with pytest.raises(OpNotAvailableError, match="past the 49152"):
        op.key_for("hyper_connection_pre", call(48 * 1024))


@pytest.mark.parametrize(
    "shape, n, c, mix_dtype",
    [
        # DeepSeek-V4-Flash decoding one token, and GLM-5.3-Flash's bfloat16 mixes.
        pytest.param((1,), 4, 4096, torch.float32, marks=pytest.mark.smoke),
        pytest.param((37,), 4, 4096, torch.bfloat16, marks=pytest.mark.smoke),
        # Enough tokens for the program giving a thread four runs.
        pytest.param((600,), 4, 4096, torch.float32, marks=pytest.mark.full),
        # A last CTA of a row past its columns: 7168 columns in 4-run CTAs of 4096.
        pytest.param((500,), 4, 7168, torch.float32, marks=pytest.mark.full),
        # Columns read 2 and 1 a vector.
        pytest.param((4,), 4, 998, torch.float32, marks=pytest.mark.full),
        pytest.param((4,), 4, 999, torch.bfloat16, marks=pytest.mark.full),
        # Folded leading axes.
        pytest.param((2, 5), 4, 512, torch.float32, marks=pytest.mark.full),
        # Other stream counts: one, a mix row not a power of two, and the largest served.
        pytest.param((3,), 1, 256, torch.float32, marks=pytest.mark.full),
        pytest.param((3,), 3, 384, torch.bfloat16, marks=pytest.mark.full),
        pytest.param((9,), 8, 4096, torch.float32, marks=pytest.mark.full),
    ],
)
def test_hyper_connection_post_op(shape, n, c, mix_dtype) -> None:
    workload = HyperConnectionPostWorkload(shape, n, c, mix_dtype)
    check(workload, HyperConnectionPostFwdOp(), *workload.gen_inputs())


@pytest.mark.smoke
def test_hyper_connection_post_reads_strided_inputs() -> None:
    """Views that are not contiguous: every other token of x and of the residual streams, and
    mixes stored transposed."""
    workload = HyperConnectionPostWorkload((6,), 4, 512)
    x, residual, post, comb = workload.gen_inputs()
    device = run_device()
    x_wide = torch.randn(12, 512, dtype=x.dtype, device=device)
    x_wide[::2] = x
    residual_wide = torch.randn(12, 4, 512, dtype=residual.dtype, device=device)
    residual_wide[::2] = residual
    comb_t = comb.transpose(-1, -2).contiguous().transpose(-1, -2)
    assert not (x_wide[::2].is_contiguous() or comb_t.is_contiguous())
    check(workload, HyperConnectionPostFwdOp(), x_wide[::2], residual_wide[::2], post, comb_t)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "x_dtype, post_dtype, comb_dtype, reason",
    [
        (torch.float16, torch.float32, torch.float32, "x dtype is not bfloat16"),
        (torch.bfloat16, torch.float16, torch.float16, "post_layer_mix dtype is outside"),
        (torch.bfloat16, torch.float32, torch.bfloat16, "comb_res_mix dtype differs"),
    ],
    ids=["float16-streams", "float16-mixes", "mixed-mixes"],
)
def test_hyper_connection_post_rejects_dtypes_outside_the_signature(
    x_dtype, post_dtype, comb_dtype, reason
) -> None:
    device = run_device()
    x = torch.randn(2, 64, dtype=x_dtype, device=device)
    residual = torch.randn(2, 4, 64, dtype=x_dtype, device=device)
    post = torch.rand(2, 4, 1, device=device).to(post_dtype)
    comb = torch.rand(2, 4, 4, device=device).to(comb_dtype)
    with pytest.raises(ValueError, match=reason):
        HyperConnectionPostFwdOp()(x, residual, post, comb)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_post_serves_new_token_counts_from_one_kernel() -> None:
    op = HyperConnectionPostFwdOp()
    for tokens in (3, 70):
        workload = HyperConnectionPostWorkload((tokens,), 4, 1024)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionPostFwdOp")
@pytest.mark.smoke
def test_hyper_connection_post_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call."""
    check_replay(HyperConnectionPostWorkload((1, 1), 4, 4096), HyperConnectionPostFwdOp())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_post_refuses_streams_past_the_register_budget() -> None:
    """Nine streams give a thread 81 comb_res_mix entries to hold."""
    workload = HyperConnectionPostWorkload((2,), 9, 64)
    with pytest.raises(OpNotAvailableError, match="register budget"):
        HyperConnectionPostFwdOp()(*workload.gen_inputs())


def _head_tokens(program: str) -> int:
    """A token count reaching *program* on the run device, whose SM count picks it: tokens a
    CTA held in registers, or streamed. Above one token, the last CTA holds one token."""
    sms = device_facts_of(torch.device(run_device())).sm_count
    return {
        "resident-1": 1,
        "resident-2": 2 * sms - 1,
        "streamed-2": 4 * sms + 1,
        "streamed-4": 4 * (5 * sms // 4 + 1) + 1,
    }[program]


@pytest.mark.parametrize(
    "program, n, c",
    [
        # DeepSeek-V4-Flash decoding one token.
        pytest.param("resident-1", 4, 4096, marks=pytest.mark.smoke),
        pytest.param("resident-2", 4, 4096, marks=pytest.mark.full),
        pytest.param("streamed-2", 4, 4096, marks=pytest.mark.full),
        pytest.param("streamed-4", 4, 4096, marks=pytest.mark.full),
        # Columns no thread count divides, in both kernels.
        pytest.param("resident-1", 4, 1000, marks=pytest.mark.full),
        pytest.param("streamed-4", 4, 1000, marks=pytest.mark.full),
        # Four column vectors a thread held; two tokens of them are past the register budget,
        # so that count streams one token a CTA.
        pytest.param("resident-1", 4, 7168, marks=pytest.mark.full),
        pytest.param("resident-2", 4, 7168, marks=pytest.mark.full),
        # Columns read 2 and 1 a vector.
        pytest.param("resident-1", 4, 998, marks=pytest.mark.full),
        pytest.param("streamed-4", 4, 999, marks=pytest.mark.full),
        # Other stream counts: none, one, three, and the largest served.
        pytest.param("resident-1", 0, 64, marks=pytest.mark.full),
        pytest.param("resident-1", 1, 256, marks=pytest.mark.full),
        pytest.param("streamed-4", 3, 384, marks=pytest.mark.full),
        pytest.param("resident-1", 8, 4096, marks=pytest.mark.full),
    ],
)
def test_hyper_connection_head_op(program, n, c) -> None:
    workload = HyperConnectionHeadWorkload((_head_tokens(program),), n, c)
    check(workload, HyperConnectionHeadFwdOp(1e-6, 1e-6), *workload.gen_inputs())


@pytest.mark.smoke
def test_hyper_connection_head_folds_leading_axes() -> None:
    workload = HyperConnectionHeadWorkload((2, 3), 4, 512)
    check(workload, HyperConnectionHeadFwdOp(1e-6, 1e-6), *workload.gen_inputs())


@pytest.mark.smoke
def test_hyper_connection_head_reads_strided_inputs() -> None:
    """Views that are not contiguous: every other token of the streams and every other
    stream bias, and hc_fn stored transposed."""
    workload = HyperConnectionHeadWorkload((6,), 4, 512)
    hidden_states, hc_fn, hc_scale, hc_base = workload.gen_inputs()
    device = run_device()
    wide = torch.randn(12, 4, 512, dtype=hidden_states.dtype, device=device)
    wide[::2] = hidden_states
    base_wide = torch.randn(8, device=device)
    base_wide[::2] = hc_base
    hc_fn_t = hc_fn.t().contiguous().t()
    views = (wide[::2], hc_fn_t, hc_scale, base_wide[::2])
    assert not any(view.is_contiguous() for view in views if view is not hc_scale)
    check(workload, HyperConnectionHeadFwdOp(1e-6, 1e-6), *views)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "hidden_dtype, fn_dtype, reason",
    [
        (torch.float16, torch.float32, "hidden_states dtype is not bfloat16"),
        (torch.bfloat16, torch.bfloat16, "hc_fn dtype is not float32"),
    ],
    ids=["float16-streams", "bfloat16-hc-fn"],
)
def test_hyper_connection_head_rejects_dtypes_outside_the_signature(
    hidden_dtype, fn_dtype, reason
) -> None:
    device = run_device()
    hidden_states = torch.randn(2, 4, 64, dtype=hidden_dtype, device=device)
    hc_fn = torch.randn(4, 256, device=device).to(fn_dtype)
    hc_scale = torch.ones(1, device=device)
    hc_base = torch.zeros(4, device=device)
    with pytest.raises(ValueError, match=reason):
        HyperConnectionHeadFwdOp(1e-6, 1e-6)(hidden_states, hc_fn, hc_scale, hc_base)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_head_serves_new_token_counts_from_one_kernel() -> None:
    """Token counts reaching the resident and the streamed programs share one kernel."""
    op = HyperConnectionHeadFwdOp(1e-6, 1e-6)
    for tokens in (3, _head_tokens("streamed-4")):
        workload = HyperConnectionHeadWorkload((tokens,), 4, 1024)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionHeadFwdOp")
@pytest.mark.smoke
def test_hyper_connection_head_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call."""
    check_replay(HyperConnectionHeadWorkload((1,), 4, 4096), HyperConnectionHeadFwdOp(1e-6, 1e-6))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_head_refuses_streams_past_the_register_budget() -> None:
    """Nine streams give a thread hc_fn vectors of nine streams to hold."""
    workload = HyperConnectionHeadWorkload((2,), 9, 64)
    with pytest.raises(OpNotAvailableError, match="register budget"):
        HyperConnectionHeadFwdOp(1e-6, 1e-6)(*workload.gen_inputs())


_GLM = {**_DSV4, "rms_eps": 1e-5, "norm_eps": 1e-5}
_SEAM_OUTPUTS = ("residual_out", "post_mix", "comb_mix", "layer_input")


def _seam_call(leading, mix="float32", c=4096, n=4, **params):
    params = {**_DSV4, "norm_eps": 1e-6, **params}
    return manifest_call("HyperConnectionPostPreFwdOp", {"M": mix}, S=leading, n=n, C=c, **params)


def _seam_case(leading, mix, mark, case_id, c=4096, **params):
    return pytest.param(leading, mix, c, params, marks=mark, id=case_id)


_SEAM_CASES = (
    # The bitwise three-op tests cover decode and a three-token call.
    _seam_case([2, 31], "bfloat16", _SMOKE, "leading-dims", **_GLM),
    _seam_case([2500], "bfloat16", _FULL, "uneven-splits", **_GLM),
)


@pytest.mark.parametrize("leading, mix, c, params", smoke_first(list(_SEAM_CASES)))
def test_hyper_connection_post_pre(leading, mix, c, params) -> None:
    call = _seam_call(leading, mix, c, **params)
    workload = HyperConnectionPostPreCall(call)
    check(workload, HyperConnectionPostPreFwdOp(**call.arguments()), *workload.gen_inputs())


def _three_ops(params):
    """HyperConnectionPostFwdOp, HyperConnectionPreFwdOp and RMSNormFwdOp in turn."""
    post = HyperConnectionPostFwdOp()
    pre = HyperConnectionPreFwdOp(**{k: v for k, v in params.items() if k != "norm_eps"})
    norms = {}

    def run(x, residual, post_mix, comb_mix, fn, hc_scale, hc_base, norm_weight):
        c = x.shape[-1]
        norm = norms.setdefault(c, RMSNormFwdOp((c,), params["norm_eps"]))
        streams = post(x, residual, post_mix, comb_mix)
        post_out, comb_out, layer_input = pre(streams, fn, hc_scale, hc_base)
        mix_dtype = post_mix.dtype
        return (
            streams,
            post_out.to(mix_dtype),
            comb_out.to(mix_dtype),
            norm(layer_input, norm_weight),
        )

    return run


def _seam_and_chain(leading, mix, params, c=4096):
    call = _seam_call(leading, mix, c, **{"norm_eps": 1e-6, **params})
    inputs = HyperConnectionPostPreCall(call).gen_inputs()
    got = HyperConnectionPostPreFwdOp(**call.arguments())(*inputs)
    return got, _three_ops(call.arguments())(*inputs)


# The in-tree kernels add the streams in the same order.
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "leading, mix, params",
    [
        pytest.param([1], "float32", _DSV4, marks=_SMOKE, id="decode"),
        pytest.param([1], "bfloat16", _GLM, marks=_SMOKE, id="decode-bfloat16-mixes"),
        pytest.param([2], "bfloat16", _GLM, marks=_FULL, id="two-token-decode"),
        # A row RMSNormFwdOp holds in 128 threads, one writer each.
        pytest.param([1], "float32", {**_DSV4, "c": 2048}, marks=_FULL, id="decode-2048-channels"),
    ],
)
def test_hyper_connection_post_pre_decode_equals_the_three_ops(leading, mix, params) -> None:
    """A one-launch call's outputs equal HyperConnectionPostFwdOp, HyperConnectionPreFwdOp and
    RMSNormFwdOp in turn bitwise."""
    assert leading[0] <= HyperConnectionPostPreKernel._DECODE_TOKENS
    params = dict(params)
    got, expected = _seam_and_chain(leading, mix, params, params.pop("c", 4096))
    for name, a, b in zip(_SEAM_OUTPUTS, got, expected, strict=True):
        assert torch.equal(a, b), name


# The in-tree kernels add the streams in the same order.
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "leading, mix, params",
    [
        pytest.param([3], "float32", _DSV4, marks=_SMOKE, id="three-tokens"),
        pytest.param([65], "float32", _DSV4, marks=_FULL, id="projection-tile-tail"),
        pytest.param([4096], "bfloat16", _GLM, marks=_FULL, id="prefill"),
    ],
)
def test_hyper_connection_post_pre_prefill_matches_the_three_ops(leading, mix, params) -> None:
    """A longer call's new streams and mixes equal the three ops' bitwise, and its normalized
    input is within one bfloat16 rounding of theirs."""
    assert leading[0] > HyperConnectionPostPreKernel._DECODE_TOKENS
    got, expected = _seam_and_chain(leading, mix, params)
    for name, a, b in zip(_SEAM_OUTPUTS[:3], got, expected, strict=False):
        assert torch.equal(a, b), name
    ulp = torch.finfo(torch.bfloat16).eps * expected[3].float().abs()
    assert ((got[3].float() - expected[3].float()).abs() <= ulp).all()


@pytest.mark.smoke
@pytest.mark.parametrize("output", range(4), ids=lambda i: _SEAM_OUTPUTS[i])
def test_hyper_connection_post_pre_verification_rejects_a_wrong_output(output) -> None:
    """The verification rejects the reference's outputs with one of them perturbed."""
    workload = HyperConnectionPostPreCall(_seam_call([3]))
    inputs = workload.gen_inputs()
    outputs = list(workload.ref_program(*inputs))
    assert accepts(workload, inputs, tuple(outputs))
    # Two comb rows of every token swapped keep every row's sum; any other output is scaled
    # past the bfloat16 tolerance.
    value = outputs[output]
    outputs[output] = value[..., [1, 0, 2, 3], :] if output == 2 else value * 1.05
    assert not accepts(workload, inputs, tuple(outputs))


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionPostPreFwdOp")
@pytest.mark.smoke
@pytest.mark.parametrize("leading", [[1], [3]], ids=["one-launch", "post-projection-and-mix"])
def test_hyper_connection_post_pre_graph_replay(leading) -> None:
    """Two calls captured back to back consume changed inputs at their captured addresses,
    each reading only its own partials and the streams it wrote."""
    call = _seam_call(leading)
    workload = HyperConnectionPostPreCall(call)
    op = HyperConnectionPostPreFwdOp(**call.arguments())
    first, second = workload.gen_inputs(), workload.gen_inputs()
    graph = CapturedGraph((op, first), (op, second))
    graph.renew(workload.gen_inputs(), workload.gen_inputs())
    graph.replay()
    check(workload, op, *first, runs=lambda *args: graph.outputs[0])
    check(workload, op, *second, runs=lambda *args: graph.outputs[1])


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionPostPreFwdOp")
@pytest.mark.smoke
def test_hyper_connection_post_pre_pdl_graph_replay() -> None:
    """GLM-5.3-Flash's one-token seam twice under ``pdl=True``, the second mixing the streams,
    mixes and input the first wrote, as the next block's seam does: an SM90 programmatic
    dependent launch reads only ``fn`` before it waits for the kernel it may overlap, so the
    replay equals the calls without it bitwise."""
    call = _seam_call([1], "bfloat16", **_GLM)
    workload = HyperConnectionPostPreCall(call)

    def chain(pdl: bool):
        op = HyperConnectionPostPreFwdOp(**{**call.arguments(), "pdl": pdl})

        def run(x, residual, post, comb, *weights):
            residual, post, comb, layer_input = op(x, residual, post, comb, *weights)
            return op(layer_input, residual, post, comb, *weights)

        return run

    check_pdl_replay(chain, workload.gen_inputs(), workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, c, params, reason",
    [
        (3, 4096, {}, "serves four streams"),
        (4, 1024, {}, "multiple of 128 threads"),
        (4, 4096, {"sinkhorn_repeat": 0}, "at least one Sinkhorn iteration"),
    ],
    ids=["three-streams", "1024-channels", "no-sinkhorn-iteration"],
)
def test_hyper_connection_post_pre_refuses_what_no_kernel_serves(n, c, params, reason) -> None:
    call = _seam_call([2], c=c, n=n, **params)
    op = HyperConnectionPostPreFwdOp(**call.arguments())
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*HyperConnectionPostPreCall(call).gen_inputs())
    assert not op._entries_built("hyper_connection_post_pre")
