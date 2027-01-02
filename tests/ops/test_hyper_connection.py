"""Public semantics of the manifold hyper-connection pre, post and head ops."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_pdl_replay, check_replay
from tests.ops.hyper_connection_helpers import DSV4, head_tokens, hyper_connection_call, seam_call
from tests.workload_test_base import accepts, check, smoke_first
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

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full


def _case(leading, mark, case_id, c=4096, **params):
    return pytest.param(leading, c, {**DSV4, **params}, marks=mark, id=case_id)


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
    call = hyper_connection_call(leading, params, c)
    workload = HyperConnectionPreCall(call)
    check(workload, HyperConnectionPreFwdOp(**call.arguments()), *workload.gen_inputs())


@pytest.mark.parametrize(
    "leading", [pytest.param([1], marks=_SMOKE), pytest.param([8500], marks=_FULL)]
)
def test_hyper_connection_pre_reads_a_broadcast_residual(leading) -> None:
    """The first block's residual, one stream expanded to all four along a stride-0 axis,
    gives what its materialized streams give."""
    call = hyper_connection_call(leading, DSV4)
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
    call = hyper_connection_call([1], DSV4)
    workload = HyperConnectionPreCall(call)
    op = HyperConnectionPreFwdOp(**call.arguments())
    inputs = workload.gen_inputs()
    poisoned = list(inputs)
    poisoned[operand] = inputs[operand].clone()
    poisoned[operand].view(bits)[index] = -1
    for output in op(*poisoned):
        assert output.isnan().all()
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionPreFwdOp")
@pytest.mark.smoke
@pytest.mark.parametrize("leading", [[1], [3]], ids=["one-launch", "projection-and-mix"])
def test_hyper_connection_pre_graph_replay(leading) -> None:
    """Two calls captured back to back consume changed inputs at their captured addresses:
    each reads only its own partials, whether one launch sums its blocks' partials or a
    projection writes the splits its mix reads."""
    call = hyper_connection_call(leading, DSV4)
    workload = HyperConnectionPreCall(call)
    op = HyperConnectionPreFwdOp(**call.arguments())
    first, second = workload.gen_inputs(), workload.gen_inputs()
    graph = CapturedGraph((op, first), (op, second))
    graph.renew(workload.gen_inputs(), workload.gen_inputs())
    graph.replay()
    check(workload, op, *first, runs=lambda *args: graph.outputs[0])
    check(workload, op, *second, runs=lambda *args: graph.outputs[1])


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


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionPostFwdOp")
@pytest.mark.smoke
def test_hyper_connection_post_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call."""
    check_replay(HyperConnectionPostWorkload((1, 1), 4, 4096), HyperConnectionPostFwdOp())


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
    workload = HyperConnectionHeadWorkload((head_tokens(program),), n, c)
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


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="HyperConnectionHeadFwdOp")
@pytest.mark.smoke
def test_hyper_connection_head_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call."""
    check_replay(HyperConnectionHeadWorkload((1,), 4, 4096), HyperConnectionHeadFwdOp(1e-6, 1e-6))


_GLM = {**DSV4, "rms_eps": 1e-5, "norm_eps": 1e-5}
_SEAM_OUTPUTS = ("residual_out", "post_mix", "comb_mix", "layer_input")


def _seam_case(leading, mix, mark, case_id, c=4096, **params):
    return pytest.param(leading, mix, c, params, marks=mark, id=case_id)


_SEAM_CASES = (
    # The bitwise three-op tests cover decode and a three-token call.
    _seam_case([2, 31], "bfloat16", _SMOKE, "leading-dims", **_GLM),
    _seam_case([2500], "bfloat16", _FULL, "uneven-splits", **_GLM),
)


@pytest.mark.parametrize("leading, mix, c, params", smoke_first(list(_SEAM_CASES)))
def test_hyper_connection_post_pre(leading, mix, c, params) -> None:
    call = seam_call(leading, mix, c, **params)
    workload = HyperConnectionPostPreCall(call)
    check(workload, HyperConnectionPostPreFwdOp(**call.arguments()), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("output", range(4), ids=lambda i: _SEAM_OUTPUTS[i])
def test_hyper_connection_post_pre_verification_rejects_a_wrong_output(output) -> None:
    """The verification rejects the reference's outputs with one of them perturbed."""
    workload = HyperConnectionPostPreCall(seam_call([3]))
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
    call = seam_call(leading)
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
    call = seam_call([1], "bfloat16", **_GLM)
    workload = HyperConnectionPostPreCall(call)

    def chain(pdl: bool):
        op = HyperConnectionPostPreFwdOp(**{**call.arguments(), "pdl": pdl})

        def run(x, residual, post, comb, *weights):
            residual, post, comb, layer_input = op(x, residual, post, comb, *weights)
            return op(layer_input, residual, post, comb, *weights)

        return run

    check_pdl_replay(chain, workload.gen_inputs(), workload.gen_inputs())
