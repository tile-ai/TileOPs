"""The H200 kernels behind hyper_connection calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.hyper_connection_helpers import DSV4, head_tokens, hyper_connection_call, seam_call
from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops.backend import OpNotAvailableError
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
from tileops.validation.workloads.sequence_modeling import (
    HyperConnectionHeadWorkload,
    HyperConnectionPostPreCall,
    HyperConnectionPostWorkload,
    HyperConnectionPreCall,
)
from tileops_nvidia_h200.sequence_modeling.hyper_connection.pre import (
    HyperConnectionPostPreKernel,
    HyperConnectionPreKernel,
)

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full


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
    op = HyperConnectionPreFwdOp(**DSV4)
    for tokens in token_counts:
        workload = HyperConnectionPreCall(hyper_connection_call([tokens], DSV4))
        check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert len(kernel._generation.programs) == program_sets


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, c, params, reason",
    [
        (3, 4096, DSV4, "serves four streams"),
        (4, 4000, DSV4, "multiple of 128"),
        (4, 4096, {**DSV4, "sinkhorn_repeat": 0}, "at least one Sinkhorn iteration"),
    ],
    ids=["three-streams", "4000-channels", "no-sinkhorn-iteration"],
)
def test_hyper_connection_pre_refuses_what_no_kernel_serves(n, c, params, reason) -> None:
    call = hyper_connection_call([2], params, c, n)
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
            **DSV4,
            device=torch.device(in_tree),
        )

    op = HyperConnectionPreFwdOp(**DSV4)
    op.key_for("hyper_connection_pre", call(160 * 1024))
    _, build = HyperConnectionPreKernel.entry_for(call(160 * 1024))
    block_m, num_stages, *_ = build()._launch(4096)
    assert (block_m, num_stages) == (128, 5)
    with pytest.raises(OpNotAvailableError, match="past the 49152"):
        op.key_for("hyper_connection_pre", call(48 * 1024))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_post_serves_new_token_counts_from_one_kernel() -> None:
    op = HyperConnectionPostFwdOp()
    for tokens in (3, 70):
        workload = HyperConnectionPostWorkload((tokens,), 4, 1024)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_post_refuses_streams_past_the_register_budget() -> None:
    """Nine streams give a thread 81 comb_res_mix entries to hold."""
    workload = HyperConnectionPostWorkload((2,), 9, 64)
    with pytest.raises(OpNotAvailableError, match="register budget"):
        HyperConnectionPostFwdOp()(*workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_head_serves_new_token_counts_from_one_kernel() -> None:
    """Token counts reaching the resident and the streamed programs share one kernel."""
    op = HyperConnectionHeadFwdOp(1e-6, 1e-6)
    for tokens in (3, head_tokens("streamed-4")):
        workload = HyperConnectionHeadWorkload((tokens,), 4, 1024)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_hyper_connection_head_refuses_streams_past_the_register_budget() -> None:
    """Nine streams give a thread hc_fn vectors of nine streams to hold."""
    workload = HyperConnectionHeadWorkload((2,), 9, 64)
    with pytest.raises(OpNotAvailableError, match="register budget"):
        HyperConnectionHeadFwdOp(1e-6, 1e-6)(*workload.gen_inputs())


_GLM = {**DSV4, "rms_eps": 1e-5, "norm_eps": 1e-5}
_SEAM_OUTPUTS = ("residual_out", "post_mix", "comb_mix", "layer_input")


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
    call = seam_call(leading, mix, c, **{"norm_eps": 1e-6, **params})
    inputs = HyperConnectionPostPreCall(call).gen_inputs()
    got = HyperConnectionPostPreFwdOp(**call.arguments())(*inputs)
    return got, _three_ops(call.arguments())(*inputs)


# The in-tree kernels add the streams in the same order.
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "leading, mix, params",
    [
        pytest.param([1], "float32", DSV4, marks=_SMOKE, id="decode"),
        pytest.param([1], "bfloat16", _GLM, marks=_SMOKE, id="decode-bfloat16-mixes"),
        pytest.param([2], "bfloat16", _GLM, marks=_FULL, id="two-token-decode"),
        # A row RMSNormFwdOp holds in 128 threads, one writer each.
        pytest.param([1], "float32", {**DSV4, "c": 2048}, marks=_FULL, id="decode-2048-channels"),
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
        pytest.param([3], "float32", DSV4, marks=_SMOKE, id="three-tokens"),
        pytest.param([65], "float32", DSV4, marks=_FULL, id="projection-tile-tail"),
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
    call = seam_call([2], c=c, n=n, **params)
    op = HyperConnectionPostPreFwdOp(**call.arguments())
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*HyperConnectionPostPreCall(call).gen_inputs())
    assert not op._entries_built("hyper_connection_post_pre")
