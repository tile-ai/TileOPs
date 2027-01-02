"""Tests for IndexedExpertGateUpFP8FwdOp and IndexedExpertDownFP8FwdOp."""

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import check
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops.backend import OpNotAvailableError
from tileops.contracts.moe import IndexedExpertFP8Call
from tileops.elementwise import SiLUAndMulFwdOp
from tileops.manifest import load_workloads
from tileops.moe import (
    ContiguousLayoutSpec,
    IndexedExpertDownFP8FwdOp,
    IndexedExpertGateUpFP8FwdOp,
    MoEGroupedGEMMFP8FwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
)
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation.workloads.moe import (
    IndexedExpertDownFP8Workload,
    IndexedExpertGateUpFP8Workload,
)
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.moe.indexed_expert_fp8 import (
    IndexedExpertDownFP8Kernel,
    IndexedExpertGateUpFP8Kernel,
)

_WORKLOADS = {
    IndexedExpertGateUpFP8FwdOp: IndexedExpertGateUpFP8Workload,
    IndexedExpertDownFP8FwdOp: IndexedExpertDownFP8Workload,
}
_BOTH = pytest.mark.parametrize("op_cls", list(_WORKLOADS))


def _case(op_cls, **row):
    """One token's call of *op_cls* at *row*: the op, its workload and its inputs."""
    workload = _WORKLOADS[op_cls](manifest_call(op_cls.__name__, T=1, **row))
    return op_cls(**workload.arguments()), workload, list(workload.gen_inputs())


@pytest.mark.sm90
@_BOTH
@pytest.mark.parametrize(
    "label",
    [
        # Routes keep their order and two of them share an expert.
        pytest.param(None, marks=pytest.mark.smoke, id="repeated-expert"),
        pytest.param("glm5-b1-dec", marks=[pytest.mark.full, pytest.mark.large_memory]),
    ],
)
def test_the_ops_match_the_reference(op_cls, label) -> None:
    if label is None:
        op, workload, inputs = _case(op_cls, E=8, K=3, H=640, F=640)
        position = list(workload.call.signature.inputs).index("topk_ids")
        inputs[position].copy_(torch.tensor([[7, 2, 7]]))
    else:
        row = next(r for r in load_workloads(op_cls.__name__) if r["label"] == label)
        op, workload, inputs = _case(
            op_cls, **{k: v for k, v in row.items() if k != "label" and k != "T"}
        )
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
def test_the_clamp_binds_on_both_sides() -> None:
    limit = 0.25
    op, workload, inputs = _case(
        IndexedExpertGateUpFP8FwdOp, E=8, K=3, H=640, F=640, swiglu_limit=limit
    )
    unclamped = IndexedExpertGateUpFP8FwdOp()(*inputs)[1]
    clamped = op(*inputs)[1]
    assert (clamped < unclamped).all()
    # |silu| peaks at 0.2785 over gates up to the limit, and its product with a clamped up
    # value at the limit times that, up to one bfloat16 rounding.
    assert clamped.max() * 448 <= 0.2785 * limit * 1.01
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
def test_an_all_zero_group_takes_the_eps_floor() -> None:
    op, workload, inputs = _case(IndexedExpertGateUpFP8FwdOp, E=8, K=3, H=640, F=640, eps=1e-4)
    weight, ids = inputs[2], inputs[4]
    # The second group's gate rows of the first route's expert.
    weight[ids[0, 0].item(), 128:256] = 0
    codes, scale = op(*inputs)
    assert not codes[0, 0, 128:256].float().any()
    torch.testing.assert_close(scale[0, 0, 1].item(), 1e-4 / 448, rtol=1e-6, atol=0)
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
def test_down_fills_out_and_adds_the_residual() -> None:
    op, workload, inputs = _case(
        IndexedExpertDownFP8FwdOp, E=8, K=3, H=640, F=640, some=["residual"]
    )
    *tensors, residual = inputs
    out = torch.full_like(residual, float("nan"))
    assert op(*tensors, residual=residual, out=out) is out
    assert torch.equal(out, op(*tensors, residual=residual))
    check(workload, op, *inputs)
    with pytest.raises(ValueError, match="out must not overlap residual"):
        op(*tensors, residual=residual, out=residual)


@pytest.mark.sm90
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param(dict(E=8, K=3, H=640, F=640), marks=pytest.mark.smoke, id="small"),
        # One K step in each kernel, fewer than either ring's stages.
        pytest.param(dict(E=4, K=2, H=128, F=128), marks=pytest.mark.full, id="one-step"),
    ],
)
def test_the_pair_equals_the_staged_pipeline_bit_for_bit(dims) -> None:
    """The staged decode path the pair replaces, off the powers of two and at one K step."""
    gate_up, _, inputs = _case(IndexedExpertGateUpFP8FwdOp, **dims, swiglu_limit=10.0, eps=1e-4)
    down, _, down_inputs = _case(IndexedExpertDownFP8FwdOp, **dims, some=["residual"])
    x, x_scale, w1, w1_scale, ids = inputs
    _, _, w2, w2_scale, weights, _, residual = down_inputs

    layout = ContiguousLayoutSpec.tight_physical_psum()
    gemm = MoEGroupedGEMMFP8FwdOp(layout)
    rows, ends, inverse, scales, _ = MoEPrePermuteWithScalesFwdOp(layout, dims["E"])(
        x, ids, hidden_scales=x_scale
    )
    hidden = SiLUAndMulFwdOp(swiglu_limit=10.0)(gemm(rows, scales, w1, w1_scale, ends))
    codes, scales, _ = FP8QuantPerTokenGroupFwdOp(128, eps=1e-4, use_ue8m0=False)(hidden)
    projected = gemm(codes, scales, w2, w2_scale, ends)
    staged = MoEPostPermuteFwdOp(layout)(projected, weights, inverse, residual=residual)

    got_codes, got_scales = gate_up(*inputs)
    row = inverse.long()
    assert torch.equal(got_codes[0].view(torch.uint8), codes[row].view(torch.uint8))
    assert torch.equal(got_scales[0], scales[row])
    got = down(got_codes, got_scales, w2, w2_scale, weights, ids, residual=residual)
    assert torch.equal(got, staged)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
@_BOTH
def test_the_op_refuses_more_than_one_token(op_cls) -> None:
    """The manifest admits any token count; no in-tree implementation serves more than one."""
    workload = _WORKLOADS[op_cls](manifest_call(op_cls.__name__, T=2, E=8, K=3, H=640, F=640))
    with pytest.raises(OpNotAvailableError, match="one token"):
        check(workload, op_cls(**workload.arguments()), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize("kernel", [IndexedExpertGateUpFP8Kernel, IndexedExpertDownFP8Kernel])
def test_the_kernels_refuse_what_they_do_not_serve(kernel) -> None:
    def refusal(smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90], **change):
        fields = dict(num_tokens=1, top_k=8, num_experts=8, hidden_size=256, ffn_size=384)
        return kernel.refusal(
            IndexedExpertFP8Call(
                **{**fields, **change}, arch=90, sm_count=132, smem_budget=smem_budget
            )
        )

    assert refusal() is None
    assert "one token" in refusal(num_tokens=2)
    assert "multiples of 128" in refusal(hidden_size=320)
    assert "multiples of 128" in refusal(ffn_size=320)
    assert "shared memory" in refusal(smem_budget=16 * 1024)
    assert kernel.supported_archs == [90]


def _check_replay(op_cls, **row) -> None:
    """Replay a capture on new values of every input, the routed experts among them."""
    op, workload, fresh = _case(op_cls, E=8, K=3, H=640, F=640, **row)
    position = list(workload.call.signature.inputs).index("topk_ids")
    fresh[position] = (fresh[position] + 3) % 8
    check_replay(workload, op, fresh)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="IndexedExpertGateUpFP8FwdOp")
@pytest.mark.smoke
def test_gate_up_replays_in_cuda_graph() -> None:
    _check_replay(IndexedExpertGateUpFP8FwdOp, swiglu_limit=1.0)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="IndexedExpertDownFP8FwdOp")
@pytest.mark.smoke
def test_down_replays_in_cuda_graph() -> None:
    _check_replay(IndexedExpertDownFP8FwdOp, some=["residual"])
