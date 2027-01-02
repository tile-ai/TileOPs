"""One token's FP8 experts read by id against the staged ops on expert-sorted rows."""

import pytest
import torch

from tileops.elementwise import SiLUAndMulFwdOp
from tileops.moe import (
    ContiguousLayoutSpec,
    IndexedExpertDownFP8FwdOp,
    IndexedExpertGateUpFP8FwdOp,
    MoEGroupedGEMMFP8FwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
)
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation import api as bench

_LAYOUT = ContiguousLayoutSpec.tight_physical_psum()


def _sort_routes(topk_ids: torch.Tensor) -> None:
    """Order the token's experts, so that the staged ops' expert-sorted rows are in route order
    and the comparison needs no gather."""
    topk_ids.copy_(topk_ids.sort(dim=-1).values)


@pytest.mark.parametrize("case", bench.cases(IndexedExpertGateUpFP8FwdOp))
def test_indexed_gate_up_fp8_bench(case) -> None:
    _sort_routes(case.inputs[-1])
    op = IndexedExpertGateUpFP8FwdOp(**case.arguments)
    permute = MoEPrePermuteWithScalesFwdOp(_LAYOUT, num_local_experts=case.inputs[2].shape[0])
    gemm = MoEGroupedGEMMFP8FwdOp(_LAYOUT)
    swiglu = SiLUAndMulFwdOp(swiglu_limit=op.swiglu_limit)
    quant = FP8QuantPerTokenGroupFwdOp(128, eps=op.eps, use_ue8m0=False)

    def staged(x, x_scale, weight, weight_scale, topk_ids):
        rows, ends, _, scales, _ = permute(x, topk_ids, hidden_scales=x_scale)
        codes, scales, _ = quant(swiglu(gemm(rows, scales, weight, weight_scale, ends)))
        return codes[None], scales[None]

    bench.Runner(op, case).compare(
        {"torch": case.reference, "staged": bench.Implementation(run=staged, args=case.inputs)}
    )


@pytest.mark.parametrize("case", bench.cases(IndexedExpertDownFP8FwdOp))
def test_indexed_down_fp8_bench(case) -> None:
    topk_ids = case.inputs[5]
    _sort_routes(topk_ids)
    op = IndexedExpertDownFP8FwdOp(**case.arguments)
    gemm = MoEGroupedGEMMFP8FwdOp(_LAYOUT)
    post = MoEPostPermuteFwdOp(_LAYOUT)
    # The layout metadata the staged gate/up's permutation leaves.
    experts = torch.arange(case.inputs[2].shape[0], device=topk_ids.device, dtype=torch.int32)
    ends = torch.searchsorted(topk_ids[0], experts, right=True, out_int32=True)
    inverse = torch.arange(topk_ids.numel(), device=topk_ids.device, dtype=torch.int32)

    def staged(x, x_scale, weight, weight_scale, topk_weights, topk_ids, residual):
        rows = gemm(x[0], x_scale[0], weight, weight_scale, ends)
        return post(rows, topk_weights, inverse, residual=residual)

    bench.Runner(op, case).compare(
        {"torch": case.reference, "staged": bench.Implementation(run=staged, args=case.inputs)}
    )
