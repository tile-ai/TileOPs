"""The fused FP8 gate/up projection, SwiGLU and quantization of contiguous expert rows against
the staged ops it replaces: MoEGroupedGEMMFP8FwdOp, SiLUAndMulFwdOp and
FP8QuantPerTokenGroupFwdOp."""

import pytest

from tileops.elementwise import SiLUAndMulFwdOp
from tileops.moe import MoEGroupedGateUpFP8FwdOp, MoEGroupedGEMMFP8FwdOp
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation import api as bench


@pytest.mark.parametrize("case", bench.cases(MoEGroupedGateUpFP8FwdOp))
def test_moe_grouped_gate_up_fp8_bench(case) -> None:
    op = MoEGroupedGateUpFP8FwdOp(**case.arguments)
    gemm = MoEGroupedGEMMFP8FwdOp(op.layout)
    swiglu = SiLUAndMulFwdOp(swiglu_limit=op.swiglu_limit)
    quant = FP8QuantPerTokenGroupFwdOp(128, eps=op.eps, use_ue8m0=False)

    def staged(a, a_scale, b, b_scale, layout_metadata):
        codes, scales, _ = quant(swiglu(gemm(a, a_scale, b, b_scale, layout_metadata)))
        return codes, scales

    bench.Runner(op, case).compare(
        {"torch": case.reference, "staged": bench.Implementation(run=staged, args=case.inputs)}
    )
