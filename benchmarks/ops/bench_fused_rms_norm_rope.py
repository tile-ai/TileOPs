"""Benchmark FusedRMSNormRoPEFwdOp against its torch reference, eager and through inductor with
its bfloat16 roundings kept; none of the libraries in ``benchmarks.baselines`` computes this
composition."""

import pytest

from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference
from tileops.norm import FusedRMSNormRoPEFwdOp
from tileops.validation import api as bench


@pytest.mark.parametrize("case", bench.cases(FusedRMSNormRoPEFwdOp))
def test_fused_rms_norm_rope_bench(case) -> None:
    op = FusedRMSNormRoPEFwdOp(**case.arguments)
    bench.Runner(op, case).compare(
        {
            "torch-ref": case.reference,
            TORCH_COMPILE_TAG: compiled_reference(case.reference, preserve_precision=True),
        }
    )
