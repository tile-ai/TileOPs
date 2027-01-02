"""Benchmark for the lightning indexer's FP8 query preparation.

The row is timed against its torch reference, eager and through inductor with its bfloat16
roundings kept; none of the libraries in ``benchmarks.baselines`` computes this composition.
"""

import pytest

from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference
from tileops.attention import FP8LightningIndexQueryFwdOp
from tileops.validation import api as bench


@pytest.mark.parametrize("case", bench.cases(FP8LightningIndexQueryFwdOp))
def test_fp8_lightning_index_query_bench(case) -> None:
    op = FP8LightningIndexQueryFwdOp(**case.arguments)
    bench.Runner(op, case).compare(
        {
            "torch-ref": case.reference,
            TORCH_COMPILE_TAG: compiled_reference(case.reference, preserve_precision=True),
        }
    )
