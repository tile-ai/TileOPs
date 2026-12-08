"""Unquantized windowed scores against the FP32 torch expression."""

import pytest

from benchmarks import api as bench
from tileops.attention import ReLUIndexScoresFwdOp


@pytest.mark.parametrize("case", bench.cases(ReLUIndexScoresFwdOp))
def test_relu_index_scores_bench(case):
    bench.Runner(ReLUIndexScoresFwdOp(), case).compare({"torch-ref": case.reference})
