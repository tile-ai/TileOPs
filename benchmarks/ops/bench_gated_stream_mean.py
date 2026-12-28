"""Sigmoid-gated mean across residual streams."""

import pytest

from benchmarks import api as bench
from tileops.sequence_modeling import GatedStreamMeanFwdOp


@pytest.mark.parametrize("case", bench.cases(GatedStreamMeanFwdOp))
def test_gated_stream_mean_bench(case):
    bench.Runner(GatedStreamMeanFwdOp(**case.arguments), case).compare({"torch": case.torch})
