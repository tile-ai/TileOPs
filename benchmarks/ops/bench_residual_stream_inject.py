"""Weighted branch injection into residual streams."""

import pytest

from benchmarks import api as bench
from tileops.sequence_modeling import ResidualStreamInjectFwdOp


@pytest.mark.parametrize("case", bench.cases(ResidualStreamInjectFwdOp))
def test_residual_stream_inject_bench(case):
    bench.Runner(ResidualStreamInjectFwdOp(**case.arguments), case).compare({"torch": case.torch})
