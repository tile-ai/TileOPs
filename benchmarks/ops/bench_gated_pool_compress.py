"""Benchmark for the gated pooling compressor op.

The row is timed against the workload's batched torch program only: no library call returns
this op's outputs and rings, and the program reads the closing tokens' count on the host, so
inductor has no single graph of it.
"""

import pytest

from tileops.attention import GatedPoolCompressFwdOp
from tileops.validation import api as bench
from tileops.validation.api import private_written


@pytest.mark.parametrize("case", bench.cases(GatedPoolCompressFwdOp))
def test_gated_pool_compress_bench(case) -> None:
    op = GatedPoolCompressFwdOp(**case.arguments)
    # The torch program writes the rings it is given, as the op does: on private copies.
    bench.Runner(op, case).compare({"torch": private_written(case.torch, case)})
