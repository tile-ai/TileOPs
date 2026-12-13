"""Block-indexer preparation, including its state updates, against a graphable torch program."""

import pytest

from benchmarks import api as bench
from benchmarks.baselines import private_written
from tileops.attention import BlockIndexPrepareFwdOp


@pytest.mark.parametrize("case", bench.cases(BlockIndexPrepareFwdOp))
def test_block_index_prepare_bench(case):
    op = BlockIndexPrepareFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch": private_written(case.torch, case)})
