"""Block-indexer preparation, including its state updates, against a graphable torch program."""

import pytest

from tileops.attention import BlockIndexPrepareFwdOp
from tileops.validation import api as bench
from tileops.validation.api import private_written


@pytest.mark.parametrize("case", bench.cases(BlockIndexPrepareFwdOp))
def test_block_index_prepare_bench(case):
    op = BlockIndexPrepareFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch": private_written(case.torch, case)})
