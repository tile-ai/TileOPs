"""N-gram hashes and context commits against torch eager and torch.compile."""

import pytest

from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference
from tileops.sequence_modeling import NGramHashFwdOp
from tileops.validation import api as bench
from tileops.validation.api import private_written


@pytest.mark.parametrize("case", bench.cases(NGramHashFwdOp))
def test_ngram_hash_bench(case):
    op = NGramHashFwdOp(**case.arguments)
    bench.Runner(op, case).compare(
        {
            "torch": private_written(case.torch, case),
            TORCH_COMPILE_TAG: private_written(compiled_reference(case.torch), case),
        }
    )
