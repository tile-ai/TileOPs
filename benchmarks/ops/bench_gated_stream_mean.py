"""Sigmoid-gated mean across residual streams."""

import pytest

from tileops.elementwise import MulFwdOp, SigmoidFwdOp
from tileops.reduction import MeanFwdOp
from tileops.sequence_modeling import GatedStreamMeanFwdOp
from tileops.validation import api as bench


@pytest.mark.parametrize("case", bench.cases(GatedStreamMeanFwdOp))
def test_gated_stream_mean_bench(case):
    sigmoid, mul, mean = SigmoidFwdOp(), MulFwdOp(), MeanFwdOp(dim=1)

    def unfused(logits, values):
        product = mul(sigmoid(logits.flatten(1)), values.flatten(1))
        return mean(product.view_as(values))

    bench.Runner(GatedStreamMeanFwdOp(**case.arguments), case).compare(
        {"torch": case.torch, "tileops-unfused": unfused}
    )
