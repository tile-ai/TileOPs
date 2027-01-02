"""The H200 kernels behind fp4_quant_per_group calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.quantization import FP4QuantPerGroupFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.quantization.quantize import (
    FP4QuantWorkload,
)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp4_quant_serves_new_token_counts_from_one_kernel() -> None:
    op = FP4QuantPerGroupFwdOp(32, inplace=True)
    for tokens in (3, 70):
        workload = FP4QuantWorkload((tokens, 128), 32, True)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "block_size, inplace, reason",
    [
        (3, False, "two blocks"),
        (192, True, "register budget"),
    ],
    ids=["odd-block", "past-register-budget"],
)
def test_fp4_quant_refuses_what_no_kernel_serves(block_size, inplace, reason) -> None:
    from tileops.backend import OpNotAvailableError

    x = torch.randn(4, 2 * block_size, dtype=torch.bfloat16, device=run_device())
    before = x.clone()
    with pytest.raises(OpNotAvailableError, match=reason):
        FP4QuantPerGroupFwdOp(block_size, inplace)(x)
    assert torch.equal(x, before)
