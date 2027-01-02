"""The H200 kernels behind fp8_quant_per_token_group calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.quantization.fp8_quant_per_token_group import (
    FP8QuantWorkload,
)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_quant_refuses_column_major_scales() -> None:
    from tileops.backend import OpNotAvailableError

    x = torch.randn(4, 128, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(OpNotAvailableError, match="column-major"):
        FP8QuantPerTokenGroupFwdOp(128, column_major_scales=True)(x)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_quant_serves_new_token_counts_from_one_kernel() -> None:
    op = FP8QuantPerTokenGroupFwdOp(128)
    for tokens in (3, 70):
        workload = FP8QuantWorkload((tokens, 256), 128, torch.bfloat16)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_quant_refuses_a_group_past_the_register_budget() -> None:
    from tileops.backend import OpNotAvailableError

    x = torch.randn(4, 384, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(OpNotAvailableError, match="register budget"):
        FP8QuantPerTokenGroupFwdOp(384)(x)
