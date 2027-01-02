"""The H200 kernels behind reduce calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.reduction_helpers import check_reduction, reduction_input
from tests.workload_test_base import check, misaligned
from tileops._ops.reduction import (
    MeanFwdOp,
    SumFwdOp,
)
from tileops.validation.workloads.reduction import (
    ReduceCase,
)

_MIDDLE_MEAN_SMOKE = (7, 4, 2560)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape,dim,dtype,fast",
    [
        pytest.param(_MIDDLE_MEAN_SMOKE, 1, None, True, marks=pytest.mark.smoke, id="four"),
        pytest.param(_MIDDLE_MEAN_SMOKE, 1, "float32", False, marks=pytest.mark.smoke, id="wide"),
        pytest.param((2, 3, 2, 5, 108), -3, None, True, marks=pytest.mark.full, id="two-tail"),
        pytest.param((3, 4, 513), 1, None, False, marks=pytest.mark.full, id="ragged"),
        pytest.param((3, 3, 512), 1, None, False, marks=pytest.mark.full, id="three"),
    ],
)
def test_middle_mean(shape, dim, dtype, fast) -> None:
    """Only short BF16 means of whole vectors use the direct interior-axis kernel."""
    x = reduction_input(shape, torch.bfloat16)
    if dim < 0:
        x = misaligned(x)
    op = MeanFwdOp(dim=dim, keepdim=True, dtype=getattr(torch, dtype) if dtype else None)
    check_reduction(op, x, dim=dim, keepdim=True, dtype=dtype)
    (entry,) = op._entries_built("reduce").values()
    assert (type(entry).__name__ == "ReduceMiddleMeanKernel") == fast


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "m, n, threads", [(4, 11008, 512), (1024, 8200, 1024)], ids=["512-threads", "1024-threads"]
)
def test_sum_wide_fold_tail(m: int, n: int, threads: int) -> None:
    """A row long enough for a wide fold that ends in a partial step.

    2752 fp32 vectors a row on 4 rows: five full steps of 512 threads, then a guarded
    step in which 192 threads load. 2050 vectors a row on 1024 rows: two full steps of
    1024 threads, then a guarded step in which 2 threads load.
    """

    op = SumFwdOp(dim=-1)
    workload = ReduceCase(m, n, torch.float32, "sum")
    check(workload, op, *workload.gen_inputs())
    (entry,) = op._entries_built("reduce").values()
    assert entry.config["threads"] == threads
