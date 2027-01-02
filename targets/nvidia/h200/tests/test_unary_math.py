"""The H200 kernels behind unary_math calls: selection, tuning and internals."""

import pytest
import torch
from elementwise_helpers import elementwise_launch_bounds, full_occupancy_bounds

from tests.workload_test_base import check
from tileops._ops.elementwise import (
    ErfFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import (
    UnaryActivationCase,
)


def _randn(n: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(n, device=run_device(), dtype=dtype)


def _erf_launch_bounds(n_total: int, dtype: torch.dtype) -> tuple[int, list]:
    """Check erf on *n_total* elements of *dtype*; return its program's threads and launch bounds."""
    workload = UnaryActivationCase(n_total, dtype, "ErfFwdOp", gen_fn=_randn)
    op = ErfFwdOp()
    check(workload, op, *workload.gen_inputs())
    return elementwise_launch_bounds(op)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n_total",
    [
        pytest.param(1_048_576, marks=pytest.mark.smoke),
        # A ragged last block, which ends in a partial vector.
        pytest.param(1_048_576 + 3, marks=pytest.mark.full),
    ],
)
def test_erf_float32_keeps_an_sm_of_threads_resident(n_total: int) -> None:
    """float32 erf is right, and asks for as many blocks an SM as the register file holds
    threads at 32 registers each."""
    threads, bounds = _erf_launch_bounds(n_total, torch.float32)
    assert bounds == full_occupancy_bounds(threads)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_erf_16bit_leaves_the_register_budget_to_nvcc() -> None:
    """float16 erf is right, and asks for no blocks an SM beyond one."""
    threads, bounds = _erf_launch_bounds(1_048_576, torch.float16)
    assert bounds == [(str(threads), "1")]
