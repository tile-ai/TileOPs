"""The H200 kernels behind logical calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops._ops.elementwise import LogicalNotFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import LogicalNotWorkload
from tileops_nvidia_h200.elementwise._base import UnaryKernel


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype,tail", [(torch.bool, 0), (torch.bool, 3), (torch.int8, 0)])
def test_logical_not_near_one_wave(tail: int, dtype: torch.dtype) -> None:
    """Bool vector loads, a partial block and the int8 fallback match torch."""
    props = torch.cuda.get_device_properties(run_device())
    resident = props.multi_processor_count * props.max_threads_per_multi_processor
    run = 256 * 64
    n_total = 20 * resident // run * run
    if not UnaryKernel.fits_l2_budget(n_total, 2, props.L2_cache_size):
        pytest.skip("twenty elements per resident thread exceed three quarters of this L2")
    workload = LogicalNotWorkload(n_total + tail, dtype)
    check(workload, LogicalNotFwdOp(), *workload.gen_inputs())
