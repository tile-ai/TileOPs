"""The H200 kernels behind paged_kv_cache_gather calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import PagedKVCacheGatherFwdOp
from tileops.backend import BUILTIN
from tileops.validation.workloads.attention.paged_kv_cache_gather import PagedKVCacheGatherWorkload
from tileops_nvidia_h200.attention.paged_kv_cache_gather import (
    PagedKVCacheGatherKernel,
    PagedKVCacheGatherRowsKernel,
    PagedKVCacheGatherShortKernel,
)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "lengths,dtype",
    [
        pytest.param([15, 16], torch.float16, marks=pytest.mark.smoke, id="one-page"),
        pytest.param([0, 32], torch.bfloat16, marks=pytest.mark.smoke, id="empty-first"),
        pytest.param([63, 65], torch.float16, marks=pytest.mark.full, id="cross-page"),
    ],
)
def test_short_gather_packed_requests(lengths, dtype):
    workload = PagedKVCacheGatherWorkload(lengths, (576,), 64, dtype, num_pages=8, table_width=4)
    inputs = workload.gen_inputs()
    op = PagedKVCacheGatherFwdOp(target=BUILTIN)
    check(workload, op, *inputs)
    assert [type(k) for k in op.iter_kernels()] == [PagedKVCacheGatherShortKernel]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "shape,kernel",
    [
        pytest.param(
            (576,), PagedKVCacheGatherRowsKernel, marks=pytest.mark.smoke, id="whole-vector-rows"
        ),
        pytest.param(
            (1025,), PagedKVCacheGatherKernel, marks=pytest.mark.full, id="partial-vector-rows"
        ),
    ],
)
def test_gather_kernel_by_row_bytes(shape, kernel):
    """A row of whole 8-element vectors takes the row kernel, whose 16-byte stores fill whole sectors.

    Any other row takes the general kernel.
    """
    workload = PagedKVCacheGatherWorkload([17, 16], shape, 16, torch.float16)
    inputs = workload.gen_inputs()
    op = PagedKVCacheGatherFwdOp(target=BUILTIN)
    check(workload, op, *inputs)
    (served,) = op.iter_kernels()
    assert type(served) is kernel
