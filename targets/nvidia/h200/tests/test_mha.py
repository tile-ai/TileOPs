"""The H200 kernels behind mha calls: selection, tuning and internals."""

import pytest
import torch

from tileops.attention import MHAPagedFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.mha import MHADecodePagedWorkload


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("dim", "page_size", "reason"),
    [(72, 256, "multiple of 16"), (912, 256, "shared memory"), (64, 8, "16-key MMA k-step")],
    ids=["off-16", "past-shared-memory", "page-off-16"],
)
def test_mha_decode_paged_refuses_an_unserved_shape(dim: int, page_size: int, reason: str) -> None:
    """A head dim or page size outside every kernel's range is refused before anything is built.

    The warp-specialized kernel spans the head dim with whole 32-lane warps up to 256. The
    general kernel contracts it in 16-wide matrix-multiply-accumulate (MMA) k-slices, up to
    the head dim whose narrowest tiles still fit a block's shared memory, and reduces a page's
    keys in 16-key MMA k-steps.
    """
    workload = MHADecodePagedWorkload(1, 8, 1, 1024, dim, page_size, False, torch.float16)
    op = MHAPagedFwdOp(page_size=page_size)
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())
    for interface in MHAPagedFwdOp.interfaces:
        assert not op._entries_built(interface)
