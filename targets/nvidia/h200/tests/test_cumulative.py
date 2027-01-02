"""The H200 kernels behind cumulative calls: selection, tuning and internals."""

import pytest
import torch

from tileops._ops.reduction.cumulative import CumsumFwdOp
from tileops.validation.workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_cumsum_cluster_exchanges_the_totals_of_all_eight_blocks() -> None:
    from tileops._utils.utils import device_facts
    from tileops.backend import BUILTIN
    from tileops_nvidia_h200.reduction.cumulative import CumsumClusterScanKernel

    if device_facts().sm_count < 128:
        pytest.skip("The eight-block cluster kernel requires at least 128 SMs")
    rows, width = 24, 65536
    storage = torch.empty(rows * width + 1, dtype=torch.float32, device=run_device())
    op = CumsumFwdOp(dim=-1, target=BUILTIN)
    for offset in (0, 1):
        x = storage[offset : offset + rows * width].view(rows, width)
        x.zero_()
        values = torch.arange(rows * 8, dtype=x.dtype, device=x.device).view(rows, 8) + 1
        x[:, ::8192] = values
        x[:, 8191::8192] = -2 * values
        expected = torch.cumsum(x, dim=-1)
        assert torch.equal(op(x), expected)
        assert [type(k) for k in op.iter_kernels()] == [CumsumClusterScanKernel]
