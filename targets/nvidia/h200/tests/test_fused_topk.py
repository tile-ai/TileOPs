"""The H200 kernels behind fused_topk calls: selection, tuning and internals."""

import pytest
import torch

from tileops._ops.moe import FusedTopKFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fused_topk_refuses_a_softmax_selection_with_a_bias() -> None:
    """No in-tree kernel adds a correction bias to softmax scores; the op refuses before
    building."""
    gating = torch.randn(4, 64, device=run_device())
    bias = torch.randn(64, device=run_device())
    op = FusedTopKFwdOp(4)
    with pytest.raises(OpNotAvailableError, match="not softmax ones"):
        op(gating, bias)
    assert not op._entries_built("fused_topk")
