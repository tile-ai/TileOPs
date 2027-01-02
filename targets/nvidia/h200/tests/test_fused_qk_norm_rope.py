"""The H200 kernels behind fused_qk_norm_rope calls: selection, tuning and internals."""

import pytest
import torch

from tileops.backend import OpNotAvailableError
from tileops.manifest.primitives import stacked_positions
from tileops.norm import FusedQKNormRoPEFwdOp
from tileops.validation.workloads.norm import (
    FusedQKNormRoPEWorkload,
)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fused_qk_norm_rope_refuses_consecutive_sections() -> None:
    """No in-tree kernel assigns frequencies to the three positions in consecutive sections:
    the op refuses such a call, naming the reason, before it builds a kernel."""
    arguments = {"mrope_section": [11, 11, 10]}
    workload = FusedQKNormRoPEWorkload(
        stacked_positions((3,), [8], (2, 2)),
        2,
        1,
        64,
        64,
        8,
        torch.bfloat16,
        torch.bfloat16,
        **arguments,
    )
    op = FusedQKNormRoPEFwdOp(2, 1, **arguments)
    with pytest.raises(OpNotAvailableError, match="mrope_interleaved"):
        op(*workload.gen_inputs())
    assert not op._entries_built("fused_qk_norm_rope")
