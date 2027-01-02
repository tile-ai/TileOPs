"""The H200 kernels behind fused_rms_norm_rope calls: selection, tuning and internals."""

import pytest

from tileops.backend import OpNotAvailableError
from tileops.contracts.norm import FusedRMSNormRoPECall
from tileops.norm import FusedRMSNormRoPEFwdOp
from tileops.validation.workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dim, rotary_half, group, reason",
    [
        (128, 32, None, "256 to 2048"),
        (768, 32, None, "power of two"),
        (512, 6, None, "whole vectors"),
        (2048, 256, None, "last step"),
        (512, 32, 4, "quant_group_size"),
        (1024, 64, 448, "quant_group_size"),
    ],
)
def test_fused_rms_norm_rope_refuses_what_no_kernel_serves(dim, rotary_half, group, reason) -> None:
    call = FusedRMSNormRoPECall(
        heads=1,
        dim=dim,
        rotary_half=rotary_half,
        has_weight=True,
        quant_group_size=group,
        device=run_device(),
    )
    with pytest.raises(OpNotAvailableError, match=reason):
        FusedRMSNormRoPEFwdOp().key_for("fused_rms_norm_rope", call)
