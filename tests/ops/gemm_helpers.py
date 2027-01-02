"""Case builders shared by the gemm tests of the op and of its H200 kernels."""

import torch

from tileops.gemm import GEMMW4A8FwdOp
from tileops.validation.workloads.device import run_device


def repacked_weights(op: GEMMW4A8FwdOp):
    """The op as a caller runs it on a row-major weight: ``repack`` with the group scales,
    then ``forward``."""

    def run(activation, packed_weight, group_scale, *scales):
        weight = op.repack(packed_weight, weight_group_scale=group_scale)
        return op(activation, weight, group_scale, *scales)

    return run


def leave_nan_in_free_blocks() -> None:
    """Free blocks the caching allocator hands out next for outputs under 1 MiB, holding NaN:
    an output element no kernel writes then reads NaN, not a fresh block's zeros."""
    blocks = [torch.full((1 << 17,), float("nan"), device=run_device()) for _ in range(16)]
    del blocks
