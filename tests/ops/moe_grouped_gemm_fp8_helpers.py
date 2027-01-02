"""Case builders shared by the moe_grouped_gemm_fp8 tests of the op and of its H200 kernels."""

import torch

from tests.ops.moe_grouped_gemm_helpers import (
    contiguous_call,
    masked_call,
)
from tileops.validation.workloads.moe import MoEGroupedGEMMFP8Workload

_OP = "MoEGroupedGEMMFP8FwdOp"


def fp8_workload(max_m: int, **dims) -> MoEGroupedGEMMFP8Workload:
    return MoEGroupedGEMMFP8Workload(masked_call(_OP, max_m, **dims))


def fp8_contiguous_workload(layout: dict, sizes: list, **dims) -> MoEGroupedGEMMFP8Workload:
    return MoEGroupedGEMMFP8Workload(
        contiguous_call(_OP, layout, sizes, **{"N": 256, "K": 512, **dims})
    )


def fp8_scaled_inputs(workload: MoEGroupedGEMMFP8Workload) -> tuple:
    """Different K and N scale blocks expose swapped or missing scale indices."""
    a, sa, b, sb, ids = workload.gen_inputs()
    sa.copy_(torch.arange(sa.numel(), device=sa.device).reshape(sa.shape).remainder(7) / 8 + 0.5)
    sb.copy_(torch.arange(sb.numel(), device=sb.device).reshape(sb.shape).remainder(11) / 8 + 0.5)
    return a, sa, b, sb, ids
