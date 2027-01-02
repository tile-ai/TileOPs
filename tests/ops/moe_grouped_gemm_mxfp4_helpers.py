"""Case builders shared by the moe_grouped_gemm_mxfp4 tests of the op and of its H200 kernels."""

from tests.ops.moe_grouped_gemm_helpers import (
    contiguous_call,
    masked_call,
)
from tileops.validation.workloads.moe import MoEGroupedGEMMMXFP4Workload

_OP = "MoEGroupedGEMMMXFP4FwdOp"
_E8M0 = {"S": "float8_e8m0fnu"}
LOOKUP_SIZES = {
    "empty-first-middle-last": [0, 0, 5, 0, 0, 130, 0],
    # DeepSeek-V4-Flash's decode: one row in each of a few experts spread over all of them.
    "decode-e256": [int(e in (0, 51, 102, 153, 204, 255)) for e in range(256)],
    # More runs of a warp's width than one warp scans in two steps.
    "two-runs": [3 * (g % 4 == 1) for g in range(32)] + [64],
    # More experts than one warp sums and than a block has threads.
    "e2100": [2 * (g % 29 == 3) for g in range(2099)] + [70],
    # Many experts' rows over several waves.
    "prefill-e256": [g * 37 % 41 * 3 for g in range(256)],
}


def mxfp4_workload(max_m: int, dtype_case: dict = _E8M0, **dims) -> MoEGroupedGEMMMXFP4Workload:
    return MoEGroupedGEMMMXFP4Workload(masked_call(_OP, max_m, dtype_case, **dims))


def mxfp4_contiguous_workload(
    layout: dict, sizes: list, dtype_case: dict = _E8M0, **dims
) -> MoEGroupedGEMMMXFP4Workload:
    return MoEGroupedGEMMMXFP4Workload(contiguous_call(_OP, layout, sizes, dtype_case, **dims))
