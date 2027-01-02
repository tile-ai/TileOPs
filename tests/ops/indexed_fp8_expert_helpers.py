"""Case builders shared by the indexed_fp8_expert tests of the op and of its H200 kernels."""

from tileops.moe import (
    IndexedExpertDownFP8FwdOp,
    IndexedExpertGateUpFP8FwdOp,
)
from tileops.validation.workloads.moe import (
    IndexedExpertDownFP8Workload,
    IndexedExpertGateUpFP8Workload,
)

INDEXED_EXPERT_WORKLOADS = {
    IndexedExpertGateUpFP8FwdOp: IndexedExpertGateUpFP8Workload,
    IndexedExpertDownFP8FwdOp: IndexedExpertDownFP8Workload,
}
