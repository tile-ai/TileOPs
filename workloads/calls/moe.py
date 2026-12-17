"""Call workloads of the moe family."""

from workloads.moe import (
    FusedMoESharedExpertWorkload,
    FusedMoEWorkload,
    FusedTopKWorkload,
    IndexedExpertDownFP8Workload,
    IndexedExpertGateUpFP8Workload,
    IndexedExpertMLPWorkload,
    MoEExpertsWorkload,
    MoEGroupedGEMMFP8Workload,
    MoEGroupedGEMMMXFP4Workload,
    MoEGroupedGEMMWorkload,
    MoEPermuteAlignWorkload,
    MoEPostPermuteWorkload,
    MoEPrePermuteWithScalesWorkload,
    SharedExpertMLPWorkload,
)

WORKLOADS = {
    "FusedTopKFwdOp": FusedTopKWorkload,
    "MoEPermuteAlignFwdOp": MoEPermuteAlignWorkload,
    "MoEPrePermuteWithScalesFwdOp": MoEPrePermuteWithScalesWorkload,
    "MoEPostPermuteFwdOp": MoEPostPermuteWorkload,
    "MoEGroupedGEMMFwdOp": MoEGroupedGEMMWorkload,
    "MoEGroupedGEMMFP8FwdOp": MoEGroupedGEMMFP8Workload,
    "MoEGroupedGEMMMXFP4FwdOp": MoEGroupedGEMMMXFP4Workload,
    "FusedMoEExpertsFwdOp": MoEExpertsWorkload,
    "IndexedExpertMLPFwdOp": IndexedExpertMLPWorkload,
    "IndexedExpertGateUpFP8FwdOp": IndexedExpertGateUpFP8Workload,
    "IndexedExpertDownFP8FwdOp": IndexedExpertDownFP8Workload,
    "FusedMoEFwdOp": FusedMoEWorkload,
    "FusedMoESharedExpertFwdOp": FusedMoESharedExpertWorkload,
    "SharedExpertMLPFwdOp": SharedExpertMLPWorkload,
}
