"""Call workloads of the moe family."""

from workloads.moe import (
    FusedMoESharedExpertWorkload,
    FusedMoEWorkload,
    FusedTopKWorkload,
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
    "FusedMoEFwdOp": FusedMoEWorkload,
    "FusedMoESharedExpertFwdOp": FusedMoESharedExpertWorkload,
    "SharedExpertMLPFwdOp": SharedExpertMLPWorkload,
}
