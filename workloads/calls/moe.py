"""Call workloads of the moe family."""

from workloads.moe import (
    FusedMoESharedExpertWorkload,
    FusedMoEWorkload,
    FusedTopKWorkload,
    IndexedExpertMLPWorkload,
    MoEExpertMLPWorkload,
    MoEExpertsWorkload,
    MoEGroupedGEMMFP8Workload,
    MoEGroupedGEMMMXFP4Workload,
    MoEGroupedGEMMWorkload,
    MoEPermuteAlignWorkload,
    MoEPostPermuteWorkload,
    MoEPrePermuteWithScalesWorkload,
    MoEPrePermuteWorkload,
    SharedExpertMLPWorkload,
)

WORKLOADS = {
    "FusedTopKFwdOp": FusedTopKWorkload,
    "MoEPermuteAlignFwdOp": MoEPermuteAlignWorkload,
    "MoEPrePermuteFwdOp": MoEPrePermuteWorkload,
    "MoEPrePermuteWithScalesFwdOp": MoEPrePermuteWithScalesWorkload,
    "MoEPostPermuteFwdOp": MoEPostPermuteWorkload,
    "MoEGroupedGEMMFwdOp": MoEGroupedGEMMWorkload,
    "MoEGroupedGEMMFP8FwdOp": MoEGroupedGEMMFP8Workload,
    "MoEGroupedGEMMMXFP4FwdOp": MoEGroupedGEMMMXFP4Workload,
    "MoEExpertMLPFwdOp": MoEExpertMLPWorkload,
    "FusedMoEExpertsFwdOp": MoEExpertsWorkload,
    "IndexedExpertMLPFwdOp": IndexedExpertMLPWorkload,
    "FusedMoEFwdOp": FusedMoEWorkload,
    "FusedMoESharedExpertFwdOp": FusedMoESharedExpertWorkload,
    "SharedExpertMLPFwdOp": SharedExpertMLPWorkload,
}
