"""Manifest calls of the gated decoder fusions."""

from workloads.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeWorkload,
    GatedResidualMixWorkload,
    GatedResidualProjectionWorkload,
    IndexedMoEResidualWorkload,
    MoEResidualMergeWorkload,
)

WORKLOADS = {
    "IndexedMoEResidualFwdOp": IndexedMoEResidualWorkload,
    "FusedGatedDeltaNetDecodeFwdOp": FusedGatedDeltaNetDecodeWorkload,
    "GatedResidualMixFwdOp": GatedResidualMixWorkload,
    "GatedResidualProjectionFwdOp": GatedResidualProjectionWorkload,
    "MoEResidualMergeFwdOp": MoEResidualMergeWorkload,
}
