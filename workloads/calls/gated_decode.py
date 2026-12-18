"""Manifest calls of the gated decoder fusions."""

from workloads.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeWorkload,
    GatedResidualMixWorkload,
    GatedResidualProjectionWorkload,
    IndexedAttentionDecodeWorkload,
    IndexedMoEResidualWorkload,
    MoEResidualMergeWorkload,
)

WORKLOADS = {
    "IndexedAttentionDecodeFwdOp": IndexedAttentionDecodeWorkload,
    "IndexedMoEResidualFwdOp": IndexedMoEResidualWorkload,
    "FusedGatedDeltaNetDecodeFwdOp": FusedGatedDeltaNetDecodeWorkload,
    "GatedResidualMixFwdOp": GatedResidualMixWorkload,
    "GatedResidualProjectionFwdOp": GatedResidualProjectionWorkload,
    "MoEResidualMergeFwdOp": MoEResidualMergeWorkload,
}
