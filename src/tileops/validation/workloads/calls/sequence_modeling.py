"""Call workloads of the sequence_modeling family."""

from tileops.validation.workloads.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeWorkload,
    GatedResidualMixWorkload,
    GatedResidualProjectionWorkload,
    IndexedAttentionDecodeWorkload,
    IndexedMoEResidualWorkload,
    MoEResidualMergeWorkload,
)
from tileops.validation.workloads.sequence_modeling.gated_stream_mean import GatedStreamMeanWorkload
from tileops.validation.workloads.sequence_modeling.hyper_connection import (
    HyperConnectionHeadWorkload,
    HyperConnectionPostPreCall,
    HyperConnectionPostWorkload,
    HyperConnectionPreCall,
)
from tileops.validation.workloads.sequence_modeling.ngram_hash import NGramHashWorkloadCall
from tileops.validation.workloads.sequence_modeling.residual_stream_inject import (
    ResidualStreamInjectWorkload,
)

WORKLOADS = {
    "GatedStreamMeanFwdOp": GatedStreamMeanWorkload,
    "IndexedAttentionDecodeFwdOp": IndexedAttentionDecodeWorkload,
    "IndexedMoEResidualFwdOp": IndexedMoEResidualWorkload,
    "FusedGatedDeltaNetDecodeFwdOp": FusedGatedDeltaNetDecodeWorkload,
    "GatedResidualMixFwdOp": GatedResidualMixWorkload,
    "GatedResidualProjectionFwdOp": GatedResidualProjectionWorkload,
    "MoEResidualMergeFwdOp": MoEResidualMergeWorkload,
    "HyperConnectionHeadFwdOp": HyperConnectionHeadWorkload.from_call,
    "HyperConnectionPostFwdOp": HyperConnectionPostWorkload.from_call,
    "HyperConnectionPostPreFwdOp": HyperConnectionPostPreCall,
    "HyperConnectionPreFwdOp": HyperConnectionPreCall,
    "NGramHashFwdOp": NGramHashWorkloadCall,
    "ResidualStreamInjectFwdOp": ResidualStreamInjectWorkload,
}
