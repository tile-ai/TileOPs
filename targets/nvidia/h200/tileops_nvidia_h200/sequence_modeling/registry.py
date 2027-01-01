"""The sequence modeling kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeKernel,
    GatedResidualMixKernel,
    GatedResidualProjectionKernel,
    MoEResidualMergeKernel,
)
from tileops_nvidia_h200.sequence_modeling.gated_stream_mean import GatedStreamMeanKernel
from tileops_nvidia_h200.sequence_modeling.hyper_connection.head import HyperConnectionHeadKernel
from tileops_nvidia_h200.sequence_modeling.hyper_connection.post import HyperConnectionPostKernel
from tileops_nvidia_h200.sequence_modeling.hyper_connection.pre import (
    HyperConnectionPostPreKernel,
    HyperConnectionPreKernel,
)
from tileops_nvidia_h200.sequence_modeling.indexed_attention_decode import (
    IndexedAttentionDecodeKernel,
)
from tileops_nvidia_h200.sequence_modeling.indexed_moe_residual import IndexedMoEResidualKernel
from tileops_nvidia_h200.sequence_modeling.ngram_hash import NGramHashKernel
from tileops_nvidia_h200.sequence_modeling.residual_stream_inject import ResidualStreamInjectKernel

__all__ = ["KERNELS"]

KERNELS = {
    "FusedGatedDeltaNetDecodeFwdOp": {"gated_decode": FusedGatedDeltaNetDecodeKernel},
    "GatedResidualMixFwdOp": {"gated_decode": GatedResidualMixKernel},
    "GatedResidualProjectionFwdOp": {"gated_decode": GatedResidualProjectionKernel},
    "GatedStreamMeanFwdOp": {"gated_mean": GatedStreamMeanKernel},
    "HyperConnectionHeadFwdOp": {"hyper_connection_head": HyperConnectionHeadKernel},
    "HyperConnectionPostFwdOp": {"hyper_connection_post": HyperConnectionPostKernel},
    "HyperConnectionPostPreFwdOp": {"hyper_connection_post_pre": HyperConnectionPostPreKernel},
    "HyperConnectionPreFwdOp": {"hyper_connection_pre": HyperConnectionPreKernel},
    "IndexedAttentionDecodeFwdOp": {"indexed": IndexedAttentionDecodeKernel},
    "IndexedMoEResidualFwdOp": {"indexed": IndexedMoEResidualKernel},
    "MoEResidualMergeFwdOp": {"gated_decode": MoEResidualMergeKernel},
    "NGramHashFwdOp": {"ngram_hash": NGramHashKernel},
    "ResidualStreamInjectFwdOp": {"inject": ResidualStreamInjectKernel},
}
