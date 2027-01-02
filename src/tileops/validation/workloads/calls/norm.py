"""Call workloads of the normalization family."""

from tileops.validation.workloads.norm import (
    BatchNormBwdCall,
    FusedAddRMSNormPerTokenQuantCall,
    FusedQKNormRoPECall,
    FusedRMSNormRoPECall,
    NormCall,
    RMSNormGatedCall,
    RunningStatsCall,
)

WORKLOADS = {
    **dict.fromkeys(
        (
            "RMSNormFwdOp",
            "FusedAddRMSNormFwdOp",
            "LayerNormFwdOp",
            "FusedAddLayerNormFwdOp",
            "AdaLayerNormFwdOp",
            "AdaLayerNormZeroFwdOp",
            "GroupNormFwdOp",
        ),
        NormCall,
    ),
    "BatchNormFwdOp": RunningStatsCall,
    "BatchNormBwdOp": BatchNormBwdCall,
    "InstanceNormFwdOp": RunningStatsCall,
    "FusedQKNormRoPEFwdOp": FusedQKNormRoPECall,
    "FusedRMSNormRoPEFwdOp": FusedRMSNormRoPECall,
    "FusedAddRMSNormPerTokenQuantFwdOp": FusedAddRMSNormPerTokenQuantCall,
    "RMSNormGatedFwdOp": RMSNormGatedCall,
}
