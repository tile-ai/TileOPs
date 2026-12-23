"""Call workloads of the normalization family."""

from workloads.norm import (
    BatchNormBwdCall,
    FusedAddRMSNormPerTokenQuantCall,
    FusedQKNormRoPECall,
    FusedRMSNormRoPECall,
    NormCall,
    RMSNormGatedCall,
    RunningStatsCall,
)

WORKLOADS = {
    **{
        name: NormCall
        for name in (
            "RMSNormFwdOp",
            "FusedAddRMSNormFwdOp",
            "LayerNormFwdOp",
            "FusedAddLayerNormFwdOp",
            "AdaLayerNormFwdOp",
            "AdaLayerNormZeroFwdOp",
            "GroupNormFwdOp",
        )
    },
    "BatchNormFwdOp": RunningStatsCall,
    "BatchNormBwdOp": BatchNormBwdCall,
    "InstanceNormFwdOp": RunningStatsCall,
    "FusedQKNormRoPEFwdOp": FusedQKNormRoPECall,
    "FusedRMSNormRoPEFwdOp": FusedRMSNormRoPECall,
    "FusedAddRMSNormPerTokenQuantFwdOp": FusedAddRMSNormPerTokenQuantCall,
    "RMSNormGatedFwdOp": RMSNormGatedCall,
}
