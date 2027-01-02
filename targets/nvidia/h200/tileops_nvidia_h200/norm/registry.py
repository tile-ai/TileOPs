"""The norm kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.norm.ada_layer_norm import AdaLayerNormKernel, AdaLayerNormZeroKernel
from tileops_nvidia_h200.norm.batch_norm_bwd import (
    BatchNormBwdKernel,
    BatchNormBwdSplitKernel,
    BatchNormBwdWideKernel,
)
from tileops_nvidia_h200.norm.batch_norm_infer import BatchNormFwdInferKernel
from tileops_nvidia_h200.norm.batch_norm_train import (
    BatchNormFwdTrainKernel,
    BatchNormFwdTrainWholeKernel,
)
from tileops_nvidia_h200.norm.batch_norm_train_split import BatchNormFwdTrainSplitKernel
from tileops_nvidia_h200.norm.batch_norm_train_wide import BatchNormFwdTrainWideKernel
from tileops_nvidia_h200.norm.fused_add_norm import FusedAddLayerNormKernel, FusedAddRMSNormKernel
from tileops_nvidia_h200.norm.fused_add_rms_norm_per_token_quant import (
    FusedAddRMSNormPerTokenQuantKernel,
    FusedAddRMSNormPerTokenQuantStreamKernel,
)
from tileops_nvidia_h200.norm.fused_qk_norm_rope import FusedQKNormRoPEKernel
from tileops_nvidia_h200.norm.fused_rms_norm_rope import FusedRMSNormRoPEKernel
from tileops_nvidia_h200.norm.group_norm import GroupNormKernel, GroupNormNoAffineKernel
from tileops_nvidia_h200.norm.group_norm_split import GroupNormSplitKernel
from tileops_nvidia_h200.norm.instance_norm import (
    InstanceNormFwdTrainKernel,
    InstanceNormFwdTrainSingleKernel,
    InstanceNormKernel,
    InstanceNormNoAffineKernel,
)
from tileops_nvidia_h200.norm.layer_norm import LayerNormKernel
from tileops_nvidia_h200.norm.layer_norm_register import (
    AdaLayerNormHeldKernel,
    AdaLayerNormZeroHeldKernel,
    FusedAddLayerNormHeldKernel,
    LayerNormHeldKernel,
)
from tileops_nvidia_h200.norm.layer_norm_warp_rows import LayerNormWarpRowKernel
from tileops_nvidia_h200.norm.rms_norm import (
    RMSNormKernel,
    RMSNormPairedKernel,
    RMSNormTwoPassKernel,
)
from tileops_nvidia_h200.norm.rms_norm_gated import RMSNormGatedKernel
from tileops_nvidia_h200.norm.rms_norm_grouped import RMSNormGroupedKernel
from tileops_nvidia_h200.norm.rms_norm_on_chip import RMSNormOnChipKernel
from tileops_nvidia_h200.norm.rms_norm_staged import RMSNormStagedKernel
from tileops_nvidia_h200.norm.rms_norm_streaming import RMSNormStreamingKernel

__all__ = ["KERNELS"]

KERNELS = {
    "AdaLayerNormFwdOp": {
        "ada_layer_norm": AdaLayerNormKernel,
        "ada_layer_norm_held": AdaLayerNormHeldKernel,
    },
    "AdaLayerNormZeroFwdOp": {
        "ada_layer_norm": AdaLayerNormZeroKernel,
        "ada_layer_norm_held": AdaLayerNormZeroHeldKernel,
    },
    "BatchNormBwdOp": {
        "bwd_wide": BatchNormBwdWideKernel,
        "bwd_split": BatchNormBwdSplitKernel,
        "bwd_kernel": BatchNormBwdKernel,
    },
    "BatchNormFwdOp": {
        "fwd_train_whole": BatchNormFwdTrainWholeKernel,
        "fwd_train_wide": BatchNormFwdTrainWideKernel,
        "fwd_train_split": BatchNormFwdTrainSplitKernel,
        "fwd_train_kernel": BatchNormFwdTrainKernel,
        "fwd_infer_kernel": BatchNormFwdInferKernel,
    },
    "FusedAddLayerNormFwdOp": {
        "fused_add_layer_norm": FusedAddLayerNormKernel,
        "fused_add_layer_norm_held": FusedAddLayerNormHeldKernel,
    },
    "FusedAddRMSNormFwdOp": {"fused_add_rms_norm": FusedAddRMSNormKernel},
    "FusedAddRMSNormPerTokenQuantFwdOp": {
        "fused_add_rms_norm_per_token_quant": FusedAddRMSNormPerTokenQuantKernel,
        "fused_add_rms_norm_per_token_quant_stream": FusedAddRMSNormPerTokenQuantStreamKernel,
    },
    "FusedQKNormRoPEFwdOp": {"fused_qk_norm_rope": FusedQKNormRoPEKernel},
    "FusedRMSNormRoPEFwdOp": {"fused_rms_norm_rope": FusedRMSNormRoPEKernel},
    "GroupNormFwdOp": {
        "group_norm": GroupNormKernel,
        "group_norm_no_affine": GroupNormNoAffineKernel,
        "group_norm_split": GroupNormSplitKernel,
    },
    "InstanceNormFwdOp": {
        "instance_norm": InstanceNormKernel,
        "instance_norm_no_affine": InstanceNormNoAffineKernel,
        "instance_norm_train_single": InstanceNormFwdTrainSingleKernel,
        "instance_norm_train": InstanceNormFwdTrainKernel,
        "instance_norm_running_stats": BatchNormFwdInferKernel,
    },
    "LayerNormFwdOp": {
        "layer_norm": LayerNormKernel,
        "layer_norm_held": LayerNormHeldKernel,
        "layer_norm_warp_row": LayerNormWarpRowKernel,
    },
    "RMSNormFwdOp": {
        "rms_norm_grouped": RMSNormGroupedKernel,
        "rms_norm": RMSNormKernel,
        "rms_norm_streaming": RMSNormStreamingKernel,
        "rms_norm_on_chip": RMSNormOnChipKernel,
        "rms_norm_paired": RMSNormPairedKernel,
        "rms_norm_staged": RMSNormStagedKernel,
        "rms_norm_two_pass": RMSNormTwoPassKernel,
    },
    "RMSNormGatedFwdOp": {"rms_norm_gated": RMSNormGatedKernel},
}
