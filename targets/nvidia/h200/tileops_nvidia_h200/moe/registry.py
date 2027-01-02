"""The moe kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.moe.fused_topk import FusedTopKKernel
from tileops_nvidia_h200.moe.indexed_expert_fp8 import (
    IndexedExpertDownFP8Kernel,
    IndexedExpertGateUpFP8Kernel,
)
from tileops_nvidia_h200.moe.indexed_expert_mlp import (
    IndexedExpertDownKernel,
    IndexedExpertGateUpKernel,
    IndexedRouteStatsKernel,
    IndexedWeightedReduceKernel,
)
from tileops_nvidia_h200.moe.moe_grouped_gemm import MoEGroupedGEMMKernel, MoEGroupedGEMMMMAKernel
from tileops_nvidia_h200.moe.moe_grouped_gemm_fp8 import (
    MoEGroupedGateUpFP8Kernel,
    MoEGroupedGEMMFP8Kernel,
)
from tileops_nvidia_h200.moe.moe_grouped_gemm_fp8_decode import MoEGroupedGEMMFP8DecodeKernel
from tileops_nvidia_h200.moe.moe_grouped_gemm_fp8_mma import MoEGroupedGEMMFP8MMAKernel
from tileops_nvidia_h200.moe.moe_grouped_gemm_mxfp4 import (
    MoEGroupedGEMMMXFP4Kernel,
    MoEGroupedGEMMMXFP4SharedDecodeKernel,
)
from tileops_nvidia_h200.moe.moe_grouped_gemm_mxfp4_decode import MoEGroupedGEMMMXFP4DecodeKernel
from tileops_nvidia_h200.moe.permute_align import MoEPermuteAlignKernel
from tileops_nvidia_h200.moe.post_permute import MoEUnpermuteKernel
from tileops_nvidia_h200.moe.pre_permute_with_scales import MoEPrePermuteContiguousKernel
from tileops_nvidia_h200.moe.shared_expert_mlp import SharedExpertMLPKernel

__all__ = ["KERNELS"]

KERNELS = {
    "FusedTopKFwdOp": {"fused_topk": FusedTopKKernel},
    "IndexedExpertDownFP8FwdOp": {
        "expert_down_fp8": IndexedExpertDownFP8Kernel,
        "weighted_reduce": IndexedWeightedReduceKernel,
    },
    "IndexedExpertGateUpFP8FwdOp": {"expert_gate_up_fp8": IndexedExpertGateUpFP8Kernel},
    "IndexedExpertMLPFwdOp": {
        "route_stats": IndexedRouteStatsKernel,
        "expert_gate_up": IndexedExpertGateUpKernel,
        "expert_down": IndexedExpertDownKernel,
        "weighted_reduce": IndexedWeightedReduceKernel,
    },
    "MoEGroupedGEMMFP8FwdOp": {
        "grouped_gemm_fp8": MoEGroupedGEMMFP8Kernel,
        "grouped_gemm_fp8_mma": MoEGroupedGEMMFP8MMAKernel,
        "grouped_gemm_fp8_decode": MoEGroupedGEMMFP8DecodeKernel,
    },
    "MoEGroupedGEMMFwdOp": {
        "grouped_gemm": MoEGroupedGEMMKernel,
        "grouped_gemm_mma": MoEGroupedGEMMMMAKernel,
    },
    "MoEGroupedGEMMMXFP4FwdOp": {
        "grouped_gemm_mxfp4": MoEGroupedGEMMMXFP4Kernel,
        "grouped_gemm_mxfp4_shared_decode": MoEGroupedGEMMMXFP4SharedDecodeKernel,
        "grouped_gemm_mxfp4_decode": MoEGroupedGEMMMXFP4DecodeKernel,
    },
    "MoEGroupedGateUpFP8FwdOp": {"grouped_gate_up_fp8": MoEGroupedGateUpFP8Kernel},
    "MoEPermuteAlignFwdOp": {"permute_align": MoEPermuteAlignKernel},
    "MoEPostPermuteFwdOp": {"post_permute_contiguous": MoEUnpermuteKernel},
    "MoEPrePermuteWithScalesFwdOp": {"pre_permute_contiguous": MoEPrePermuteContiguousKernel},
    "SharedExpertMLPFwdOp": {"shared_expert_mlp": SharedExpertMLPKernel},
}
