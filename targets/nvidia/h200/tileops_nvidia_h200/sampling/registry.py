"""The sampling kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.sampling.chain_speculative_sampling import (
    ChainSpeculativeSamplingFwdKernel,
)
from tileops_nvidia_h200.sampling.min_p_mask import MinPMaskFwdKernel
from tileops_nvidia_h200.sampling.sampling_from_probs import SamplingFromProbsFwdKernel
from tileops_nvidia_h200.sampling.top_k_mask import TopKMaskFwdKernel
from tileops_nvidia_h200.sampling.top_k_top_p_mask import TopKTopPMaskFwdKernel
from tileops_nvidia_h200.sampling.top_p_mask import TopPMaskFwdKernel

__all__ = ["KERNELS"]

KERNELS = {
    "ChainSpeculativeSamplingFwdOp": {
        "chain_speculative_sampling": ChainSpeculativeSamplingFwdKernel
    },
    "MinPMaskFwdOp": {"min_p_mask_fwd": MinPMaskFwdKernel},
    "SamplingFromProbsFwdOp": {"sampling_from_probs": SamplingFromProbsFwdKernel},
    "TopKTopPMaskFwdOp": {
        "top_k_mask_fwd": TopKMaskFwdKernel,
        "top_p_mask_fwd": TopPMaskFwdKernel,
        "top_k_top_p_mask_fwd": TopKTopPMaskFwdKernel,
    },
}
