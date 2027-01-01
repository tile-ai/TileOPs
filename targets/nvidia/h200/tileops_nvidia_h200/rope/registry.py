"""The rope kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.rope.cos_sin import RoPECosSinKernel
from tileops_nvidia_h200.rope.positions import (
    RoPENeoxPositionIdsKernel,
    RoPENeoxStagedRowsKernel,
    RoPENonNeoxKernel,
    RoPENonNeoxStagedRowsKernel,
)

__all__ = ["KERNELS"]

ROTARY_EMBEDDING = {
    "rope_neox_positions": RoPENeoxPositionIdsKernel,
    "rope_gptj": RoPENonNeoxKernel,
    "rope_neox_staged_rows": RoPENeoxStagedRowsKernel,
    "rope_gptj_staged_rows": RoPENonNeoxStagedRowsKernel,
}

KERNELS = {
    "LongRoPEFwdOp": ROTARY_EMBEDDING,
    "RoPECosSinFwdOp": {"rope_cos_sin": RoPECosSinKernel},
    "RoPEFwdOp": ROTARY_EMBEDDING,
    "RoPELlama31FwdOp": ROTARY_EMBEDDING,
    "YaRNFwdOp": ROTARY_EMBEDDING,
}
