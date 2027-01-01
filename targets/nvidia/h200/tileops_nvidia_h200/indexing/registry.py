"""The indexing kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.indexing.concat import ConcatKernel
from tileops_nvidia_h200.indexing.embedding import EmbeddingKernel
from tileops_nvidia_h200.indexing.masked_scatter import MaskedScatterKernel

__all__ = ["KERNELS"]

KERNELS = {
    "ConcatFwdOp": {"concat": ConcatKernel},
    "EmbeddingFwdOp": {"embedding": EmbeddingKernel},
    "MaskedScatterFwdOp": {"masked_scatter": MaskedScatterKernel},
}
