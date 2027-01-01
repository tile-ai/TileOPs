"""The indexing kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops._kernels.indexing.concat import ConcatKernel
from tileops._kernels.indexing.embedding import EmbeddingKernel
from tileops._kernels.indexing.masked_scatter import MaskedScatterKernel

__all__ = ["KERNELS"]

KERNELS = {
    "ConcatFwdOp": {"concat": ConcatKernel},
    "EmbeddingFwdOp": {"embedding": EmbeddingKernel},
    "MaskedScatterFwdOp": {"masked_scatter": MaskedScatterKernel},
}
