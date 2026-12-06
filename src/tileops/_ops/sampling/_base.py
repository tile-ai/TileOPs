"""Shared launch of the sampling ops that read one ``[batch, vocab]`` row tensor."""

import torch

from tileops._kernels.sampling import SamplingCall
from tileops._ops.op_base import Op


class _RowSamplingOp(Op):
    """An op whose one interface takes ``[batch, vocab]`` rows and per-row operands."""

    def _launch(self, rows: torch.Tensor, *per_row: torch.Tensor) -> torch.Tensor:
        """Run the op's kernel on contiguous copies of *rows* and *per_row*."""
        rows = rows.contiguous()
        per_row = tuple(tensor.contiguous() for tensor in per_row)
        batch, vocab = rows.shape
        (interface,) = self.interfaces
        kernel = self.kernel_for(
            interface,
            lambda: SamplingCall(device=rows.device, batch=batch, vocab=vocab, dtype=rows.dtype),
        )
        return kernel(rows, *per_row)
