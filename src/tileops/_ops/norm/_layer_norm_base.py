"""Shared launch of the LayerNorm family, whose kernels share one call record."""

import torch

from tileops._kernels.norm.call_spec import LayerNormCall
from tileops._ops.op_base import Op


class _LayerNormFamilyOp(Op):
    """An op normalizing rows of ``n`` elements through its one interface."""

    def _launch(
        self, n: int, x: torch.Tensor, *operands: torch.Tensor | None
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run the op's kernel on contiguous copies of *x* and *operands*; ``None`` passes."""
        x = x.contiguous()
        operands = tuple(None if tensor is None else tensor.contiguous() for tensor in operands)
        (interface,) = self.interfaces
        kernel = self.kernel_for(
            interface,
            lambda: LayerNormCall(
                device=x.device, n=n, eps=self.eps, dtype=x.dtype, rows=x.numel() // n
            ),
        )
        return kernel(x, *operands)
