"""Shared pieces of the normalization ops: the LayerNorm family's launch and the constant an
absent affine tensor stands for."""

from collections.abc import Sequence

import torch

from tileops._kernels.norm.call_spec import LayerNormCall
from tileops._ops.op_base import Op

__all__ = ["affine_or_constant"]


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


def affine_or_constant(
    tensor: torch.Tensor | None,
    shape: Sequence[int],
    value: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """*tensor*, or the constant an absent affine tensor stands for: ones for a scale,
    zeros for a shift. Multiplying by one and adding zero leave every value unchanged."""
    if tensor is not None:
        return tensor.contiguous()
    return torch.full(tuple(shape), value, dtype=dtype, device=device)
