"""Shared launch of the quantize ops that read one 2-D tensor."""

import torch

from tileops._kernels.quantization.call_spec import QuantizeCall
from tileops._ops.op_base import Op


class _QuantizeOp(Op):
    """An op quantizing a ``[rows, cols]`` tensor through its one interface."""

    def _launch(
        self, x: torch.Tensor, *operands: torch.Tensor, **fields: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the op's kernel on contiguous copies of *x* and *operands*; *fields* widen the
        call record."""
        x = x.contiguous()
        operands = tuple(tensor.contiguous() for tensor in operands)
        (interface,) = self.interfaces
        kernel = self.kernel_for(
            interface,
            lambda: QuantizeCall(
                device=x.device, rows=x.shape[0], cols=x.shape[1], dtype=x.dtype, **fields
            ),
        )
        return kernel(x, *operands)
