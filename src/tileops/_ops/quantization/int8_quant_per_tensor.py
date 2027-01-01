"""Per-tensor symmetric INT8 quantization operator."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._kernels.quantization.call_spec import INT8QuantPerTensorFwdInterface
from tileops._ops.quantization._base import _QuantizeOp

__all__ = ["INT8QuantPerTensorFwdOp"]


class INT8QuantPerTensorFwdOp(_QuantizeOp):
    """Symmetric INT8 quantization of a 2-D tensor against one scale for the whole tensor.

    ``scale`` is ``amax(|x|) / 127`` in float32, or 1.0 when ``x`` is all zero, and is the
    dequantization multiplier: ``x ~= q * scale``. ``q`` is ``x / scale`` rounded half to
    even and clamped to ``[-127, 127]``. Both are bit-equal to the torch expression.

    A NaN or an infinity in ``x`` reaches ``scale`` as it does in torch; ``q`` is then
    unspecified.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "int8_quant_per_tensor_fwd": INT8QuantPerTensorFwdInterface
    }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``x`` against its absolute maximum.

        Args:
            x: $[M \\times K]$, ``float16``, ``bfloat16`` or ``float32``.

        Returns:
            ``q`` $[M \\times K]$ in ``int8`` and ``scale`` $[1]$ in ``float32``.
        """
        return self._launch(x)
