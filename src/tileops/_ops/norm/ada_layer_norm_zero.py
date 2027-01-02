from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.norm._base import _LayerNormFamilyOp
from tileops.backend import Target
from tileops.contracts.norm import AdaLayerNormZeroFwdInterface

__all__ = ["AdaLayerNormZeroFwdOp"]


class AdaLayerNormZeroFwdOp(_LayerNormFamilyOp):
    r"""Adaptive Layer Normalization-Zero (AdaLN-Zero) with per-token scale, shift and gate.

    $$
    y = g \cdot \left( s \cdot \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} + d \right)
    $$

    ``s`` (scale), ``d`` (shift) and ``g`` (gate) are per-token tensors shaped like ``x``,
    computed by the caller from a conditioning signal.

    Supports ``float32``, ``float16`` and ``bfloat16``, any number of leading dimensions,
    non-contiguous inputs and any hidden size.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "ada_layer_norm": AdaLayerNormZeroFwdInterface
    }

    def __init__(
        self,
        eps: float = 1e-5,
        *,
        target: Target = None,
    ):
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            eps: Epsilon for numerical stability.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        super().__init__(target=target)

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """Apply adaptive layer normalization with zero-init gating.

        Args:
            x: Tensor of shape ``(*leading, N)``.
            scale: Tensor of shape ``(*leading, N)``.
            shift: Tensor of shape ``(*leading, N)``.
            gate: Tensor of shape ``(*leading, N)``.

        Returns:
            Tensor of the same shape as ``x``.

        Raises:
            ValueError: When dtypes or shapes disagree.
        """
        return self._launch(x.shape[-1], x, scale, shift, gate)
