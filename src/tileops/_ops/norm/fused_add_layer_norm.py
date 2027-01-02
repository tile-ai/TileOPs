from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.norm._base import _LayerNormFamilyOp
from tileops.backend import Target
from tileops.contracts.norm import FusedAddLayerNormFwdInterface

__all__ = ["FusedAddLayerNormFwdOp"]


class FusedAddLayerNormFwdOp(_LayerNormFamilyOp):
    r"""Residual addition followed by Layer Normalization.

    $$
    \begin{aligned}
    r &= x + \mathrm{residual} \\
    y &= \frac{r - \mathrm{E}[r]}{\sqrt{\mathrm{Var}[r] + \epsilon}} \cdot w + b
    \end{aligned}
    $$

    Returns ``(y, residual_out)``, where ``residual_out`` is the pre-norm sum ``r``.

    Supports ``float32``, ``float16`` and ``bfloat16``, any number of leading dimensions,
    non-contiguous inputs and any hidden size.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "fused_add_layer_norm": FusedAddLayerNormFwdInterface
    }

    def __init__(
        self,
        eps: float = 1e-6,
        *,
        target: Target = None,
    ):
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            eps: Epsilon for numerical stability. The default ``1e-6`` is that of
                ``flash_attn``'s ``layer_norm_fn``.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        super().__init__(target=target)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply fused residual addition and normalization.

        Args:
            x: Input tensor of shape ``(*leading, N)``.
            residual: Residual tensor of the same shape as ``x``.
            weight: Affine scale of shape ``[N]``.
            bias: Affine shift of shape ``[N]``.

        Returns:
            y: The normalized sum, shaped like ``x``.
            residual_out: ``x + residual``, shaped like ``x``.

        Raises:
            ValueError: The dtypes or shapes disagree.
        """
        y, residual_out = self._launch(x.shape[-1], x, residual, weight, bias)
        return y, residual_out
