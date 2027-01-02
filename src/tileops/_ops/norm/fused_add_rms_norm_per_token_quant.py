import math
from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.norm import (
    FusedAddRMSNormPerTokenQuantFwdInterface,
    RMSNormQuantCall,
)

__all__ = ["FusedAddRMSNormPerTokenQuantFwdOp"]


class FusedAddRMSNormPerTokenQuantFwdOp(Op):
    r"""Residual addition, RMS normalization and dynamic per-token quantization.

    $$
    \begin{aligned}
    r &= x + \mathrm{residual} \\
    y &= \frac{r}{\sqrt{\mathrm{mean}(r^2) + \epsilon}} \cdot w \\
    s &= \max\left(\frac{\min(\max|y|, \mathrm{scale\_ub})}{q_{\max}}, s_{\min}\right) \\
    q &= \mathrm{sat}(y \cdot s^{-1})
    \end{aligned}
    $$

    Follows vLLM's ``rms_norm_dynamic_per_token_quant``: ``r`` enters the reduction in float32
    unrounded and ``y`` rounds to the input dtype before and after the weight multiply.
    $q_{\max}$ is 448 for ``float8_e4m3fn`` and 127 for ``int8``; $s_{\min}$ is
    $1 / (448 \cdot 512)$ and the float32 epsilon respectively. ``int8`` codes round half to
    even. ``scale_ub`` applies to ``float8_e4m3fn`` only. The absolute maximum skips NaN; a NaN
    code becomes +448 in ``float8_e4m3fn`` and 0 in ``int8``.

    Against vLLM, the scale may differ by up to two ulps of the input dtype, an FP8 code by one
    step and an INT8 code by $\lceil 4 \epsilon_T \cdot 127 \rceil$ (4 for ``bfloat16``, 1 for
    ``float16``); ``residual_out`` is exact. Inputs are ``float16`` or ``bfloat16``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "fused_add_rms_norm_per_token_quant": FusedAddRMSNormPerTokenQuantFwdInterface
    }

    def __init__(
        self,
        quant_dtype: torch.dtype = torch.float8_e4m3fn,
        eps: float = 1e-6,
        scale_ub: float | None = None,
        *,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            quant_dtype: Dtype of the codes, ``torch.float8_e4m3fn`` or ``torch.int8``.
            eps: Epsilon for numerical stability. vLLM's
                ``rms_norm_dynamic_per_token_quant`` takes it without a default; ``1e-6`` is
                the default of vLLM's ``RMSNorm`` layer.
            scale_ub: Upper bound on a token's absolute maximum before it sets the scale,
                or ``None`` for no bound.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.quant_dtype = quant_dtype
        self.eps = eps
        self.scale_ub = scale_ub
        super().__init__(target=target)

    def forward(
        self, input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Add, normalize and quantize each token.

        Args:
            input: Input tensor of shape ``(*B, N)``.
            residual: Residual tensor of the same shape as ``input``.
            weight: Affine scale of shape $[N]$.

        Returns:
            q: Codes shaped like ``input``, in ``quant_dtype``.
            scale: ``float32`` per-token scale, ``(*B, 1)``.
            residual_out: ``input + residual``, shaped and typed like ``input``.

        Raises:
            ValueError: When dtypes or shapes disagree.
        """
        kernel = self.kernel_for(
            "fused_add_rms_norm_per_token_quant",
            lambda: RMSNormQuantCall(
                device=input.device,
                n=input.shape[-1],
                rows=math.prod(input.shape[:-1]),
                eps=self.eps,
                dtype=input.dtype,
                quant_dtype=self.quant_dtype,
                scale_ub=self.scale_ub,
            ),
        )
        q, scale, residual_out = kernel(input, residual, weight)
        return q, scale, residual_out
