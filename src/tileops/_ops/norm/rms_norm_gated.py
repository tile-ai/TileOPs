"""Gated RMS normalization operator.

Provides:
  - RMSNormGatedFwdOp: y = rmsnorm(x) * w + b, gated by silu(z) or sigmoid(z) after or
    before the norm
"""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.norm import RMSNormGatedCall, RMSNormGatedFwdInterface

__all__ = ["RMSNormGatedFwdOp"]


class RMSNormGatedFwdOp(Op):
    r"""RMS normalization over groups of the last axis, gated by ``act(z)``.

    Follows ``mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn``, with fla's sigmoid gate. Over
    each group of ``group_size`` columns of a row (the whole row when ``None``):

    $$
    y = \frac{h}{\sqrt{\mathrm{mean}(h^2) + \epsilon}} \cdot w + b
    $$

    With ``norm_before_gate``, $h = x$ and ``y`` is then multiplied by ``act(z)``; otherwise
    $h = x \cdot \mathrm{act}(z)$. ``act`` is silu or sigmoid, by ``activation``. Without ``z``
    there is no gate; ``bias`` ``None`` shifts by zero.

    Arithmetic is float32 and ``y`` rounds once to the dtype of ``x``. The reciprocal square root
    and the gate's reciprocal are within two float32 ulp. The gate's exponential,
    $2^{-64} \exp_2(64 - |z| \log_2 e)$, keeps a gate down to the smallest float32 subnormal and
    is less exact than the reciprocal.

    ``pdl=True`` launches an SM90 call of at most one group per SM as a programmatic dependent
    launch (PDL): it may start while the previous kernel on the stream runs, with bitwise-equal
    results; other calls ignore it. The next kernel on the stream must wait for this one, as
    ``Op`` states.
    """

    launch_parameters: ClassVar[tuple[str, ...]] = ("pdl",)
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "rms_norm_gated": RMSNormGatedFwdInterface
    }

    def __init__(
        self,
        eps: float = 1e-6,
        group_size: int | None = None,
        norm_before_gate: bool = True,
        activation: str = "silu",
        *,
        target: Target = None,
        pdl: bool = False,
    ) -> None:
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            eps: Added to the mean square before the root.
            group_size: Columns each norm runs over, dividing the row; ``None`` for the
                whole row.
            norm_before_gate: Gate the normalized row when true, the input when false.
            activation: ``"silu"`` or ``"sigmoid"``, the gate's activation.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
            pdl: Launch the calls the class docstring names as programmatic dependent
                launches; results are unchanged.
        """
        self.eps = eps
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.activation = activation
        self.pdl = pdl
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalize, scale, shift and gate each row of ``x``.

        Args:
            x: ``(*B, N)``, float16, bfloat16 or float32. Read where it lies when each row is
                contiguous and the rows are evenly spaced, as the columns of a wider
                projection are; copied otherwise.
            weight: ``(N,)`` scale, float16, bfloat16 or float32.
            bias: ``(N,)`` shift, float16, bfloat16 or float32, or ``None``.
            z: The gate, shaped like ``x``, float16, bfloat16 or float32, or ``None``; read
                as ``x`` is.

        Returns:
            A new tensor shaped like ``x``, in its dtype.
        """
        n = x.shape[-1]
        weight = weight.contiguous()
        bias = None if bias is None else bias.contiguous()
        return self.kernel_for(
            "rms_norm_gated",
            lambda: RMSNormGatedCall(
                device=x.device,
                n=n,
                group=n if self.group_size is None else self.group_size,
                eps=self.eps,
                norm_before_gate=self.norm_before_gate,
                activation=self.activation,
                dtype=x.dtype,
                weight_dtype=weight.dtype,
                bias_dtype=None if bias is None else bias.dtype,
                z_dtype=None if z is None else z.dtype,
                pdl=self.pdl,
            ),
        )(x, weight, bias, z)
