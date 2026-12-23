"""RMSNorm fused with RoPE of the trailing columns and optional FP8 fake quantization of the rest
(host-side Op layer)."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.norm import FusedRMSNormRoPEKernel
from tileops._kernels.norm.call_spec import FusedRMSNormRoPECall, FusedRMSNormRoPEFwdInterface
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["FusedRMSNormRoPEFwdOp"]


class FusedRMSNormRoPEFwdOp(Op):
    """RMSNorm of each head row, RoPE of its trailing columns and, with ``quant_group_size``, FP8
    fake quantization of the columns before them.

    DeepSeek-V4-Flash's preparation of its queries, KV rows and compressed entries in one pass.
    Token ``s`` reads row ``s + seqlen_offsets`` of ``cos`` and ``sin`` ``[P, Rh]``. Each row:

    - is normalized and rounded to bfloat16, to within one bfloat16 step of ``RMSNormFwdOp``,
      whose kernels sum in different orders;
    - rotates pair ``i`` of its trailing ``2 * Rh`` columns, ``(x[2i], x[2i + 1])`` counted from
      the first of them, by column ``i`` of the token's rows, as ``RoPECosSinFwdOp`` does, each
      value rounded to bfloat16;
    - has its other columns fake-quantized to e4m3 per ``quant_group_size`` columns under
      power-of-two scales, as ``FP8QuantPerTokenGroupFwdOp`` with ``use_ue8m0`` does in place.

    A token whose row falls outside the tables reads its nearest row, row 0 or the last. With
    quantization, a row holding an infinity or a NaN has no defined result.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "fused_rms_norm_rope": FusedRMSNormRoPEKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "fused_rms_norm_rope": FusedRMSNormRoPEFwdInterface
    }

    def __init__(
        self,
        eps: float = 1e-6,
        quant_group_size: int | None = None,
        quant_eps: float = 1e-10,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes come with each call.

        Args:
            eps: Added to the mean square before the root.
            quant_group_size: Columns a quantization scale covers; None to quantize nothing.
            quant_eps: Floor of each group's absolute maximum.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        self.quant_group_size = quant_group_size
        self.quant_eps = quant_eps
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seqlen_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize, rotate and fake-quantize each row of ``x``.

        Args:
            x: ``[S, H, D]`` bfloat16.
            weight: ``[D]`` bfloat16, the RMSNorm weight, or None.
            cos: ``[P, Rh]`` float32.
            sin: ``[P, Rh]`` float32.
            seqlen_offsets: ``[1]`` int32, the table row of token 0.

        Returns:
            A new tensor shaped as ``x``, bfloat16.
        """
        return self.kernel_for(
            "fused_rms_norm_rope",
            lambda: FusedRMSNormRoPECall(
                heads=x.shape[1],
                dim=x.shape[-1],
                rotary_half=cos.shape[1],
                eps=self.eps,
                has_weight=weight is not None,
                quant_group_size=self.quant_group_size,
                quant_eps=self.quant_eps,
                device=x.device,
            ),
        )(
            x.contiguous(),
            None if weight is None else weight.contiguous(),
            cos.contiguous(),
            sin.contiguous(),
            seqlen_offsets.contiguous(),
        )
