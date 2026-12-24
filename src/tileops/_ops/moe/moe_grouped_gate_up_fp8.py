"""The block-scaled FP8 gate/up projection of contiguous expert rows, its clamped SwiGLU and
the FP8 quantization of the result in one op."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.moe import MGroupedGateUpFP8FwdInterface, MoEGroupedGateUpFP8Kernel
from tileops._ops.moe._scaled_grouped_gemm import _ScaledGroupedGEMMOp
from tileops._ops.moe.contracts import ContiguousLayoutSpec
from tileops._ops.moe.moe_grouped_gemm_fp8 import MoEGroupedGEMMFP8FwdOp
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["MoEGroupedGateUpFP8FwdOp"]


class MoEGroupedGateUpFP8FwdOp(_ScaledGroupedGEMMOp):
    """The gate/up half of the routed FP8 experts of a contiguous expert layout, from FP8 rows to
    FP8 rows.

    What ``MoEGroupedGEMMFP8FwdOp``, ``SiLUAndMulFwdOp(swiglu_limit=swiglu_limit)`` and
    ``FP8QuantPerTokenGroupFwdOp(128, eps=eps)`` compute in turn: each expert's rows of ``a``
    are projected onto its ``N / 2`` gate rows and ``N / 2`` up rows of ``b``, each 128-wide K
    block contracted from the raw FP8 values, multiplied by its two scales and added in
    float32; the projection rounds to bfloat16, the SwiGLU of each gate and up pair rounds to
    bfloat16, and each 128 columns of the result are quantized under the scale of their
    absolute maximum, floored at ``eps``, over 448. Rows an aligned layout pads with hold
    unspecified values. The metadata is not checked, since checking would synchronise.

    The in-tree kernel serves contiguous layouts on SM90 and equals the three ops bit for bit.

    Accuracy: each scale is within ``2e-2`` relative of an fp32 reference's, and each code times
    its scale within one e4m3 step of the reference's.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "grouped_gate_up_fp8": MoEGroupedGateUpFP8Kernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "grouped_gate_up_fp8": MGroupedGateUpFP8FwdInterface
    }

    def __init__(
        self,
        layout: ContiguousLayoutSpec,
        swiglu_limit: float = 0.0,
        eps: float = 1e-10,
        *,
        target: Target = None,
    ) -> None:
        """Fix the expert layout, the activation's clamp and the quantizer's floor.

        Args:
            layout: The packing and metadata of the contiguous expert rows.
            swiglu_limit: A positive limit clamps the gate to at most it and the up value to
                within plus or minus it, before the activation; 0 clamps neither.
            eps: Floor of each group's absolute maximum.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.swiglu_limit = swiglu_limit
        self.eps = eps
        super().__init__(layout, target=target)

    # Contiguous rows only, so the outputs are written whole: Op's, not a masked slab's rows.
    roofline_written_bytes = Op.roofline_written_bytes

    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project, activate and quantize each expert's rows.

        Args:
            a: ``float8_e4m3fn`` expert rows, ``[P, K]``.
            a_scale: ``float32`` scales of ``a``, ``[P, K / 128]``.
            b: ``float8_e4m3fn`` weights, ``[E, N, K]``: each expert's ``N / 2`` gate rows,
                then its up rows.
            b_scale: ``float32`` block scales of ``b``, ``[E, N / 128, K / 128]``.
            layout_metadata: ``int32`` metadata of the layout, as ``MoEGroupedGEMMFP8FwdOp``
                reads it.

        Returns:
            ``float8_e4m3fn`` codes ``[P, N / 2]`` and their ``float32`` scales
            ``[P, N / 256]``; the rows no expert owns are undefined.
        """
        return self._run(a, a_scale, b, b_scale, layout_metadata)

    def _grouped_call(
        self, a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor
    ) -> dict[str, object]:
        """``MoEGroupedGEMMFP8FwdOp``'s fields, and the activation's clamp and the quantizer's
        floor."""
        return {
            **MoEGroupedGEMMFP8FwdOp._grouped_call(self, a, a_scale, b, b_scale),
            "swiglu_limit": float(self.swiglu_limit),
            "quant_eps": float(self.eps),
        }
