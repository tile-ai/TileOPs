"""MXFP4 M-grouped GEMM over masked expert slabs or contiguous expert rows: DeepSeek-V4-Flash
``inference/kernel.py`` ``fp4_gemm`` per expert."""

import math
from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.moe._scaled_grouped_gemm import _ScaledGroupedGEMMOp
from tileops.contracts.moe import MGroupedGEMMMXFP4FwdInterface

__all__ = ["MoEGroupedGEMMMXFP4FwdOp"]


class MoEGroupedGEMMMXFP4FwdOp(_ScaledGroupedGEMMOp):
    r"""MXFP4 GEMM per expert over its rows: ``out[rows of g] = a[rows of g] @ b[g]^T``.

    ``a`` holds the expert rows in ``float8_e4m3fn`` with one scale per row and 128 columns.
    ``b`` is ``[E, N, K / 2]`` ``uint8``, two e2m1 (FP4) codes per byte along K, the even k in
    the low nibble, with one scale per 32 of K. Both scales are ``float8_e8m0fnu``
    (Microscaling, MX) or both ``float32``. ``K`` is a multiple of 128. The layout places the
    rows and fixes ``layout_metadata`` as in ``MoEGroupedGEMMFwdOp``. Output is ``bfloat16``.

    Padding rows, and a masked slab's rows past its valid count, are undefined in ``out``. The
    metadata is not checked: a masked count past ``max_m`` is read as ``max_m``, a negative one
    as 0, and nothing outside ``out`` is written.

    Accuracy: valid rows match a float32 dequantized reference to
    ``atol = 2e-2 * sqrt(max(1, K / 1024))``, ``rtol = 2e-2``, unless large products cancel; the
    error is then relative to their magnitude. No scale product overflows or flushes before it
    is added. An ``a_scale`` of $2^{-127}$ may flush to zero,
    and a row under it then loses results below $K \cdot 2^{-52}$; float32 terms and sums
    below $2^{-126}$ may flush to zero. Where a dequantized value passes float32's range, the
    reference is not finite and the output is the sum of the scaled block products, each of
    which may overflow, rounded to bfloat16.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "grouped_gemm_mxfp4": MGroupedGEMMMXFP4FwdInterface
    }

    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one MXFP4 GEMM per expert over its rows.

        Args:
            a: ``float8_e4m3fn`` activations, ``[M, K]``, or ``[E, max_m, K]`` when masked.
            a_scale: ``float8_e8m0fnu`` or ``float32`` scales of ``a``, ``a``'s shape with
                ``K / 128`` columns.
            b: ``uint8`` per-expert weights, ``[E, N, K / 2]``, two e2m1 codes per byte.
            b_scale: Scales of ``b`` in ``a_scale``'s dtype, ``[E, N, K / 32]``.
            layout_metadata: ``int32`` metadata of the layout, as ``MoEGroupedGEMMFwdOp``
                reads it.
            out: Optional preallocated contiguous ``bfloat16`` output, ``a``'s shape with
                ``N`` columns, written in place and returned; ``None`` allocates one. Must not
                overlap any input, or a ``ValueError`` is raised before writing.

        Returns:
            ``a``'s shape with ``N`` columns in ``bfloat16``; the rows no expert owns are
                undefined.
        """
        return self._run(a, a_scale, b, b_scale, layout_metadata, out=out)

    def _grouped_call(
        self, a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor
    ) -> dict[str, object]:
        num_experts, n, _ = b.shape
        k = a.shape[-1]
        return {
            "scale_dtype": a_scale.dtype,
            "num_groups": num_experts,
            "m": math.prod(a.shape[:-1]),
            "n": n,
            "k": k,
        }
