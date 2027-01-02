from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.attention import (
    FP8LightningIndexQueryCall,
    FP8LightningIndexQueryFwdInterface,
)

__all__ = ["FP8LightningIndexQueryFwdOp"]


class FP8LightningIndexQueryFwdOp(Op):
    """Prepare the FP8 queries and folded head weights ``FP8LightningIndexerFwdOp`` scores with.

    Each head row of token ``s``, in float32:

    - rotates pairs ``(x[2i], x[2i + 1])`` of its trailing ``2 * Rh`` columns, with
      ``c = cos[s + seqlen_offsets, i]`` and ``t = sin[s + seqlen_offsets, i]``: ``x[2i]``
      becomes ``fma(x[2i], c, -(x[2i + 1] * t))`` and ``x[2i + 1]``
      ``fma(x[2i], t, x[2i + 1] * c)``, each rounded to bfloat16;
    - takes the Hadamard transform scaled by ``1 / sqrt(D)``, subnormals kept, rounded to
      bfloat16;
    - is fake-quantized per 32 columns: each value over the block scale
      $2^{\\lceil \\log_2(\\max(\\mathrm{amax}, 6 \\cdot 2^{-126}) \\cdot r) \\rceil}$, $r$ the
      float32 nearest $1/6$, rounds to the nearest e2m1 value, ties to even, and is
      multiplied back in bfloat16;
    - is quantized to e4m3 under the row scale
      $\\max(2^{\\lceil \\log_2(\\max(\\mathrm{amax}, 10^{-4}) \\cdot r') \\rceil}, 2^{-126})$,
      $r'$ the float32 nearest $1/448$.

    ``index_weights`` is ``weights`` times each row's scale in float32, which overflows or
    underflows where that product leaves float32's range.
    ``index_weights[s, h] * index_q[s, h]`` is the weight times the fake-quantized row while
    the row's block scales span at most 14 binades and none lies below ``2 ** -30``; past
    that, codes round in e4m3. A row holding an infinity or a NaN has no defined result.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "fp8_lightning_index_query": FP8LightningIndexQueryFwdInterface
    }

    def __init__(self, *, target: Target = None) -> None:
        """Build the op. Shapes and dtypes are taken from each call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seqlen_offsets: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize each head row of ``q`` and fold its scale into its weight.

        Args:
            q: ``[S, H, D]`` bfloat16, the indexer's projected queries.
            weights: ``[S, H]`` bfloat16 or float32, the head weights.
            cos: ``[P, Rh]`` float32.
            sin: ``[P, Rh]`` float32.
            seqlen_offsets: The table row of token 0: an int in ``[0, P - S]``, or ``[1]``
                int32. A tensor offset is unchecked, and a token whose row falls outside the
                tables reads row 0 or the last.

        Returns:
            index_q: ``[S, H, D]`` ``float8_e4m3fn`` queries ``FP8LightningIndexerFwdOp``
                takes.
            index_weights: ``[S, H]`` ``float32`` folded head weights
                ``FP8LightningIndexerFwdOp`` takes.

        Raises:
            CheckError: An int ``seqlen_offsets`` lies outside ``[0, P - S]``.
        """
        offsets_tensor = isinstance(seqlen_offsets, torch.Tensor)
        if offsets_tensor:
            seqlen_offsets = seqlen_offsets.contiguous()
        q, weights = q.contiguous(), weights.contiguous()
        cos, sin = cos.contiguous(), sin.contiguous()
        return self.kernel_for(
            "fp8_lightning_index_query",
            lambda: FP8LightningIndexQueryCall(
                heads=q.shape[1],
                head_dim=q.shape[2],
                rotary_half=cos.shape[1],
                weights_dtype=weights.dtype,
                offset_tensor=offsets_tensor,
                device=q.device,
            ),
        )(q, weights, cos, sin, seqlen_offsets)
