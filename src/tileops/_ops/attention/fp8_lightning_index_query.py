from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.attention.call_spec import (
    FP8LightningIndexQueryCall,
    FP8LightningIndexQueryFwdInterface,
)
from tileops._kernels.attention.fp8_lightning_index_query import FP8LightningIndexQueryKernel
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["FP8LightningIndexQueryFwdOp"]


class FP8LightningIndexQueryFwdOp(Op):
    """The FP8 queries and folded head weights ``FP8LightningIndexerFwdOp`` scores with.

    DeepSeek-V4-Flash's indexer query preparation in one pass. Token ``s`` reads row
    ``s + seqlen_offsets`` of ``cos`` and ``sin`` ``[P, Rh]``. Each head row ``x`` of ``q``:

    - rotates pair ``i`` of its trailing ``2 * Rh`` columns, ``(x[2i], x[2i + 1])`` counted
      from the first of them, by column ``i`` of the token's rows ``c`` and ``s``: in float32,
      ``x[2i]`` becomes ``fma(x[2i], c, -(x[2i + 1] * s))`` and ``x[2i + 1]``
      ``fma(x[2i], s, x[2i + 1] * c)``, each rounded to bfloat16;
    - takes the Hadamard transform scaled by ``1 / sqrt(D)`` in float32, subnormals kept,
      rounded to bfloat16;
    - is fake-quantized per 32 columns: each value over the block scale
      ``2 ** ceil(log2(max(amax, 6 * 2 ** -126) * r))``, ``r`` the float32 nearest ``1 / 6``,
      rounds to the nearest e2m1 value, ties to even, and is multiplied back in bfloat16;
    - is quantized to e4m3 under the row scale ``2 ** ceil(log2(max(amax, 1e-4) * r'))`` of at
      least ``2 ** -126``, ``r'`` the float32 nearest ``1 / 448``.

    ``index_weights`` is ``weights`` times each row's scale in float32, which overflows or
    underflows where that product leaves float32's range. ``index_weights[s, h] *
    index_q[s, h]`` is the weight times the fake-quantized row while the row's FP4 block
    scales span at most 14 binades and none lies below ``2 ** -30``; past that, codes round in
    e4m3. A row holding an infinity or a NaN has no defined result. An int ``seqlen_offsets``
    outside ``[0, P - S]`` raises ``CheckError``; a tensor one inside it is the caller's
    obligation, and unchecked, a token whose row falls outside the tables reads its nearest
    row, row 0 or the last.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "fp8_lightning_index_query": FP8LightningIndexQueryKernel
    }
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
            seqlen_offsets: The table row of token 0: an int, or ``[1]`` int32.

        Returns:
            ``(index_q, index_weights)``: ``[S, H, D]`` float8_e4m3fn and ``[S, H]`` float32,
            the queries and weights ``FP8LightningIndexerFwdOp`` takes.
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
