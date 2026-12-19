"""Unquantized ReLU indexer scores over per-query key windows."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.attention.call_spec import ReLUIndexScoresCall, ReLUIndexScoresFwdInterface
from tileops._kernels.attention.relu_index_scores import ReLUIndexScoresKernel
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["ReLUIndexScoresFwdOp"]


class ReLUIndexScoresFwdOp(Op):
    """Sum the rectified query-key dot products across query heads, in float32.

    Each query shares one key head and scores only its window ``[starts, ends)``.
    The inputs remain bfloat16, without quantization; dot products and the head sum
    accumulate in float32. ``head_weights`` scales each head's rectified product before the
    sum. Slots outside the window, including every slot of an empty
    or inverted window, are negative infinity. No scale, normalization or top-k is applied.
    Device-resident windows may change between CUDA graph replays at fixed tensor shapes.
    """

    contraction_dtype_from = "q"
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "relu_index_scores": ReLUIndexScoresKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "relu_index_scores": ReLUIndexScoresFwdInterface
    }

    def __init__(self, *, target: Target = None) -> None:
        """Build the indexer; shapes arrive with each call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        head_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score each query's visible keys.

        Args:
            q: Bfloat16 queries [B, S, H, D].
            k: Bfloat16 keys [B, N, D], shared by the H query heads.
            starts: Int32 first key positions [B, S], between 0 and N inclusive.
            ends: Int32 exclusive key ends [B, S], between 0 and N inclusive.
            head_weights: Optional float32 weight of each query head [B, S, H], of either sign.

        Returns:
            Float32 scores [B, S, N]; negative infinity outside each window.
        """
        q, k, starts, ends = (x.contiguous() for x in (q, k, starts, ends))
        if head_weights is not None:
            head_weights = head_weights.contiguous()
        kernel = self.kernel_for(
            "relu_index_scores",
            lambda: ReLUIndexScoresCall(
                device=q.device,
                batch=q.shape[0],
                queries=q.shape[1],
                heads=q.shape[2],
                dim=q.shape[3],
                keys=k.shape[1],
                weighted=head_weights is not None,
            ),
        )
        return kernel(q, k, starts, ends, head_weights)
