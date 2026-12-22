"""The dense linear layer of FP8 checkpoints with 128x128 block scales."""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["FP8Linear"]


class FP8Linear:
    """A dense linear layer: FP8 e4m3 weight ``[N, K]`` and float32 128x128 block scales."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self.weight = weight
        self.scale = scale

    def __call__(
        self, ops: Any, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Return ``x @ weight^T`` in bfloat16, by ``ops.gemm_fp8``, for 2-D bfloat16 ``x``,
        which is quantized as ``ops.act_quant`` does, or for the codes and float32 scales of
        that quantization, which layers reading one input share."""
        q, s = ops.act_quant(x)[:2] if isinstance(x, torch.Tensor) else x
        return ops.gemm_fp8(q, self.weight, s, self.scale)

    def rows(self, start: int, stop: int) -> FP8Linear:
        """The layer of output rows ``[start, stop)``, viewing this one's weight and scales;
        ``start`` must open a 128-row scale block, as the loader's stacking ensures, so the
        view's scales are its own."""
        return FP8Linear(self.weight[start:stop], self.scale[start // 128 : -(-stop // 128)])
