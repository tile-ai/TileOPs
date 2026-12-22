"""Qwen3.8-27B's MLP: the dense SwiGLU after each layer's token mixer."""

from __future__ import annotations

import torch

from tileops.models.qwen3_8.config import Qwen3_8Config
from tileops.models.qwen3_8.ops import ModelOps

__all__ = ["SwiGLU"]


class SwiGLU:
    """Dense SwiGLU MLP; ``gate_up_proj`` stacks HF's ``gate_proj`` rows, then ``up_proj``'s."""

    def __init__(self, cfg: Qwen3_8Config) -> None:
        self.gate_up_proj: torch.Tensor
        self.down_proj: torch.Tensor

    def __call__(self, ops: ModelOps, x: torch.Tensor) -> torch.Tensor:
        return ops.gemm(ops.gemm_silu_and_mul(x, self.gate_up_proj), self.down_proj)
