"""The TileOPs ops one Qwen3.8-27B model calls, built once and shared by its layers."""

from __future__ import annotations

from models.components.hybrid_decoder import HybridOps
from models.qwen3_8.config import Qwen3_8Config
from tileops.gemm import GEMMFwdOp

__all__ = ["ModelOps"]


class ModelOps(HybridOps):
    """The hybrid decoder's ops and the SwiGLU MLP's gate-up projection."""

    def __init__(self, cfg: Qwen3_8Config) -> None:
        super().__init__(cfg)
        self.gemm_silu_and_mul = GEMMFwdOp(activation="silu_and_mul")
