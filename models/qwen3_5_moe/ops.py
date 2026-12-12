"""The TileOPs ops one Qwen3.6-35B-A3B model calls, built once and shared by its layers."""

from __future__ import annotations

from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_8 import ops as qwen3_8_ops
from tileops.elementwise import AddFwdOp
from tileops.moe import FusedMoESharedExpertFwdOp

__all__ = ["ModelOps"]


class ModelOps(qwen3_8_ops.ModelOps):
    """Qwen3.8-27B's ops and those of the sparse MoE block.

    ``moe`` takes the router's bfloat16 logits cast to float32, routes by softmax to the top
    ``num_experts_per_tok`` experts, renormalizes their weights, and runs the shared expert
    beside them.
    """

    def __init__(self, cfg: Qwen3_5MoeConfig) -> None:
        super().__init__(cfg)
        self.moe = FusedMoESharedExpertFwdOp(
            top_k=cfg.num_experts_per_tok, scoring_func="softmax", renormalize=True
        )
        self.add = AddFwdOp()
