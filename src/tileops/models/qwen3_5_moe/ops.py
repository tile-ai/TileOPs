"""The TileOPs ops one Qwen3.6-35B-A3B model calls, built once and shared by its layers."""

from __future__ import annotations

from tileops.elementwise import AddFwdOp
from tileops.models._components.hybrid_decoder import HybridOps
from tileops.models.qwen3_5_moe.config import Qwen3_5MoEConfig
from tileops.moe import FusedMoESharedExpertFwdOp

__all__ = ["ModelOps"]


class ModelOps(HybridOps):
    """The hybrid decoder's ops and those of the sparse MoE block.

    ``moe`` takes the router's bfloat16 logits cast to float32, routes by softmax to the top
    ``num_experts_per_tok`` experts, renormalizes their weights, and runs the shared expert
    beside them.
    """

    def __init__(self, cfg: Qwen3_5MoEConfig) -> None:
        super().__init__(cfg)
        self.moe = FusedMoESharedExpertFwdOp(
            top_k=cfg.num_experts_per_tok, scoring_func="softmax", renormalize=True
        )
        self.add = AddFwdOp()
