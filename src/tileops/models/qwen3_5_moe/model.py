"""Qwen3.6-35B-A3B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

import torch

from tileops.elementwise import AddFwdOp
from tileops.models._components.hybrid_decoder import HybridDecoder, HybridOps
from tileops.models._components.moe import MoE, load_moe
from tileops.models.qwen3_5_moe.config import Qwen3_5MoEConfig
from tileops.moe import FusedMoESharedExpertFwdOp

__all__ = ["ModelOps", "Qwen3_5MoEForCausalLM"]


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


class Qwen3_5MoEForCausalLM(HybridDecoder):
    """Qwen3.6-35B-A3B text decoder: a hybrid decoder with a sparse MoE block in every layer."""

    _config_type = Qwen3_5MoEConfig
    _ops_type = ModelOps
    _mlp_type = MoE

    @staticmethod
    def _load_mlp(mlp: MoE, t: dict[str, torch.Tensor]) -> None:
        """Pop the MoE block's tensors from its layer's ``t``, named relative to ``layers.<i>.``:
        HF's fused expert tensors ``mlp.experts.gate_up_proj`` and ``mlp.experts.down_proj``."""
        load_moe(mlp, {n.removeprefix("mlp."): t.pop(n) for n in list(t) if n.startswith("mlp.")})
