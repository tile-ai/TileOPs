"""Qwen3.6-35B-A3B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from models.components.hybrid_decoder import HybridDecoder
from models.components.moe import MoE
from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_5_moe.loader import load_mlp
from models.qwen3_5_moe.ops import ModelOps

__all__ = ["Qwen3_5MoeForCausalLM"]


class Qwen3_5MoeForCausalLM(HybridDecoder):
    """Qwen3.6-35B-A3B text decoder: a hybrid decoder with a sparse MoE block in every layer."""

    config_type = Qwen3_5MoeConfig
    ops_type = ModelOps
    mlp_type = MoE
    load_mlp = staticmethod(load_mlp)
