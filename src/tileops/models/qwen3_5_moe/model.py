"""Qwen3.6-35B-A3B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from tileops.models._components.hybrid_decoder import HybridDecoder
from tileops.models._components.moe import MoE
from tileops.models.qwen3_5_moe.config import Qwen3_5MoEConfig
from tileops.models.qwen3_5_moe.loader import load_mlp
from tileops.models.qwen3_5_moe.ops import ModelOps

__all__ = ["Qwen3_5MoEForCausalLM"]


class Qwen3_5MoEForCausalLM(HybridDecoder):
    """Qwen3.6-35B-A3B text decoder: a hybrid decoder with a sparse MoE block in every layer."""

    _config_type = Qwen3_5MoEConfig
    _ops_type = ModelOps
    _mlp_type = MoE
    _load_mlp = staticmethod(load_mlp)
