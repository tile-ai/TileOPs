"""Qwen3.8-27B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from tileops.models._components.hybrid_decoder import HybridDecoder
from tileops.models.qwen3_8.config import Qwen3_8Config
from tileops.models.qwen3_8.layers import SwiGLU
from tileops.models.qwen3_8.loader import load_mlp
from tileops.models.qwen3_8.ops import ModelOps

__all__ = ["Qwen3_8ForCausalLM"]


class Qwen3_8ForCausalLM(HybridDecoder):
    """Qwen3.8-27B text decoder: a hybrid decoder with a dense SwiGLU MLP in every layer."""

    config_type = Qwen3_8Config
    ops_type = ModelOps
    mlp_type = SwiGLU
    load_mlp = staticmethod(load_mlp)
