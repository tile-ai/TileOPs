"""Qwen3.6-35B-A3B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_5_moe.layers import DecoderLayer
from models.qwen3_5_moe.loader import load_weights
from models.qwen3_5_moe.ops import ModelOps
from models.qwen3_8.model import Qwen3_8ForCausalLM

__all__ = ["Qwen3_5MoeForCausalLM"]


class Qwen3_5MoeForCausalLM(Qwen3_8ForCausalLM):
    """Qwen3.6-35B-A3B text decoder: Qwen3.8-27B's, with a sparse MoE block in every layer.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill).
    """

    config_type = Qwen3_5MoeConfig
    load_weights = staticmethod(load_weights)
    ops_type = ModelOps
    layer_type = DecoderLayer
