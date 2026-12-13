"""Qwen3.6-35B-A3B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from typing import Any

import torch

from models.causal_lm import CausalLM
from models.components.gated_delta_net import GatedDeltaNet
from models.components.step import Step, rope_cos_sin
from models.hf_config import LINEAR_ATTENTION
from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_5_moe.layers import DecoderLayer
from models.qwen3_5_moe.loader import load_weights
from models.qwen3_5_moe.ops import ModelOps

__all__ = ["Qwen3_5MoeForCausalLM"]


class Qwen3_5MoeForCausalLM(CausalLM):
    """Qwen3.6-35B-A3B text decoder: embedding, decoder layers, final norm, LM head.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill).
    """

    config_type = Qwen3_5MoeConfig
    load_weights = staticmethod(load_weights)

    def __init__(self, config: Qwen3_5MoeConfig, **options: Any) -> None:
        super().__init__(config, **options)
        self.ops = ModelOps(config)
        self.gdn_states = GatedDeltaNet.states(
            config, config.layer_types.count(LINEAR_ATTENTION), self.device
        )
        self.layers = [
            DecoderLayer(config, i, self.max_seq_len, self.device, self.gdn_states)
            for i in range(config.num_hidden_layers)
        ]
        self.cos_sin = rope_cos_sin(config, self.max_seq_len, self.device)
        self.embed: torch.Tensor
        self.norm: torch.Tensor
        self.lm_head: torch.Tensor

    def reset(self) -> None:
        """Attention reads only the cache rows below ``cache_seqlens``, so the KV cache stays."""
        for states in self.gdn_states:
            states.zero_()
        super().reset()

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(start_pos, seqlen, self.cos_sin)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        ops = self.ops
        x = ops.embedding(ids[0], self.embed)
        residual = None
        for layer in self.layers:
            x, residual = layer(ops, x, residual, step)
        h, _ = ops.add_norm(x[-1:], residual[-1:], self.norm)
        return ops.gemm_f32(h, self.lm_head)
