"""Qwen3.8-27B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from models.causal_lm import CausalLM
from models.qwen3_8.config import LINEAR_ATTENTION, Qwen3_8Config
from models.qwen3_8.layers import DecoderLayer, GatedDeltaNet, Step
from models.qwen3_8.loader import load_weights
from models.qwen3_8.ops import ModelOps, rope_cos_sin

__all__ = ["Qwen3_8ForCausalLM"]


class Qwen3_8ForCausalLM(CausalLM):
    """Qwen3.8-27B text decoder: embedding, decoder layers, final norm, LM head.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill). ``ops_type``
    and ``layer_type`` build the ops and the decoder layers.
    """

    config_type = Qwen3_8Config
    load_weights = staticmethod(load_weights)
    ops_type: ClassVar[type[ModelOps]] = ModelOps
    layer_type: ClassVar[type[DecoderLayer]] = DecoderLayer

    def __init__(self, config: Qwen3_8Config, **options: Any) -> None:
        super().__init__(config, **options)
        self.ops = self.ops_type(config)
        self.gdn_states = GatedDeltaNet.states(
            config, config.layer_types.count(LINEAR_ATTENTION), self.device
        )
        self.layers = [
            self.layer_type(config, i, self.max_seq_len, self.device, self.gdn_states)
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
