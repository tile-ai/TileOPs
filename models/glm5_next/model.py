"""GLM-5.3-Flash causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

from typing import Any

import torch

from models.causal_lm import CausalLM
from models.glm5_next.config import Glm5NextConfig
from models.glm5_next.layers import DecoderLayer, Step
from models.glm5_next.loader import load_weights
from models.glm5_next.ops import ModelOps

__all__ = ["Glm5NextForCausalLM"]


class Glm5NextForCausalLM(CausalLM):
    """GLM-5.3-Flash text decoder: embedding, ``hc_mult`` streams through the decoder layers,
    their mean, final norm, LM head.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill). A decode phase
    is whether the step's token closes an indexer pool and whether any pool has closed. The
    MTP layer is not built.
    """

    config_type = Glm5NextConfig
    load_weights = staticmethod(load_weights)

    def __init__(self, config: Glm5NextConfig, **options: Any) -> None:
        super().__init__(config, **options)
        self.ops = ModelOps(config)
        self.layers = [
            DecoderLayer(config, i, self.max_seq_len, self.device)
            for i in range(config.num_hidden_layers)
        ]
        self.embed: torch.Tensor
        self.norm: torch.Tensor
        self.lm_head: torch.Tensor

    def reset(self) -> None:
        """Clear every layer's decoding state; the next call must start at position 0."""
        for layer in self.layers:
            layer.reset()
        super().reset()

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(start_pos, seqlen, self.config.index_kpool, self.device)

    def _phase(self, step: Step) -> tuple[bool, bool]:
        return step.closes(), step.has_pools()

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        ops = self.ops
        x = ops.embedding(ids[0], self.embed)
        h = x.unsqueeze(1).expand(-1, self.config.hc_mult, -1).contiguous()
        for layer in self.layers:
            h = layer(ops, h, step)
        x = ops.stream_mean(h[-1:])
        return ops.gemm_f32(ops.norm(x, self.norm), self.lm_head)
