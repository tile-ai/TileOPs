"""Qwen3.6-35B-A3B decoder layers: Gated DeltaNet or gated full attention, then a sparse MoE
block.

Every layer works on one request's tokens, ``[T, hidden]``, and keeps that request's decoding
state. Weights are filled by the loader in the layouts the ops read.
"""

from __future__ import annotations

import torch

from models.components.gated_attention import GatedAttention
from models.components.gated_delta_net import GatedDeltaNet
from models.components.moe import MoE
from models.components.step import Step
from models.hf_config import LINEAR_ATTENTION
from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_5_moe.ops import ModelOps

__all__ = ["DecoderLayer"]


class DecoderLayer:
    """Pre-norm residual block: token mixer, then ``mlp``, a :class:`MoE`.

    A call takes the previous layer's ``(out, residual)`` and returns its own; the layer's
    hidden state, HF's decoder-layer output, is ``out + residual``. The first layer takes
    ``residual=None`` and ``x`` the embeddings. A Gated DeltaNet layer takes its entries of
    ``gdn_states``, the tensors :meth:`GatedDeltaNet.states` returns.
    """

    def __init__(
        self,
        cfg: Qwen3_5MoeConfig,
        layer_id: int,
        max_seq_len: int,
        device: torch.device,
        gdn_states: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        self.layer_id = layer_id
        self.input_norm: torch.Tensor
        self.post_norm: torch.Tensor
        if cfg.layer_types[layer_id] == LINEAR_ATTENTION:
            rank = cfg.layer_types[:layer_id].count(LINEAR_ATTENTION)
            conv_state, state = gdn_states
            self.mixer: GatedDeltaNet | GatedAttention = GatedDeltaNet(
                cfg, device, conv_state[rank], state[rank]
            )
        else:
            self.mixer = GatedAttention(cfg, max_seq_len, device)
        self.mlp = MoE(cfg)

    def __call__(
        self, ops: ModelOps, x: torch.Tensor, residual: torch.Tensor | None, step: Step
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            h = ops.norm(x, self.input_norm)
        else:
            h, residual = ops.add_norm(x, residual, self.input_norm)
        h, residual = ops.add_norm(self.mixer(ops, h, step), residual, self.post_norm)
        return self.mlp(ops, h), residual
