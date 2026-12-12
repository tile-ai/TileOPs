"""Qwen3.6-35B-A3B decoder layers: Qwen3.8-27B's token mixers, then a sparse MoE block.

Every layer works on one request's tokens, ``[T, hidden]``, and keeps that request's decoding
state. Weights are filled by the loader in the layouts the ops read.
"""

from __future__ import annotations

import torch

from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_5_moe.ops import ModelOps
from models.qwen3_8 import layers as qwen3_8_layers
from models.qwen3_8.layers import Step
from models.qwen3_8_flash_next.layers import MoE

__all__ = ["DecoderLayer"]


class DecoderLayer(qwen3_8_layers.DecoderLayer):
    """Qwen3.8-27B's pre-norm residual block with ``mlp``, a :class:`MoE`, as its MLP.

    A call takes and returns ``(out, residual)`` as Qwen3.8-27B's layer does.
    """

    def __init__(
        self,
        cfg: Qwen3_5MoeConfig,
        layer_id: int,
        max_seq_len: int,
        device: torch.device,
        gdn_states: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        super().__init__(cfg, layer_id, max_seq_len, device, gdn_states)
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
