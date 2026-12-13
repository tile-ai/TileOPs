"""The TileOPs ops one Qwen3.6-35B-A3B model calls, built once and shared by its layers."""

from __future__ import annotations

import torch

from models.components.gated_delta_net import GatedDeltaNetOps
from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from tileops.attention import GQAPagedFwdOp, PagedKVCacheWriteFwdOp
from tileops.elementwise import AddFwdOp, MulFwdOp, SigmoidFwdOp
from tileops.gemm import GEMMFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.moe import FusedMoESharedExpertFwdOp
from tileops.norm import FusedAddRMSNormFwdOp, FusedQKNormRoPEFwdOp, RMSNormFwdOp
from tileops.reduction import ArgmaxFwdOp

__all__ = ["ModelOps"]


class ModelOps(GatedDeltaNetOps):
    """One instance of every op the model calls; ops take their shapes from each call.

    Every RMSNorm of the decoder, the q/k norms included, scales by ``1 + w``; the Gated
    DeltaNet output norm scales by ``w``, over each value head of a token's row. ``moe`` takes
    the router's bfloat16 logits cast to float32, routes by softmax to the top
    ``num_experts_per_tok`` experts, renormalizes their weights, and runs the shared expert
    beside them.
    """

    def __init__(self, cfg: Qwen3_5MoeConfig) -> None:
        eps = cfg.rms_norm_eps
        super().__init__(eps, cfg.linear_value_head_dim, "silu")
        self.embedding = EmbeddingFwdOp()
        self.norm = RMSNormFwdOp((cfg.hidden_size,), eps, zero_centered=True)
        self.add_norm = FusedAddRMSNormFwdOp(eps, zero_centered=True)
        self.gemm_f32 = GEMMFwdOp(out_dtype=torch.float32)
        self.qk_norm_rope = FusedQKNormRoPEFwdOp(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            eps,
            "neox",
            zero_centered=True,
            mrope_section=cfg.mrope_section,
            mrope_interleaved=True,
        )
        self.kv_write = PagedKVCacheWriteFwdOp()
        self.attention = GQAPagedFwdOp(is_causal=True)
        self.moe = FusedMoESharedExpertFwdOp(
            top_k=cfg.num_experts_per_tok, scoring_func="softmax", renormalize=True
        )
        self.sigmoid = SigmoidFwdOp()
        self.mul = MulFwdOp()
        self.add = AddFwdOp()
        self.argmax = ArgmaxFwdOp(dim=-1)
