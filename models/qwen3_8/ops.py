"""The TileOPs ops one Qwen3.8-27B model calls, built once and shared by its layers."""

from __future__ import annotations

import torch

from models.components.gated_delta_net import GatedDeltaNetOps
from models.qwen3_8.config import Qwen3_8Config
from tileops.attention import GQAPagedFwdOp, PagedKVCacheWriteFwdOp
from tileops.elementwise import MulFwdOp, SigmoidFwdOp
from tileops.gemm import GEMMFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.norm import FusedAddRMSNormFwdOp, FusedQKNormRoPEFwdOp, RMSNormFwdOp
from tileops.reduction import ArgmaxFwdOp

__all__ = ["ModelOps"]


class ModelOps(GatedDeltaNetOps):
    """One instance of every op the model calls; ops take their shapes from each call.

    Every RMSNorm of the decoder, the q/k norms included, scales by ``1 + w``; the Gated
    DeltaNet output norm scales by ``w``, over each value head of a token's row.
    """

    def __init__(self, cfg: Qwen3_8Config) -> None:
        eps = cfg.rms_norm_eps
        super().__init__(eps, cfg.linear_value_head_dim, "silu")
        self.embedding = EmbeddingFwdOp()
        self.norm = RMSNormFwdOp((cfg.hidden_size,), eps, zero_centered=True)
        self.add_norm = FusedAddRMSNormFwdOp(eps, zero_centered=True)
        self.gemm_silu_and_mul = GEMMFwdOp(activation="silu_and_mul")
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
        self.sigmoid = SigmoidFwdOp()
        self.mul = MulFwdOp()
        self.argmax = ArgmaxFwdOp(dim=-1)
