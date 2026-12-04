"""Public TileOPs operations shared by Flash-Next text components."""

import torch

from models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.attention import NSAVarlenFwdOp, TopKSelectFwdOp
from tileops.elementwise import (
    AbsFwdOp,
    AddFwdOp,
    ClampFwdOp,
    DivFwdOp,
    MulFwdOp,
    NegFwdOp,
    ReLUFwdOp,
    SigmoidFwdOp,
    SignFwdOp,
    SiLUFwdOp,
    SqrtFwdOp,
)
from tileops.gemm import GEMMFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.linear_attention import GDNFwdOp
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops.moe import FusedMoESharedExpertFwdOp
from tileops.norm import RMSNormFwdOp, RMSNormGatedFwdOp
from tileops.reduction import MeanFwdOp, SumFwdOp
from tileops.sequence_modeling import NGramHashFwdOp

__all__ = ["ModelOps"]


class ModelOps:
    """Public ops shared by the components; no kernel is chosen by model code."""

    def __init__(self, cfg: Qwen3_8FlashNextConfig):
        self.gemm = GEMMFwdOp()
        self.gemm_f32 = GEMMFwdOp(out_dtype=torch.float32)
        self.moe = FusedMoESharedExpertFwdOp(
            top_k=cfg.num_experts_per_tok,
            scoring_func="softmax",
            renormalize=cfg.norm_topk_prob,
        )
        self.add, self.mul, self.div = AddFwdOp(), MulFwdOp(), DivFwdOp()
        self.silu, self.sigmoid = SiLUFwdOp(), SigmoidFwdOp()
        self.relu, self.neg = ReLUFwdOp(), NegFwdOp()
        self.abs, self.clamp = AbsFwdOp(), ClampFwdOp()
        self.sqrt, self.sign = SqrtFwdOp(), SignFwdOp()
        self.sum_last = SumFwdOp(dim=-1, keepdim=True)
        self.sum_heads = SumFwdOp(dim=1)
        self.mean = MeanFwdOp(dim=1)
        self.pool = MeanFwdOp(dim=1, dtype=torch.float32)
        self.group_norm = RMSNormFwdOp(
            (cfg.hc_count * cfg.hidden_size,),
            cfg.rms_norm_eps,
            group_size=cfg.hidden_size,
            zero_centered=True,
        )
        self.head_norm = RMSNormFwdOp((cfg.head_dim,), cfg.rms_norm_eps, zero_centered=True)
        self.index_norm = RMSNormFwdOp(
            (cfg.indexer_head_dim,),
            cfg.rms_norm_eps,
            zero_centered=True,
        )
        self.topk = TopKSelectFwdOp(
            cfg.indexer_budget // cfg.indexer_compress_ratio,
            fill_value=-1,
        )
        self.attention = NSAVarlenFwdOp(block_size=cfg.indexer_compress_ratio)
        self.hash = NGramHashFwdOp(cfg.eos_token_id)
        self.embedding = EmbeddingFwdOp()
        # HF rounds the convolution before applying SiLU; keep these as separate ops.
        self.conv = CausalConv1dFwdOp(None, dilation=cfg.ngram_size)
        self.conv_update = CausalConv1dUpdateFwdOp(None, dilation=cfg.ngram_size)
        self.gdn_conv = CausalConv1dFwdOp("silu")
        self.gdn_conv_update = CausalConv1dUpdateFwdOp("silu")
        self.gdn = GDNFwdOp(
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_gate_in_kernel=True,
        )
        self.gated_norm = RMSNormGatedFwdOp(
            cfg.rms_norm_eps,
            cfg.linear_value_head_dim,
            norm_before_gate=True,
            activation="sigmoid",
        )

    def divide(self, x: torch.Tensor, value: float) -> torch.Tensor:
        """Scalar division without first rounding the scalar to bfloat16."""
        scalar = torch.tensor(float(value), dtype=torch.float32, device=x.device)
        return self.div(x.float(), scalar).to(x.dtype)

    def rotary(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """NeoX partial rotation with HF's two product-rounding boundaries.

        ``x`` is [T, H, D], tables [T, rotary_dim / 2] in x's dtype.
        """
        half = cos.shape[-1]
        c = torch.cat((cos, cos), dim=-1).unsqueeze(1)
        s = torch.cat((sin, sin), dim=-1).unsqueeze(1)
        rotated = torch.cat((self.neg(x[..., half : 2 * half]), x[..., :half]), dim=-1)
        leading = self.add(self.mul(x[..., : 2 * half], c), self.mul(rotated, s))
        return torch.cat((leading, x[..., 2 * half :]), dim=-1)
