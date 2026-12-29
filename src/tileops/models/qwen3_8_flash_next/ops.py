"""Public TileOPs operations shared by Flash-Next text components."""

import torch

from tileops.attention import (
    BlockIndexPrepareFwdOp,
    NSAVarlenFwdOp,
    ReLUIndexScoresFwdOp,
    TopKSelectFwdOp,
)
from tileops.elementwise import (
    AbsFwdOp,
    AddFwdOp,
    ClampFwdOp,
    DivFwdOp,
    MulFwdOp,
    NegFwdOp,
    SigmoidFwdOp,
    SignFwdOp,
    SiLUFwdOp,
    SqrtFwdOp,
)
from tileops.gemm import GEMMFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops.models._components.gated_delta_net import GatedDeltaNetOps
from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.moe import FusedMoESharedExpertFwdOp, FusedTopKFwdOp
from tileops.norm import FusedQKNormRoPEFwdOp, RMSNormFwdOp
from tileops.reduction import ArgmaxFwdOp, MeanFwdOp, SumFwdOp
from tileops.sequence_modeling import (
    FusedGatedDeltaNetDecodeFwdOp,
    GatedResidualMixFwdOp,
    GatedResidualProjectionFwdOp,
    GatedStreamMeanFwdOp,
    IndexedAttentionDecodeFwdOp,
    IndexedMoEResidualFwdOp,
    MoEResidualMergeFwdOp,
    NGramHashFwdOp,
    ResidualStreamInjectFwdOp,
)

__all__ = ["ModelOps"]


class ModelOps(GatedDeltaNetOps):
    """Public ops shared by the components; no kernel is chosen by model code."""

    def __init__(self, cfg: Qwen3_8FlashNextConfig, *, fused_decode: bool = False):
        if fused_decode and cfg.output_gate_type != "sigmoid":
            raise ValueError("fused_decode requires output_gate_type='sigmoid'")
        super().__init__(
            cfg.rms_norm_eps, cfg.linear_value_head_dim, cfg.output_gate_type, state_v_first=False
        )
        self.fused_decode = fused_decode
        self.decode_mix = GatedResidualMixFwdOp(cfg.rms_norm_eps) if fused_decode else None
        self.decode_projection = GatedResidualProjectionFwdOp() if fused_decode else None
        self.decode_gdn = FusedGatedDeltaNetDecodeFwdOp(cfg.rms_norm_eps) if fused_decode else None
        self.decode_topk = (
            FusedTopKFwdOp(
                top_k=cfg.num_experts_per_tok,
                scoring_func="softmax",
                renormalize=cfg.norm_topk_prob,
            )
            if fused_decode
            else None
        )
        self.decode_attention = (
            IndexedAttentionDecodeFwdOp()
            if fused_decode
            and (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (24, 2, 256)
            and cfg.indexer_compress_ratio == 4
            and cfg.indexer_budget == 2048
            else None
        )
        self.decode_experts = IndexedMoEResidualFwdOp() if fused_decode else None
        self.decode_merge = MoEResidualMergeFwdOp() if fused_decode else None
        self.gemm_f32 = GEMMFwdOp(out_dtype=torch.float32)
        self.argmax = ArgmaxFwdOp(dim=-1)
        self.moe = FusedMoESharedExpertFwdOp(
            top_k=cfg.num_experts_per_tok,
            scoring_func="softmax",
            renormalize=cfg.norm_topk_prob,
        )
        self.add, self.mul, self.div = AddFwdOp(), MulFwdOp(), DivFwdOp()
        self.gated_inject = (
            ResidualStreamInjectFwdOp() if cfg.hc_count == 4 and cfg.hidden_size % 4 == 0 else None
        )
        self.silu, self.sigmoid = SiLUFwdOp(), SigmoidFwdOp()
        self.neg = NegFwdOp()
        self.abs, self.clamp = AbsFwdOp(), ClampFwdOp()
        self.sqrt, self.sign = SqrtFwdOp(), SignFwdOp()
        self.sum_last = SumFwdOp(dim=-1, keepdim=True)
        self.index_scores = ReLUIndexScoresFwdOp()
        self.indexer_prepare = BlockIndexPrepareFwdOp(cfg.rms_norm_eps)
        self.mean = MeanFwdOp(dim=1)
        self.gated_mean = (
            GatedStreamMeanFwdOp() if cfg.hc_count == 4 and cfg.hidden_size % 4 == 0 else None
        )
        self.pool = MeanFwdOp(dim=1, dtype=torch.float32)
        self.group_norm = RMSNormFwdOp(
            (cfg.hc_count * cfg.hidden_size,),
            cfg.rms_norm_eps,
            group_size=cfg.hidden_size,
            zero_centered=True,
        )
        self.qk_norm_rope = FusedQKNormRoPEFwdOp(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rms_norm_eps,
            "neox",
            zero_centered=True,
        )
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
        self.hash = NGramHashFwdOp(cfg.ple_eos_token_id)
        self.embedding = EmbeddingFwdOp()
        # HF rounds the convolution before applying SiLU; keep these as separate ops.
        self.conv = CausalConv1dFwdOp(None, dilation=cfg.ngram_size)
        self.conv_update = CausalConv1dUpdateFwdOp(None, dilation=cfg.ngram_size)

    def rotary(self, x: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
        """NeoX partial rotation with HF's two product-rounding boundaries.

        ``x`` is [T, H, D]; ``cos_sin`` is [T, rotary_dim], cosines then sines, which round to
        x's dtype first, as HF's tables do.
        """
        half = cos_sin.shape[-1] // 2
        cos, sin = cos_sin.to(x.dtype).split(half, dim=-1)
        c = torch.cat((cos, cos), dim=-1).unsqueeze(1)
        s = torch.cat((sin, sin), dim=-1).unsqueeze(1)
        rotated = torch.cat((self.neg(x[..., half : 2 * half]), x[..., :half]), dim=-1)
        leading = self.add(self.mul(x[..., : 2 * half], c), self.mul(rotated, s))
        return torch.cat((leading, x[..., 2 * half :]), dim=-1)
