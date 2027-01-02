"""The TileOPs ops one GLM-5.3-Flash model calls, built once and shared by its layers."""

from __future__ import annotations

import torch

from tileops.attention import (
    DSADenseFwdOp,
    GatedPoolCompressFwdOp,
    GQAVarlenFwdOp,
    ReLUIndexScoresFwdOp,
    TopKSelectFwdOp,
)
from tileops.elementwise import GELUFwdOp, SigmoidFwdOp, SiLUAndMulFwdOp
from tileops.gemm import BMMFwdOp, GEMMFP8FwdOp, GEMMFwdOp
from tileops.indexing import EmbeddingFwdOp, MaskedScatterFwdOp
from tileops.linear_attention import KDAFwdOp
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops.models._components.side_streams import SideStreams
from tileops.models.glm5_next.config import Glm5NextConfig, Glm5NextVisionConfig
from tileops.moe import (
    ContiguousLayoutSpec,
    FusedTopKFwdOp,
    IndexedExpertDownFP8FwdOp,
    IndexedExpertGateUpFP8FwdOp,
    MoEGroupedGateUpFP8FwdOp,
    MoEGroupedGEMMFP8FwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
)
from tileops.norm import FusedAddRMSNormFwdOp, LayerNormFwdOp, RMSNormFwdOp, RMSNormGatedFwdOp
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.reduction import ArgmaxFwdOp, MeanFwdOp
from tileops.rope import RoPECosSinFwdOp
from tileops.sequence_modeling import (
    HyperConnectionPostFwdOp,
    HyperConnectionPostPreFwdOp,
    HyperConnectionPreFwdOp,
)

__all__ = ["ModelOps", "VisionOps"]


class ModelOps:
    """One instance of every op the model calls; ops take their shapes from each call.

    ``act_quant`` quantizes activations as transformers' FP8 linear layers do on SM90 with
    float32 block scales (DeepGEMM's ``per_token_cast_to_fp8``): per row and 128 columns, the
    scale is the group's absolute maximum, floored at 1e-4, over 448. The mHC post mix is
    doubled, and the attention scale is ``qk_head_dim ** -0.5`` of the expanded heads, whose
    query-key products the absorbed latent ones equal. ``side`` holds the ``side_streams``
    streams on ``device`` on which a call captured in a CUDA graph runs its independent work,
    each with a ``ModelOps`` of its own, which has no side streams.

    ``gemm``, ``gemm_fp8``, ``gated_norm`` and ``hc_post_pre`` launch their decode kernels
    with programmatic dependent launch (``pdl=True``): each lets the next kernel start early
    and waits for the kernel before it, so one starts early only after another of them. Every
    kernel GLM queues after one of them on the same stream waits for it or launches without
    PDL, so their results are unchanged. The GEMV ring of many rows and the MoE kernels
    measured slower with it, and launch without it.
    """

    def __init__(self, cfg: Glm5NextConfig, device: torch.device, side_streams: int = 3) -> None:
        eps = cfg.rms_norm_eps
        self.embedding = EmbeddingFwdOp()
        self.norms = {
            d: RMSNormFwdOp((d,), eps) for d in {cfg.hidden_size, cfg.q_lora_rank, cfg.kv_lora_rank}
        }
        self.add_norm = FusedAddRMSNormFwdOp(eps)
        self.gemm = GEMMFwdOp(pdl=True)
        self.gemm_f32 = GEMMFwdOp(out_dtype=torch.float32)
        quant_eps = 1e-4
        self.act_quant = FP8QuantPerTokenGroupFwdOp(128, eps=quant_eps, use_ue8m0=False)
        self.gemm_fp8 = GEMMFP8FwdOp(pdl=True)
        self.bmm = BMMFwdOp()
        self.conv = CausalConv1dFwdOp("silu")
        self.conv_update = CausalConv1dUpdateFwdOp("silu")
        # A verified call's token and its draft.
        self.conv_verify = CausalConv1dUpdateFwdOp("silu", max_query_len=2)
        self.kda = KDAFwdOp(
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=cfg.linear_lower_bound,
        )
        self.gated_norm = RMSNormGatedFwdOp(
            eps, cfg.linear_head_dim, norm_before_gate=True, activation="sigmoid", pdl=True
        )
        self.sigmoid = SigmoidFwdOp()
        # The indexer's key norm is transformers' nn.LayerNorm default of 1e-6.
        self.key_norm = LayerNormFwdOp((cfg.index_head_dim,), 1e-6)
        self.pool = GatedPoolCompressFwdOp(cfg.index_kpool)
        self.index_scores = ReLUIndexScoresFwdOp()
        self.index_topk = TopKSelectFwdOp(
            cfg.index_topk // cfg.index_kpool, fill_value=-1, pool_size=cfg.index_kpool
        )
        # For a prefill with short windows. The attention skips the 64-key blocks past a row's
        # last live entry and takes its blocks in pairs: a tail on a 128-entry boundary lets it
        # skip the fills, and in a pair of its own sums as it would after every entry. A decode
        # row gains nothing from it and keeps the appended tail.
        self.index_topk_prefill = TopKSelectFwdOp(
            cfg.index_topk // cfg.index_kpool,
            fill_value=-1,
            pool_size=cfg.index_kpool,
            tail_align=128,
        )
        self.attention = DSADenseFwdOp(
            dim_tail=0,
            stride_kv=1,
            q_start_index_s=0,
            sm_scale=cfg.qk_nope_head_dim**-0.5,
            is_causal=False,
        )
        hc = {
            "rms_eps": eps,
            "hc_pre_eps": cfg.hc_eps,
            "hc_sinkhorn_eps": cfg.hc_eps,
            "hc_post_mult_value": 2.0,
            "sinkhorn_repeat": cfg.hc_sinkhorn_iters,
        }
        self.hc_pre = HyperConnectionPreFwdOp(**hc)
        self.hc_post = HyperConnectionPostFwdOp()
        self.hc_post_pre = HyperConnectionPostPreFwdOp(**hc, norm_eps=eps, pdl=True)
        self.stream_mean = MeanFwdOp(dim=-2)
        self.route = FusedTopKFwdOp(
            cfg.num_experts_per_tok,
            scoring_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=cfg.routed_scaling_factor,
        )
        layout = ContiguousLayoutSpec.tight_physical_psum()
        self.permute = MoEPrePermuteWithScalesFwdOp(layout, cfg.n_routed_experts)
        self.expert_gemm = MoEGroupedGEMMFP8FwdOp(layout)
        # The routed gate/up projection, swiglu and act_quant in one kernel, for calls past
        # staged_gate_up_rows routed rows. Up to it the separate ops are faster on H200: 64 is
        # the row limit of the decode kernel that serves expert_gemm there.
        self.expert_gate_up = MoEGroupedGateUpFP8FwdOp(layout, cfg.swiglu_limit, quant_eps)
        self.staged_gate_up_rows = 64
        self.unpermute = MoEPostPermuteFwdOp(layout)
        # One token's experts, read by id: expert_gemm, swiglu and act_quant in one kernel, then
        # the down projection and the weighted sum.
        self.indexed_gate_up = IndexedExpertGateUpFP8FwdOp(cfg.swiglu_limit, quant_eps)
        self.indexed_down = IndexedExpertDownFP8FwdOp()
        self.swiglu = SiLUAndMulFwdOp(swiglu_limit=cfg.swiglu_limit)
        self.argmax = ArgmaxFwdOp(dim=-1)
        side_ops = [ModelOps(cfg, device, side_streams=0) for _ in range(side_streams)]
        self.side = SideStreams(device, side_ops)

    def norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """RMS-normalize the last axis of ``x``, scaled by ``weight``."""
        return self.norms[x.shape[-1]](x, weight)


class VisionOps:
    """One instance of every op the vision encoder and the placement of its tokens call.

    The attention of a frame's patches is bidirectional, scaled by ``head_dim ** -0.5``; RoPE
    rotates each query and key head in NeoX halves by per-patch angle tables. The merger's
    LayerNorm keeps ``torch.nn.LayerNorm``'s default epsilon of 1e-5 and its GELU is exact.
    """

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        eps = cfg.rms_norm_eps
        self.gemm = GEMMFwdOp()
        self.norm = RMSNormFwdOp((cfg.hidden_size,), eps)
        self.head_norm = RMSNormFwdOp((cfg.head_dim,), eps)
        self.add_norm = FusedAddRMSNormFwdOp(eps)
        self.rope = RoPECosSinFwdOp(inplace=True)
        self.attention = GQAVarlenFwdOp(sm_scale=cfg.head_dim**-0.5)
        self.swiglu = SiLUAndMulFwdOp(swiglu_limit=cfg.swiglu_limit)
        self.merger_norm = LayerNormFwdOp((cfg.out_hidden_size,), 1e-5)
        self.gelu = GELUFwdOp()
        self.scatter = MaskedScatterFwdOp()
