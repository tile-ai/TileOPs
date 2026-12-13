"""Compile-boundary contract for the ops whose operator is generated from the manifest.

One case per op: a cold ``torch.compile(op, fullgraph=True)`` matches eager, the fake
reports what the op returns, and the traced graph holds nothing but the op's own operator.
A case builds its inputs from the op's own workload where there is one.
"""

import functools
from collections.abc import Callable
from math import inf
from typing import NamedTuple

import pytest
import torch

from tests.compile_contract import (
    assert_fake_matches_eager,
    assert_op_owns_graph_nodes,
    assert_same_result,
    register_compile_contract,
)
from tileops._ops.attention.block_index_prepare import BlockIndexPrepareFwdOp
from tileops._ops.attention.dsa import DSADenseFwdOp, DSAPagedFwdOp
from tileops._ops.attention.fp8_lightning_index_query import FP8LightningIndexQueryFwdOp
from tileops._ops.attention.fp8_lightning_indexer import FP8LightningIndexerFwdOp
from tileops._ops.attention.gated_pool_compress import GatedPoolCompressFwdOp
from tileops._ops.attention.gqa.bwd import GQADenseBwdOp
from tileops._ops.attention.gqa.dense import GQADenseFwdOp, GQADenseWithLSEFwdOp
from tileops._ops.attention.gqa.paged import GQAPagedFwdOp
from tileops._ops.attention.gqa.varlen import GQAVarlenFwdOp
from tileops._ops.attention.mha import (
    MHAPagedFwdOp,
)
from tileops._ops.attention.mla import (
    MLADenseBwdOp,
    MLADenseDecodeFwdOp,
    MLAVarlenBwdOp,
    MLAVarlenFwdOp,
)
from tileops._ops.attention.nsa import (
    NSACompressedVarlenFwdOp,
    NSATopKVarlenFwdOp,
    NSAVarlenFwdOp,
)
from tileops._ops.attention.relu_index_scores import ReLUIndexScoresFwdOp
from tileops._ops.attention.topk_select import TopKSelectFwdOp
from tileops._ops.fft import FFTC2CFwdOp
from tileops._ops.gemm.bmm import BMMFP8FwdOp, BMMFwdOp, BMMW8A16FwdOp
from tileops._ops.gemm.gemm import (
    GEMMFP8FwdOp,
    GEMMFwdOp,
    GEMMINT8W8A8FwdOp,
    GEMMW4A8FwdOp,
    GEMMW4A16FwdOp,
)
from tileops._ops.gemm.grouped_gemm import GroupedGEMMFwdOp
from tileops._ops.indexing import EmbeddingFwdOp, MaskedScatterFwdOp
from tileops._ops.linear_attention.deltanet.chunk import DeltaNetChunkBwdOp, DeltaNetChunkFwdOp
from tileops._ops.linear_attention.deltanet.fwd import DeltaNetFwdOp
from tileops._ops.linear_attention.deltanet.recurrent import DeltaNetRecurrentFwdOp
from tileops._ops.linear_attention.gdn import GDNFwdOp
from tileops._ops.linear_attention.gla.chunk import GLAChunkBwdOp, GLAChunkFwdOp
from tileops._ops.linear_attention.gla.fwd import GLAFwdOp
from tileops._ops.linear_attention.gla.recurrent import GLARecurrentFwdOp
from tileops._ops.linear_attention.kda import KDAFwdOp
from tileops._ops.mamba.causal_conv1d import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops._ops.mamba.selective_scan import SelectiveScanFwdOp
from tileops._ops.mamba.ssd_chunk_coupling import SSDChunkCouplingFwdOp
from tileops._ops.mamba.ssd_chunk_cumsum import SSDChunkCumsumFwdOp
from tileops._ops.mamba.ssd_chunk_scan import SSDChunkScanFwdOp
from tileops._ops.mamba.ssd_chunk_state import SSDChunkStateFwdOp
from tileops._ops.mamba.ssd_recurrent import SSDRecurrentFwdOp
from tileops._ops.mamba.ssd_state_passing import SSDStatePassingFwdOp
from tileops._ops.norm import (
    AdaLayerNormFwdOp,
    AdaLayerNormZeroFwdOp,
    BatchNormBwdOp,
    BatchNormFwdOp,
    FusedAddLayerNormFwdOp,
    FusedAddRMSNormFwdOp,
    FusedAddRMSNormPerTokenQuantFwdOp,
    GroupNormFwdOp,
    InstanceNormFwdOp,
    LayerNormFwdOp,
    RMSNormGatedFwdOp,
)
from tileops._ops.pool.mean_pooling import MeanPoolingFwdOp
from tileops._ops.quantization import (
    FP8QuantPerBlockFwdOp,
    INT4QuantPerGroupFwdOp,
    INT8DequantPerBlockFwdOp,
    INT8DequantPerChannelFwdOp,
    INT8DequantPerTensorFwdOp,
    INT8QuantPerChannelFwdOp,
    INT8QuantPerTensorFwdOp,
    INT8QuantPerTokenGroupFwdOp,
    SmoothQuantFwdOp,
)
from tileops._ops.quantization.fp4_quant import FP4QuantPerGroupFwdOp
from tileops._ops.quantization.fp8_quant import FP8QuantPerTokenGroupFwdOp
from tileops._ops.reduction import (
    AllFwdOp,
    AmaxFwdOp,
    AminFwdOp,
    AnyFwdOp,
    ArgmaxFwdOp,
    ArgminFwdOp,
    CountNonzeroFwdOp,
    CumprodFwdOp,
    CumsumFwdOp,
    LogSoftmaxFwdOp,
    LogSumExpFwdOp,
    MeanFwdOp,
    ProdFwdOp,
    SoftmaxFwdOp,
    StdFwdOp,
    SumFwdOp,
    VarFwdOp,
    VarMeanFwdOp,
    VectorNormFwdOp,
)
from tileops._ops.rope import (
    LongRoPEFwdOp,
    RoPECosSinFwdOp,
    RoPEFwdOp,
    RoPELlama31FwdOp,
    YaRNFwdOp,
)
from tileops._ops.sampling.chain_speculative_sampling import ChainSpeculativeSamplingFwdOp
from tileops._ops.sampling.min_p_mask import MinPMaskFwdOp
from tileops._ops.sampling.sampling_from_probs import SamplingFromProbsFwdOp
from tileops._ops.sampling.top_k_mask import TopKMaskFwdOp
from tileops._ops.sampling.top_k_top_p_mask import TopKTopPMaskFwdOp
from tileops._ops.sampling.top_p_mask import TopPMaskFwdOp
from tileops._ops.sequence_modeling.engram import EngramGateConvBwdOp, EngramGateConvFwdOp
from tileops._ops.sequence_modeling.engram_decode import EngramDecodeFwdOp
from tileops._ops.sequence_modeling.hyper_connection import (
    HyperConnectionHeadFwdOp,
    HyperConnectionPostFwdOp,
    HyperConnectionPostPreFwdOp,
    HyperConnectionPreFwdOp,
)
from tileops._ops.transform import HadamardTransformFwdOp
from workloads.attention.block_index_prepare import BlockIndexPrepareCall
from workloads.attention.dsa import DSADecodeWorkload, DSAPagedCall
from workloads.attention.fp8_lightning_index_query import FP8LightningIndexQueryWorkload
from workloads.attention.fp8_lightning_indexer import FP8LightningIndexerWorkload
from workloads.attention.gqa.bwd import GQABwdWorkload
from workloads.attention.gqa.dense import GQADenseDecodeWorkload, GQADenseWithLSECall
from workloads.attention.gqa.paged import GQAPagedFwdWorkload
from workloads.attention.gqa.varlen import GQAVarlenFwdWorkload
from workloads.attention.mha import MHADecodePagedWorkload
from workloads.attention.mla import (
    MLADecodeWorkload,
    MLADenseBwdWorkload,
    MLAVarlenBwdWorkload,
    MLAVarlenWorkload,
)
from workloads.attention.nsa import NSACompressedFwdWorkload, NSAFwdWorkload, NSATopKWorkload
from workloads.attention.relu_index_scores import ReLUIndexScoresWorkload
from workloads.device import run_device
from workloads.quantization.int8_dequant import (
    INT8DequantPerBlockWorkload,
    INT8DequantPerChannelWorkload,
    INT8DequantPerTensorWorkload,
)
from workloads.quantization.quantize import (
    FP8QuantPerBlockWorkload,
    INT4QuantPerGroupWorkload,
    INT8QuantPerBlockWorkload,
    INT8QuantPerChannelWorkload,
    INT8QuantPerTensorWorkload,
    SmoothQuantWorkload,
)
from workloads.workload_base import manifest_call


def _randn(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(*shape, dtype=dtype, device=run_device())


def _attention_cases():
    """The attention ops, each with the inputs it is built for."""
    _DTYPE = torch.float16
    _HEADS, _HEADS_KV, _DIM = 8, 2, 128

    def gqa_dense():
        case = GQADenseDecodeWorkload(2, _HEADS, _HEADS_KV, 256, _DIM, _DTYPE)
        return GQADenseFwdOp(), case.gen_inputs()

    def gqa_dense_with_lse():
        row = dict(B=1, S_q=256, S_kv=256, H=_HEADS, H_kv=_HEADS_KV, D=_DIM, is_causal=True)
        call = manifest_call("GQADenseWithLSEFwdOp", {"T": "float16"}, **row)
        return GQADenseWithLSEFwdOp(is_causal=True), GQADenseWithLSECall(call).gen_inputs()

    def gqa_bwd():
        case = GQABwdWorkload(1, _HEADS, _HEADS_KV, 256, _DIM, True, _DTYPE)
        op = GQADenseBwdOp(is_causal=True)
        return op, case.gen_inputs()

    def gqa_varlen():
        lens = [128, 128]
        case = GQAVarlenFwdWorkload(2, lens, lens, _HEADS, _HEADS_KV, _DIM, True, -1, -1, _DTYPE)
        op = GQAVarlenFwdOp()
        return op, case.gen_inputs()

    def gqa_paged_decode():
        case = GQAPagedFwdWorkload(_HEADS, _HEADS_KV, _DIM, [1, 1], [256, 200], 64, 4, 8, _DTYPE)
        return GQAPagedFwdOp(), case.gen_inputs()

    def mha_decode_paged():
        case = MHADecodePagedWorkload(1, _HEADS, 1, 256, _DIM, 128, False, _DTYPE)
        op = MHAPagedFwdOp(page_size=128, is_causal=False)
        return op, case.gen_inputs()

    def mla_decode():
        case = MLADecodeWorkload(1, 64, 1, 256, _DIM, 64, _DTYPE)
        op = MLADenseDecodeFwdOp()
        return op, case.gen_inputs()

    def mla_varlen():
        case = MLAVarlenWorkload([128, 128], _HEADS, _DIM, 64, _DIM, _DTYPE)
        return MLAVarlenFwdOp(), case.gen_inputs()

    def mla_dense_bwd():
        case = MLADenseBwdWorkload(1, 256, 256, _HEADS, 192, _DIM, _DTYPE)
        return MLADenseBwdOp(), case.gen_inputs()

    def mla_varlen_bwd():
        case = MLAVarlenBwdWorkload([128, 128], [128, 128], _HEADS, 192, _DIM, _DTYPE)
        return MLAVarlenBwdOp(), case.gen_inputs()

    def nsa_fwd():
        case = NSAFwdWorkload(1, 16, 512, 64, True, 0.1, 32, 16, 1, _DTYPE)
        op = NSAVarlenFwdOp(is_causal=True, sm_scale=0.1, block_size=32)
        return op, case.gen_inputs()

    def nsa_compressed_fwd():
        case = NSACompressedFwdWorkload(1, 512, 32, _DIM, _DIM, 16, 0.088, 32, _DTYPE)
        op = NSACompressedVarlenFwdOp(sm_scale=0.088, block_size=32)
        return op, case.gen_inputs()

    def nsa_topk():
        case = NSATopKWorkload(1, 512, 32, _DIM, 16, 1.0, 16, 32, _DTYPE)
        op = NSATopKVarlenFwdOp(sm_scale=1.0, selected_block_num=16, block_size=32)
        return op, case.gen_inputs()

    def dsa_decode():
        batch, heads, seq_len, seq_len_kv, dim, tail, topk = 1, 64, 64, 128, 512, 64, 128
        case = DSADecodeWorkload(batch, heads, seq_len, seq_len_kv, dim, tail, topk, 1, 1, seq_len)
        op = DSADenseFwdOp(tail, 1, q_start_index_s=seq_len)
        return op, case.gen_inputs()

    def dsa_paged():
        call = manifest_call(
            "DSAPagedFwdOp",
            {"KV": "uint8"},
            DK=576,
            S_q=1,
            H=64,
            K=128,
            NP=8,
            PS=64,
            W=2,
            cache_lens="repeat(128, 2)",
        )
        return DSAPagedFwdOp(), DSAPagedCall(call).gen_inputs()[:5]

    def fp8_lightning_indexer():
        case = FP8LightningIndexerWorkload(1, 2048, 8, 64, 4096, 1)
        return FP8LightningIndexerFwdOp(), case.gen_inputs()

    def block_index_prepare():
        call = manifest_call(
            "BlockIndexPrepareFwdOp",
            {"W": "float32"},
            B=1,
            H=4,
            D=128,
            C=4,
            N=1032,
            P=4128,
            R=64,
            position=511,
        )
        return BlockIndexPrepareFwdOp(), BlockIndexPrepareCall(call).gen_inputs()

    def relu_index_scores():
        return ReLUIndexScoresFwdOp(), ReLUIndexScoresWorkload(1, 3, 4, 128, 67).gen_inputs()

    def fp8_lightning_index_query():
        case = FP8LightningIndexQueryWorkload(4, 8, 128, 32, 16, 3, True)
        return FP8LightningIndexQueryFwdOp(), case.gen_inputs()

    def topk_select():
        score = torch.randn(1, 256, 512, 1, dtype=torch.float32, device=run_device())
        starts = torch.zeros(1, 256, dtype=torch.int32, device=run_device())
        ends = torch.full((1, 256), 512, dtype=torch.int32, device=run_device())
        return TopKSelectFwdOp(top_k=64), (score, starts, ends)

    def gated_pool_compress():
        kv = torch.randn(33, 256, dtype=torch.float32, device=run_device())
        score = torch.randn(33, 256, dtype=torch.float32, device=run_device())
        ape = torch.randn(4, 256, dtype=torch.float32, device=run_device())
        kv_state = torch.randn(4, 8, 256, dtype=torch.float32, device=run_device())
        score_state = torch.randn(4, 8, 256, dtype=torch.float32, device=run_device())
        cu_seqlens = torch.tensor([0, 1, 33], dtype=torch.int32, device=run_device())
        start_pos = torch.tensor([11, 0], dtype=torch.int32, device=run_device())
        state_slots = torch.tensor([2, 0], dtype=torch.int32, device=run_device())
        return GatedPoolCompressFwdOp(4, True), (
            kv,
            score,
            ape,
            kv_state,
            score_state,
            cu_seqlens,
            start_pos,
            state_slots,
        )

    return (
        ("gqa-dense", GQADenseFwdOp, gqa_dense),
        # Only the SM90 kernel serves it.
        ("gqa-dense-with-lse", GQADenseWithLSEFwdOp, gqa_dense_with_lse, True, (pytest.mark.sm90,)),
        ("gqa-bwd", GQADenseBwdOp, gqa_bwd),
        ("gqa-varlen", GQAVarlenFwdOp, gqa_varlen),
        ("gqa-paged-decode", GQAPagedFwdOp, gqa_paged_decode),
        ("mha-decode-paged", MHAPagedFwdOp, mha_decode_paged),
        ("mla-decode", MLADenseDecodeFwdOp, mla_decode),
        ("mla-varlen", MLAVarlenFwdOp, mla_varlen),
        # dQ lands through float32 atomic adds, whose order differs from run to run. Only the
        # SM90 kernels serve them.
        ("mla-dense-bwd", MLADenseBwdOp, mla_dense_bwd, False, (pytest.mark.sm90,)),
        ("mla-varlen-bwd", MLAVarlenBwdOp, mla_varlen_bwd, False, (pytest.mark.sm90,)),
        ("nsa-fwd", NSAVarlenFwdOp, nsa_fwd),
        ("nsa-cmp-fwd", NSACompressedVarlenFwdOp, nsa_compressed_fwd),
        ("nsa-topk", NSATopKVarlenFwdOp, nsa_topk),
        ("dsa-decode", DSADenseFwdOp, dsa_decode),
        ("dsa-paged", DSAPagedFwdOp, dsa_paged),
        ("fp8-lightning-indexer", FP8LightningIndexerFwdOp, fp8_lightning_indexer),
        ("block-index-prepare", BlockIndexPrepareFwdOp, block_index_prepare),
        ("relu-index-scores", ReLUIndexScoresFwdOp, relu_index_scores),
        ("fp8-lightning-index-query", FP8LightningIndexQueryFwdOp, fp8_lightning_index_query),
        # Picks the same set every time, but the atomic increments that claim the slots
        # decide which index lands where.
        ("topk-selector", TopKSelectFwdOp, topk_select, False),
        # Entries are defined at the closing tokens only; the rest of the tensor is unwritten.
        ("gated-pool-compress", GatedPoolCompressFwdOp, gated_pool_compress, False),
    )


def _gemm_cases():
    """The gemm ops, each with the inputs it is built for."""
    _DTYPE = torch.float16
    _M, _N, _K = 128, 256, 256

    _x = functools.partial(_randn, dtype=_DTYPE)

    def gemm():
        return GEMMFwdOp(), (_x(_M, _K), _x(_N, _K))

    def gemm_fp8():
        fp8 = dict(dtype=torch.float8_e4m3fn)
        f32 = dict(dtype=torch.float32)
        return GEMMFP8FwdOp(), (
            _x(_M, _K).to(**fp8),
            _x(_N, _K).to(**fp8),
            _x(1, 1, **f32).abs(),
            _x(1, 1, **f32).abs(),
            None,
        )

    def gemm_int8_w8a8():
        i8 = dict(dtype=torch.int8, device=run_device())
        f32 = dict(dtype=torch.float32)
        return GEMMINT8W8A8FwdOp(), (
            torch.randint(-127, 128, (_M, _K), **i8),
            torch.randint(-127, 128, (_N, _K), **i8),
            _x(_M, 1, **f32).abs(),
            _x(1, _N, **f32).abs(),
            None,
        )

    def gemm_w4a16():
        group = 128
        return GEMMW4A16FwdOp(), (
            _x(_M, _K),
            torch.randint(0, 255, (_N, _K // 2), dtype=torch.uint8, device=run_device()),
            _x(_N, _K // group).abs(),  # the scale follows the activation dtype
            torch.randint(0, 15, (_N, _K // group), dtype=torch.uint8, device=run_device()),
        )

    def gemm_w4a8():
        group = 128
        fp8 = dict(dtype=torch.float8_e4m3fn)
        f32 = dict(dtype=torch.float32)
        return GEMMW4A8FwdOp(), (
            _x(_M, _K).to(**fp8),
            # Any byte pattern is a valid prepacked weight.
            torch.randint(0, 255, (_N, _K // 2), dtype=torch.uint8, device=run_device()),
            _x(_N, _K // group).abs().to(**fp8),
            _x(_N, **f32).abs(),
            _x(_M, **f32).abs(),
        )

    def grouped_gemm():
        groups, rows = 2, 128
        sizes = torch.full((groups,), rows, dtype=torch.int32, device=run_device())
        offsets = torch.tensor([0, rows], dtype=torch.int32, device=run_device())
        return GroupedGEMMFwdOp(), (
            _x(groups * rows, _K),
            _x(groups, _N, _K),
            sizes,
            offsets,
        )

    def bmm():
        batch = 2
        return BMMFwdOp(), (_x(batch, _M, _K), _x(batch, _K, _N))

    def bmm_fp8():
        batch = 2
        fp8 = dict(dtype=torch.float8_e4m3fn)
        scale = torch.tensor(1.0, dtype=torch.float32, device=run_device())
        return BMMFP8FwdOp(out_dtype=torch.float16, trans_b=False), (
            _x(batch, _M, _K).to(**fp8),
            _x(batch, _K, _N).to(**fp8),
            scale,
            scale.clone(),
        )

    def bmm_w8a16():
        batch = 2
        exponent = torch.randint(-12, -8, (batch, _N // 128, _K // 128), device=run_device())
        return BMMW8A16FwdOp(), (
            _x(batch, _M, _K, dtype=torch.bfloat16),
            _x(batch, _N, _K).to(torch.float8_e4m3fn),
            torch.exp2(exponent.float()),
        )

    return (
        ("gemm", GEMMFwdOp, gemm),
        ("gemm-fp8", GEMMFP8FwdOp, gemm_fp8),
        ("gemm-int8-w8a8", GEMMINT8W8A8FwdOp, gemm_int8_w8a8),
        ("gemm-w4a16", GEMMW4A16FwdOp, gemm_w4a16),
        # Only the SM90 kernels serve it.
        ("gemm-w4a8", GEMMW4A8FwdOp, gemm_w4a8, True, (pytest.mark.sm90,)),
        ("grouped-gemm", GroupedGEMMFwdOp, grouped_gemm),
        ("bmm", BMMFwdOp, bmm),
        ("bmm-fp8", BMMFP8FwdOp, bmm_fp8),
        ("bmm-w8a16", BMMW8A16FwdOp, bmm_w8a16),
    )


def _mamba_cases():
    """The mamba ops, each with the inputs it is built for."""
    _DTYPE = torch.float16
    _B, _H, _P, _N, _G = 1, 8, 64, 128, 1
    _Q, _NC = 256, 2
    _S = _Q * _NC

    _x = functools.partial(_randn, dtype=_DTYPE)

    f32 = dict(dtype=torch.float32)

    def ssd_chunk_cumsum():
        op = SSDChunkCumsumFwdOp(chunk_size=_Q, out_dtype=_DTYPE, dt_softplus=True)
        return op, (_x(_B, _S, _H, **f32), -_x(_H, **f32).abs(), None)

    def ssd_chunk_coupling():
        op = SSDChunkCouplingFwdOp(_Q)
        return op, (_x(_B, _S, _G, _N), _x(_B, _S, _G, _N))

    def ssd_chunk_state():
        return SSDChunkStateFwdOp(), (
            _x(_B, _S, _H, _P),
            _x(_B, _S, _G, _N),
            _x(_B, _H, _NC, _Q),
            _x(_B, _H, _NC, _Q, **f32),
            None,
        )

    def ssd_state_passing():
        return SSDStatePassingFwdOp(), (
            _x(_B, _NC, _H, _P * _N),
            _x(_B, _H, _NC, **f32),
            None,
        )

    def ssd_chunk_scan():
        return SSDChunkScanFwdOp(), (
            _x(_B, _S, _H, _P),
            _x(_B, _NC, _G, _Q, _Q),
            _x(_B, _H, _NC, _Q, **f32),
            _x(_B, _S, _G, _N),
            _x(_B, _NC, _H, _P, _N, **f32),
            _x(_B, _H, _NC, _Q),
        )

    def ssd_decode():
        return SSDRecurrentFwdOp(), (
            -_x(_H, _P, _N, **f32).abs(),
            _x(_B, _H, _P, **f32),
            _x(_B, _H, _P),
            _x(_B, _G, _N),
            _x(_B, _G, _N),
            _x(_B, _H, _P, _N, **f32),
        )

    def causal_conv1d():
        cu_seqlens = torch.tensor([0, 5, 64], dtype=torch.int32, device=run_device())
        flags = torch.tensor([True, False], device=run_device())
        return CausalConv1dFwdOp(), (
            _x(64, 256),
            _x(256, 4),
            _x(2, 256, 3),
            cu_seqlens,
            _x(256),
            flags,
        )

    def causal_conv1d_update():
        return CausalConv1dUpdateFwdOp(), (_x(3, 256), _x(256, 4), _x(3, 256, 3), _x(256))

    def selective_scan():
        return SelectiveScanFwdOp(), (
            _x(1, 16, 64),
            0.1 * _x(1, 16, 64),
            -_x(16, 16, **f32).abs(),
            _x(1, 1, 16, 64),
            _x(1, 1, 16, 64),
            _x(16, **f32),
            _x(1, 16, 64),
            _x(16, **f32),
            None,
            None,
        )

    return (
        ("causal-conv1d", CausalConv1dFwdOp, causal_conv1d),
        ("causal-conv1d-update", CausalConv1dUpdateFwdOp, causal_conv1d_update),
        ("selective-scan", SelectiveScanFwdOp, selective_scan),
        ("da-cumsum", SSDChunkCumsumFwdOp, ssd_chunk_cumsum),
        ("cb-producer", SSDChunkCouplingFwdOp, ssd_chunk_coupling),
        ("ssd-chunk-state", SSDChunkStateFwdOp, ssd_chunk_state),
        ("ssd-state-passing", SSDStatePassingFwdOp, ssd_state_passing),
        ("ssd-chunk-scan", SSDChunkScanFwdOp, ssd_chunk_scan),
        ("ssd-decode", SSDRecurrentFwdOp, ssd_decode),
    )


def _linear_attention_cases():
    """The linear attention ops, each with the inputs it is built for."""
    _DTYPE = torch.bfloat16
    _B, _H, _S, _D = 1, 4, 256, 64
    _CHUNK = 64
    _SCALE = _D**-0.5

    _x = functools.partial(_randn, dtype=_DTYPE)

    chunks = _S // _CHUNK + 1

    def gla_chunk_fwd():
        op = GLAChunkFwdOp(chunk_size=_CHUNK, scale=_SCALE)
        # ``g`` is a log-space decay, so it must be non-positive.
        return op, (
            _x(_B, _S, _H, _D),
            _x(_B, _S, _H, _D),
            _x(_B, _S, _H, _D),
            -_x(_B, _S, _H, _D).abs(),
            None,
        )

    def gla_chunk_bwd():
        op = GLAChunkBwdOp(chunk_size=_CHUNK, scale=_SCALE)
        return op, (
            _x(_B, _S, _H, _D),
            _x(_B, _H, _D, _D, dtype=torch.float32),
            _x(_B, _S, _H, _D),
            _x(_B, _S, _H, _D),
            _x(_B, _S, _H, _D),
            -_x(_B, _S, _H, _D).abs(),
            _x(_B, chunks, _H, _D, _D, dtype=torch.float32),
        )

    def gla_decode():
        op = GLARecurrentFwdOp(scale=_SCALE)
        return op, (
            _x(_B, _H, _D),
            _x(_B, _H, _D),
            _x(_B, _H, _D),
            -_x(_B, _H, _D).abs(),
            _x(_B, _H, _D, _D),
        )

    def deltanet_chunk_fwd():
        # The delta rule is a recurrence over S steps; unit-variance operands overflow it
        # into NaN, which compares unequal to itself. Scale as ``DeltaNetChunkwiseWorkload`` does.
        op = DeltaNetChunkFwdOp(chunk_size=_CHUNK)
        return op, (
            _x(_B, _H, _S, _D) * 0.1,
            _x(_B, _H, _S, _D) * 0.1,
            _x(_B, _H, _S, _D) * 0.1,
            _x(_B, _H, _S).sigmoid() * 0.5,
        )

    def deltanet_chunk_bwd():
        op = DeltaNetChunkBwdOp(chunk_size=_CHUNK)
        return op, (
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S).sigmoid(),
            _x(_B, _H, chunks, _D, _D, dtype=torch.float32),
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S, _D),
            _x(_B, _H, _S, _D),
        )

    def deltanet_decode():
        return DeltaNetRecurrentFwdOp(), (
            _x(_B, _H, _D),
            _x(_B, _H, _D),
            _x(_B, _H, _D),
            _x(_B, _H).sigmoid(),
            _x(_B, _H, _D, _D),
        )

    def gla():
        return GLAFwdOp(scale=_SCALE), (
            _x(_B, _S, _H, _D) * 0.1,
            _x(_B, _S, _H, _D) * 0.1,
            _x(_B, _S, _H, _D) * 0.1,
            -_x(_B, _S, _H, _D).abs() * 0.1,
        )

    def deltanet():
        k = torch.nn.functional.normalize(_x(_B, _S, _H, _D, dtype=torch.float32), dim=-1)
        return DeltaNetFwdOp(), (
            _x(_B, _S, _H, _D) * 0.1,
            k.to(_DTYPE),
            _x(_B, _S, _H, _D) * 0.1,
            _x(_B, _S, _H).sigmoid() * 0.5,
        )

    def gdn():
        # A 128-wide head, which both the in-tree prefill and decode kernels serve.
        k = torch.nn.functional.normalize(_x(_B, _S, _H, 128, dtype=torch.float32), dim=-1)
        return GDNFwdOp(), (
            _x(_B, _S, _H, 128) * 0.1,
            k.to(_DTYPE),
            _x(_B, _S, _H, 128) * 0.1,
            -_x(_B, _S, _H).abs() * 0.1,
            _x(_B, _S, _H).sigmoid(),
        )

    def kda():
        # A 128-wide square state with a precomputed gate, which the in-tree prefill serves.
        k = torch.nn.functional.normalize(_x(_B, _S, _H, 128, dtype=torch.float32), dim=-1)
        return KDAFwdOp(), (
            _x(_B, _S, _H, 128) * 0.1,
            k.to(_DTYPE),
            _x(_B, _S, _H, 128) * 0.1,
            -_x(_B, _S, _H, 128).abs() * 0.1,
            _x(_B, _S, _H).sigmoid(),
        )

    return (
        ("gla-chunk-fwd", GLAChunkFwdOp, gla_chunk_fwd),
        ("gla-chunk-bwd", GLAChunkBwdOp, gla_chunk_bwd),
        ("gla-decode", GLARecurrentFwdOp, gla_decode),
        ("deltanet-chunk-fwd", DeltaNetChunkFwdOp, deltanet_chunk_fwd),
        ("deltanet-chunk-bwd", DeltaNetChunkBwdOp, deltanet_chunk_bwd),
        ("deltanet-decode", DeltaNetRecurrentFwdOp, deltanet_decode),
        ("gla", GLAFwdOp, gla),
        ("deltanet", DeltaNetFwdOp, deltanet),
        ("gdn", GDNFwdOp, gdn),
        ("kda", KDAFwdOp, kda),
    )


def _other_cases():
    """The FFT, Hadamard, indexing, quantization and pooling ops, each with its inputs."""

    def fft_c2c():
        x = torch.randn(2, 64, dtype=torch.complex64, device=run_device())
        return FFTC2CFwdOp(), (x,)

    def hadamard_transform():
        x = torch.randn(2, 128, dtype=torch.bfloat16, device=run_device())
        return HadamardTransformFwdOp(), (x,)

    def embedding():
        weight = torch.randn(100, 64, dtype=torch.bfloat16, device=run_device())
        index = torch.randint(0, 100, (3, 5), device=run_device())
        return EmbeddingFwdOp(), (index, weight)

    def masked_scatter():
        x = torch.randn(6, 64, dtype=torch.bfloat16, device=run_device())
        mask = torch.rand(6, 1, device=run_device()) < 0.5
        source = torch.randn(6, 64, dtype=torch.bfloat16, device=run_device())
        return MaskedScatterFwdOp(), (x, mask, source)

    def fp8_quant():
        x = torch.randn(64, 256, dtype=torch.float16, device=run_device())
        return FP8QuantPerTokenGroupFwdOp(128), (x,)

    def fp8_quant_ue8m0_inplace():
        x = torch.randn(64, 448, dtype=torch.bfloat16, device=run_device())
        return FP8QuantPerTokenGroupFwdOp(64, 1e-4, use_ue8m0=True, inplace=True), (x,)

    def fp4_quant():
        x = torch.randn(4, 64, 128, dtype=torch.bfloat16, device=run_device())
        return FP4QuantPerGroupFwdOp(), (x,)

    def fp4_quant_inplace():
        x = torch.randn(4, 64, 128, dtype=torch.bfloat16, device=run_device())
        return FP4QuantPerGroupFwdOp(inplace=True), (x,)

    def fp8_quant_per_block():
        return FP8QuantPerBlockFwdOp(), FP8QuantPerBlockWorkload(
            200, 392, torch.bfloat16
        ).gen_inputs()

    def int8_dequant_per_channel():
        case = INT8DequantPerChannelWorkload(64, 64, torch.bfloat16)
        return INT8DequantPerChannelFwdOp(torch.bfloat16), case.gen_inputs()

    def int8_dequant_per_block():
        case = INT8DequantPerBlockWorkload(64, 64, torch.bfloat16)
        return INT8DequantPerBlockFwdOp(torch.bfloat16), case.gen_inputs()

    def int8_dequant_per_tensor():
        case = INT8DequantPerTensorWorkload(64, 64, torch.bfloat16)
        return INT8DequantPerTensorFwdOp(torch.bfloat16), case.gen_inputs()

    def int8_quant_per_block():
        return INT8QuantPerTokenGroupFwdOp(), INT8QuantPerBlockWorkload(
            64, 256, torch.bfloat16
        ).gen_inputs()

    def int8_quant_per_channel():
        return INT8QuantPerChannelFwdOp(), INT8QuantPerChannelWorkload(
            64, 64, torch.bfloat16
        ).gen_inputs()

    def int8_quant_per_tensor():
        return INT8QuantPerTensorFwdOp(), INT8QuantPerTensorWorkload(
            64, 64, torch.bfloat16
        ).gen_inputs()

    def int4_quant_per_group():
        return INT4QuantPerGroupFwdOp(), INT4QuantPerGroupWorkload(
            64, 256, torch.float16
        ).gen_inputs()

    def smooth_quant():
        return SmoothQuantFwdOp(), SmoothQuantWorkload(64, 64, torch.bfloat16).gen_inputs()

    def mean_pooling():
        x = torch.randn(1, 64, 2, 64, dtype=torch.float16, device=run_device())
        return MeanPoolingFwdOp(32, torch.float32), (x,)

    return (
        ("fft-c2c", FFTC2CFwdOp, fft_c2c),
        ("hadamard-transform", HadamardTransformFwdOp, hadamard_transform),
        ("embedding", EmbeddingFwdOp, embedding),
        ("masked-scatter", MaskedScatterFwdOp, masked_scatter),
        ("fp8-quant", FP8QuantPerTokenGroupFwdOp, fp8_quant),
        ("fp8-quant-ue8m0-inplace", FP8QuantPerTokenGroupFwdOp, fp8_quant_ue8m0_inplace),
        ("fp4-quant", FP4QuantPerGroupFwdOp, fp4_quant),
        ("fp4-quant-inplace", FP4QuantPerGroupFwdOp, fp4_quant_inplace),
        ("fp8-quant-per-block", FP8QuantPerBlockFwdOp, fp8_quant_per_block),
        ("int4-quant-per-group", INT4QuantPerGroupFwdOp, int4_quant_per_group),
        ("int8-dequant-per-block", INT8DequantPerBlockFwdOp, int8_dequant_per_block),
        ("int8-dequant-per-channel", INT8DequantPerChannelFwdOp, int8_dequant_per_channel),
        ("int8-dequant-per-tensor", INT8DequantPerTensorFwdOp, int8_dequant_per_tensor),
        ("int8-quant-per-block", INT8QuantPerTokenGroupFwdOp, int8_quant_per_block),
        ("int8-quant-per-channel", INT8QuantPerChannelFwdOp, int8_quant_per_channel),
        ("int8-quant-per-tensor", INT8QuantPerTensorFwdOp, int8_quant_per_tensor),
        ("mean-pooling", MeanPoolingFwdOp, mean_pooling),
        ("smooth-quant", SmoothQuantFwdOp, smooth_quant),
    )


def _sampling_cases():
    """The sampling ops, each with the inputs it is built for."""

    def min_p_mask():
        logits = torch.randn(4, 256, dtype=torch.bfloat16, device=run_device())
        min_p = torch.full((4,), 0.1, device=run_device())
        return MinPMaskFwdOp(), (logits, min_p)

    def top_k_mask():
        logits = torch.randn(2, 256, dtype=torch.bfloat16, device=run_device())
        k = torch.tensor([1, 40], dtype=torch.int32, device=run_device())
        return TopKMaskFwdOp(), (logits, k)

    def top_p_mask():
        logits = torch.randn(4, 256, dtype=torch.bfloat16, device=run_device())
        p = torch.full((4,), 0.9, device=run_device())
        return TopPMaskFwdOp(), (logits, p)

    def top_k_top_p_mask():
        logits = torch.randn(2, 256, dtype=torch.bfloat16, device=run_device())
        k = torch.tensor([1, 40], dtype=torch.int32, device=run_device())
        p = torch.tensor([0.9, 0.7], dtype=torch.float32, device=run_device())
        return TopKTopPMaskFwdOp(), (logits, k, p)

    def sampling_from_probs():
        probs = torch.rand(4, 256, device=run_device()).softmax(-1)
        state = torch.tensor([7], dtype=torch.int64, device=run_device())
        return SamplingFromProbsFwdOp(), (probs, state, state)

    def chain_speculative_sampling():
        draft = torch.rand(4, 2, 256, device=run_device()).softmax(-1)
        target = torch.rand(4, 3, 256, device=run_device()).softmax(-1)
        ids = torch.randint(0, 256, (4, 2), dtype=torch.int32, device=run_device())
        state = torch.tensor([7], dtype=torch.int64, device=run_device())
        return ChainSpeculativeSamplingFwdOp(), (draft, ids, target, state, state)

    return (
        ("min-p-mask", MinPMaskFwdOp, min_p_mask),
        ("top-k-mask", TopKMaskFwdOp, top_k_mask),
        ("top-p-mask", TopPMaskFwdOp, top_p_mask),
        ("top-k-top-p-mask", TopKTopPMaskFwdOp, top_k_top_p_mask),
        ("sampling-from-probs", SamplingFromProbsFwdOp, sampling_from_probs),
        ("chain-speculative-sampling", ChainSpeculativeSamplingFwdOp, chain_speculative_sampling),
    )


def _sequence_modeling_cases():
    """The sequence modeling ops, each with the inputs it is built for."""
    _DTYPE = torch.bfloat16
    _M = 1
    _SEQ_LEN = 32
    _D = 256
    _CONV_TAPS = 4

    _x = functools.partial(_randn, dtype=_DTYPE)

    def engram_gate_conv_fwd():
        op = EngramGateConvFwdOp()
        return op, (
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, _D),
            _x(_D),
            _x(_D),
            _x(_CONV_TAPS, _D),
        )

    def engram_gate_conv_bwd():
        f32 = dict(dtype=torch.float32)
        op = EngramGateConvBwdOp()
        return op, (
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, _D),
            _x(_D),
            _x(_D),
            _x(_CONV_TAPS, _D),
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, **f32),
            _x(_M, _SEQ_LEN, **f32).abs(),
            _x(_M, _SEQ_LEN, **f32).abs(),
            _x(_M, _SEQ_LEN, **f32).abs(),
        )

    def engram_decode():
        batch, d_mem, max_conv_len, dilation = 2, 128, 8, 1
        op = EngramDecodeFwdOp(max_conv_len, _CONV_TAPS, dilation)
        return op, (
            _x(batch, d_mem),
            _x(batch, _D),
            _x(batch, max_conv_len, _D),
            _x(d_mem, _D),
            _x(d_mem, _D),
            _x(_D),
            _x(_D),
            _x(_CONV_TAPS, _D),
        )

    def hyper_connection_pre():
        n, c = 4, 256
        op = HyperConnectionPreFwdOp(1e-6, 1e-6, 1e-6, 2.0, 20)
        q = n * n + 2 * n
        return op, (
            _x(3, n, c),
            _x(q, n * c, dtype=torch.float32) / (n * c) ** 0.5,
            _x(3, dtype=torch.float32),
            _x(q, dtype=torch.float32),
        )

    def hyper_connection_post():
        streams = 4
        f32 = dict(dtype=torch.float32)
        return HyperConnectionPostFwdOp(), (
            _x(_M, _SEQ_LEN, _D),
            _x(_M, _SEQ_LEN, streams, _D),
            _x(_M, _SEQ_LEN, streams, 1, **f32),
            _x(_M, _SEQ_LEN, streams, streams, **f32),
        )

    def hyper_connection_post_pre():
        n, c = 4, 2048
        f32 = dict(dtype=torch.float32)
        q = n * n + 2 * n
        op = HyperConnectionPostPreFwdOp(1e-6, 1e-6, 1e-6, 2.0, 20, 1e-6)
        return op, (
            _x(3, c),
            _x(3, n, c),
            _x(3, n, 1, **f32),
            _x(3, n, n, **f32).softmax(-1),
            _x(q, n * c, **f32) / (n * c) ** 0.5,
            _x(3, **f32),
            _x(q, **f32),
            _x(c),
        )

    def hyper_connection_head():
        streams = 4
        f32 = dict(dtype=torch.float32)
        return HyperConnectionHeadFwdOp(1e-6, 1e-6), (
            _x(_M, _SEQ_LEN, streams, _D),
            _x(streams, streams * _D, **f32),
            _x(1, **f32),
            _x(streams, **f32),
        )

    return (
        ("engram-gate-conv-fwd", EngramGateConvFwdOp, engram_gate_conv_fwd),
        ("engram-gate-conv-bwd", EngramGateConvBwdOp, engram_gate_conv_bwd),
        ("engram-decode", EngramDecodeFwdOp, engram_decode),
        ("hyper-connection-pre", HyperConnectionPreFwdOp, hyper_connection_pre),
        ("hyper-connection-post", HyperConnectionPostFwdOp, hyper_connection_post),
        ("hyper-connection-post-pre", HyperConnectionPostPreFwdOp, hyper_connection_post_pre),
        ("hyper-connection-head", HyperConnectionHeadFwdOp, hyper_connection_head),
    )


def _rope_cases():
    """The RoPE ops, each with positions past 0, a query and a key."""
    _DTYPE = torch.float16
    _TOKENS, _HEADS, _D = 64, 4, 64
    common = {"head_size": _D, "rotary_dim": _D, "max_position_embeddings": 4096, "base": 1e4}

    def _inputs():
        positions = torch.arange(100, 100 + _TOKENS, device=run_device())
        q = torch.randn(_TOKENS, _HEADS * _D, dtype=_DTYPE, device=run_device())
        k = torch.randn(_TOKENS, _D, dtype=_DTYPE, device=run_device())
        return positions, q, k

    def rope():
        return RoPEFwdOp(**common, is_neox_style=True, dtype=_DTYPE), _inputs()

    def rope_inplace():
        # In place, the leading half of each head rotating and the rest untouched.
        partial = {**common, "rotary_dim": _D // 2}
        op = RoPEFwdOp(**partial, is_neox_style=False, dtype=_DTYPE, inplace=True)
        return op, _inputs()

    def llama31():
        op = RoPELlama31FwdOp(
            **common,
            is_neox_style=True,
            dtype=_DTYPE,
            scaling_factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            orig_max_position=1024,
        )
        return op, _inputs()

    def yarn():
        return YaRNFwdOp(**common, is_neox_style=True, scaling_factor=2.0, dtype=_DTYPE), _inputs()

    def longrope():
        rescale = torch.linspace(1.0, 2.0, _D // 2).tolist()
        op = LongRoPEFwdOp(_D, _D, 8192, 4096, 1e4, True, _DTYPE, rescale)
        return op, _inputs()

    def cos_sin():
        x = torch.randn(2, _TOKENS, _HEADS, _D, dtype=_DTYPE, device=run_device())
        cos, sin = torch.randn(2, 128, _D // 2, device=run_device()).unbind(0)
        return RoPECosSinFwdOp(), (x, cos, sin)

    def cos_sin_packed_inplace():
        # Packed, in place, each sequence at its own offset.
        x = torch.randn(_TOKENS, _HEADS, _D, dtype=_DTYPE, device=run_device())
        cos, sin = torch.randn(2, 128, _D // 2, device=run_device()).unbind(0)
        cu_seqlens = torch.tensor([0, 20, _TOKENS], dtype=torch.int32, device=run_device())
        offsets = torch.tensor([3, 50], device=run_device())
        op = RoPECosSinFwdOp(interleaved=True, inplace=True, max_seqlen=_TOKENS - 20)
        return op, (x, cos, sin, cu_seqlens, offsets)

    return (
        ("rope-neox", RoPEFwdOp, rope),
        ("rope-gptj-inplace", RoPEFwdOp, rope_inplace),
        ("rope-llama31", RoPELlama31FwdOp, llama31),
        ("rope-yarn", YaRNFwdOp, yarn),
        ("rope-longrope", LongRoPEFwdOp, longrope),
        ("rope-cos-sin", RoPECosSinFwdOp, cos_sin),
        ("rope-cos-sin-packed-inplace", RoPECosSinFwdOp, cos_sin_packed_inplace),
    )


def _norm_cases():
    """The norm ops except RMSNorm, which has its own module. A builder returns
    ``(op, inputs)`` or ``(op, inputs, keyword inputs)``."""
    _DTYPE = torch.float16
    n = 256

    def x(*shape, dtype=_DTYPE):
        return torch.randn(*shape, dtype=dtype, device=run_device())

    def batch_norm(training):
        def build():
            f32 = torch.float32
            stats = (x(4, dtype=f32).abs(), x(4, dtype=f32).abs(), x(4, dtype=f32), x(4, dtype=f32))
            return BatchNormFwdOp(training=training), (x(2, 4, 8, 8), *stats)

        return build

    def batch_norm_bwd():
        f32 = torch.float32
        inputs = (x(2, 4, 8, 8), x(2, 4, 8, 8), x(4, dtype=f32), x(4, dtype=f32).abs())
        return BatchNormBwdOp(), inputs, {"weight": x(4, dtype=f32)}

    return (
        (
            "layer-norm",
            LayerNormFwdOp,
            lambda: (LayerNormFwdOp(normalized_shape=(n,)), (x(8, n), x(n), x(n))),
        ),
        (
            "ada-layer-norm",
            AdaLayerNormFwdOp,
            lambda: (AdaLayerNormFwdOp(), (x(8, n), x(8, n), x(8, n))),
        ),
        (
            "ada-layer-norm-zero",
            AdaLayerNormZeroFwdOp,
            lambda: (AdaLayerNormZeroFwdOp(), (x(8, n), x(8, n), x(8, n), x(8, n))),
        ),
        (
            "fused-add-layer-norm",
            FusedAddLayerNormFwdOp,
            lambda: (FusedAddLayerNormFwdOp(), (x(8, n), x(8, n), x(n), x(n))),
        ),
        (
            "fused-add-rms-norm",
            FusedAddRMSNormFwdOp,
            lambda: (FusedAddRMSNormFwdOp(), (x(8, n), x(8, n), x(n))),
        ),
        (
            "fused-add-rms-norm-per-token-quant",
            FusedAddRMSNormPerTokenQuantFwdOp,
            lambda: (FusedAddRMSNormPerTokenQuantFwdOp(), (x(8, n), x(8, n), x(n))),
        ),
        (
            "rms-norm-gated",
            RMSNormGatedFwdOp,
            lambda: (RMSNormGatedFwdOp(), (x(8, n), x(n), None, x(8, n))),
        ),
        (
            "group-norm",
            GroupNormFwdOp,
            lambda: (GroupNormFwdOp(num_groups=2), (x(2, 4, 8, 8), x(4), x(4))),
        ),
        (
            "group-norm-no-affine",
            GroupNormFwdOp,
            lambda: (GroupNormFwdOp(num_groups=2), (x(2, 4, 8, 8),)),
        ),
        (
            "instance-norm",
            InstanceNormFwdOp,
            lambda: (InstanceNormFwdOp(), (x(2, 4, 8, 8), None, None, x(4), x(4))),
        ),
        # Training writes the running statistics, an input.
        ("batch-norm-infer", BatchNormFwdOp, batch_norm(False)),
        ("batch-norm-train", BatchNormFwdOp, batch_norm(True)),
        ("batch-norm-bwd", BatchNormBwdOp, batch_norm_bwd),
    )


def _reduction_cases():
    """The reduction ops. ``dim`` is spelled out in every case: left implicit, softmax
    resolves it by PyTorch's rule and logsumexp reduces everything, and either keeps the
    output shape while changing the values."""
    rows = (8, 256)

    def one_tensor(op_cls, *args, **kwargs):
        def build():
            x = torch.randn(*rows, dtype=torch.float16, device=run_device())
            return op_cls(*args, **kwargs), (x,)

        return build

    def all_empty_dim_bool():
        # dim=[] is a no-op, and a bool input makes the cast to bool one too, so the
        # result must still be a tensor of its own.
        x = torch.randint(2, rows, dtype=torch.bool, device=run_device())
        return AllFwdOp(dim=[]), (x,)

    return (
        ("sum", SumFwdOp, one_tensor(SumFwdOp, dim=-1)),
        # A reduced leading axis: the fake follows `dim`, not the last axis.
        ("sum-leading-axis", SumFwdOp, one_tensor(SumFwdOp, dim=0)),
        ("sum-keepdim", SumFwdOp, one_tensor(SumFwdOp, dim=-1, keepdim=True)),
        ("sum-full", SumFwdOp, one_tensor(SumFwdOp, dim=None)),
        ("mean", MeanFwdOp, one_tensor(MeanFwdOp, dim=-1)),
        ("amin", AminFwdOp, one_tensor(AminFwdOp, dim=-1)),
        ("amax", AmaxFwdOp, one_tensor(AmaxFwdOp, dim=-1)),
        ("prod", ProdFwdOp, one_tensor(ProdFwdOp, dim=-1)),
        ("std", StdFwdOp, one_tensor(StdFwdOp, dim=-1)),
        ("var", VarFwdOp, one_tensor(VarFwdOp, dim=-1)),
        # Two outputs, so two names in the fake and a getitem per result in the graph.
        ("var-mean", VarMeanFwdOp, one_tensor(VarMeanFwdOp, dim=-1)),
        ("argmax", ArgmaxFwdOp, one_tensor(ArgmaxFwdOp, dim=-1)),
        ("argmin", ArgminFwdOp, one_tensor(ArgminFwdOp, dim=-1)),
        # bool out, not the input dtype: the fake reads the manifest, not the input.
        ("all", AllFwdOp, one_tensor(AllFwdOp, dim=-1)),
        ("all-empty-dim-bool", AllFwdOp, all_empty_dim_bool),
        ("any", AnyFwdOp, one_tensor(AnyFwdOp, dim=-1)),
        # int64 out.
        ("count-nonzero", CountNonzeroFwdOp, one_tensor(CountNonzeroFwdOp, dim=-1)),
        ("l2-norm", VectorNormFwdOp, one_tensor(VectorNormFwdOp, 2, dim=-1)),
        # A non-finite `ord` crosses the graph as a constant.
        ("inf-norm", VectorNormFwdOp, one_tensor(VectorNormFwdOp, inf, dim=-1)),
        ("softmax", SoftmaxFwdOp, one_tensor(SoftmaxFwdOp, dim=-1)),
        # A same-shape result over a non-last axis comes back through a permute, so its
        # strides have to match what the fake promised.
        ("softmax-leading-axis", SoftmaxFwdOp, one_tensor(SoftmaxFwdOp, dim=0)),
        ("log-softmax", LogSoftmaxFwdOp, one_tensor(LogSoftmaxFwdOp, dim=-1)),
        ("logsumexp", LogSumExpFwdOp, one_tensor(LogSumExpFwdOp, dim=-1)),
        ("cumsum", CumsumFwdOp, one_tensor(CumsumFwdOp, dim=-1)),
        ("cumsum-leading-axis", CumsumFwdOp, one_tensor(CumsumFwdOp, dim=0)),
        ("cumprod", CumprodFwdOp, one_tensor(CumprodFwdOp, dim=-1)),
    )


_FAMILIES = (
    _attention_cases,
    _gemm_cases,
    _mamba_cases,
    _linear_attention_cases,
    _norm_cases,
    _reduction_cases,
    _sampling_cases,
    _sequence_modeling_cases,
    _rope_cases,
    _other_cases,
)


class _Case(NamedTuple):
    """`build` returns `(op, inputs[, kwargs])`. `exact=False` checks only the traced graph,
    shapes and dtypes."""

    name: str
    op_cls: type
    build: Callable[[], tuple]
    exact: bool = True
    marks: tuple = ()


def _built(case: _Case) -> tuple:
    """``case``'s op, positional inputs and keyword inputs."""
    op, inputs, *keywords = case.build()
    assert type(op) is case.op_cls
    return op, inputs, dict(*keywords)


# Builders run in the test: the CPU-only compile-contract runner imports this module.
_CASES = [_Case(*entry) for family in _FAMILIES for entry in family()]


def _cases():
    """Every case, as pytest params."""
    return [pytest.param(case, id=case.name, marks=case.marks) for case in _CASES]


for _op_cls in dict.fromkeys(case.op_cls for case in _CASES):
    register_compile_contract(_op_cls)


def _detached(inputs, clone: bool = False):
    """``inputs`` without autograd history: a backward op's operator has no autograd formula.
    ``inputs`` is a tuple or a dict of keyword inputs."""

    def detach(t):
        return None if t is None else (t.detach().clone() if clone else t.detach())

    if isinstance(inputs, dict):
        return {k: detach(t) for k, t in inputs.items()}
    return tuple(detach(t) for t in inputs)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
@pytest.mark.parametrize("case", _cases())
def test_a_cold_op_traces_fullgraph_and_matches_eager(case) -> None:
    """Cold is the whole contract: a warm op has nothing left for dynamo to trace into."""
    op, inputs, keywords = _built(case)
    # Each call gets its own copies: an op that writes an input (a paged cache, BatchNorm's
    # running statistics) would otherwise hand the second call a different starting state.
    compiled_inputs, compiled_keywords = _detached(inputs, True), _detached(keywords, True)
    eager_inputs, eager_keywords = _detached(inputs, True), _detached(keywords, True)

    compiled = torch.compile(op, fullgraph=True)(*compiled_inputs, **compiled_keywords)

    assert_same_result(compiled, op(*eager_inputs, **eager_keywords), exact=case.exact)
    if case.exact:
        # An input the op writes must come out of the compiled call holding what eager left.
        torch.testing.assert_close(compiled_inputs, eager_inputs)
        torch.testing.assert_close(compiled_keywords, eager_keywords)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
@pytest.mark.parametrize("case", _cases())
def test_the_fake_reports_what_the_op_returns(case) -> None:
    """The fake is the op's whole promise to the compiler, so it must be the truth."""
    op, inputs, keywords = _built(case)
    assert_fake_matches_eager(op, *_detached(inputs), **_detached(keywords))


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
@pytest.mark.parametrize("case", _cases())
def test_the_traced_graph_holds_only_this_ops_operator(case) -> None:
    """The node is the op's, so replacing the kernel cannot change the graph."""
    op, inputs, keywords = _built(case)
    assert_op_owns_graph_nodes(op, *_detached(inputs), **_detached(keywords))
