"""Packed variable-length GQA prefill over FP8 THD Q/K/V.

Sequence offsets delimit requests and apply bottom-right causal and window
masking. A block serves one request and KV head, so its per-request scales are
folded into the score and output rescale instead of promoting every element.
"""

import itertools
from collections.abc import Callable
from typing import ClassVar

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm

from tileops._csrc import csrc_include
from tileops._kernels.attention.call_spec import ATTENTION_DTYPES, AttentionCall, check_head_groups
from tileops._kernels.attention.fp8_fa3_layouts import (
    fa3_acc_fragment,
    fa3_pack_p,
    fa3_pv,
    fa3_qk,
    fa3_qk_acc_column,
    fa3_qk_row_fragment,
    fa3_row_max,
    fa3_transpose_v,
    make_fa3_row_sum,
    make_fa3_stage_output,
)
from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_online_softmax_with_mask_guard,
    make_rescale,
    make_sink_scale,
)
from tileops._kernels.attention.varlen import (
    VarlenKernel,
    aligned_bytes,
    stages_score_tile,
    varlen_key_tiles,
    varlen_visible,
)
from tileops._kernels.attention.varlen_rope import make_varlen_query_rope
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    LOG2E,
    TMA_DTYPE_BFLOAT16,
    TMA_DTYPE_FLOAT16,
    TMA_DTYPE_UINT8,
    TMA_INTERLEAVE_NONE,
    TMA_L2_PROMOTION_128B,
    TMA_OOB_FILL_NONE,
    TMA_SWIZZLE_128B,
    VECTOR_ACCESS_BYTES,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.stream_counter import stream_counter

__all__ = ["GQAVarlenFP8FwdKernel", "GQAVarlenFP8WSFwdKernel"]

_FP8_DTYPE = "float8_e4m3fn"
# Scale probabilities by 2^8 before e4m3 packing (below the 448.0 max) and undo the
# exact power-of-two factor in the value descale so small weights on later tiles do not
# flush to zero against a monotone running maximum while logsum keeps them in FP32.
_FP8_P_SCALE = 256.0


@target_cache(maxsize=32)
def _gqa_varlen_fp8_fwd_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    out_dtype: str = "float16",
    window_size_left: int = -1,
    window_size_right: int = -1,
    has_sinks: bool = False,
    qk_dtype: str = _FP8_DTYPE,
) -> Callable:
    score_scale = dim**-0.5 if sm_scale is None else sm_scale
    use_softcap = softcap > 0.0
    check_head_groups(heads, heads_kv)
    groups = heads // heads_kv
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[8],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _gqa_varlen_fp8_fwd_func(
        block_m: int, block_n: int, num_stages: int, threads: int
    ) -> Callable:
        total_q = T.dynamic("total_q")
        total_kv = T.dynamic("total_kv")
        q_shape = (total_q, heads, dim)
        kv_shape = (total_kv, heads_kv, dim)
        scale_shape = (batch, heads_kv)
        # The score scale carries LOG2E so the softmax reduces with exp2; the
        # per-request dequantization multiplies it at run time.
        exp2_scale = score_scale * LOG2E
        online_softmax = make_online_softmax_with_mask_guard(1.0, accum_dtype, block_m, block_n)
        rescale = make_rescale(block_m, dim)
        q_tiling = GroupTiling(batch, block_m)
        num_q_tiles = q_tiling.tile_upper_bound(total_q)

        sink_scale = make_sink_scale(1.0, accum_dtype, block_m)

        @T.prim_func
        def _gqa_varlen_fp8_fwd_main(
            q: T.Tensor(q_shape, qk_dtype),
            k: T.Tensor(kv_shape, qk_dtype),
            v: T.Tensor(kv_shape, _FP8_DTYPE),
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),
            cu_seqlens_kv: T.Tensor([batch + 1], T.int32),
            q_descale: T.Tensor(scale_shape, accum_dtype),
            k_descale: T.Tensor(scale_shape, accum_dtype),
            v_descale: T.Tensor(scale_shape, accum_dtype),
            output: T.Tensor(q_shape, out_dtype),
            Sinks: T.Tensor([heads], "float32"),
        ) -> None:
            with T.Kernel(num_q_tiles, heads, threads=threads) as (q_tile, by):
                q_shared = T.alloc_shared([block_m, dim], qk_dtype)
                k_shared = T.alloc_shared([block_n, dim], qk_dtype)
                v_shared = T.alloc_shared([block_n, dim], _FP8_DTYPE)
                p_shared = T.alloc_shared([block_m, block_n], _FP8_DTYPE)
                o_shared = T.alloc_shared([block_m, dim], out_dtype)
                tile_cum = T.alloc_shared([batch + 1], "int32")
                acc_s = T.alloc_fragment([block_m, block_n], accum_dtype)
                acc_o = T.alloc_fragment([block_m, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_m], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_m], accum_dtype)
                scores_scale = T.alloc_fragment([block_m], accum_dtype)
                scores_sum = T.alloc_fragment([block_m], accum_dtype)
                logsum = T.alloc_fragment([block_m], accum_dtype)
                inv_logsum = T.alloc_fragment([block_m], accum_dtype)
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                q_row = T.alloc_local([1], "int32")
                request = T.alloc_local([1], "int32")

                q_tiling.cumsum_offsets(cu_seqlens_q, tile_cum)
                if q_tile < tile_cum[batch]:
                    q_tiling.decode(q_tile, tile_cum, lo, hi, request, q_row)

                    q_start = cu_seqlens_q[request[0]]
                    kv_start = cu_seqlens_kv[request[0]]
                    q_len = cu_seqlens_q[request[0] + 1] - q_start
                    kv_len = cu_seqlens_kv[request[0] + 1] - kv_start
                    causal_offset = kv_len - q_len
                    cur_kv_head = by // groups
                    # Both scales are read once per block: the score scale folds
                    # q_scale * k_scale, and the epilogue folds v_scale.
                    qk_scale = T.alloc_var(
                        accum_dtype,
                        init=q_descale[request[0], cur_kv_head]
                        * k_descale[request[0], cur_kv_head]
                        * T.cast(score_scale if use_softcap else exp2_scale, accum_dtype),
                    )
                    value_scale = T.alloc_var(
                        accum_dtype,
                        init=v_descale[request[0], cur_kv_head]
                        * T.cast(1.0 / _FP8_P_SCALE, accum_dtype),
                    )

                    for i, d in T.Parallel(block_m, dim):
                        q_pos = q_row[0] + i
                        q_shared[i, d] = T.if_then_else(
                            q_pos < q_len, q[q_start + q_pos, by, d], T.cast(0, qk_dtype)
                        )

                    T.clear(acc_o)
                    T.clear(logsum)
                    T.fill(scores_max, -T.infinity(accum_dtype))

                    k_first, loop_range = varlen_key_tiles(
                        q_row[0],
                        block_m,
                        kv_len,
                        causal_offset,
                        block_n,
                        is_causal,
                        window_size_left,
                        window_size_right,
                    )
                    for k_idx in T.Pipelined(loop_range, num_stages=num_stages):
                        tile_start = (k_first + k_idx) * block_n
                        tile_end = tile_start + block_n
                        if tile_end <= kv_len:
                            T.copy(
                                k[kv_start + tile_start : kv_start + tile_end, cur_kv_head, :],
                                k_shared,
                            )
                            T.copy(
                                v[kv_start + tile_start : kv_start + tile_end, cur_kv_head, :],
                                v_shared,
                            )
                        else:
                            for j, d in T.Parallel(block_n, dim):
                                kv_pos = tile_start + j
                                if kv_pos < kv_len:
                                    k_shared[j, d] = k[kv_start + kv_pos, cur_kv_head, d]
                                    v_shared[j, d] = v[kv_start + kv_pos, cur_kv_head, d]
                                else:
                                    k_shared[j, d] = T.cast(0, qk_dtype)
                                    v_shared[j, d] = T.cast(0, _FP8_DTYPE)

                        T.gemm(
                            q_shared,
                            k_shared,
                            acc_s,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=True,
                        )
                        for i, j in T.Parallel(block_m, block_n):
                            q_pos = q_row[0] + i
                            kv_pos = tile_start + j
                            valid = varlen_visible(
                                q_pos,
                                kv_pos,
                                q_len,
                                kv_len,
                                causal_offset,
                                is_causal,
                                window_size_left,
                                window_size_right,
                            )
                            if use_softcap:
                                logit = T.cast(softcap * LOG2E, accum_dtype) * T.tanh(
                                    acc_s[i, j] * qk_scale / T.cast(softcap, accum_dtype)
                                )
                            else:
                                logit = acc_s[i, j] * qk_scale
                            acc_s[i, j] = T.if_then_else(valid, logit, -T.infinity(accum_dtype))
                        online_softmax(
                            acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum
                        )
                        for i, j in T.Parallel(block_m, block_n):
                            acc_s[i, j] *= T.cast(_FP8_P_SCALE, accum_dtype)
                        T.copy(acc_s, p_shared)
                        rescale(acc_o, scores_scale)
                        T.gemm(p_shared, v_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                    for i in T.Parallel(block_m):
                        inv_logsum[i] = T.if_then_else(
                            logsum[i] > 0,
                            value_scale / logsum[i],
                            T.cast(0, accum_dtype),
                        )
                    if has_sinks:
                        sink_scale(scores_max, logsum, Sinks, by, inv_logsum)
                        for i in T.Parallel(block_m):
                            inv_logsum[i] *= value_scale
                    if q_row[0] + block_m <= q_len:
                        for i, j in T.Parallel(block_m, dim):
                            o_shared[i, j] = T.cast(acc_o[i, j] * inv_logsum[i], out_dtype)
                        T.copy(
                            o_shared,
                            output[q_start + q_row[0] : q_start + q_row[0] + block_m, by, :],
                            disable_tma=True,
                        )
                    else:
                        for i, j in T.Parallel(block_m, dim):
                            q_pos = q_row[0] + i
                            if q_pos < q_len:
                                output[q_start + q_pos, by, j] = T.cast(
                                    acc_o[i, j] * inv_logsum[i], out_dtype
                                )

        return _gqa_varlen_fp8_fwd_main

    return _gqa_varlen_fp8_fwd_func


@target_cache(maxsize=32)
def _gqa_varlen_fp8_ws_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    sm_scale: float,
    softcap: float,
    out_dtype: str,
    window_size_left: int,
    window_size_right: int,
    fuse_rope: bool,
    max_position: int,
    rotary_dim: int,
    rope_layout: str,
    rope_dtype: str,
    rope_placeholder_width: int,
    num_ctas: int,
    claim_slots: int,
    has_sinks: bool = False,
) -> Callable:
    """Build the warp-specialized FP8 packed-varlen program.

    The compute warpgroups issue the FA3 WGMMAs of ``fp8_fa3_layouts``: ``T.wgmma_gemm`` has
    no FP8 lowering.
    """
    groups = heads // heads_kv
    accum_dtype = "float"
    # The FA3 tile: a 64-row WGMMA per warpgroup, a 224-key block and a 128-wide head.
    block_n = 224
    half_m = WGMMA_ROWS
    block_m = 2 * half_m
    # Threads of the two compute warpgroups, which the turn-passing barriers count.
    compute_threads = 2 * WARPGROUP_THREADS
    # Named barriers in use: 1 and 2 pass the turn between the compute warpgroups, 3 and
    # 4 close each one's query tile and epilogue, 5 and 6 bracket the transfer
    # warpgroup's claim.
    claim_read_barrier = 5
    claim_write_barrier = 6
    # Key and value tiles in flight: one more than either compute warpgroup needs, so
    # one of them can be a tile ahead of the other. A fourth does not fit beside the
    # query and output buffers.
    stages = 3
    # A tile holds the group's query heads side by side, so it spans this many query
    # positions and its causal bound advances once every ``groups`` rows. The tiling
    # therefore counts positions, not rows: FlashAttention-3's ``PackGQA`` traversal.
    positions_per_tile = block_m // groups
    positions_per_half = half_m // groups
    o_tma_dtype = TMA_DTYPE_BFLOAT16 if out_dtype == "bfloat16" else TMA_DTYPE_FLOAT16
    scale = sm_scale * LOG2E
    use_softcap = softcap > 0.0
    capped_softmax_scale = softcap * LOG2E
    has_left = window_size_left >= 0
    has_right = window_size_right >= 0
    q_tiling = GroupTiling(batch, positions_per_tile)
    # The program always takes the tables so one body serves both calls; a call without
    # rotation hands it a one-entry placeholder it never reads.
    rope_half = rotary_dim // 2 if fuse_rope else rope_placeholder_width
    # The query tile is rotated where it lands, in the warpgroup that owns it; the keys
    # were rotated in their own launch, because every query tile of a request reads them.
    rotate_query_tile = (
        make_varlen_query_rope(
            half_m,
            rotary_dim,
            rope_layout,
            max_position,
            _FP8_DTYPE,
            positions=positions_per_half,
        )
        if fuse_rope
        else None
    )

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            *csrc_include("approx_math.h", "pack.h"),
        ],
    )
    def func():
        total_q = T.dynamic("total_q")
        total_kv = T.dynamic("total_kv")
        row_sum = make_fa3_row_sum()
        stage_output = make_fa3_stage_output(out_dtype)
        tma_store = tvm.ir.Op.get("tl.tma_store")

        @T.macro
        def online_softmax(
            acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum, qk_descale
        ):
            """Fold one scaled score tile into the running max and the lane-local row sums."""
            if use_softcap:
                T.copy(scores_max, scores_max_prev)
                fa3_row_max(acc_s, scores_max)
                for i in T.Parallel(half_m):
                    scores_max[i] = T.max(T.max(scores_max[i], scores_max_prev[i]), -1e38)
                    scores_scale[i] = T.exp2(
                        (scores_max_prev[i] - scores_max[i])
                        * T.cast(capped_softmax_scale, accum_dtype)
                    )
                for i, j in T.Parallel(half_m, block_n):
                    acc_s[i, j] = T.exp2(
                        (acc_s[i, j] - scores_max[i]) * T.cast(capped_softmax_scale, accum_dtype)
                    )
            else:
                score_scale_softmax = qk_descale * scale
                T.copy(scores_max, scores_max_prev)
                fa3_row_max(acc_s, scores_max)
                for i in T.Parallel(half_m):
                    scores_max[i] = T.max(
                        T.max(scores_max[i] * qk_descale, scores_max_prev[i]),
                        finite_max_floor(scale),
                    )
                    scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
                for i, j in T.Parallel(half_m, block_n):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * score_scale_softmax - scores_max[i] * scale)
            for i in T.Parallel(half_m):
                logsum[i] = logsum[i] * scores_scale[i]
            # Lane-local row sums; the quad reduction is deferred to the epilogue.
            row_sum(acc_s, scores_sum)
            for i in T.Parallel(half_m):
                logsum[i] = logsum[i] + scores_sum[i]

        sink_scale = make_sink_scale(
            capped_softmax_scale if use_softcap else scale,
            accum_dtype,
            half_m,
            positions_per_half,
        )

        rescale = make_rescale(half_m, dim)

        @T.macro
        def locate(work, CuQ, CuKV, tile_cum, lo, hi, request, q_row, meta):
            """Fill meta for item *work*: KV head, offsets, lengths, first position, key tiles."""
            # Items are handed out from the last query tile of the call. Under the causal
            # mask a later tile scans more keys, so the longest go first and the closing
            # wave carries the short ones.
            q_tiling.decode(
                tile_cum[batch] - 1 - work // heads_kv, tile_cum, lo, hi, request, q_row
            )
            meta[0] = work % heads_kv
            meta[1] = CuQ[request[0]] + q_row[0]
            meta[2] = CuKV[request[0]]
            meta[3] = CuQ[request[0] + 1] - CuQ[request[0]]
            meta[4] = CuKV[request[0] + 1] - meta[2]
            meta[5] = q_row[0]
            # Key tiles wholly left of the window are skipped, not masked.
            if has_left:
                meta[8] = T.max(0, meta[4] - meta[3] + meta[5] - window_size_left) // block_n
            else:
                meta[8] = 0
            if is_causal:
                last = T.min(
                    T.ceildiv(meta[4], block_n),
                    T.ceildiv(meta[5] + positions_per_tile + meta[4] - meta[3], block_n),
                )
            elif has_right:
                last = T.min(
                    T.ceildiv(meta[4], block_n),
                    T.ceildiv(
                        meta[5] + positions_per_tile + meta[4] - meta[3] + window_size_right,
                        block_n,
                    ),
                )
            else:
                last = T.ceildiv(meta[4], block_n)
            meta[6] = T.max(1, last - meta[8])
            meta[7] = request[0]

        @T.macro
        def consumer(
            wg: int,
            q_shared,
            o_shared,
            logsum_shared,
            acc_s,
            acc_o,
            scores_max,
            scores_max_prev,
            scores_scale,
            scores_sum,
            logsum,
            item_ring,
            item_full,
            item_empty,
            q_full,
            q_free,
            k_smem,
            k_full,
            k_empty,
            v_smem,
            v_full,
            v_empty,
            meta,
            QD,
            KD,
            VD,
            RopeCos,
            RopeSin,
            Sinks,
            O,
            tx,
        ):
            """Compute warpgroup *wg*: positions ``wg * positions_per_half`` onward of each item.

            The warpgroups take turns at the tensor cores: each waits on named barrier
            ``1 + wg`` and arrives on the other's; ``3 + wg`` closes its query tile and epilogue.
            """
            lead = 128 * (wg + 1)  # the warpgroup's first thread, which issues its bulk stores
            T.inc_max_nreg(240)
            # The previous key tile's probabilities as the value contraction's
            # operand registers.
            p_regs = T.alloc_local([block_n // 2], _FP8_DTYPE)
            # Key and value ring positions: stage and barrier phase.
            k_stage = T.alloc_var("int32", init=0)
            k_phase = T.alloc_var("int32", init=0)
            v_stage = T.alloc_var("int32", init=0)
            v_phase = T.alloc_var("int32", init=0)
            work = T.alloc_var("int32", init=0)
            taken = T.alloc_var("int32", init=0)
            T.barrier_wait(item_full[0], 0)
            work = item_ring[0, 9]
            if wg == 1:
                T.named_barrier_arrive(1, compute_threads)  # let warpgroup 0 take the first turn
            # Fence the prologue's shared writes before entering the item loop.
            T.fence_proxy_async()
            while work >= 0:
                for i in T.unroll(9):
                    meta[i] = item_ring[taken % 2, i]
                T.barrier_arrive(item_empty[taken % 2])
                head_kv = meta[0]
                head_base = head_kv * groups
                q_at = meta[1] + wg * positions_per_half
                q_len = meta[3]
                kv_len = meta[4]
                pos_base = meta[5] + wg * positions_per_half
                num_key_tiles = meta[6]
                first_key_tile = meta[8]
                causal_offset = kv_len - q_len
                qk_descale = T.alloc_var(
                    accum_dtype, init=QD[meta[7], head_kv] * KD[meta[7], head_kv]
                )
                value_descale = T.alloc_var(
                    accum_dtype,
                    init=VD[meta[7], head_kv] * T.cast(1.0 / _FP8_P_SCALE, accum_dtype),
                )
                T.barrier_wait(q_full[wg], taken % 2)
                if fuse_rope:
                    # Query token i of a request sits at position kv_len - q_len + i.
                    rotate_query_tile(q_shared, RopeCos, RopeSin, causal_offset + pos_base)
                    T.fence_proxy_async()
                    T.sync_threads(barrier_id=3 + wg, arrive_count=128)
                T.clear(acc_o)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity(accum_dtype))
                for n_idx in T.Pipelined(num_key_tiles, num_stages=0):
                    # The turn to issue passes between the compute warpgroups, so one
                    # folds its score tile while the other runs its contractions. Each
                    # contraction retires before the next is issued and before the loop
                    # repeats: a contraction still in flight across either makes ptxas
                    # serialize every WGMMA of the kernel.
                    T.sync_threads(1 + wg, compute_threads)
                    if n_idx > 0:
                        rescale(acc_o, scores_scale)
                        T.barrier_wait(v_full[v_stage], v_phase)
                        fa3_pv(p_regs, T.access_ptr(v_smem[v_stage, 0, 0], "r"), acc_o)
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(acc_o, num_regs=64)
                        T.warpgroup_fence_operand(p_regs, num_regs=28)
                        T.barrier_arrive(v_empty[v_stage])
                        v_phase = v_phase ^ T.Cast("int32", v_stage == stages - 1)
                        v_stage = T.if_then_else(v_stage == stages - 1, 0, v_stage + 1)
                    T.barrier_wait(k_full[k_stage], k_phase)
                    fa3_qk(
                        q_shared.access_ptr("r"), T.access_ptr(k_smem[k_stage, 0, 0], "r"), acc_s
                    )
                    T.named_barrier_arrive(2 - wg, compute_threads)
                    T.wait_wgmma(0)
                    T.warpgroup_fence_operand(acc_s, num_regs=112)
                    T.barrier_arrive(k_empty[k_stage])
                    if n_idx == num_key_tiles - 1:
                        T.barrier_arrive(q_free[wg])
                    k_phase = k_phase ^ T.Cast("int32", k_stage == stages - 1)
                    k_stage = T.if_then_else(k_stage == stages - 1, 0, k_stage + 1)
                    if use_softcap:
                        score_to_cap = qk_descale * sm_scale / softcap
                        for i, j in T.Parallel(half_m, block_n):
                            acc_s[i, j] = T.call_extern(
                                "float32", "tileops::approx_tanh", acc_s[i, j] * score_to_cap
                            )
                    # Only a tile the request's end or a mask boundary cuts
                    # needs the per-element pass; one wholly inside the
                    # visible range keeps every score it computed.
                    tile_end = (first_key_tile + n_idx + 1) * block_n
                    cut = tile_end > kv_len
                    if is_causal:
                        cut = cut | (tile_end > causal_offset + pos_base + 1)
                    elif has_right:
                        cut = cut | (tile_end > causal_offset + pos_base + window_size_right + 1)
                    if has_left:
                        cut = cut | (
                            (first_key_tile + n_idx) * block_n
                            < causal_offset + pos_base + positions_per_half - window_size_left
                        )
                    if cut:
                        for i, j in T.Parallel(half_m, block_n):
                            kv_pos = (first_key_tile + n_idx) * block_n + fa3_qk_acc_column(j)
                            limit = causal_offset + pos_base + i % positions_per_half
                            if is_causal:
                                visible = (kv_pos < kv_len) & (kv_pos <= limit)
                            elif has_right:
                                visible = (kv_pos < kv_len) & (kv_pos <= limit + window_size_right)
                            else:
                                visible = kv_pos < kv_len
                            if has_left:
                                visible = visible & (kv_pos >= limit - window_size_left)
                            acc_s[i, j] = T.if_then_else(
                                visible, acc_s[i, j], -T.infinity(accum_dtype)
                            )
                    online_softmax(
                        acc_s,
                        scores_max,
                        scores_max_prev,
                        scores_scale,
                        scores_sum,
                        logsum,
                        qk_descale,
                    )
                    fa3_pack_p(acc_s, p_regs, _FP8_P_SCALE)
                    T.warpgroup_fence_operand(p_regs, num_regs=28)
                rescale(acc_o, scores_scale)
                T.barrier_wait(v_full[v_stage], v_phase)
                fa3_pv(p_regs, T.access_ptr(v_smem[v_stage, 0, 0], "r"), acc_o)
                T.wait_wgmma(0)
                T.warpgroup_fence_operand(acc_o, num_regs=64)
                T.warpgroup_fence_operand(p_regs, num_regs=28)
                T.barrier_arrive(v_empty[v_stage])
                v_phase = v_phase ^ T.Cast("int32", v_stage == stages - 1)
                v_stage = T.if_then_else(v_stage == stages - 1, 0, v_stage + 1)
                for i in T.Parallel(half_m):
                    logsum[i] = logsum[i] + T.shfl_xor(logsum[i], 1)
                    logsum[i] = logsum[i] + T.shfl_xor(logsum[i], 2)
                if has_sinks:
                    sink_scale(scores_max, logsum, Sinks, head_base, scores_scale)
                    # The accumulator is normalized now; the store only applies V's descale.
                    T.fill(logsum, 1)
                    rescale(acc_o, scores_scale)
                else:
                    # Fully masked rows have a zero accumulator and denominator.
                    for i in T.Parallel(half_m):
                        logsum[i] = T.if_then_else(logsum[i] > 0, logsum[i], 1)
                T.copy(logsum, logsum_shared)
                # The previous item's bulk store has to have read the tile first.
                if tx == lead:
                    T.tma_store_wait()
                T.sync_threads(barrier_id=3 + wg, arrive_count=128)
                stage_output(acc_o, logsum_shared, value_descale, o_shared)
                T.fence_proxy_async()
                T.sync_threads(barrier_id=3 + wg, arrive_count=128)
                if pos_base + positions_per_half <= q_len:
                    if tx == lead:
                        # O as [dim, heads, tokens]; one box is one head's
                        # positions over 64 columns.
                        o_desc = T.create_tma_descriptor(
                            o_tma_dtype,
                            3,
                            O.data,
                            dim,
                            heads,
                            total_q,
                            2,
                            dim * 2,
                            heads * dim * 2,
                            dim // 2,
                            1,
                            positions_per_half,
                            1,
                            1,
                            1,
                            TMA_INTERLEAVE_NONE,
                            TMA_SWIZZLE_128B,
                            TMA_L2_PROMOTION_128B,
                            TMA_OOB_FILL_NONE,
                        )
                        for half in T.unroll(2):
                            for g in T.unroll(groups):
                                T.call_intrin(
                                    "handle",
                                    tma_store,
                                    o_desc,
                                    o_shared.access_ptr(
                                        "r",
                                        offset=half * 4096 + g * positions_per_half * 64,
                                        extent=positions_per_half * 64,
                                    ),
                                    half * 64,
                                    head_base + g,
                                    q_at,
                                    0,
                                    0,
                                )
                        T.tma_store_arrive()
                elif pos_base < q_len:
                    # Staged row r is position r % positions_per_half of head r // that.
                    column = tx % 128
                    for r in T.unroll(half_m):
                        if r % positions_per_half < q_len - pos_base:
                            O[
                                q_at + r % positions_per_half,
                                head_base + r // positions_per_half,
                                column,
                            ] = o_shared[
                                column // 64 * 4096
                                + r * 64
                                + ((column % 64 // 8) ^ (r % 8)) * 8
                                + column % 8
                            ]
                taken = taken + 1
                T.barrier_wait(item_full[taken % 2], (taken // 2) % 2)
                work = item_ring[taken % 2, 9]
            if tx == lead:
                T.tma_store_wait(read=False)

        @T.prim_func
        def main(
            Q: T.Tensor([total_q, heads, dim], _FP8_DTYPE),
            K: T.Tensor([total_kv, heads_kv, dim], _FP8_DTYPE),
            V: T.Tensor([total_kv, heads_kv, dim], _FP8_DTYPE),
            CuQ: T.Tensor([batch + 1], "int32"),
            CuKV: T.Tensor([batch + 1], "int32"),
            QD: T.Tensor([batch, heads_kv], accum_dtype),
            KD: T.Tensor([batch, heads_kv], accum_dtype),
            VD: T.Tensor([batch, heads_kv], accum_dtype),
            RopeCos: T.Tensor([max_position, rope_half], rope_dtype),
            RopeSin: T.Tensor([max_position, rope_half], rope_dtype),
            Claim: T.Tensor([claim_slots], "int32"),
            O: T.Tensor([total_q, heads, dim], out_dtype),
            Sinks: T.Tensor([heads], "float32"),
        ) -> None:
            # A CTA's items come off the claim counter, so the block index names nothing.
            with T.Kernel(num_ctas, threads=3 * WARPGROUP_THREADS) as _cta:
                q_shared_1 = T.alloc_shared([half_m, dim], _FP8_DTYPE)
                q_shared_2 = T.alloc_shared([half_m, dim], _FP8_DTYPE)
                k_smem = T.alloc_shared([stages, block_n, dim], _FP8_DTYPE)
                v_smem = T.alloc_shared([stages, dim, block_n], _FP8_DTYPE)
                o_shared_1 = T.alloc_shared([half_m * dim], out_dtype)
                o_shared_2 = T.alloc_shared([half_m * dim], out_dtype)
                logsum_shared_1 = T.alloc_shared([half_m], accum_dtype)
                logsum_shared_2 = T.alloc_shared([half_m], accum_dtype)
                tile_cum = T.alloc_shared([batch + 1], "int32")
                claimed = T.alloc_shared([1], "int32")
                acc_s_1 = T.alloc_fragment([half_m, block_n], accum_dtype)
                acc_o_1 = T.alloc_fragment([half_m, dim], accum_dtype)
                scores_max_1 = T.alloc_fragment([half_m], accum_dtype)
                scores_max_prev_1 = T.alloc_fragment([half_m], accum_dtype)
                scores_scale_1 = T.alloc_fragment([half_m], accum_dtype)
                scores_sum_1 = T.alloc_fragment([half_m], accum_dtype)
                logsum_1 = T.alloc_fragment([half_m], accum_dtype)
                acc_s_2 = T.alloc_fragment([half_m, block_n], accum_dtype)
                acc_o_2 = T.alloc_fragment([half_m, dim], accum_dtype)
                scores_max_2 = T.alloc_fragment([half_m], accum_dtype)
                scores_max_prev_2 = T.alloc_fragment([half_m], accum_dtype)
                scores_scale_2 = T.alloc_fragment([half_m], accum_dtype)
                scores_sum_2 = T.alloc_fragment([half_m], accum_dtype)
                logsum_2 = T.alloc_fragment([half_m], accum_dtype)
                k_full = T.alloc_barrier([WARPGROUP_THREADS] * stages)
                k_empty = T.alloc_barrier([compute_threads] * stages)
                v_raw_full = T.alloc_barrier([WARPGROUP_THREADS] * stages)
                v_full = T.alloc_barrier([WARPGROUP_THREADS] * stages)
                v_empty = T.alloc_barrier([compute_threads] * stages)
                # The transfer warpgroup publishes each item it claims here, and stages each
                # compute warpgroup's query tile once that warpgroup has run its last key
                # product of the item before.
                item_ring = T.alloc_shared([2, 10], "int32")
                item_full = T.alloc_barrier([1, 1])
                item_empty = T.alloc_barrier([compute_threads, compute_threads])
                q_full = T.alloc_barrier([WARPGROUP_THREADS, WARPGROUP_THREADS])
                q_free = T.alloc_barrier([WARPGROUP_THREADS, WARPGROUP_THREADS])
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                q_row = T.alloc_local([1], "int32")
                request = T.alloc_local([1], "int32")
                meta = T.alloc_local([9], "int32")
                T.annotate_layout(
                    {
                        q_shared_1: tilelang.layout.make_swizzled_layout(q_shared_1),
                        q_shared_2: tilelang.layout.make_swizzled_layout(q_shared_2),
                        k_smem: tilelang.layout.make_swizzled_layout(k_smem),
                        acc_s_1: fa3_acc_fragment(block_n, 128),
                        acc_s_2: fa3_acc_fragment(block_n, 256),
                        scores_max_1: fa3_qk_row_fragment(128),
                        scores_max_prev_1: fa3_qk_row_fragment(128),
                        scores_scale_1: fa3_qk_row_fragment(128),
                        scores_sum_1: fa3_qk_row_fragment(128),
                        logsum_1: fa3_qk_row_fragment(128),
                        scores_max_2: fa3_qk_row_fragment(256),
                        scores_max_prev_2: fa3_qk_row_fragment(256),
                        scores_scale_2: fa3_qk_row_fragment(256),
                        scores_sum_2: fa3_qk_row_fragment(256),
                        logsum_2: fa3_qk_row_fragment(256),
                        acc_o_1: fa3_acc_fragment(dim, 128),
                        acc_o_2: fa3_acc_fragment(dim, 256),
                    }
                )
                q_tiling.cumsum_offsets(CuQ, tile_cum)
                T.sync_threads()
                tx = T.get_thread_binding()
                shared = (
                    item_ring,
                    item_full,
                    item_empty,
                    q_full,
                    q_free,
                    k_smem,
                    k_full,
                    k_empty,
                    v_smem,
                    v_full,
                    v_empty,
                    meta,
                    QD,
                    KD,
                    VD,
                    RopeCos,
                    RopeSin,
                    Sinks,
                    O,
                    tx,
                )
                if tx < 128:
                    T.dec_max_nreg(24)
                    issued = T.alloc_var("int32", init=0)
                    folded = T.alloc_var("int32", init=0)
                    work = T.alloc_var("int32", init=0)
                    published = T.alloc_var("int32", init=0)
                    # One thread draws the next item; the first barrier holds the draw until
                    # every thread of the warpgroup has read the previous one.
                    T.sync_threads(barrier_id=claim_read_barrier, arrive_count=WARPGROUP_THREADS)
                    if T.get_thread_binding() == 0:
                        claimed[0] = T.atomic_add(Claim[0], 1, return_prev=True)
                    T.sync_threads(barrier_id=claim_write_barrier, arrive_count=WARPGROUP_THREADS)
                    work = claimed[0]
                    while work < tile_cum[batch] * heads_kv:
                        locate(work, CuQ, CuKV, tile_cum, lo, hi, request, q_row, meta)
                        head_kv = meta[0]
                        kv_start = meta[2]
                        first_key_tile = meta[8]
                        T.barrier_wait(item_empty[published % 2], ((published // 2) % 2) ^ 1)
                        if tx == 0:
                            for i in T.unroll(9):
                                item_ring[published % 2, i] = meta[i]
                            item_ring[published % 2, 9] = work
                            T.barrier_arrive(item_full[published % 2])
                        # Each compute warpgroup's query tile, once that warpgroup has freed
                        # the last: a contiguous run of the request's tokens a head.
                        T.barrier_wait(q_free[0], (published % 2) ^ 1)
                        q_at = meta[1]
                        for g in T.unroll(groups):
                            T.tma_copy(
                                Q[q_at : q_at + positions_per_half, meta[0] * groups + g, :],
                                q_shared_1[
                                    g * positions_per_half : (g + 1) * positions_per_half, :
                                ],
                                barrier=q_full[0],
                            )
                        T.barrier_arrive(q_full[0])
                        T.barrier_wait(q_free[1], (published % 2) ^ 1)
                        q_at = meta[1] + positions_per_half
                        for g in T.unroll(groups):
                            T.tma_copy(
                                Q[q_at : q_at + positions_per_half, meta[0] * groups + g, :],
                                q_shared_2[
                                    g * positions_per_half : (g + 1) * positions_per_half, :
                                ],
                                barrier=q_full[1],
                            )
                        T.barrier_arrive(q_full[1])
                        for n_idx in T.Pipelined(meta[6], num_stages=0):
                            if issued >= stages:
                                T.barrier_wait(
                                    v_empty[issued % stages], ((issued // stages) % 2) ^ 1
                                )
                            if tx == 0:
                                T.mbarrier_expect_tx(v_raw_full[issued % stages], dim * block_n)
                                v_desc = T.create_tma_descriptor(
                                    TMA_DTYPE_UINT8,
                                    4,
                                    V.data,
                                    dim,
                                    heads_kv,
                                    total_kv,
                                    1,
                                    1,
                                    dim,
                                    heads_kv * dim,
                                    total_kv * heads_kv * dim,
                                    dim,
                                    1,
                                    block_n,
                                    1,
                                    1,
                                    1,
                                    1,
                                    1,
                                    TMA_INTERLEAVE_NONE,
                                    TMA_SWIZZLE_128B,
                                    TMA_L2_PROMOTION_128B,
                                    TMA_OOB_FILL_NONE,
                                )
                                T.tma_load(
                                    v_desc,
                                    v_raw_full[issued % stages],
                                    T.access_ptr(v_smem[issued % stages, 0, 0], "w"),
                                    0,
                                    head_kv,
                                    kv_start + (first_key_tile + n_idx) * block_n,
                                    0,
                                    0,
                                )
                            T.barrier_arrive(v_raw_full[issued % stages])
                            if issued >= stages:
                                T.barrier_wait(
                                    k_empty[issued % stages], ((issued // stages) % 2) ^ 1
                                )
                            T.tma_copy(
                                K[
                                    kv_start + (first_key_tile + n_idx) * block_n : kv_start
                                    + (first_key_tile + n_idx + 1) * block_n,
                                    head_kv,
                                    :,
                                ],
                                k_smem[issued % stages, :, :],
                                barrier=k_full[issued % stages],
                            )
                            T.barrier_arrive(k_full[issued % stages])
                            issued = issued + 1
                            # Both descriptors are out first, so this tile's transfers are
                            # in flight while the previous tile's value is transformed.
                            if issued - folded >= stages:
                                T.barrier_wait(v_raw_full[folded % stages], (folded // stages) % 2)
                                fa3_transpose_v(
                                    v_smem,
                                    folded % stages * dim * block_n,
                                    v_smem,
                                    folded % stages * dim * block_n,
                                    True,
                                )
                                T.barrier_arrive(v_full[folded % stages])
                                folded = folded + 1
                        # Every tile this item staged is turned into its operand before the
                        # item ends. Carrying one over would hold a compute warpgroup on
                        # ``v_full`` while this warpgroup waits at the claim, and the claim
                        # is what would have issued the tiles that released it.
                        while folded < issued:
                            T.barrier_wait(v_raw_full[folded % stages], (folded // stages) % 2)
                            fa3_transpose_v(
                                v_smem,
                                folded % stages * dim * block_n,
                                v_smem,
                                folded % stages * dim * block_n,
                                True,
                            )
                            T.barrier_arrive(v_full[folded % stages])
                            folded = folded + 1
                        published = published + 1
                        # The next item is claimed once the later compute warpgroup has run
                        # this item's last key product, so the items a CTA is left holding
                        # when the counter runs out differ by at most that tail.
                        T.barrier_wait(q_free[1], (published % 2) ^ 1)
                        T.sync_threads(
                            barrier_id=claim_read_barrier, arrive_count=WARPGROUP_THREADS
                        )
                        if T.get_thread_binding() == 0:
                            claimed[0] = T.atomic_add(Claim[0], 1, return_prev=True)
                        T.sync_threads(
                            barrier_id=claim_write_barrier, arrive_count=WARPGROUP_THREADS
                        )
                        work = claimed[0]
                    # The stop for the compute warpgroups.
                    T.barrier_wait(item_empty[published % 2], ((published // 2) % 2) ^ 1)
                    if tx == 0:
                        item_ring[published % 2, 9] = -1
                        T.barrier_arrive(item_full[published % 2])
                    while folded < issued:
                        T.barrier_wait(v_raw_full[folded % stages], (folded // stages) % 2)
                        fa3_transpose_v(
                            v_smem,
                            folded % stages * dim * block_n,
                            v_smem,
                            folded % stages * dim * block_n,
                            True,
                        )
                        T.barrier_arrive(v_full[folded % stages])
                        folded = folded + 1
                    # A CTA touches the counter for the last time before it arrives here,
                    # so the CTA that arrives last leaves both slots zeroed for the next
                    # launch and no caller has to clear them.
                    if tx == 0:
                        arrived = T.atomic_add(Claim[1], 1, return_prev=True)
                        if arrived == num_ctas - 1:
                            Claim[0] = 0
                            Claim[1] = 0
                elif tx < 256:
                    consumer(
                        0,
                        q_shared_1,
                        o_shared_1,
                        logsum_shared_1,
                        acc_s_1,
                        acc_o_1,
                        scores_max_1,
                        scores_max_prev_1,
                        scores_scale_1,
                        scores_sum_1,
                        logsum_1,
                        *shared,
                    )
                else:
                    consumer(
                        1,
                        q_shared_2,
                        o_shared_2,
                        logsum_shared_2,
                        acc_s_2,
                        acc_o_2,
                        scores_max_2,
                        scores_max_prev_2,
                        scores_scale_2,
                        scores_sum_2,
                        logsum_2,
                        *shared,
                    )

        return main

    return func


def fp8_prefill_shared_bytes(
    config: dict,
    *,
    batch: int,
    dim: int,
    element: int,
    qk_element: int = 1,
    arch: int | None = None,
) -> int:
    """Estimate aligned shared storage, reserving one K/V buffer per stage by default."""
    block_m, block_n = config["block_m"], config["block_n"]
    # TileLang's SM89 lowering gives the packed loop one K and one V buffer.
    kv_buffers = 1 if arch == 89 else config["num_stages"]
    tile = block_n * dim
    buffers = [
        block_m * dim * qk_element,
        kv_buffers * tile * qk_element,
        kv_buffers * tile,
        block_m * block_n,
        block_m * dim * element,
        4 * (batch + 1),
    ]
    if stages_score_tile(block_m, config["threads"]):
        buffers += [4 * config["threads"], 4 * config["threads"]]
    return aligned_bytes(buffers)


class GQAVarlenFP8FwdKernel(VarlenKernel):
    """Packed prefill over FP8 Q/K/V with one dequantization scale per request and KV head."""

    supported_archs: list[int] = [89, 90]
    _AUTOTUNE_PIPELINE_ARCHS = (89,)

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """Why this class does not serve *call*, or ``None`` when it does."""
        reason = cls._contract_refusal(call)
        if reason is not None or not call.smem_budget:
            return reason
        if cls._fitting_config(call.batch, call.dim, call.dtype.itemsize, call.smem_budget) is None:
            return f"no tile fits the {call.smem_budget} bytes of shared memory a block may take"
        return None

    @staticmethod
    def _contract_refusal(call: AttentionCall, rope_ok: bool = False) -> str | None:
        """The inputs the FP8 programs take, apart from the resources one needs; *rope_ok*
        admits fused RoPE."""
        if not call.is_fp8:
            return "requires float8_e4m3fn q, k and v"
        if call.dim != 128:
            return "requires head dimension 128"
        if call.fuse_rope and not rope_ok:
            return "does not serve fused RoPE"
        return None

    @staticmethod
    def _fitting_config(batch: int, dim: int, element: int, budget: int) -> dict | None:
        """The first default candidate *budget* bytes of shared memory hold, or ``None``."""
        # Without ``arch`` the estimate reserves a K/V buffer per stage on every arch.
        wide = {"block_m": 128, "block_n": 128, "num_stages": 2, "threads": 256}
        candidates = [
            wide,
            {**wide, "num_stages": 1},
            {"block_m": 64, "block_n": 64, "num_stages": 1, "threads": 128},
        ]
        return next(
            (
                c
                for c in candidates
                if fp8_prefill_shared_bytes(c, batch=batch, dim=dim, element=element) <= budget
            ),
            None,
        )

    def __init__(self, *args, dtype: torch.dtype, **kwargs) -> None:
        if dtype not in ATTENTION_DTYPES:
            raise ValueError("FP8 packed-varlen GQA outputs float16 or bfloat16")
        super().__init__(*args, dtype=dtype, **kwargs)

    @property
    def rotated_dtype_str(self) -> str:
        """The rotation reads and writes the FP8 inputs, not the 16-bit output.

        Rotating is linear, so the stored values are rotated under the per-request scales
        they already carry and the attention program is the one a call without RoPE runs.
        """
        return _FP8_DTYPE

    def _make_kernel(self) -> Callable:
        return _gqa_varlen_fp8_fwd_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.dim,
            self.is_causal,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
            self.window_size_left,
            self.window_size_right,
            self.has_sinks,
        )

    def _make_supply_prog(self) -> Callable:
        """Supply FP8 packed tensors, offsets and scales while autotuning."""
        from tilelang.utils.device import get_current_device

        batch, heads, heads_kv, dim = self.batch, self.heads, self.heads_kv, self.dim
        # Two 128-token tiles exercise the tiled loop while keeping every candidate
        # probe bounded.
        tokens_per_request = 256
        total = batch * tokens_per_request

        def supply_prog(params):
            if len(params) != 9:
                raise RuntimeError(
                    f"autotuning {type(self).__name__} expects q, k, v, two cumulative-length "
                    f"inputs, three scales and a sink vector, got {len(params)} parameters"
                )
            device = get_current_device()
            cu_seqlens = torch.arange(
                0, total + 1, tokens_per_request, dtype=torch.int32, device=device
            )
            fp8 = [
                (torch.randn(total, h, dim, device=device) * 0.2).to(torch.float8_e4m3fn)
                for h in (heads, heads_kv, heads_kv)
            ]
            scales = [
                torch.ones(batch, heads_kv, dtype=torch.float32, device=device) for _ in range(3)
            ]
            return [
                *fp8,
                cu_seqlens,
                cu_seqlens.clone(),
                *scales,
                torch.randn(heads, dtype=torch.float32, device=device),
            ]

        return supply_prog

    @property
    def default_config(self) -> dict:
        """The first candidate the device's shared memory holds."""
        cap = self.build_target.smem_budget
        config = self._fitting_config(self.batch, self.dim, self.dtype.itemsize, cap)
        if config is None:
            raise ValueError(f"no tile fits the {cap} bytes of shared memory a block may take")
        return config

    @property
    def autotune_configs(self) -> list[dict]:
        configs = itertools.product([64, 128], [64, 128, 192], [1, 2, 3], [128, 256])
        return [
            {"block_m": c[0], "block_n": c[1], "num_stages": c[2], "threads": c[3]} for c in configs
        ]

    def tuning_candidates(self, configs, untuned=None) -> list[dict]:
        candidates = super().tuning_candidates(configs, untuned)
        target = self.build_target
        if target.arch != 89:
            return candidates
        element = self.dtype.itemsize
        return [
            config
            for config in candidates
            if fp8_prefill_shared_bytes(
                config, batch=self.batch, dim=self.dim, element=element, arch=target.arch
            )
            <= target.smem_budget
        ]

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if q_scale is None or k_scale is None or v_scale is None:
            raise ValueError(f"{type(self).__name__} requires q_scale, k_scale and v_scale")
        if rope_cos is not None or rope_sin is not None:
            raise ValueError(f"{type(self).__name__} does not serve fused RoPE")
        return self.program(self._compile)(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            q_scale,
            k_scale,
            v_scale,
            sinks if self.has_sinks else self._unused_sinks,
        )


class GQAVarlenFP8WSFwdKernel(GQAVarlenFP8FwdKernel):
    """SM90 warp-specialized FP8 packed prefill: a persistent CTA per SM."""

    supported_archs: list[int] = [90]

    preferred_over: ClassVar[frozenset[str]] = frozenset({"gqa_varlen_fp8"})
    # Which CTA runs which item follows the order the claims land in, which is not fixed
    # between launches. An item owns a disjoint slice of the output, so the result does
    # not depend on that order.
    # The work counter the persistent CTAs claim from: the next item to hand out, and the
    # CTAs that have stopped claiming. The program leaves both at zero for the next launch.
    _CLAIM_SLOTS = 2
    # The staged FA3 buffers take 217 KB of the 227 KB an SM90 block may use, and the
    # per-request tile prefix takes four bytes a request out of what is left. Recompute
    # it from the buffer list in the program if any shared buffer grows.
    _MAX_BATCH: int = 2048
    # A call without rotation still hands the program its tables, so the placeholder's
    # innermost extent is a whole vectorized access, which the packed ABI requires.
    _ROPE_PLACEHOLDER_WIDTH = VECTOR_ACCESS_BYTES // 2
    _rope_placeholder: torch.Tensor | None = None

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """Why this class does not serve *call*, or ``None`` when it does."""
        # The rotation is this class's alone: it rotates the query tile inside the CTA
        # that owns it, which the pipelined program has no warpgroup split to do.
        base = GQAVarlenFP8FwdKernel._contract_refusal(call, rope_ok=True)
        if base is not None:
            return base
        if call.empty_kv:
            return "requires a key in at least one request"
        if WGMMA_ROWS % (call.heads // call.heads_kv):
            return (
                "packs a KV group's query heads into one tile, so the group must divide "
                f"the {WGMMA_ROWS} rows a warpgroup holds"
            )
        if call.batch > cls._MAX_BATCH:
            return (
                f"holds the per-request tile prefix in shared memory, so batch <= {cls._MAX_BATCH}"
            )
        return None

    def __init__(self, *args, **kwargs) -> None:
        self._counters: dict = {}
        super().__init__(*args, **kwargs)

    def _rope_tables(
        self, rope_cos: torch.Tensor | None, rope_sin: torch.Tensor | None
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """The rotation tables, or the placeholder a call without rotation passes instead."""
        if self.key_rope is None:
            if rope_cos is not None or rope_sin is not None:
                raise ValueError(f"{type(self).__name__} was not built for fused RoPE")
            if self._rope_placeholder is None:
                self._rope_placeholder = torch.zeros(
                    self.max_position,
                    self._ROPE_PLACEHOLDER_WIDTH,
                    dtype=self.dtype,
                    device=torch.device("cuda", self.device_index or 0),
                )
            return self._rope_placeholder, self._rope_placeholder
        if rope_cos is None or rope_sin is None:
            raise ValueError("fused RoPE requires rope_cos and rope_sin")
        return rope_cos, rope_sin

    def _make_kernel(self) -> Callable:
        return _gqa_varlen_fp8_ws_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.dim,
            self.is_causal,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
            self.window_size_left,
            self.window_size_right,
            self.key_rope is not None,
            self.max_position,
            self.rotary_dim,
            self.rope_layout,
            self.rope_table_dtype_str,
            self._ROPE_PLACEHOLDER_WIDTH,
            self.build_target.sm_count,
            self._CLAIM_SLOTS,
            self.has_sinks,
        )

    @property
    def default_config(self) -> dict:
        return {}

    @property
    def autotune_configs(self) -> list[dict] | None:
        return None

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if q_scale is None or k_scale is None or v_scale is None:
            raise ValueError(f"{type(self).__name__} requires q_scale, k_scale and v_scale")
        cos, sin = self._rope_tables(rope_cos, rope_sin)
        if self.key_rope is not None:
            k = self.key_rope(k, cu_seqlens_kv, rope_cos, rope_sin)
        out = torch.empty(q.shape, dtype=self.dtype, device=q.device)
        claim = stream_counter(self._counters, q.device, self._CLAIM_SLOTS)
        self.program(self._compile)(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            q_scale,
            k_scale,
            v_scale,
            cos,
            sin,
            claim,
            out,
            sinks if self.has_sinks else self._unused_sinks,
        )
        return out

    def _compile(self, cfg: dict):
        """The persistent program for this geometry."""
        return self.kernel()
