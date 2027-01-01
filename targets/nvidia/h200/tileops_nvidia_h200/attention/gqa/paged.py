"""Packed grouped-query attention over a paged KV cache the kernel only reads.

One CTA owns one KV head and ``block_M`` of that head's query rows, where row ``r`` of a
request is query position ``r // group`` of head ``kv_head * group + r % group``, so a
one-token request's KV group is a single tile.

The grid takes an upper bound on the row tiles; a tile past the count the kernel computes
exits, and a request with no query tokens owns no tile.
"""

import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E, WARPGROUP_THREADS, WGMMA_ROWS
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.attention import AttentionCall, GQAPagedFwdInterface
from tileops_nvidia_h200.attention._common import (
    ATTENTION_DTYPES,
    check_head_groups,
    paged_args,
    rope_args,
    tensor_core_dim_refusal,
)
from tileops_nvidia_h200.attention.gqa.paged_layout import kv_pool_type, kv_pool_views
from tileops_nvidia_h200.attention.online_softmax import (
    make_apply_softcap,
    make_online_softmax_with_mask_guard,
    make_rescale,
    make_sink_scale,
)
from tileops_nvidia_h200.attention.varlen_rope import rope_channel_pair
from tileops_nvidia_h200.grouped_tiling import GroupTiling

__all__ = ["GQAPagedFwdKernel"]

# Registers a consumer thread of the SM90 split scan takes.
CONSUMER_REGISTERS = 240


def _softmax_scale(sm_scale: float, softcap: float) -> float:
    """The exp2 factor the softmax applies to a score. A softcap or a nonpositive scale is
    applied to the scores before masking, so the factor stays positive."""
    return LOG2E if softcap > 0.0 or sm_scale <= 0.0 else sm_scale * LOG2E


def _make_tile_parts(
    block_M,
    block_N,
    dim,
    group,
    is_causal,
    window_size_left,
    window_size_right,
    page_size,
    page_rows,
    sm_scale,
    softcap,
    dtype,
    accum_dtype,
    fuse_rope,
    rotary_dim,
    rope_layout,
    specialized,
    q_dtype,
    kv_dtype,
    num_stages,
):
    """The key-tile pieces the unsplit and the split program share.

    An FP8 query or cache is converted to ``dtype`` as it lands in shared memory: e4m3
    converts exactly into either 16-bit type, so the dequantization scales act on the scores
    and the output instead.
    """
    q_fp8 = q_dtype != dtype
    kv_fp8 = kv_dtype != dtype
    descaled = q_fp8 or kv_fp8
    softmax_scale = _softmax_scale(sm_scale, softcap)
    # Zero scores are cleared to avoid multiplying a mask sentinel by zero.
    zero_scores = softcap <= 0.0 and sm_scale == 0.0

    def as_dtype(value):
        return T.cast(value, dtype) if kv_fp8 else value

    def as_q_dtype(value):
        return T.cast(value, dtype) if q_fp8 else value

    # A tile starts at a multiple of block_N, so only a page at least that long holds one
    # whole, and only then is it contiguous. A tile spanning several pages is gathered row by
    # row, not copied per page: FlashAttention-3 draws the same line at page_size % kBlockN.
    # An FP8 tile is gathered too, converting as it lands: a copied one would land in a
    # staging buffer and convert in the compute stage, and the pipeline then buffers the
    # converted tile per stage, which layout inference rejects.
    one_page_holds_tile = page_size % block_N == 0 and not kv_fp8
    # Only the contiguous copy reads past the cache end; a gather clamps its rows. Warp
    # specialization cannot pipeline two loops over one set of buffers, so a warp
    # specialized scan keeps one loop and zeroes the cut tile's stale V rows in ``scan_tile``.
    copies_tile = one_page_holds_tile and not fuse_rope
    separate_cut = copies_tile and not specialized
    zero_cut_rows = copies_tile and specialized

    @T.macro
    def load_q(Q, rope_cos, rope_sin, q_shared, q_start, row0, rows, kv_head, align):
        if fuse_rope:
            for i, freq in T.Parallel(block_M, rotary_dim // 2):
                r = T.min(row0 + i, rows - 1)
                pos = r // group + align
                head = kv_head * group + r % group
                d0, d1 = rope_channel_pair(rope_layout, rotary_dim // 2, freq)
                x0 = T.cast(Q[q_start + r // group, head, d0], accum_dtype)
                x1 = T.cast(Q[q_start + r // group, head, d1], accum_dtype)
                c = T.cast(rope_cos[pos, freq], accum_dtype)
                s = T.cast(rope_sin[pos, freq], accum_dtype)
                q_shared[i, d0] = T.cast(x0 * c - x1 * s, dtype)
                q_shared[i, d1] = T.cast(x1 * c + x0 * s, dtype)
            if rotary_dim < dim:
                for i, d in T.Parallel(block_M, dim - rotary_dim):
                    r = T.min(row0 + i, rows - 1)
                    q_shared[i, rotary_dim + d] = as_q_dtype(
                        Q[q_start + r // group, kv_head * group + r % group, rotary_dim + d]
                    )
        else:
            for i, d in T.Parallel(block_M, dim):
                r = T.min(row0 + i, rows - 1)
                q_shared[i, d] = T.if_then_else(
                    row0 + i < rows,
                    as_q_dtype(Q[q_start + r // group, kv_head * group + r % group, d]),
                    T.cast(0, dtype),
                )

    @T.macro
    def load_kv(
        K,
        V,
        page_table,
        rope_cos,
        rope_sin,
        k_shared,
        v_shared,
        request,
        kv_head,
        key0,
        last_key,
        cut,
    ):
        """Read one key tile through the page table, copied where one page holds it and
        otherwise gathered with each row clamped to the cache's last key *last_key*.

        The tile the cache end cuts clamps V's rows too, in a loop of its own: a NaN or infinity
        in a stale V row would survive its zero weight in the value sum.
        """
        if fuse_rope:
            # Positions belong to logical cache rows, not to the physical page pool.
            # Clamp padded rows before reading either the table or V: masked NaN values
            # would otherwise survive their zero attention weight.
            for j, freq in T.Parallel(block_N, rotary_dim // 2):
                key = T.min(key0 + j, last_key)
                row = page_table[request, key // page_size] * page_rows + key % page_size
                d0, d1 = rope_channel_pair(rope_layout, rotary_dim // 2, freq)
                x0 = T.cast(K[row, kv_head, d0], accum_dtype)
                x1 = T.cast(K[row, kv_head, d1], accum_dtype)
                c = T.cast(rope_cos[key, freq], accum_dtype)
                s = T.cast(rope_sin[key, freq], accum_dtype)
                k_shared[j, d0] = T.cast(x0 * c - x1 * s, dtype)
                k_shared[j, d1] = T.cast(x1 * c + x0 * s, dtype)
            if rotary_dim < dim:
                for j, d in T.Parallel(block_N, dim - rotary_dim):
                    key = T.min(key0 + j, last_key)
                    row = page_table[request, key // page_size] * page_rows + key % page_size
                    k_shared[j, rotary_dim + d] = as_dtype(K[row, kv_head, rotary_dim + d])
            for j, d in T.Parallel(block_N, dim):
                key = T.min(key0 + j, last_key)
                row = page_table[request, key // page_size] * page_rows + key % page_size
                v_shared[j, d] = as_dtype(V[row, kv_head, d])
        elif one_page_holds_tile:
            base = page_table[request, key0 // page_size] * page_rows + key0 % page_size
            T.copy(K[base : base + block_N, kv_head, :], k_shared)
            if cut:
                for j, d in T.Parallel(block_N, dim):
                    v_shared[j, d] = V[base + T.min(j, last_key - key0), kv_head, d]
            else:
                T.copy(V[base : base + block_N, kv_head, :], v_shared)
        else:
            for j, d in T.Parallel(block_N, dim):
                key = T.min(key0 + j, last_key)
                row = page_table[request, key // page_size] * page_rows + key % page_size
                k_shared[j, d] = as_dtype(K[row, kv_head, d])
                v_shared[j, d] = as_dtype(V[row, kv_head, d])

    def masked(key, q_pos, kv_len):
        """Whether *key* is outside what the row at *q_pos* sees.

        A tile starts at or after key zero, so only the upper end needs a bound.
        """
        out = key >= kv_len
        if is_causal:
            out = out | (key > q_pos)
        if window_size_left >= 0:
            out = out | (key < q_pos - window_size_left)
        if window_size_right >= 0:
            out = out | (key > q_pos + window_size_right)
        return out

    @T.macro
    def apply_mask(acc_s, key0, row0, rows, align, kv_len):
        # Only a tile the cache end or a mask boundary cuts needs the per-element pass; one
        # wholly inside every row's visible range keeps every score it computed. The tile's
        # upper bound is set by its first row, which sees the fewest keys, and its lower
        # bound by its last row, which sees the most.
        first_q = row0 // group + align
        last_q = T.min(row0 + block_M - 1, rows - 1) // group + align
        cut = key0 + block_N > kv_len
        if is_causal:
            cut = cut | (key0 + block_N > first_q + 1)
        elif window_size_right >= 0:
            cut = cut | (key0 + block_N > first_q + window_size_right + 1)
        if window_size_left >= 0:
            cut = cut | (key0 < last_q - window_size_left)
        if cut:
            for i, j in T.Parallel(block_M, block_N):
                acc_s[i, j] = T.if_then_else(
                    masked(key0 + j, (row0 + i) // group + align, kv_len) | (row0 + i >= rows),
                    -T.infinity(accum_dtype),
                    acc_s[i, j],
                )

    online_softmax = make_online_softmax_with_mask_guard(
        softmax_scale, accum_dtype, block_M, block_N
    )
    apply_softcap = (
        make_apply_softcap(sm_scale, softcap, accum_dtype, block_M, block_N)
        if softcap > 0.0
        else None
    )
    rescale = make_rescale(block_M, dim)

    @T.macro
    def scan_tile(
        q_shared,
        k_shared,
        v_shared,
        acc_s,
        acc_s_cast,
        acc_o,
        scores_max,
        scores_max_prev,
        scores_scale,
        scores_sum,
        logsum,
        key0,
        row0,
        rows,
        align,
        kv_len,
        qk_descale,
    ):
        """Fold one loaded key tile into the row tile's output and softmax statistics.

        *qk_descale* is the product of the query's and the keys' dequantization scales.
        """
        T.clear(acc_s)
        # The GEMM runs even for zero scores: it fixes the layout the row statistics share.
        T.gemm(q_shared, k_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
        if zero_scores:
            T.clear(acc_s)
        elif descaled:
            # A positive scale is applied by the softmax; a nonpositive one joins the descale.
            score_scale = sm_scale if softcap <= 0.0 and sm_scale < 0.0 else 1.0
            for i, j in T.Parallel(block_M, block_N):
                acc_s[i, j] *= qk_descale * score_scale
        elif softcap <= 0.0 and sm_scale < 0.0:
            for i, j in T.Parallel(block_M, block_N):
                acc_s[i, j] *= sm_scale
        if softcap > 0.0:
            apply_softcap(acc_s)
        apply_mask(acc_s, key0, row0, rows, align, kv_len)
        online_softmax(acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum)
        T.copy(acc_s, acc_s_cast)
        rescale(acc_o, scores_scale)
        # Nested: `and` between a Python bool and a TIR comparison is not TIR.
        if zero_cut_rows:  # noqa: SIM102
            if key0 + block_N > kv_len:
                # A select that reads the tile waits for its load; a plain store is placed
                # before that wait, and the load lands over it.
                for j, d in T.Parallel(block_N, dim):
                    v_shared[j, d] = T.if_then_else(
                        key0 + j < kv_len, v_shared[j, d], T.cast(0, dtype)
                    )
        T.gemm(acc_s_cast, v_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

    @T.macro
    def scan_keys(
        K,
        V,
        page_table,
        rope_cos,
        rope_sin,
        q_shared,
        k_shared,
        v_shared,
        acc_s,
        acc_s_cast,
        acc_o,
        scores_max,
        scores_max_prev,
        scores_scale,
        scores_sum,
        logsum,
        request,
        kv_head,
        row0,
        rows,
        q_len,
        align,
        kv_len,
        qk_descale,
        chunk,
        chunks,
    ):
        """Fold chunk *chunk* of *chunks* of the key tiles the row tile sees into its output
        and softmax statistics: whole key tiles a chunk, so a chunk boundary never splits one.
        *chunks* is ``None`` for the unsplit scan, which folds every key tile. A copied tile the
        cache end cuts, at most the last, takes its own loop."""
        last_q = T.min(q_len - 1, (row0 + block_M - 1) // group) + align
        if is_causal:
            key_end = T.min(kv_len, last_q + 1)
        elif window_size_right >= 0:
            key_end = T.min(kv_len, last_q + 1 + window_size_right)
        else:
            key_end = kv_len
        if window_size_left >= 0:
            key_start = T.max(0, row0 // group + align - window_size_left)
        else:
            key_start = 0
        tile0 = key_start // block_N
        span = T.max(0, T.ceildiv(key_end, block_N) - tile0)
        if chunks is None:
            mine = span
            first = tile0
            last_key = kv_len - 1
        else:
            # Held in registers, so the division is not inlined into every key address. The
            # max tells nvcc, and the assumption TileLang, that both are non-negative, so the
            # page-table reads need no bounds guards.
            bounds = T.alloc_local([2], "int32")
            bounds[0] = T.ceildiv(span, chunks)
            bounds[1] = tile0 + chunk * bounds[0]
            per_split = T.max(bounds[0], 0)
            first = T.max(bounds[1], 0)
            mine = T.max(0, T.min(per_split, span - (first - tile0)))
            T.assume((per_split >= 0) & (first >= 0))
            # Never clamps where a chunk has a key tile; it spares the table index a guard.
            last_key = T.max(kv_len - 1, 0)
        whole = T.min(mine, T.max(0, kv_len // block_N - first)) if separate_cut else mine
        tiles = (K, V, page_table, rope_cos, rope_sin, k_shared, v_shared, request, kv_head)
        state = (q_shared, k_shared, v_shared, acc_s, acc_s_cast, acc_o, scores_max)
        stats = (scores_max_prev, scores_scale, scores_sum, logsum)
        for t in T.Pipelined(whole, num_stages=num_stages):
            key0 = (first + t) * block_N
            load_kv(*tiles, key0, last_key, False)
            scan_tile(*state, *stats, key0, row0, rows, align, kv_len, qk_descale)
        if separate_cut:
            for t in T.Pipelined(mine - whole, num_stages=num_stages):
                key0 = (first + whole + t) * block_N
                load_kv(*tiles, key0, last_key, True)
                scan_tile(*state, *stats, key0, row0, rows, align, kv_len, qk_descale)

    return load_q, scan_keys


def _make_descales(dtype, q_dtype, kv_dtype, per_request_kv_scale, accum_dtype):
    """The function giving one request and KV head's score and value dequantization scales.

    The score scale is the query's times the keys'; a 16-bit operand contributes 1. The
    scales are held in local variables: the pipelined scan would rename a let-bound scalar
    but not its uses.
    """
    q_fp8 = q_dtype != dtype
    kv_fp8 = kv_dtype != dtype

    def descales(QS, KS, VS, request, kv_head):
        if not kv_fp8:
            return 1.0, 1.0
        kv_at = (request, kv_head) if per_request_kv_scale else (0,)
        score = KS[kv_at] * QS[request, kv_head] if q_fp8 else KS[kv_at]
        return T.alloc_var(accum_dtype, init=score), T.alloc_var(accum_dtype, init=VS[kv_at])

    return descales


@target_cache(maxsize=32)
def _gqa_paged_varlen_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    dim: int,
    page_size: int,
    max_pages_per_req: int,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sm_scale: float,
    softcap: float,
    dtype: str,
    fuse_rope: bool,
    max_position: int,
    rotary_dim: int,
    rope_layout: str,
    has_sinks: bool,
    sm90: bool,
    q_dtype: str,
    kv_dtype: str,
    per_request_kv_scale: bool,
    producer_warpgroup: bool,
    split: bool,
    page_rows: int,
    row_stride: int,
    head_stride: int,
):
    """Build the paged packed-query attention program for one fixed set of call facts.

    *dtype* is the type the program computes and returns in; *q_dtype* and *kv_dtype* are the
    stored query and cache types, either *dtype* or FP8. With *split* the program cuts each
    row tile's key range into the chunk count its ``glse`` holds, one CTA per (row tile, KV
    head, chunk), for ``_gqa_paged_combine_kernel`` to merge.
    """
    accum_dtype = "float"
    group = heads // heads_kv
    softmax_scale = _softmax_scale(sm_scale, softcap)

    @tilelang.jit(
        out_idx=None if split else [-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            # Row i of the tile is query i // group of head i % group, which is injective
            # in i; the checker cannot prove it and reports the output store as a race.
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: not producer_warpgroup,
        },
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _func(block_M: int, block_N: int, num_stages: int, threads: int):
        total_q = T.dynamic("total_q")
        splits = T.dynamic("splits") if split else None
        pool_rows = T.dynamic("pool_rows")
        shape_q = (total_q, heads, dim)
        shape_kv = (pool_rows, heads_kv, dim)
        kv_scale_shape = (batch, heads_kv) if per_request_kv_scale else (1,)
        rope_shape = (max_position, rotary_dim // 2) if fuse_rope else (1, 1)
        tiling = GroupTiling(batch, block_M, rows_per_offset=group)
        load_q, scan_keys = _make_tile_parts(
            block_M,
            block_N,
            dim,
            group,
            is_causal,
            window_size_left,
            window_size_right,
            page_size,
            page_rows,
            sm_scale,
            softcap,
            dtype,
            accum_dtype,
            fuse_rope,
            rotary_dim,
            rope_layout,
            sm90 and producer_warpgroup,
            q_dtype,
            kv_dtype,
            num_stages,
        )
        kv_fp8 = kv_dtype != dtype
        descales = _make_descales(dtype, q_dtype, kv_dtype, per_request_kv_scale, accum_dtype)
        sink_scale = make_sink_scale(softmax_scale, accum_dtype, block_M, head_group=group)

        @T.macro
        def scan(
            Q,
            K,
            V,
            cache_seqlens,
            page_table,
            cu_seqlens_q,
            QS,
            KS,
            VS,
            rope_cos,
            rope_sin,
            Sinks,
            Output,
            glse,
            partial,
            tile_map,
            bx,
            by,
            bz,
        ):
            """Row tile *bx* of KV head *by* over key chunk *bz*: into ``Output`` unsplit, else
            into the chunk's ``partial`` rows and ``glse``, with the tile's decoded request in
            ``tile_map`` for the combine."""
            q_shared = T.alloc_shared([block_M, dim], dtype)
            k_shared = T.alloc_shared([block_N, dim], dtype)
            v_shared = T.alloc_shared([block_N, dim], dtype)
            tile_cum = T.alloc_shared([batch + 1], "int32")
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
            acc_o = T.alloc_fragment([block_M, dim], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)
            row_scale = T.alloc_fragment([block_M], accum_dtype)
            lo = T.alloc_local([1], "int32")
            hi = T.alloc_local([1], "int32")
            found = T.alloc_local([1], "int32")
            first_row = T.alloc_local([1], "int32")

            tiling.cumsum_offsets(cu_seqlens_q, tile_cum)
            if split:  # noqa: SIM102
                if (by == 0) & (bz == 0):
                    tile_map[bx, 0] = -1
            if bx < tile_cum[batch]:
                tiling.decode(bx, tile_cum, lo, hi, found, first_row)
                # FIXME(staged-rollout): the search results are bound to plain values.
                #
                # Broken invariant: values found before specialization reach every warp role.
                # Why: warp specialization hands the TMA producer uninitialized copies of
                #      the local buffers, and it hangs.
                # Cleanup: read found and first_row directly once TileLang's producer sees
                #   the written local buffers.
                request = found[0]
                row0 = first_row[0]
                q_start = cu_seqlens_q[request]
                q_len = cu_seqlens_q[request + 1] - q_start
                rows = q_len * group
                if split:  # noqa: SIM102
                    if (by == 0) & (bz == 0):
                        tile_map[bx, 0] = request
                        tile_map[bx, 1] = row0
                        tile_map[bx, 2] = q_start
                        tile_map[bx, 3] = rows
                kv_len = cache_seqlens[request]
                # Queries sit at the end of the cache: position i is key kv_len - q_len + i.
                align = kv_len - q_len
                qk_descale, v_descale = descales(QS, KS, VS, request, by)

                load_q(Q, rope_cos, rope_sin, q_shared, q_start, row0, rows, by, align)
                T.clear(acc_o)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity(accum_dtype))

                scan_keys(
                    K,
                    V,
                    page_table,
                    rope_cos,
                    rope_sin,
                    q_shared,
                    k_shared,
                    v_shared,
                    acc_s,
                    acc_s_cast,
                    acc_o,
                    scores_max,
                    scores_max_prev,
                    scores_scale,
                    scores_sum,
                    logsum,
                    request,
                    by,
                    row0,
                    rows,
                    q_len,
                    align,
                    kv_len,
                    qk_descale,
                    bz,
                    splits,
                )

                if has_sinks and not split:
                    sink_scale(scores_max, logsum, Sinks, by * group, row_scale, row0)
                else:
                    # One reciprocal per row, shared by all output channels.
                    for i in T.Parallel(block_M):
                        row_scale[i] = T.if_then_else(logsum[i] == 0, 0, 1.0 / logsum[i])
                if kv_fp8:
                    for i in T.Parallel(block_M):
                        row_scale[i] *= v_descale
                if split:
                    for i, d in T.Parallel(block_M, dim):
                        partial[bx, by, bz, i, d] = T.cast(acc_o[i, d] * row_scale[i], dtype)
                    for i in T.Parallel(block_M):
                        # A row this chunk saw no key for weighs nothing in the combine.
                        safe = T.if_then_else(logsum[i] == 0, 1, logsum[i])
                        glse[bx, by, bz, i] = T.if_then_else(
                            logsum[i] == 0,
                            -T.infinity(accum_dtype),
                            T.log2(safe) + scores_max[i] * softmax_scale,
                        )
                else:
                    for i, d in T.Parallel(block_M, dim):
                        if row0 + i < rows:
                            r = row0 + i
                            Output[q_start + r // group, by * group + r % group, d] = (
                                acc_o[i, d] * row_scale[i]
                            )

        if not split:

            @T.prim_func
            def gqa_paged_varlen(
                Q: T.Tensor(shape_q, q_dtype),
                K: kv_pool_type(shape_kv, kv_dtype, row_stride, head_stride),
                V: kv_pool_type(shape_kv, kv_dtype, row_stride, head_stride),
                cache_seqlens: T.Tensor([batch], T.int32),
                page_table: T.Tensor([batch, max_pages_per_req], T.int32),
                cu_seqlens_q: T.Tensor([batch + 1], T.int32),
                QS: T.Tensor([batch, heads_kv], accum_dtype),
                KS: T.Tensor(kv_scale_shape, accum_dtype),
                VS: T.Tensor(kv_scale_shape, accum_dtype),
                rope_cos: T.Tensor(rope_shape, dtype),
                rope_sin: T.Tensor(rope_shape, dtype),
                Sinks: T.Tensor([heads], "float32"),
                Output: T.Tensor(shape_q, dtype),
            ):
                with T.Kernel(
                    tiling.tile_upper_bound(total_q * group), heads_kv, threads=threads
                ) as (bx, by):
                    scan(
                        Q,
                        K,
                        V,
                        cache_seqlens,
                        page_table,
                        cu_seqlens_q,
                        QS,
                        KS,
                        VS,
                        rope_cos,
                        rope_sin,
                        Sinks,
                        Output,
                        None,
                        None,
                        None,
                        bx,
                        by,
                        0,
                    )

            return gqa_paged_varlen

        tiles = T.dynamic("tiles")
        shape_lse = (tiles, heads_kv, splits, block_M)
        shape_partial = (tiles, heads_kv, splits, block_M, dim)
        # Each row tile's request, first row, first query and the request's rows, or a request
        # of -1 past the packing's tiles: the scan has decoded them, and the combine reads them
        # instead of rebuilding the tile prefix.
        shape_map = (tiles, 4)

        @T.prim_func
        def gqa_paged_varlen_split(
            Q: T.Tensor(shape_q, q_dtype),
            K: kv_pool_type(shape_kv, kv_dtype, row_stride, head_stride),
            V: kv_pool_type(shape_kv, kv_dtype, row_stride, head_stride),
            cache_seqlens: T.Tensor([batch], T.int32),
            page_table: T.Tensor([batch, max_pages_per_req], T.int32),
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),
            QS: T.Tensor([batch, heads_kv], accum_dtype),
            KS: T.Tensor(kv_scale_shape, accum_dtype),
            VS: T.Tensor(kv_scale_shape, accum_dtype),
            rope_cos: T.Tensor(rope_shape, dtype),
            rope_sin: T.Tensor(rope_shape, dtype),
            Sinks: T.Tensor([heads], "float32"),
            glse: T.Tensor(shape_lse, accum_dtype),
            partial: T.Tensor(shape_partial, dtype),
            tile_map: T.Tensor(shape_map, T.int32),
        ):
            with T.Kernel(tiles, heads_kv, splits, threads=threads) as (bx, by, bz):
                # TileLang's default split, stated: it takes the producer's stored chunk bounds
                # for a SIMT copy and would leave the registers even.
                T.annotate_producer_reg_dealloc(24)
                T.annotate_consumer_reg_alloc(CONSUMER_REGISTERS)
                scan(
                    Q,
                    K,
                    V,
                    cache_seqlens,
                    page_table,
                    cu_seqlens_q,
                    QS,
                    KS,
                    VS,
                    rope_cos,
                    rope_sin,
                    Sinks,
                    None,
                    glse,
                    partial,
                    tile_map,
                    bx,
                    by,
                    bz,
                )

        return gqa_paged_varlen_split

    return _func


@target_cache(maxsize=32)
def _gqa_paged_combine_kernel(
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: str,
    has_sinks: bool,
    block_M: int,
    counts: tuple[int, ...],
):
    """Build the program that merges the chunks of the split scan into the output.

    It holds one kernel per chunk count in *counts*, each with its chunk loops unrolled, and
    a launch runs the kernel of the count ``glse`` carries. It reads the tile map the scan
    wrote.
    """
    accum_dtype = "float"
    group = heads // heads_kv
    # Below this a split saw no key at all. A threshold, not an equality with -inf: fast math
    # folds comparisons with infinity away.
    no_key_lse = -1.0e30

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            # Row i of the tile is query i // group of head i % group, which is injective
            # in i; the checker cannot prove it and reports the output store as a race.
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _func(counts: tuple[int, ...]):
        total_q = T.dynamic("total_q")
        tiles = T.dynamic("tiles")
        splits = T.dynamic("splits")
        shape_q = (total_q, heads, dim)
        shape_lse = (tiles, heads_kv, splits, block_M)
        shape_partial = (tiles, heads_kv, splits, block_M, dim)
        # Rows one combine CTA merges: its threads each read one 16-byte vector of a 16-bit
        # partial row per chunk, in a power of two that divides the query tile, and at least
        # the rows whose channels split evenly over the threads.
        combine_threads = 128
        vector_rows = max(1, combine_threads * 16 // (2 * dim))
        combine_rows = min(
            block_M,
            max(
                1 << (vector_rows.bit_length() - 1),
                combine_threads // math.gcd(dim, combine_threads),
            ),
        )

        @T.macro
        def merge(Sinks, glse, partial, tile_map, Output, count: int):
            with T.Kernel(tiles, heads_kv, block_M // combine_rows, threads=combine_threads) as (
                bx,
                by,
                bm,
            ):
                # Each row's weight per chunk, computed row-parallel and stored split-major, so
                # the threads of one chunk write consecutive words.
                weight = T.alloc_shared([count, combine_rows], accum_dtype)
                lse_max = T.alloc_fragment([combine_rows], accum_dtype)
                total = T.alloc_fragment([combine_rows], accum_dtype)
                o_accum = T.alloc_fragment([combine_rows, dim], accum_dtype)
                # Variables, so the code reads them once rather than at every use. The first row
                # of this CTA's block is m0 within the tile, row0 within the request.
                m0 = bm * combine_rows
                request = T.alloc_var("int32", init=tile_map[bx, 0])
                row0 = T.alloc_var("int32", init=tile_map[bx, 1] + m0)
                q_start = T.alloc_var("int32", init=tile_map[bx, 2])
                rows = T.alloc_var("int32", init=tile_map[bx, 3])
                if (request >= 0) & (row0 < rows):
                    for i in T.Parallel(combine_rows):
                        sink = Sinks[by * group + (row0 + i) % group] * LOG2E
                        lse_max[i] = -T.infinity(accum_dtype)
                        for k in T.unroll(count):
                            lse_max[i] = T.max(lse_max[i], glse[bx, by, k, m0 + i])
                        if has_sinks:
                            lse_max[i] = T.max(lse_max[i], sink)
                        # Weights relative to the max keep the normalization term from
                        # rounding away.
                        total[i] = 0
                        for k in T.unroll(count):
                            total[i] += T.exp2(glse[bx, by, k, m0 + i] - lse_max[i])
                        if has_sinks:
                            total[i] += T.exp2(sink - lse_max[i])
                        total[i] = T.log2(total[i]) + lse_max[i]
                        for k in T.unroll(count):
                            # A row no chunk saw a key for, or an infinite sink, is zero.
                            weight[k, i] = T.if_then_else(
                                (lse_max[i] < T.cast(no_key_lse, accum_dtype))
                                | ((lse_max[i] == T.infinity(accum_dtype)) if has_sinks else False),
                                0,
                                T.exp2(glse[bx, by, k, m0 + i] - total[i]),
                            )
                    T.clear(o_accum)
                    for k in T.unroll(count):
                        for i, d in T.Parallel(combine_rows, dim):
                            if row0 + i < rows:
                                o_accum[i, d] += partial[bx, by, k, m0 + i, d] * weight[k, i]
                    for i, d in T.Parallel(combine_rows, dim):
                        if row0 + i < rows:
                            r = row0 + i
                            Output[q_start + r // group, by * group + r % group, d] = o_accum[i, d]

        @T.prim_func
        def gqa_paged_combine(
            Sinks: T.Tensor([heads], "float32"),
            glse: T.Tensor(shape_lse, accum_dtype),
            partial: T.Tensor(shape_partial, dtype),
            tile_map: T.Tensor((tiles, 4), T.int32),
            Output: T.Tensor(shape_q, dtype),
        ):
            for count in counts:
                if splits == count:
                    # The buffers again at this count's extent, so the kernel's strides are
                    # constants.
                    lse = T.Tensor((tiles, heads_kv, count, block_M), accum_dtype, glse.data)
                    chunks = T.Tensor((tiles, heads_kv, count, block_M, dim), dtype, partial.data)
                    merge(Sinks, lse, chunks, tile_map, Output, count)

        return gqa_paged_combine

    return _func(counts)


class GQAPagedFwdKernel(Kernel, GQAPagedFwdInterface):
    """Paged attention over packed queries of any per-request length, or a restricted window."""

    supported_archs: list[int] = [80, 89, 90]

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """Why *call* is outside this implementation's region, or ``None`` when it is inside.

        It serves every call computed in float16 or bfloat16 whose query and cache are of
        that dtype, or whose cache, and optionally query, are FP8: any mix of per-request
        query lengths, any positive page size, both window bounds, causal and bidirectional.
        Rotary positions follow each request's logical cache.
        """
        if call.dtype not in ATTENTION_DTYPES:
            return "requires a float16 or bfloat16 output"
        if call.cache_dtype not in (call.dtype, torch.float8_e4m3fn):
            return "requires a cache of the output dtype or FP8"
        if call.query_dtype not in (None, call.dtype, call.cache_dtype):
            return "requires a query of the output dtype or, over an FP8 cache, FP8"
        if call.page_size <= 0:
            return "requires a positive page size"
        if (reason := tensor_core_dim_refusal(call)) is not None:
            return reason
        return None

    @staticmethod
    def _converts_wide_tiles(cache_dtype: torch.dtype | None, dim: int) -> bool:
        """Whether the consumers convert FP8 key tiles wider than 128 channels; before SM90
        such a tile needs two warpgroups (one would hold a 256-register accumulator)."""
        return cache_dtype == torch.float8_e4m3fn and dim > 128

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """The packed totals are absent: the kernel reads them from the tensors it is handed,
        so one object serves every packing of these call facts. The device index is in the
        identity, because the kernel is compiled for its architecture."""
        index = call.device_index
        args = dict(
            **paged_args(call),
            window_size_left=call.window_size_left,
            window_size_right=call.window_size_right,
            cache_dtype=call.cache_dtype or call.dtype,
            # RoPE and a wide FP8 cache redo per-tile work on K; amortise it when the
            # packing averages at least 128 query/head rows per request.
            rows_fill_tile=(
                call.is_uniform and call.max_seqlen_q * call.heads // call.heads_kv >= 128
            )
            or (
                (call.fuse_rope or cls._converts_wide_tiles(call.cache_dtype, call.dim))
                and call.max_seqlen_q * call.heads // call.heads_kv >= 128 * call.batch
            ),
            has_sinks=call.has_sinks,
            **rope_args(call),
        )
        return (*args.values(), index), lambda: cls(**args, device_index=index)

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        dim: int,
        page_size: int,
        max_pages_per_req: int,
        is_causal: bool,
        window_size_left: int = -1,
        window_size_right: int = -1,
        dtype: torch.dtype = torch.float16,
        query_dtype: torch.dtype | None = None,
        cache_dtype: torch.dtype | None = None,
        per_request_kv_scale: bool = False,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        rows_fill_tile: bool = False,
        has_sinks: bool = False,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        check_head_groups(heads, heads_kv)
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if max_pages_per_req <= 0:
            raise ValueError("max_pages_per_req must be positive")
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.dim = dim
        self.page_size = page_size
        self.max_pages_per_req = max_pages_per_req
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.dtype = dtype
        self.query_dtype = query_dtype or dtype
        self.cache_dtype = cache_dtype or dtype
        self.per_request_kv_scale = per_request_kv_scale
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.rows_fill_tile = rows_fill_tile
        self.has_sinks = has_sinks
        device = torch.device("cuda", self.device_index)
        self._unused_sinks = torch.empty(heads, dtype=torch.float32, device=device)
        self.fuse_rope = fuse_rope
        self.max_position = max_position
        self.rotary_dim = rotary_dim or dim
        self.rope_layout = rope_layout
        self._unused_rope = torch.empty((1, 1), dtype=dtype, device=device)
        # Stand-ins for the scales of a 16-bit operand, which the program never reads.
        kv_scale_shape = (batch, heads_kv) if per_request_kv_scale else (1,)
        self._unit_scales = (
            torch.ones((batch, heads_kv), dtype=torch.float32, device=device),
            torch.ones(kv_scale_shape, dtype=torch.float32, device=device),
            torch.ones(kv_scale_shape, dtype=torch.float32, device=device),
        )
        # Read once: reading it per call costs more than the kernel does on a short row.
        target = self.build_target
        self._processors = target.sm_count
        self._sm_shared_bytes = target.smem_per_sm
        # The SM keeps the difference from the per-block opt-in limit for each resident CTA.
        self._cta_reserved_bytes = target.smem_per_sm - target.smem_budget
        self._sm_threads = target.threads_per_sm
        self._builder_args = (
            batch,
            heads,
            heads_kv,
            dim,
            page_size,
            max_pages_per_req,
            is_causal,
            window_size_left,
            window_size_right,
            self.sm_scale,
            softcap,
            self.dtype_str,
            fuse_rope,
            max_position,
            self.rotary_dim,
            rope_layout,
            has_sinks,
            # A producer warpgroup specializes the scan on SM90 only, which decides how the
            # key tile the cache end cuts drops its stale rows.
            target.arch >= 90,
            self.dtype_to_str(self.query_dtype),
            self.dtype_to_str(self.cache_dtype),
            per_request_kv_scale,
        )
        self._supply_prog = self._make_supply_prog()
        self.init_config()

    @property
    def kernel(self):
        """The unsplit scan for the configured tile, with the warp roles that tile wants."""
        return self._unsplit_builder(self.config or self.default_config, self.page_size, 0, 0)

    def _unsplit_builder(self, config: dict, page_rows: int, row_stride: int, head_stride: int):
        """The unsplit scan's builder for *config*'s tile, with the warp roles it wants."""
        # TileLang infers a producer warpgroup for the key-tile copy, which doubles the block
        # and takes registers per thread to 240. A single warpgroup scanning a key tile of at
        # most one WGMMA's rows runs faster without it; a wider key tile and the two-warpgroup
        # query tile keep it, and so does the split scan, whose chunk is too short to absorb
        # the copy any other way.
        producer = config["threads"] > WARPGROUP_THREADS or config["block_N"] > WGMMA_ROWS
        return _gqa_paged_varlen_kernel(
            *self._builder_args, producer, False, page_rows, row_stride, head_stride
        )

    def _shared_bytes(self, config: dict) -> int:
        """Shared memory the program allocates for *config*: the query rows, a K and a V tile
        per stage, and the per-request tile offsets."""
        rows = config["block_M"] + 2 * config["num_stages"] * config["block_N"]
        return rows * self.dim * self.dtype.itemsize + 4 * (self.batch + 1)

    @property
    def default_config(self) -> dict:
        """The 128-row query tile for full requests (average fill with RoPE), 64 otherwise,
        over the widest key tile up to 128 rows that one page holds, or, where a tile row is
        128 bytes or less, a width the page does not hold so the tile is gathered. A page
        under 32 rows holds no contiguous tile and gathers 64.
        """
        page = self.page_size
        # A tile row of 128 bytes or less leaves the contiguous copy too little to move per
        # row, so a gathered width beats every contiguous one. The tile is then the narrowest such
        # width where a window bounds the key range, and 80 rows where none does.
        if self.dim * self.dtype.itemsize <= 128:
            bounded = self.window_size_left >= 0 or self.window_size_right >= 0
            order = (48, 64, 80, 96) if bounded else (80, 96, 64, 48)
            block_n = next((n for n in order if page % n != 0), 64)
        else:
            held = [n for n in (128, 64, 48, 32) if page % n == 0]
            block_n = held[0] if held else 64
        wide = self.rows_fill_tile
        if wide and block_n < WGMMA_ROWS:
            # A key tile below one WGMMA's rows leaves the score accumulator small enough that
            # the wide query tile still fills two consumer warpgroups, which is half again the
            # warp slots.
            tile = {
                "block_M": 2 * WGMMA_ROWS,
                "block_N": block_n,
                "num_stages": 3,
                "threads": 2 * WARPGROUP_THREADS,
            }
        elif wide:
            # One warpgroup over the wide query tile holds the fp32 score tile, its 16-bit
            # copy and the fp32 output accumulator. On SM90, once they fill a consumer
            # thread's registers they spill, and a second warpgroup halves them; where they
            # fit, one warpgroup runs faster.
            block_m = 2 * WGMMA_ROWS
            row_bytes = block_n * (4 + self.dtype.itemsize) + 4 * self.dim
            registers = block_m * row_bytes // (4 * WARPGROUP_THREADS)
            if self.build_target.arch >= 90:
                split = registers >= CONSUMER_REGISTERS
            else:
                split = self._converts_wide_tiles(self.cache_dtype, self.dim)
            tile = {
                "block_M": block_m,
                "block_N": block_n,
                "num_stages": 2,
                "threads": (2 if split else 1) * WARPGROUP_THREADS,
            }
        else:
            tile = {
                "block_M": WGMMA_ROWS,
                "block_N": block_n,
                "num_stages": 2,
                "threads": WARPGROUP_THREADS,
            }
        # Zero reads the chunk count from the launch geometry; a positive value pins it.
        tile["num_split"] = 0
        candidates = [
            tile,
            {**tile, "num_stages": 1},
            {**tile, "block_N": min(block_n, 16), "num_stages": 1},
        ]
        if tile["block_M"] > WGMMA_ROWS:
            candidates.append(
                {**candidates[-1], "block_M": WGMMA_ROWS, "threads": WARPGROUP_THREADS}
            )
        cap = self.build_target.smem_budget
        for config in candidates:
            if self._shared_bytes(config) <= cap:
                return config
        raise ValueError(
            f"{type(self).__name__} needs {self._shared_bytes(candidates[-1])} bytes of shared "
            f"memory at head dimension {self.dim}; the device grants {cap}"
        )

    @property
    def autotune_configs(self) -> list[dict]:
        # A warpgroup owns WGMMA_ROWS rows of the score tile, so a second one needs twice that.
        cap = self.build_target.smem_budget
        configs = [
            {
                "block_M": block_m,
                "block_N": block_n,
                "num_stages": stages,
                "threads": threads,
            }
            for block_m, threads in (
                (WGMMA_ROWS, WARPGROUP_THREADS),
                (2 * WGMMA_ROWS, WARPGROUP_THREADS),
                (2 * WGMMA_ROWS, 2 * WARPGROUP_THREADS),
            )
            # The gather reads any width, so the sweep is not restricted to the page's own.
            for block_n in (16, 32, 48, 64, 80, 96, 128)
            for stages in (1, 2, 3, 4)
        ]
        return [c for c in configs if self._shared_bytes(c) <= cap]

    def _make_supply_prog(self):
        """Supply one complete packed call while autotuning.

        Every tensor is built here: the query and the two pools carry a packed total this
        kernel reads at run time, which the automatic supplier cannot draw from a symbolic
        extent, and the lengths and the page table decide how many key tiles run at all.
        """
        batch, width, page_size = self.batch, self.max_pages_per_req, self.page_size
        heads, heads_kv, dim, dtype = self.heads, self.heads_kv, self.dim, self.dtype
        # One row tile of query tokens a request, against the cache its table spans: a
        # synthetic tuning point, not a claim about any packing.
        tokens_per_request = 8
        cache_len = (
            min(width * page_size, self.max_position) if self.fuse_rope else width * page_size
        )
        tokens_per_request = min(tokens_per_request, cache_len)

        def supply_prog(params):
            if len(params) != 12:
                raise RuntimeError(
                    f"autotuning {type(self).__name__} expects q, the two pools, the cache "
                    f"lengths, the page table, query offsets, three scales, rotary tables "
                    f"and sinks, got {len(params)} "
                    f"parameters"
                )
            device = torch.device("cuda", self.device_index)
            total_q = batch * tokens_per_request
            pool_pages = batch * width
            pool = torch.randn(
                pool_pages * page_size, heads_kv, dim, dtype=dtype, device=device
            ).to(self.cache_dtype)
            return [
                torch.randn(total_q, heads, dim, dtype=dtype, device=device).to(self.query_dtype),
                pool,
                pool.clone(),
                torch.full((batch,), cache_len, dtype=torch.int32, device=device),
                torch.arange(pool_pages, dtype=torch.int32, device=device).view(batch, width),
                torch.arange(
                    0,
                    total_q + tokens_per_request,
                    tokens_per_request,
                    dtype=torch.int32,
                    device=device,
                ),
                *self._unit_scales,
                torch.ones((self.max_position, self.rotary_dim // 2), dtype=dtype, device=device)
                if self.fuse_rope
                else self._unused_rope,
                torch.zeros((self.max_position, self.rotary_dim // 2), dtype=dtype, device=device)
                if self.fuse_rope
                else self._unused_rope,
                torch.zeros(heads, dtype=torch.float32, device=device),
            ]

        return supply_prog

    @property
    def autotune_supply_prog(self):
        return self._supply_prog

    def _tile_bound(self, total_q: int, block_m: int) -> int:
        """Row tiles this packing can need, at most one partial tile per request.

        The grid and the partial buffers take this bound; a tile past the count the kernel
        finds at run time exits. Read from the shapes, because summing the offsets would
        synchronize with the device on every call.
        """
        return total_q * (self.heads // self.heads_kv) // block_m + self.batch

    def _tile_estimate(self, total_q: int, block_m: int) -> int:
        """Row tiles this packing is likely to launch, for the split count to be read against.

        At least the tiles the packed rows need and the requests that can hold a token; exact
        for a packing of one-token requests.
        """
        rows = total_q * (self.heads // self.heads_kv)
        return max(min(self.batch, total_q), -(-rows // block_m), 1)

    def _sm_holds(self, config: dict) -> int:
        """Split-scan CTAs of *config* one SM holds where the scan gathers or rotates keys; one
        where it copies them unrotated."""
        if self.page_size % config["block_N"] == 0 and not self.fuse_rope:
            return 1
        footprint = self._shared_bytes(config) + self._cta_reserved_bytes
        return min(self._sm_shared_bytes // footprint, self._sm_threads // config["threads"])

    def _split_counts(self, config: dict, few: bool) -> tuple[int, ...]:
        """The chunk counts the combine holds a kernel for: the one *config* pins, else every
        count above one that ``_splits_for`` gives to a tile estimate below the request count
        where *few*, at or above it otherwise.

        ``_splits_for`` gives one chunk once the row tiles' CTAs outnumber those the SMs hold,
        so the tile counts up to there give them all.
        """
        if config.get("num_split"):
            return (config["num_split"],)
        if few:
            tiles = range(1, self.batch)
        else:
            last = self._processors * self._sm_holds(config) // self.heads_kv + 1
            tiles = range(self.batch, max(last, self.batch) + 1)
        return tuple(sorted({self._splits_for(t, config) for t in tiles} - {1}))

    def _splits_for(self, tiles: int, config: dict) -> int:
        """Cover the SMs, then grow towards residency while chunks average eight key tiles.

        The key range is the page table's span, bounded by a left window, and the count never
        exceeds its key tiles. Without RoPE, the count past covering the SMs is capped at the
        square root of ``key_tiles * block_N / block_M``, where a further split adds more combine
        reads than it removes from the scan.
        """
        resident = tiles * self.heads_kv
        processors = self._processors
        block_n = config["block_N"]
        copied = self.page_size % block_n == 0
        holds = self._sm_holds(config)
        fill = processors * holds // resident
        cover = max(1, processors // resident if copied else -(-processors // resident))
        start = cover
        if not copied and -(-resident * start // processors) >= holds:
            start = max(start, fill)
        keys = self.max_pages_per_req * self.page_size
        if self.window_size_left >= 0 and (self.is_causal or self.window_size_right >= 0):
            right = 0 if self.is_causal else self.window_size_right
            keys = min(keys, self.window_size_left + right + config["block_M"])
        key_tiles = -(-keys // block_n)
        min_chunk_tiles = 8
        splits = max(start, min(fill, key_tiles // min_chunk_tiles))
        if not self.fuse_rope:
            splits = min(splits, max(cover, math.isqrt(key_tiles * block_n // config["block_M"])))
        return max(1, min(key_tiles, splits))

    def forward(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        cache_seqlens: torch.Tensor,
        page_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = q.contiguous()
        sinks = sinks if self.has_sinks else self._unused_sinks
        rope_cos = rope_cos if self.fuse_rope else self._unused_rope
        rope_sin = rope_sin if self.fuse_rope else self._unused_rope
        scales = tuple(
            t if t is not None else unit
            for t, unit in zip((q_scale, k_scale, v_scale), self._unit_scales, strict=True)
        )
        c = self.config
        tiles = self._tile_bound(q.shape[0], c["block_M"])
        estimate = self._tile_estimate(q.shape[0], c["block_M"])
        splits = c.get("num_split") or self._splits_for(estimate, c)
        k_pool, v_pool, layout = kv_pool_views(k_pool, v_pool)
        program = self.program(self._compile, splits > 1, *layout)
        if splits == 1:
            return program(
                q,
                k_pool,
                v_pool,
                cache_seqlens,
                page_table,
                cu_seqlens_q,
                *scales,
                rope_cos,
                rope_sin,
                sinks,
            )
        glse = torch.empty(
            (tiles, self.heads_kv, splits, c["block_M"]), dtype=torch.float32, device=q.device
        )
        partial = torch.empty(
            (tiles, self.heads_kv, splits, c["block_M"], self.dim),
            dtype=self.dtype,
            device=q.device,
        )
        tile_map = torch.empty((tiles, 4), dtype=torch.int32, device=q.device)
        program(
            q,
            k_pool,
            v_pool,
            cache_seqlens,
            page_table,
            cu_seqlens_q,
            *scales,
            rope_cos,
            rope_sin,
            sinks,
            glse,
            partial,
            tile_map,
        )
        out = torch.empty((q.shape[0], self.heads, self.dim), dtype=self.dtype, device=q.device)
        # Fewer query tokens than requests give the only estimates below the request count.
        few = estimate < self.batch
        self.program(self._compile_combine, few)(sinks, glse, partial, tile_map, out)
        return out

    def _compile(self, cfg: dict, split: bool, page_rows: int, row_stride: int, head_stride: int):
        """The scan for *cfg*'s tile: unsplit, or cut into the chunk count its call passes."""
        tile = (cfg["block_M"], cfg["block_N"], cfg["num_stages"], cfg["threads"])
        if not split:
            return self._unsplit_builder(cfg, page_rows, row_stride, head_stride)(*tile)
        # The split scan keeps its producer warpgroup.
        builder = _gqa_paged_varlen_kernel(
            *self._builder_args, True, True, page_rows, row_stride, head_stride
        )
        return builder(*tile)

    def _compile_combine(self, cfg: dict, few: bool):
        """The merge of *cfg*'s split scan, for every chunk count it can take on the side of
        the request count *few* names."""
        return _gqa_paged_combine_kernel(
            self.heads,
            self.heads_kv,
            self.dim,
            self.dtype_str,
            self.has_sinks,
            cfg["block_M"],
            self._split_counts(cfg, few),
        )
