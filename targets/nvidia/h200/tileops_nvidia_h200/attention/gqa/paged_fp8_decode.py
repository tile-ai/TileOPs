"""SM90 grouped-query attention over a paged FP8 cache, for packings of few query rows a request.

One CTA owns one KV head, a tile of one request's packed rows and one chunk of its key range.
Row ``r`` of a request is query position ``r // group`` of head ``kv_head * group + r % group``.
A 64-row tile holds the rows on the WGMMA M extent; a narrower tile holds the keys there.
Chunks of one row tile combine by their log-sum-exp in a second kernel.
"""

import functools
import operator

import tilelang
import tilelang.language as T
import torch
from tilelang.layout import make_swizzled_layout

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E, WARPGROUP_THREADS, WGMMA_ROWS
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.attention import AttentionCall, GQAPagedFwdInterface
from tileops_nvidia_h200.attention._common import (
    ATTENTION_DTYPES,
    nonpositive_scale_refusal,
    paged_args,
)
from tileops_nvidia_h200.attention.gqa.fp8_widen import widen_fp8_tile
from tileops_nvidia_h200.attention.gqa.paged_layout import kv_pool_type, kv_pool_views
from tileops_nvidia_h200.grouped_tiling import GroupTiling
from tileops_nvidia_h200.tiling import align_up

__all__ = ["GQAPagedFP8DecodeKernel"]


@target_cache(maxsize=32)
def _gqa_paged_fp8_decode_kernel(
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
    q_dtype: str,
    per_request_kv_scale: bool,
    page_rows: int,
    row_stride: int,
    head_stride: int,
):
    """Build the split decode program for one fixed set of call facts."""
    fp8_dtype = "float8_e4m3fn"
    accum = "float"
    group = heads // heads_kv
    q_fp8 = q_dtype != dtype
    # The type the tensor cores multiply in. An e4m3 value converts exactly into either
    # 16-bit type, and into float16 in one instruction, so an FP8 query multiplies in float16
    # whatever the output type; a 16-bit query fixes it.
    wide = "float16" if q_fp8 else dtype
    use_softcap = softcap > 0.0
    # exp2 of a score times this is exp of the scaled score; a softcap applies the scale first.
    softmax_scale = LOG2E if use_softcap else sm_scale * LOG2E
    # Below this a chunk saw no key. A threshold, not an equality with -inf: fast math folds
    # comparisons with infinity away.
    no_key = -1.0e30
    consumers = WARPGROUP_THREADS
    policy = T.GemmWarpPolicy.FullRow

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            # The roles meet at mbarriers and named barriers of their own threads; a block-wide
            # barrier the pass inserts would wait for threads that never reach it.
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            # Row i of the tile is query i // group of head i % group, which is injective
            # in i; the checker cannot prove it and reports the output store as a race.
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
            # The planner reads the roles' rings as live at different times and may overlap
            # them, while the copies of one role land beside the reads of another.
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _func(
        block_m: int,
        block_n: int,
        num_split: int,
        stages: int,
        cstages: int,
        producer_regs: int,
        consumer_regs: int,
        resident: int,
    ):
        rows_on_m = block_m == WGMMA_ROWS
        # Widened value stages: two with the rows on M, so one tile's value product runs while
        # the next one's values widen; one with the keys on M, whose consumer waits for its
        # value product, so more CTAs share a multiprocessor.
        vstages = 2 if rows_on_m else 1
        converters = WARPGROUP_THREADS - 32
        # The consumer warpgroup and, with the rows on M, a producer warpgroup whose first warp
        # copies and whose others widen the keys; with the keys on M, one copying warp, the
        # keys widening in the consumer's registers.
        threads = WARPGROUP_THREADS + (WARPGROUP_THREADS if rows_on_m else 32)
        total_q = T.dynamic("total_q")
        pool_rows = T.dynamic("pool_rows")
        tiles = T.dynamic("tiles")
        shape_q = (total_q, heads, dim)
        shape_kv = (pool_rows, heads_kv, dim)
        kv_scale_shape = (batch, heads_kv) if per_request_kv_scale else (1,)
        shape_lse = (tiles, heads_kv, num_split, block_m)
        shape_partial = (tiles, heads_kv, num_split, block_m, dim)
        tiling = GroupTiling(batch, block_m, rows_per_offset=group)
        # A key tile is part of one page or a run of whole pages: one copy per page.
        box = min(block_n, page_size)
        boxes = block_n // box
        split = num_split > 1

        @T.macro
        def cap_and_mask(
            scores,
            keys_on_m: bool,
            key0,
            kv_len,
            first_q,
            last_q,
            row0,
            align,
            qk_descale,
            item_scale,
        ):
            """Bring the score tile at *key0*, held rows-by-keys or (keys on M) keys-by-rows, to
            log2 units by item_scale, softcapped first when there is one, then send the scores
            of keys a row does not see to -inf. The scale applies before the mask, so no scale,
            zero included, multiplies an infinity."""
            if use_softcap:
                for i, j in T.Parallel(block_m, block_n):
                    at = (j, i) if keys_on_m else (i, j)
                    scores[at] = (
                        item_scale
                        * T.cast(softcap, accum)
                        * T.tanh(scores[at] * qk_descale * T.cast(sm_scale / softcap, accum))
                    )
            else:
                for i, j in T.Parallel(block_m, block_n):
                    at = (j, i) if keys_on_m else (i, j)
                    scores[at] = scores[at] * item_scale
            # A tile wholly inside every row's visible range keeps every score; its upper bound
            # is set by the tile's first row and its lower by its last.
            bounds = [key0 + block_n > kv_len]
            if is_causal:
                bounds.append(key0 + block_n > first_q + 1)
            elif window_size_right >= 0:
                bounds.append(key0 + block_n > first_q + window_size_right + 1)
            if window_size_left >= 0:
                bounds.append(key0 < last_q - window_size_left)
            if functools.reduce(operator.or_, bounds):
                for i, j in T.Parallel(block_m, block_n):
                    at = (j, i) if keys_on_m else (i, j)
                    hidden = [key0 + j >= kv_len]
                    if is_causal:
                        hidden.append(key0 + j > (row0 + i) // group + align)
                    if window_size_left >= 0:
                        hidden.append(key0 + j < (row0 + i) // group + align - window_size_left)
                    if window_size_right >= 0:
                        hidden.append(key0 + j > (row0 + i) // group + align + window_size_right)
                    scores[at] = T.if_then_else(
                        functools.reduce(operator.or_, hidden), -T.infinity(accum), scores[at]
                    )

        @T.macro
        def softmax(
            acc_s,
            red,
            row_max,
            row_max_prev,
            rescale,
            partial_sums,
            key0,
            kv_len,
            first_q,
            last_q,
            row0,
            align,
            qk_descale,
            item_scale,
        ):
            """Fold the rows-by-keys score tile at *key0* into the running maxima and sums,
            leaving its probabilities in acc_s and the factor that rescales earlier tiles in
            rescale."""
            cap_and_mask(
                acc_s, False, key0, kv_len, first_q, last_q, row0, align, qk_descale, item_scale
            )
            T.copy(row_max, row_max_prev)
            # Two levels, so each thread's maximum is a tree, not one chain of block_n.
            T.reduce_max(T.reshape(acc_s, [block_m, block_n // 8, 8]), red, dim=1, clear=True)
            T.reduce_max(red, row_max, dim=1, clear=False)
            # Keep each row's maximum until it grows by 2^8, so its probabilities stay below 256,
            # exact in either 16-bit type, and most tiles skip the rescale; rescale holds the factor
            # that brings earlier tiles to the kept maximum.
            for i in T.Parallel(block_m):
                row_max[i] = T.max(row_max[i], T.cast(-1e38, accum))
                row_max[i] = T.if_then_else(
                    row_max[i] - row_max_prev[i] > 8.0, row_max[i], row_max_prev[i]
                )
                rescale[i] = T.exp2(row_max_prev[i] - row_max[i])
            for i, j in T.Parallel(block_m, block_n):
                acc_s[i, j] = T.exp2(acc_s[i, j] - row_max[i])
            # Each thread sums the columns it holds; the rows reduce once, after the last tile.
            for i, j in T.Parallel(block_m, 16):
                partial_sums[i, j] *= rescale[i]
            for u in T.unroll(block_n // 16):
                for i, j in T.Parallel(block_m, 16):
                    partial_sums[i, j] += acc_s[i, j + u * 16]

        @T.macro
        def store(
            acc,
            keys_on_m: bool,
            row_max,
            logsum,
            row_sum,
            glse,
            partial,
            Output,
            v_descale,
            q_start,
            row0,
            rows,
            bx,
            by,
            bz,
        ):
            """Normalize the tile's output, held rows-by-dims or (keys on M) dims-by-rows, and
            store it: the chunk's partial and log-sum-exp when the range is split, else the
            output rows."""
            for i in T.Parallel(block_m):
                row_sum[i] = T.if_then_else(logsum[i] == 0, 0, v_descale / logsum[i])
            if split:
                for i, d in T.Parallel(block_m, dim):
                    held = acc[d, i] if keys_on_m else acc[i, d]
                    partial[bx, by, bz, i, d] = held * row_sum[i]
                for i in T.Parallel(block_m):
                    # The row's log2-sum-exp, -inf where it saw no key.
                    glse[bx, by, bz, i] = T.if_then_else(
                        logsum[i] == 0,
                        -T.infinity(accum),
                        T.log2(T.if_then_else(logsum[i] == 0, 1, logsum[i])) + row_max[i],
                    )
            else:
                for i, d in T.Parallel(block_m, dim):
                    if row0 + i < rows:
                        row = row0 + i
                        held = acc[d, i] if keys_on_m else acc[i, d]
                        Output[q_start + row // group, by * group + row % group, d] = T.cast(
                            held * row_sum[i], dtype
                        )

        @T.macro
        def scan(
            Q: T.Tensor(shape_q, q_dtype),
            K: kv_pool_type(shape_kv, fp8_dtype, row_stride, head_stride),
            V: kv_pool_type(shape_kv, fp8_dtype, row_stride, head_stride),
            cache_seqlens: T.Tensor([batch], T.int32),
            page_table: T.Tensor([batch, max_pages_per_req], T.int32),
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),
            QS: T.Tensor([batch, heads_kv], accum),
            KS: T.Tensor(kv_scale_shape, accum),
            VS: T.Tensor(kv_scale_shape, accum),
            glse: T.Tensor(shape_lse, accum),
            partial: T.Tensor(shape_partial, accum),
            Output: T.Tensor(shape_q, dtype),
        ):
            with T.Kernel(tiles, heads_kv, num_split, threads=threads) as (bx, by, bz):
                T.annotate_min_blocks_per_sm(resident)
                tile_cum = T.alloc_shared([batch + 1], "int32")
                valid = T.alloc_shared([stages], "int32")
                k_r = T.alloc_shared([stages, block_n, dim], fp8_dtype)
                v_r = T.alloc_shared([stages, block_n, dim], fp8_dtype)
                v_c = T.alloc_shared([vstages, block_n, dim], wide)
                layouts = {
                    k_r: make_swizzled_layout(k_r),
                    v_r: make_swizzled_layout(v_r),
                    v_c: make_swizzled_layout(v_c),
                }
                if rows_on_m:
                    k_c = T.alloc_shared([cstages, block_n, dim], wide)
                    layouts[k_c] = make_swizzled_layout(k_c)
                else:
                    # The products' B operands: the query rows and the probabilities.
                    q_s = T.alloc_shared([block_m, dim], wide)
                    p_s = T.alloc_shared([block_m, block_n], wide)
                    layouts[q_s] = make_swizzled_layout(q_s)
                    layouts[p_s] = make_swizzled_layout(p_s)
                T.annotate_layout(layouts)
                kr_ready = T.alloc_barrier([32] * stages)
                kr_free = T.alloc_barrier([converters if rows_on_m else consumers] * stages)
                vr_ready = T.alloc_barrier([32] * stages)
                vr_free = T.alloc_barrier([consumers] * stages)
                if rows_on_m:
                    kc_ready = T.alloc_barrier([converters] * cstages)
                    kc_free = T.alloc_barrier([consumers] * cstages)
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                found = T.alloc_local([1], "int32")
                first_row = T.alloc_local([1], "int32")

                tiling.cumsum_offsets(cu_seqlens_q, tile_cum)
                tx = T.get_thread_binding()
                if bx < tile_cum[batch]:
                    tiling.decode(bx, tile_cum, lo, hi, found, first_row)
                    request = found[0]
                    row0 = first_row[0]
                    q_start = cu_seqlens_q[request]
                    q_len = cu_seqlens_q[request + 1] - q_start
                    kv_len = cache_seqlens[request]
                    rows = q_len * group
                    # Queries sit at the end of the cache: position i is key kv_len - q_len + i.
                    align = kv_len - q_len
                    first_q = row0 // group + align
                    last_q = T.min(q_len - 1, (row0 + block_m - 1) // group) + align
                    key_end = T.alloc_var("int32", init=kv_len)
                    if is_causal:
                        key_end = T.min(kv_len, last_q + 1)
                    elif window_size_right >= 0:
                        key_end = T.min(kv_len, last_q + 1 + window_size_right)
                    key_start = T.alloc_var("int32", init=0)
                    if window_size_left >= 0:
                        key_start = T.max(0, first_q - window_size_left)
                    tile0 = key_start // block_n
                    span = T.max(0, T.ceildiv(key_end, block_n) - tile0)
                    # Whole key tiles per chunk, so a chunk boundary never splits one.
                    per_split = T.ceildiv(span, num_split)
                    chunk_tiles = T.max(0, T.min(per_split, span - bz * per_split))
                    first_tile = tile0 + bz * per_split
                    last_page = T.max(0, (kv_len - 1) // page_size)
                    kv_at = (request, by) if per_request_kv_scale else (0,)
                    qk_descale = T.alloc_var(
                        accum,
                        init=KS[kv_at] * QS[request, by] if q_fp8 else KS[kv_at],
                    )
                    v_descale = T.alloc_var(accum, init=VS[kv_at])
                    # A softcap reads the dequantized score; otherwise the descale joins the
                    # exponent.
                    item_scale = T.alloc_var(
                        accum, init=softmax_scale if use_softcap else softmax_scale * qk_descale
                    )

                    if rows_on_m and tx >= consumers:
                        T.set_max_nreg(producer_regs, 0)
                    if tx >= consumers and tx < consumers + 32:
                        for t in T.serial(chunk_tiles):
                            stage = t % stages
                            phase = (t // stages) % 2
                            key0 = (first_tile + t) * block_n
                            T.mbarrier_wait_parity(kr_free[stage], phase ^ 1)
                            # One copy a page; a page past the cache end repeats the last
                            # one, whose rows the mask and the value zeroing discard.
                            for b in T.unroll(boxes):
                                key = key0 + b * box
                                row = page_table[
                                    request, T.min(key // page_size, last_page)
                                ] * page_rows + (key % page_size)
                                T.tma_copy(
                                    K[row : row + box, by, :],
                                    k_r[stage, b * box : (b + 1) * box, :],
                                    barrier=kr_ready[stage],
                                )
                            T.mbarrier_arrive(kr_ready[stage])
                            T.mbarrier_wait_parity(vr_free[stage], phase ^ 1)
                            if tx == consumers:
                                valid[stage] = kv_len - key0
                            for b in T.unroll(boxes):
                                key = key0 + b * box
                                row = page_table[
                                    request, T.min(key // page_size, last_page)
                                ] * page_rows + (key % page_size)
                                T.tma_copy(
                                    V[row : row + box, by, :],
                                    v_r[stage, b * box : (b + 1) * box, :],
                                    barrier=vr_ready[stage],
                                )
                            T.mbarrier_arrive(vr_ready[stage])
                    if rows_on_m and tx >= consumers + 32:
                        for t in T.serial(chunk_tiles):
                            stage = t % stages
                            phase = (t // stages) % 2
                            key_stage = t % cstages
                            key_phase = (t // cstages) % 2
                            converter = tx - consumers - 32
                            T.mbarrier_wait_parity(kr_ready[stage], phase)
                            T.mbarrier_wait_parity(kc_free[key_stage], key_phase ^ 1)
                            widen_fp8_tile(
                                k_r, stage, k_c, key_stage, converter, None, converters, False
                            )
                            T.mbarrier_arrive(kr_free[stage])
                            # The consumer reads the tile through the async proxy.
                            T.fence_proxy_async()
                            T.mbarrier_arrive(kc_ready[key_stage])
                    with T.ws(0):
                        row_max = T.alloc_fragment([block_m], accum)
                        row_max_prev = T.alloc_fragment([block_m], accum)
                        rescale = T.alloc_fragment([block_m], accum)
                        logsum = T.alloc_fragment([block_m], accum)
                        row_sum = T.alloc_fragment([block_m], accum)
                        if rows_on_m:
                            T.set_max_nreg(consumer_regs, 1)
                            q_f = T.alloc_fragment([block_m, dim], wide)
                            acc_s = T.alloc_fragment([block_m, block_n], accum)
                            p_f = T.alloc_fragment([block_m, block_n], wide)
                            acc_o = T.alloc_fragment([block_m, dim], accum)
                            red = T.alloc_fragment([block_m, 8], accum)
                            partial_sums = T.alloc_fragment([block_m, 16], accum)
                            # The query is the register operand of every key product.
                            # The tile's query rows, zero past the request's rows.
                            for i, d in T.Parallel(block_m, dim):
                                row = T.min(row0 + i, rows - 1)
                                query = Q[q_start + row // group, by * group + row % group, d]
                                q_f[i, d] = T.if_then_else(
                                    row0 + i < rows,
                                    T.cast(query, wide) if q_fp8 else query,
                                    T.cast(0, wide),
                                )
                            T.clear(acc_o)
                            T.clear(partial_sums)
                            T.fill(row_max, -T.infinity(accum))
                            if chunk_tiles > 0:
                                T.mbarrier_wait_parity(kc_ready[0], 0)
                                T.wgmma_gemm(
                                    q_f,
                                    k_c[0, :, :],
                                    acc_s,
                                    transpose_B=True,
                                    policy=policy,
                                    clear_accum=True,
                                )
                                # Tile 0's values widen into stage 0 once no warp's value
                                # product reads it. A warp's WGMMA wait retires only its own
                                # share of a value product: every warp passes its wait for the
                                # one that read the stage before any warp writes it.
                                T.mbarrier_wait_parity(vr_ready[0], 0)
                                T.sync_threads(1, consumers)
                                widen_fp8_tile(v_r, 0, v_c, 0, tx, valid[0], consumers, dim == 128)
                                T.mbarrier_arrive(vr_free[0])
                                T.fence_proxy_async()
                                T.sync_threads(1, consumers)
                                T.wait_wgmma(0)
                                T.mbarrier_arrive(kc_free[0])
                                softmax(
                                    acc_s,
                                    red,
                                    row_max,
                                    row_max_prev,
                                    rescale,
                                    partial_sums,
                                    first_tile * block_n,
                                    kv_len,
                                    first_q,
                                    last_q,
                                    row0,
                                    align,
                                    qk_descale,
                                    item_scale,
                                )
                                T.copy(acc_s, p_f)
                                # Tile t's key product and value widening run beside tile t - 1's
                                # value product; tile t's softmax follows while the latter ends.
                                for t in T.serial(1, chunk_tiles):
                                    T.mbarrier_wait_parity(
                                        kc_ready[t % cstages], (t // cstages) % 2
                                    )
                                    T.wgmma_gemm(
                                        q_f,
                                        k_c[t % cstages, :, :],
                                        acc_s,
                                        transpose_B=True,
                                        policy=policy,
                                        clear_accum=True,
                                    )
                                    # A thread skips the rescale when no row's maximum moved.
                                    moved = T.alloc_var("int32", init=0)
                                    for i in T.Parallel(block_m):
                                        if rescale[i] != 1.0:
                                            moved = 1
                                    if moved == 1:
                                        for i, d in T.Parallel(block_m, dim):
                                            acc_o[i, d] *= rescale[i]
                                    T.wgmma_gemm(
                                        p_f,
                                        v_c[(t - 1) % vstages, :, :],
                                        acc_o,
                                        policy=policy,
                                        clear_accum=False,
                                    )
                                    value_stage = t % stages
                                    T.mbarrier_wait_parity(vr_ready[value_stage], (t // stages) % 2)
                                    T.sync_threads(1, consumers)
                                    widen_fp8_tile(
                                        v_r,
                                        value_stage,
                                        v_c,
                                        t % vstages,
                                        tx,
                                        valid[value_stage],
                                        consumers,
                                        dim == 128,
                                    )
                                    T.mbarrier_arrive(vr_free[value_stage])
                                    T.fence_proxy_async()
                                    T.sync_threads(1, consumers)
                                    T.wait_wgmma(1)
                                    T.mbarrier_arrive(kc_free[t % cstages])
                                    softmax(
                                        acc_s,
                                        red,
                                        row_max,
                                        row_max_prev,
                                        rescale,
                                        partial_sums,
                                        (first_tile + t) * block_n,
                                        kv_len,
                                        first_q,
                                        last_q,
                                        row0,
                                        align,
                                        qk_descale,
                                        item_scale,
                                    )
                                    T.wait_wgmma(0)
                                    T.copy(acc_s, p_f)
                                moved = T.alloc_var("int32", init=0)
                                for i in T.Parallel(block_m):
                                    if rescale[i] != 1.0:
                                        moved = 1
                                if moved == 1:
                                    for i, d in T.Parallel(block_m, dim):
                                        acc_o[i, d] *= rescale[i]
                                T.wgmma_gemm(
                                    p_f,
                                    v_c[(chunk_tiles - 1) % vstages, :, :],
                                    acc_o,
                                    policy=policy,
                                    clear_accum=False,
                                )
                                T.wait_wgmma(0)
                            T.reduce_sum(partial_sums, logsum, dim=1)
                            store(
                                acc_o,
                                False,
                                row_max,
                                logsum,
                                row_sum,
                                glse,
                                partial,
                                Output,
                                v_descale,
                                q_start,
                                row0,
                                rows,
                                bx,
                                by,
                                bz,
                            )
                        else:
                            k_f = T.alloc_fragment([block_n, dim], wide)
                            key_scores = T.alloc_fragment([block_n, block_m], accum)
                            key_sums = T.alloc_fragment([block_n, block_m], accum)
                            acc_ot = T.alloc_fragment([dim, block_m], accum)
                            # The tile's query rows, zero past the request's rows.
                            for i, d in T.Parallel(block_m, dim):
                                row = T.min(row0 + i, rows - 1)
                                query = Q[q_start + row // group, by * group + row % group, d]
                                q_s[i, d] = T.if_then_else(
                                    row0 + i < rows,
                                    T.cast(query, wide) if q_fp8 else query,
                                    T.cast(0, wide),
                                )
                            T.fence_proxy_async()
                            T.sync_threads(1, consumers)
                            T.clear(acc_ot)
                            T.clear(key_sums)
                            T.fill(row_max, -T.infinity(accum))
                            # Tile t's key product and value widening run beside tile t - 1's
                            # value product.
                            for t in T.serial(chunk_tiles):
                                stage = t % stages
                                # The keys widen into the register operand of their product.
                                T.mbarrier_wait_parity(kr_ready[stage], (t // stages) % 2)
                                for j, d in T.Parallel(block_n, dim):
                                    k_f[j, d] = T.cast(k_r[stage, j, d], wide)
                                T.mbarrier_arrive(kr_free[stage])
                                T.wgmma_gemm(
                                    k_f,
                                    q_s,
                                    key_scores,
                                    transpose_B=True,
                                    policy=policy,
                                    clear_accum=True,
                                )
                                # The previous value product reads the one value stage; the key
                                # product just issued runs on while the values widen.
                                T.wait_wgmma(1)
                                value_stage = t % stages
                                T.mbarrier_wait_parity(vr_ready[value_stage], (t // stages) % 2)
                                T.sync_threads(1, consumers)
                                widen_fp8_tile(
                                    v_r,
                                    value_stage,
                                    v_c,
                                    t % vstages,
                                    tx,
                                    valid[value_stage],
                                    consumers,
                                    dim == 128,
                                )
                                T.mbarrier_arrive(vr_free[value_stage])
                                T.fence_proxy_async()
                                T.sync_threads(1, consumers)
                                T.wait_wgmma(0)
                                # The softmax over the keys, the tile's first axis; the sums stay
                                # per element until the last tile.
                                key0 = (first_tile + t) * block_n
                                cap_and_mask(
                                    key_scores,
                                    True,
                                    key0,
                                    kv_len,
                                    first_q,
                                    last_q,
                                    row0,
                                    align,
                                    qk_descale,
                                    item_scale,
                                )
                                T.copy(row_max, row_max_prev)
                                T.reduce_max(key_scores, row_max, dim=0, clear=False)
                                # The softmax's lazy maximum, over the keys on M.
                                for i in T.Parallel(block_m):
                                    row_max[i] = T.max(row_max[i], T.cast(-1e38, accum))
                                    row_max[i] = T.if_then_else(
                                        row_max[i] - row_max_prev[i] > 8.0,
                                        row_max[i],
                                        row_max_prev[i],
                                    )
                                    rescale[i] = T.exp2(row_max_prev[i] - row_max[i])
                                for j, i in T.Parallel(block_n, block_m):
                                    key_scores[j, i] = T.exp2(key_scores[j, i] - row_max[i])
                                    key_sums[j, i] = key_sums[j, i] * rescale[i] + key_scores[j, i]
                                for d, i in T.Parallel(dim, block_m):
                                    acc_ot[d, i] *= rescale[i]
                                for j, i in T.Parallel(block_n, block_m):
                                    p_s[i, j] = T.cast(key_scores[j, i], wide)
                                T.fence_proxy_async()
                                T.sync_threads(1, consumers)
                                T.wgmma_gemm(
                                    v_c[t % vstages, :, :],
                                    p_s,
                                    acc_ot,
                                    transpose_A=True,
                                    transpose_B=True,
                                    policy=policy,
                                    clear_accum=False,
                                )
                            T.wait_wgmma(0)
                            T.reduce_sum(key_sums, logsum, dim=0)
                            store(
                                acc_ot,
                                True,
                                row_max,
                                logsum,
                                row_sum,
                                glse,
                                partial,
                                Output,
                                v_descale,
                                q_start,
                                row0,
                                rows,
                                bx,
                                by,
                                bz,
                            )

        @T.macro
        def combine(
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),
            glse: T.Tensor(shape_lse, accum),
            partial: T.Tensor(shape_partial, accum),
            Output: T.Tensor(shape_q, dtype),
        ):
            with T.Kernel(tiles, heads_kv, threads=WARPGROUP_THREADS) as (bx, by):
                tile_cum = T.alloc_shared([batch + 1], "int32")
                lse_max = T.alloc_local([1], accum)
                total = T.alloc_local([1], accum)
                o_acc = T.alloc_fragment([dim], accum)
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                found = T.alloc_local([1], "int32")
                first_row = T.alloc_local([1], "int32")

                tiling.cumsum_offsets(cu_seqlens_q, tile_cum)
                if bx < tile_cum[batch]:
                    tiling.decode(bx, tile_cum, lo, hi, found, first_row)
                    request = found[0]
                    row0 = first_row[0]
                    q_start = cu_seqlens_q[request]
                    rows = (cu_seqlens_q[request + 1] - q_start) * group
                    for i in T.serial(block_m):
                        if row0 + i < rows:
                            lse_max[0] = -T.infinity(accum)
                            for k in T.serial(num_split):
                                lse_max[0] = T.max(lse_max[0], glse[bx, by, k, i])
                            total[0] = 0
                            for k in T.serial(num_split):
                                total[0] += T.exp2(glse[bx, by, k, i] - lse_max[0])
                            total[0] = T.log2(total[0]) + lse_max[0]
                            T.clear(o_acc)
                            for k in T.serial(num_split):
                                weight = T.exp2(glse[bx, by, k, i] - total[0])
                                for d in T.Parallel(dim):
                                    o_acc[d] += partial[bx, by, k, i, d] * weight
                            row = row0 + i
                            for d in T.Parallel(dim):
                                Output[q_start + row // group, by * group + row % group, d] = (
                                    T.if_then_else(lse_max[0] < T.cast(no_key, accum), 0, o_acc[d])
                                )

        @T.prim_func
        def gqa_paged_fp8_decode(
            Q: T.Tensor(shape_q, q_dtype),
            K: kv_pool_type(shape_kv, fp8_dtype, row_stride, head_stride),
            V: kv_pool_type(shape_kv, fp8_dtype, row_stride, head_stride),
            cache_seqlens: T.Tensor([batch], T.int32),
            page_table: T.Tensor([batch, max_pages_per_req], T.int32),
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),
            QS: T.Tensor([batch, heads_kv], accum),
            KS: T.Tensor(kv_scale_shape, accum),
            VS: T.Tensor(kv_scale_shape, accum),
            glse: T.Tensor(shape_lse, accum),
            partial: T.Tensor(shape_partial, accum),
            Output: T.Tensor(shape_q, dtype),
        ):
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
                glse,
                partial,
                Output,
            )
            if split:
                combine(cu_seqlens_q, glse, partial, Output)

        return gqa_paged_fp8_decode

    return _func


class GQAPagedFP8DecodeKernel(Kernel, GQAPagedFwdInterface):
    """SM90 paged attention over an FP8 cache for packings of at most 64 rows a request.

    It serves a float16 or bfloat16 output over an FP8 cache, the query 16-bit in that dtype
    or FP8, at head dimension 64 or 128, over pages of a multiple or a divisor of 64 rows and
    at least 128 bytes a KV head, causal or bidirectional, with windows and a softcap, and a
    positive scale. RoPE and sinks stay on ``GQAPagedFwdKernel``. A tile of 64 query rows
    holds the rows on the WGMMA M extent; a narrower one holds the keys there.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"gqa_paged_varlen_kernel"})
    _DIMS: tuple[int, ...] = (64, 128)
    # Query rows a tile holds at most: one WGMMA's M extent.
    _MAX_ROWS: int = WGMMA_ROWS
    # Registers a consumer thread keeps beyond its tiles: indices, addresses and loop state. Set
    # above what ptxas keeps beyond the tiles, so the register bound never asks for more CTAs
    # than the launch bound lets fit.
    _ADDRESS_REGS: int = 32
    # FP8 key and value stages, and widened key stages with the rows on M, of the default
    # configuration.
    _STAGES: int = 2
    _KEY_STAGES: int = 2

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """Why *call* is outside this implementation's region, or ``None`` when it is inside."""
        if call.dtype not in ATTENTION_DTYPES:
            return "requires a float16 or bfloat16 output"
        if call.cache_dtype != torch.float8_e4m3fn:
            return "requires an FP8 cache"
        if call.query_dtype not in (None, call.dtype, torch.float8_e4m3fn):
            return "requires a query of the output dtype or FP8"
        if call.dim not in cls._DIMS:
            return f"requires head dimension in {cls._DIMS}"
        if not call.whole_head_groups:
            return "requires heads to be a multiple of heads_kv"
        if (reason := nonpositive_scale_refusal(call)) is not None:
            return reason
        # The key tile is one WGMMA's 64 rows, part of one page or a run of whole pages.
        if call.page_size <= 0 or (
            call.page_size % WGMMA_ROWS != 0 and WGMMA_ROWS % call.page_size != 0
        ):
            return f"requires a page size that is a multiple or a divisor of {WGMMA_ROWS} rows"
        # Each page's TMA copy lands at a multiple of its bytes, and TMA needs 128-byte aligned
        # shared memory.
        if call.page_size * call.dim < 128:
            return "requires pages of at least 128 bytes a KV head"
        if call.fuse_rope:
            return "does not serve RoPE"
        if call.has_sinks:
            return "does not serve sinks"
        # Rows a tile holds: the packed rows a request averages, in steps of eight.
        rows = -(-call.max_seqlen_q * (call.heads // call.heads_kv) // max(1, call.batch))
        rows = max(8, align_up(rows, 8))
        if rows > cls._MAX_ROWS:
            return f"serves packings of at most {cls._MAX_ROWS} rows a request"
        need = cls.shared_bytes(
            rows, call.dim, call.batch, WGMMA_ROWS, cls._STAGES, cls._KEY_STAGES
        )
        if need > call.smem_budget:
            return (
                f"holds the per-request tile prefix beside its tiles: {need} bytes of shared "
                f"memory at batch {call.batch}, past the {call.smem_budget} a block has"
            )
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """The device index is in the identity: the kernel is compiled for its architecture,
        and the split count reads its multiprocessors."""
        index = call.device_index
        # Rows a tile holds: the packed rows a request averages, in steps of eight.
        rows = -(-call.max_seqlen_q * (call.heads // call.heads_kv) // max(1, call.batch))
        args = dict(
            **paged_args(call),
            window_size_left=call.window_size_left,
            window_size_right=call.window_size_right,
            block_m=max(8, align_up(rows, 8)),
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
        per_request_kv_scale: bool = False,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        block_m: int = WGMMA_ROWS,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.dim = dim
        self.page_size = page_size
        self.max_pages_per_req = max_pages_per_req
        self.dtype = dtype
        self.query_dtype = query_dtype or dtype
        self.block_m = block_m
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        device = torch.device("cuda", self.device_index)
        self._unit_q_scale = torch.ones((batch, heads_kv), dtype=torch.float32, device=device)
        target = self.build_target
        self._processors = target.sm_count
        self._sm_shared_bytes = target.smem_per_sm
        # The multiprocessor keeps the difference from the per-block opt-in limit for each CTA.
        self._cta_reserved_bytes = target.smem_per_sm - target.smem_budget
        self._sm_registers = target.regs_per_sm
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
            self.dtype_to_str(self.query_dtype),
            per_request_kv_scale,
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        # Zero reads the chunk count from the launch geometry; a positive value pins it. With
        # rows on M, two widened key stages; keys on M widen the keys in registers.
        rows_on_m = self.block_m == WGMMA_ROWS
        widened_keys = {"cstages": self._KEY_STAGES} if rows_on_m else {}
        return {
            **widened_keys,
            # The key tile: one WGMMA's 64 rows, part of one page or a run of whole pages.
            "block_n": WGMMA_ROWS
            if self.page_size % WGMMA_ROWS == 0 or WGMMA_ROWS % self.page_size == 0
            else None,
            "num_split": 0,
            "stages": self._STAGES,
            # The copying warp and ``widen_fp8_tile``'s 16-byte loads and stores fit without
            # spilling; what the producer warpgroup does not keep goes to the consumer.
            "producer_regs": 56,
        }

    @classmethod
    def shared_bytes(
        cls, block_m: int, dim: int, batch: int, block_n: int, stages: int, cstages: int
    ) -> int:
        """Shared memory a scan CTA of *block_m*-row tiles takes, at most."""

        tile = block_n * dim
        value_stages = 2 if block_m == WGMMA_ROWS else 1
        buffers = [4 * (batch + 1), stages * tile, stages * tile, value_stages * tile * 2]
        if block_m == WGMMA_ROWS:
            buffers.append(cstages * tile * 2)
            small = 2
        else:
            buffers += [block_m * dim * 2, block_m * block_n * 2]
            small = 3
        return sum(align_up(b, 1024) for b in buffers) + small * 1024

    def resident_ctas(self, cfg: dict) -> int:
        """CTAs a multiprocessor holds: as many as both its shared memory and its registers
        fit. The launch bound asks ptxas for the same count."""
        block_n, rows, dim = cfg["block_n"], self.block_m, self.dim
        tile = block_n * dim
        if rows == WGMMA_ROWS:
            # Scores, row sums and output in float; query and probabilities in 16-bit pairs.
            held = (rows * block_n + rows * 16 + rows * dim) + (rows * dim + rows * block_n) // 2
            regs = (held // WARPGROUP_THREADS + self._ADDRESS_REGS + cfg["producer_regs"]) // 2
        else:
            # Scores, their sums and the output in float; the widened keys in 16-bit pairs.
            held = 2 * block_n * rows + dim * rows + tile // 2
            regs = held // WARPGROUP_THREADS + self._ADDRESS_REGS
        shared = self.shared_bytes(
            rows, dim, self.batch, block_n, cfg["stages"], cfg.get("cstages", 0)
        )
        footprint = shared + self._cta_reserved_bytes
        threads = WARPGROUP_THREADS + (WARPGROUP_THREADS if rows == WGMMA_ROWS else 32)
        by_registers = self._sm_registers // (threads * regs)
        return max(1, min(self._sm_shared_bytes // footprint, by_registers))

    def chunks(self, total_q: int) -> int:
        """The chunk count a call of *total_q* packed query tokens launches: the pinned one, else
        the count that minimizes the launch's waves times one CTA's key tiles plus the ring it
        fills before its first tile.

        A wave is the CTAs the multiprocessors hold at once; the key range is the table's, the
        longest any request can read. A request owning tokens owns at least one tile, and no
        packing owns fewer than its rows need: exact for packings whose requests fit one tile.
        """
        if self.config["num_split"]:
            return self.config["num_split"]
        group = self.heads // self.heads_kv
        cfg = self.config
        slots = self.resident_ctas(cfg) * self._processors
        items = max(min(self.batch, total_q), -(-total_q * group // self.block_m), 1)
        items *= self.heads_kv
        span = max(1, -(-self.max_pages_per_req * self.page_size // cfg["block_n"]))
        # A chunk runs more key tiles than its ring fills and drains, so it spends longer
        # streaming than starting and stopping.
        steady = [n for n in range(2, span + 1) if -(-span // n) > 2 * cfg["stages"]]
        return min(
            [1, *steady],
            key=lambda n: (-(-items * n // slots) * (-(-span // n) + cfg["stages"]), n),
        )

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
        group = self.heads // self.heads_kv
        # Row tiles this packing can need, at most one partial tile per request; read from
        # the shapes, because summing the offsets would synchronize with the device.
        tiles = q.shape[0] * group // self.block_m + self.batch
        splits = self.chunks(q.shape[0])
        k_pool, v_pool, layout = kv_pool_views(k_pool, v_pool)
        program = self.program(self._compile, splits, *layout)
        glse = torch.empty(
            (tiles, self.heads_kv, splits, self.block_m), dtype=torch.float32, device=q.device
        )
        partial = torch.empty(
            (tiles, self.heads_kv, splits, self.block_m, self.dim),
            dtype=torch.float32,
            device=q.device,
        )
        return program(
            q,
            k_pool,
            v_pool,
            cache_seqlens,
            page_table,
            cu_seqlens_q,
            q_scale if q_scale is not None else self._unit_q_scale,
            k_scale,
            v_scale,
            glse,
            partial,
        )

    def _compile(self, cfg: dict, splits: int, page_rows: int, row_stride: int, head_stride: int):
        """The program for *cfg* with the key range cut into *splits* chunks."""
        consumer_regs = 0
        if self.block_m == WGMMA_ROWS:
            # A rows-on-M consumer thread raises its count to the launch bound's share of the
            # register file for the CTA, less what the producer warpgroup keeps, at most the
            # 256 `setmaxnreg` takes.
            threads = 2 * WARPGROUP_THREADS
            launch = self._sm_registers // (self.resident_ctas(cfg) * threads) // 8 * 8
            spare = launch * threads - cfg["producer_regs"] * (threads - WARPGROUP_THREADS)
            consumer_regs = min(256, spare // WARPGROUP_THREADS // 8 * 8)
        return _gqa_paged_fp8_decode_kernel(
            *self._builder_args, page_rows, row_stride, head_stride
        )(
            self.block_m,
            cfg["block_n"],
            splits,
            cfg["stages"],
            # Keys on M widen no key tile and raise no register count.
            cfg.get("cstages", 0),
            cfg["producer_regs"],
            consumer_regs,
            self.resident_ctas(cfg),
        )
