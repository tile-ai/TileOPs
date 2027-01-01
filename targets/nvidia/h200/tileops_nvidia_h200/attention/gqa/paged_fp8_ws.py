"""SM90 warp-specialized GQA over a read-only paged FP8 cache."""

import tilelang
import tilelang.language as T
import torch
from tilelang.layout import make_swizzled_layout

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.attention import AttentionCall, GQAPagedFwdInterface
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.attention._common import (
    ATTENTION_DTYPES,
    nonpositive_scale_refusal,
    paged_args,
)
from tileops_nvidia_h200.attention.gqa.fp8_widen import widen_fp8_tile
from tileops_nvidia_h200.attention.gqa.paged_layout import kv_pool_type, kv_pool_views
from tileops_nvidia_h200.attention.gqa.paged_ws import GQAPagedFwdWSKernel
from tileops_nvidia_h200.attention.online_softmax import (
    make_add_partial_sums,
    make_apply_softcap,
    make_ws_online_softmax,
)
from tileops_nvidia_h200.attention.ws_schedule import claim_work, release_work, stop_consumers
from tileops_nvidia_h200.grouped_tiling import GroupTiling
from tileops_nvidia_h200.stream_counter import stream_counter
from tileops_nvidia_h200.tiling import align_up

__all__ = ["GQAPagedFP8WSKernel"]


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        # Row r of a tile stores query r % span of head r // span, which is injective in r;
        # the checker cannot prove it and reports the output store as a race.
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        # The planner reads the warp roles' buffers as live at different times and gave the
        # split handover the addresses of the stored value ring, which copies still land in.
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
    },
    compile_flags=[
        *CUDA_COMPILE_FLAGS,
        *csrc_include("value_wait_anchor.h"),
    ],
)
def _gqa_paged_fp8_ws_kernel(
    batch,
    heads,
    heads_kv,
    dim,
    page_size,
    max_pages_per_req,
    is_causal,
    sm_scale,
    softcap,
    dtype,
    q_dtype,
    per_request_kv_scale,
    block_n,
    stages,
    cstages,
    num_ctas,
    split_small,
    split_chunks,
    row_sums,
    item_meta_words,
    sum_cols,
    split_min_tiles,
    page_rows,
    row_stride,
    head_stride,
):
    """A persistent CTA per SM: a TMA warp and three converting warps feed two consumers."""
    fp8_dtype = "float8_e4m3fn"
    q_fp8 = q_dtype != dtype
    use_softcap = softcap > 0.0
    scale = LOG2E if use_softcap else sm_scale * LOG2E
    group = heads // heads_kv
    accum = "float"
    # The 16-bit type the converted operands take: an FP8 query multiplies its values in
    # float16, whatever the output type, and a 16-bit query fixes it.
    wide = "float16" if q_fp8 else dtype
    # The query and the keys meet in e4m3 for an FP8 query, and in the 16-bit type otherwise.
    qk_dtype = fp8_dtype if q_fp8 else dtype
    half = 64  # rows per consumer warpgroup: one m64 WGMMA
    block_m = 2 * half
    consumers = 256  # threads of the two consumer warpgroups
    converters = 96  # the producer warpgroup's three converting warps
    # A program that keeps one run a request builds the single-run scan alone.
    runs = split_chunks > 1
    # kv head, request, q_start, q_len, kv_len, q0, key tiles; with runs, also first key tile,
    # chunks, chunk
    meta_count = item_meta_words if runs else 7
    policy = T.GemmWarpPolicy.FullRow
    total_q = T.dynamic("total_q")
    pool_rows = T.dynamic("pool_rows")
    shape_kv = (pool_rows, heads_kv, dim)
    kv_scale_shape = (batch, heads_kv) if per_request_kv_scale else (1,)
    # Row r of a tile is query r % span of head kv_head * group + r // span.
    span = block_m // group
    tiling = GroupTiling(batch, span)
    # A key tile is part of one page or a run of whole pages: one TMA copy per page.
    box = min(block_n, page_size)
    boxes = block_n // box
    # A TMA box spans 128 bytes of a row, the widest that lands on the swizzled buffer.
    q_cols = 128 // (1 if q_fp8 else 2)
    kv_cols = 128
    # Marks the stage that ends the converting warps' loop.
    stop = -(1 << 30)

    def request_tiles(src, request_index):
        """Work items of request *request_index*: its key-tile runs if it splits, else its
        query tiles."""
        cu_q, kv_lens = src
        q_len = cu_q[request_index + 1] - cu_q[request_index]
        key_tiles = T.max(1, T.ceildiv(kv_lens[request_index], block_n))
        # A split request's key tiles divide into up to split_chunks runs of at least
        # split_min_tiles tiles; a request that does not split has zero.
        small = (q_len > 0) & (q_len * group <= half) & (key_tiles >= split_min_tiles)
        chunks = T.if_then_else(small, T.min(split_chunks, key_tiles // split_min_tiles), 0)
        return T.if_then_else(chunks > 0, chunks, T.ceildiv(q_len, span))

    request_prefix = tiling.cumsum_by(request_tiles)
    # The split runs' workspace: placeholders where a request keeps one run.
    part_shape = [batch, heads_kv] if split_chunks > 1 else [1, 1]

    # Row sums: a product with ones at 128-key tiles, lane-local partial sums otherwise.
    ones_sums = row_sums and block_n == 128
    partial_sums = row_sums and not ones_sums
    threads = consumers + 128
    # Keys come from the stored ring (`stages`) with an FP8 query, else the converted (`cstages`).
    kstages = stages if q_fp8 else cstages

    apply_softcap = (
        make_apply_softcap(sm_scale, softcap, accum, half, block_n) if use_softcap else None
    )

    ws_online_softmax = make_ws_online_softmax(half, block_n)

    add_partial_sums = make_add_partial_sums(half, block_n)

    @T.macro
    def kv_step(
        q_tile,
        Ks,
        Vs,
        kready,
        kfree,
        vready,
        vfree,
        acc_s,
        pcast,
        acc_o,
        scores_max,
        scores_max_prev,
        alpha,
        tile_sums,
        red,
        logsum,
        own_barrier,
        next_barrier,
        key_tile,
        tile_count,
        q0,
        wg,
        align,
        kv_len,
        tail: bool,
        item_scale,
        qk_descale,
        ones,
        acc_l,
        anchor,
    ):
        """QK of key tile *key_tile* overlapped with PV of the tile before it; *tile_count*
        counts tiles across items."""
        k_stage = tile_count % kstages
        v_stage = (tile_count - 1) % cstages
        T.sync_threads(own_barrier, consumers)
        T.mbarrier_wait_parity(kready[k_stage], (tile_count // kstages) % 2)
        T.wgmma_gemm(
            q_tile, Ks[k_stage, :, :], acc_s, transpose_B=True, policy=policy, clear_accum=True
        )
        rescale = T.alloc_var("int32", init=0)
        for i in T.Parallel(half):
            if alpha[i] != 1.0:
                rescale = 1
        if rescale == 1:
            for i, j in T.Parallel(half, dim):
                acc_o[i, j] *= alpha[i]
            if ones_sums:
                for i, j in T.Parallel(half, sum_cols):
                    acc_l[i, j] *= alpha[i]
        T.mbarrier_wait_parity(vready[v_stage], ((tile_count - 1) // cstages) % 2)
        T.wgmma_gemm(pcast, Vs[v_stage, :, :], acc_o, policy=policy, clear_accum=False)
        if ones_sums:
            T.wgmma_gemm(pcast, ones, acc_l, transpose_B=True, policy=policy, clear_accum=False)
        T.named_barrier_arrive(next_barrier, consumers)
        T.wait_wgmma(2 if ones_sums else 1)
        T.mbarrier_arrive(kfree[k_stage])
        if use_softcap:
            # A softcap reads the dequantized score.
            for i, j in T.Parallel(half, block_n):
                acc_s[i, j] *= qk_descale
        if tail:
            key0 = key_tile * block_n
            # Keys past the cache end, or past a row's position, score -inf.
            for i, j in T.Parallel(half, block_n):
                if is_causal:
                    hidden = (key0 + j >= kv_len) | (key0 + j > q0 + (wg * half + i) % span + align)
                else:
                    hidden = key0 + j >= kv_len
                acc_s[i, j] = T.if_then_else(hidden, -T.infinity(accum), acc_s[i, j])
        if use_softcap:
            apply_softcap(acc_s)
        ws_online_softmax(acc_s, scores_max, scores_max_prev, alpha, red, item_scale)
        if not row_sums:
            T.reduce_sum(acc_s, tile_sums, dim=1, batch=2)
        if partial_sums:
            for i, j in T.Parallel(half, 16):
                acc_l[i, j] *= alpha[i]
            add_partial_sums(acc_s, acc_l)
        if ones_sums:
            # A read: no async-proxy op reads the anchor, so its store needs no proxy fence.
            T.call_extern(
                "handle", "tileops::value_wait_anchor_slot", T.access_ptr(anchor[wg * 2, 0], "r")
            )
        T.wait_wgmma(0)
        T.mbarrier_arrive(vfree[v_stage])
        if not row_sums:
            for i in T.Parallel(half):
                logsum[i] = logsum[i] * alpha[i] + tile_sums[i]
        T.copy(acc_s, pcast)

    @T.macro
    def locate(work, CuQ, cache_seqlens, tile_cum, lo, hi, request, q_row, meta):
        """Fill meta (kv head, request, q_start, q_len, kv_len, q0, tiles) for *work*.

        Requests run in order, each from its last query tile back, so a causal request's
        longest tiles start first and the split one-tile requests at the packing's end fill
        the closing wave.
        """
        if split_small:
            tiling.decode(work // heads_kv, tile_cum, lo, hi, request, q_row)
            q_row[0] = (tile_cum[request[0] + 1] - tile_cum[request[0]] - 1) * span - q_row[0]
        else:
            tiling.decode(tile_cum[batch] - 1 - work // heads_kv, tile_cum, lo, hi, request, q_row)
        meta[0] = work % heads_kv
        meta[1] = request[0]
        meta[2] = CuQ[request[0]]
        meta[3] = CuQ[request[0] + 1] - meta[2]
        meta[4] = cache_seqlens[request[0]]
        meta[5] = q_row[0]
        if is_causal:
            # The tile's last row sees the most keys: query positions end at the cache end.
            last_q = T.min(meta[3] - 1, meta[5] + span - 1) + meta[4] - meta[3]
            key_end = T.min(meta[4], last_q + 1)
        else:
            key_end = meta[4]
        # At least one tile, so a cache shorter than its queries, outside the op's contract,
        # cannot leave the consumers waiting on a tile the producer never loads.
        meta[6] = T.max(1, T.ceildiv(key_end, block_n))
        if runs:
            meta[7] = 0
            meta[8] = 0
            meta[9] = 0
            chunks = T.alloc_var(
                "int32",
                init=T.if_then_else(
                    (meta[3] > 0) & (meta[3] * group <= half) & (meta[6] >= split_min_tiles),
                    T.min(split_chunks, meta[6] // split_min_tiles),
                    0,
                ),
            )
            if chunks > 0:
                # A split request's rows are all of its queries; q0 indexes its key-tile run.
                tiles = T.alloc_var("int32", init=meta[6])
                chunk = T.alloc_var("int32", init=meta[5] // span)
                meta[5] = 0
                meta[7] = chunk * tiles // chunks
                meta[6] = (chunk + 1) * tiles // chunks - meta[7]
                meta[8] = chunks
                meta[9] = chunk

    @T.macro
    def load_q(Q, Qs, slot, q_bar, q_start, kv_head):
        """TMA each head's run of the tile's queries into the warpgroup that owns its rows; a
        head spans both warpgroups when the tile holds more queries than one has rows."""
        rows = min(half, span)
        for wg in T.unroll(2):
            for h in T.unroll(max(1, half // span)):
                head = kv_head * group + (wg * half) // span + h
                first = q_start + (wg * half) % span
                for c in T.unroll(dim // q_cols):
                    T.tma_copy(
                        Q[first : first + rows, head, c * q_cols : (c + 1) * q_cols],
                        Qs[slot, wg, h * rows : (h + 1) * rows, c * q_cols : (c + 1) * q_cols],
                        barrier=q_bar[slot],
                    )

    @T.macro
    def producer(
        Q,
        K,
        V,
        CuQ,
        cache_seqlens,
        page_table,
        Sched,
        Qs,
        Kr,
        Vr,
        item_slot,
        valid,
        q_bar,
        qfree,
        kr_ready,
        kr_free,
        vr_ready,
        vr_free,
        total,
        tile_cum,
        lo,
        hi,
        request,
        q_row,
        meta,
        lane,
    ):
        """Claim work items until none remain; load each one's Q, then its key tiles."""
        issued = T.alloc_var("int32", init=0)
        loaded = T.alloc_var("int32", init=0)
        work = T.alloc_local([1], "int32")
        rows = T.alloc_local([boxes], "int32")
        claim_work(Sched, lane, work)
        while work[0] < total:
            locate(work[0], CuQ, cache_seqlens, tile_cum, lo, hi, request, q_row, meta)
            kv_head = meta[0]
            req = meta[1]
            kv_len = meta[4]
            slot = loaded % 2
            T.mbarrier_wait_parity(qfree[slot], ((loaded // 2) % 2) ^ 1)
            # The consumers read the item's geometry here rather than decode it again.
            for i in T.unroll(meta_count):
                item_slot[slot, i] = meta[i]
            item_slot[slot, meta_count] = work[0]
            # A split item's consumers gather its query rows themselves.
            if runs:
                if meta[8] == 0:
                    load_q(Q, Qs, slot, q_bar, meta[2] + meta[5], kv_head)
            elif split_small:
                if (meta[3] * group > half) | (meta[6] < split_min_tiles):
                    load_q(Q, Qs, slot, q_bar, meta[2] + meta[5], kv_head)
            else:
                load_q(Q, Qs, slot, q_bar, meta[2] + meta[5], kv_head)
            T.mbarrier_arrive(q_bar[slot])
            for k in T.serial(meta[6]):
                tile = issued + k
                stage = tile % stages
                key0 = (meta[7] + k) * block_n if runs else k * block_n
                # The pool row each box of the key tile starts at, read before the wait, so the
                # table's latency hides behind the consumers. A page past the cache end repeats
                # the last one, whose rows the mask and the value zeroing discard.
                last_page = T.max(0, (kv_len - 1) // page_size)
                for b in T.unroll(boxes):
                    key = key0 + b * box
                    rows[b] = page_table[req, T.min(key // page_size, last_page)] * page_rows + (
                        key % page_size
                    )
                T.mbarrier_wait_parity(kr_free[stage], ((tile // stages) % 2) ^ 1)
                for b in T.unroll(boxes):
                    for c in T.unroll(dim // kv_cols):
                        T.tma_copy(
                            K[rows[b] : rows[b] + box, kv_head, c * kv_cols : (c + 1) * kv_cols],
                            Kr[stage, b * box : (b + 1) * box, c * kv_cols : (c + 1) * kv_cols],
                            barrier=kr_ready[stage],
                        )
                T.mbarrier_arrive(kr_ready[stage])
                T.mbarrier_wait_parity(vr_free[stage], ((tile // stages) % 2) ^ 1)
                # The rows of the tile that lie inside the cache; the converters zero the rest.
                if lane == 0:
                    valid[stage] = kv_len - key0
                for b in T.unroll(boxes):
                    for c in T.unroll(dim // kv_cols):
                        T.tma_copy(
                            V[rows[b] : rows[b] + box, kv_head, c * kv_cols : (c + 1) * kv_cols],
                            Vr[stage, b * box : (b + 1) * box, c * kv_cols : (c + 1) * kv_cols],
                            barrier=vr_ready[stage],
                        )
                T.mbarrier_arrive(vr_ready[stage])
            issued += meta[6]
            loaded += 1
            claim_work(Sched, lane, work)
        # Stop the converters and the consumers, then leave the counters zeroed.
        stop_stage = issued % stages
        T.mbarrier_wait_parity(vr_free[stop_stage], ((issued // stages) % 2) ^ 1)
        if lane == 0:
            valid[stop_stage] = stop
        T.mbarrier_arrive(vr_ready[stop_stage])
        if not q_fp8:
            T.mbarrier_wait_parity(kr_free[stop_stage], ((issued // stages) % 2) ^ 1)
            T.mbarrier_arrive(kr_ready[stop_stage])
        stop_consumers(qfree, q_bar, item_slot, loaded, 2, meta_count)
        release_work(Sched, lane, num_ctas)

    @T.macro
    def converter(
        Kr,
        Vr,
        Kc,
        Vc,
        valid,
        kr_ready,
        kr_free,
        kc_ready,
        kc_free,
        vr_ready,
        vr_free,
        vc_ready,
        vc_free,
        t,
    ):
        """Convert each landed tile into the consumers' 16-bit stage until the stop mark."""
        n = T.alloc_var("int32", init=0)
        running = T.alloc_var("int32", init=1)
        while running == 1:
            s = n % stages
            phase = (n // stages) % 2
            c = n % cstages
            cphase = (n // cstages) % 2
            if not q_fp8:
                T.mbarrier_wait_parity(kr_ready[s], phase)
            T.mbarrier_wait_parity(vr_ready[s], phase)
            rows_in = valid[s]
            if rows_in == stop:
                running = 0
            else:
                if not q_fp8:
                    T.mbarrier_wait_parity(kc_free[c], cphase ^ 1)
                    widen_fp8_tile(Kr, s, Kc, c, t, None, converters, True)
                    T.mbarrier_arrive(kr_free[s])
                    # The consumers read the tile through the async proxy.
                    T.fence_proxy_async()
                    T.mbarrier_arrive(kc_ready[c])
                T.mbarrier_wait_parity(vc_free[c], cphase ^ 1)
                # Row by row: that form skips the per-row zeroing test on a tile of only valid
                # rows, which the prefetched form applies to every row.
                widen_fp8_tile(Vr, s, Vc, c, t, rows_in, converters, False)
                T.mbarrier_arrive(vr_free[s])
                T.fence_proxy_async()
                T.mbarrier_arrive(vc_ready[c])
                n += 1

    @T.macro
    def split_item(
        wg: int,
        q_frag,
        Ks,
        Vs,
        O,
        kready,
        kfree,
        vready,
        vfree,
        handover_stats,
        handover_rows,
        acc_s,
        pcast,
        acc_o,
        scores_max,
        scores_max_prev,
        alpha,
        tile_sums,
        red,
        logsum,
        kv_head,
        q_start,
        q_len,
        kv_len,
        num_key_tiles,
        done,
        item_scale,
        qk_descale,
        v_descale,
        req,
        first_key_tile,
        chunks,
        chunk,
        Part,
        PartML,
        Arrive,
        item_slot,
    ):
        """Both warpgroups attend one request's rows, at most 64, held position-major in
        ``q_frag``, over one run of its key tiles: warpgroup *wg* scans tiles wg, wg + 2, ...
        and arrives on the others' barriers so that their phases stay shared; warpgroup 1
        hands its normalized half to warpgroup 0, which merges. A request split into several
        runs leaves each run's partial in global memory, and the last run to arrive combines
        them."""
        rows = q_len * group
        align = kv_len - q_len
        for k in T.serial(num_key_tiles):
            k_stage = (done + k) % kstages
            k_phase = ((done + k) // kstages) % 2
            v_stage = (done + k) % cstages
            v_phase = ((done + k) // cstages) % 2
            T.mbarrier_wait_parity(kready[k_stage], k_phase)
            if k % 2 == wg:
                T.wgmma_gemm(
                    q_frag,
                    Ks[k_stage, :, :],
                    acc_s,
                    transpose_B=True,
                    policy=policy,
                    clear_accum=True,
                )
                T.wait_wgmma(0)
                T.mbarrier_arrive(kfree[k_stage])
                # Under partial sums a warp of padding rows skips the softmax.
                live = (T.get_thread_binding() % 128) // 32 * 16 < rows if partial_sums else True
                if live:
                    if use_softcap:
                        for i, j in T.Parallel(half, block_n):
                            acc_s[i, j] *= qk_descale
                    key0 = (first_key_tile + k) * block_n
                    if (key0 + block_n > kv_len) | (
                        key0 + block_n > align + 1 if is_causal else False
                    ):
                        for i, j in T.Parallel(half, block_n):
                            hidden = key0 + j >= kv_len
                            if is_causal:
                                hidden = hidden | (key0 + j > i // group + align)
                            acc_s[i, j] = T.if_then_else(hidden, -T.infinity(accum), acc_s[i, j])
                    if use_softcap:
                        apply_softcap(acc_s)
                    ws_online_softmax(acc_s, scores_max, scores_max_prev, alpha, red, item_scale)
                    T.reduce_sum(acc_s, tile_sums, dim=1, batch=2)
                    for i in T.Parallel(half):
                        logsum[i] = logsum[i] * alpha[i] + tile_sums[i]
                    for i, d in T.Parallel(half, dim):
                        acc_o[i, d] *= alpha[i]
                T.copy(acc_s, pcast)
                T.mbarrier_wait_parity(vready[v_stage], v_phase)
                T.wgmma_gemm(pcast, Vs[v_stage, :, :], acc_o, policy=policy, clear_accum=False)
                T.wait_wgmma(0)
                T.mbarrier_arrive(vfree[v_stage])
            else:
                T.mbarrier_arrive(kfree[k_stage])
                T.mbarrier_wait_parity(vready[v_stage], v_phase)
                T.mbarrier_arrive(vfree[v_stage])
        if wg == 1:
            for i, d in T.Parallel(half, dim):
                handover_rows[i, d] = T.cast(
                    T.if_then_else(logsum[i] > 0, acc_o[i, d] / logsum[i], 0), wide
                )
            for i in T.Parallel(half):
                handover_stats[0, i] = scores_max[i]
                handover_stats[1, i] = logsum[i]
        T.sync_threads(3, consumers)
        if wg == 0:
            combine = (chunks > 1) if runs else False
            # The run's partial leaves out the value descale; the combine applies it once.
            unit = T.if_then_else(combine, 1.0, v_descale) if runs else v_descale
            for i in T.Parallel(half):
                peak = T.max(scores_max[i], handover_stats[0, i])
                own = T.exp2((scores_max[i] - peak) * item_scale)
                other = T.exp2((handover_stats[0, i] - peak) * item_scale) * handover_stats[1, i]
                total = logsum[i] * own + other
                alpha[i] = T.if_then_else(total > 0, own * unit / total, 0)
                tile_sums[i] = T.if_then_else(total > 0, other * unit / total, 0)
                if runs:
                    scores_max[i] = peak
                    logsum[i] = total
            if combine:
                for i, d in T.Parallel(half, dim):
                    Part[req, kv_head, chunk, i, d] = T.cast(
                        acc_o[i, d] * alpha[i] + T.cast(handover_rows[i, d], accum) * tile_sums[i],
                        wide,
                    )
                for i in T.Parallel(half):
                    PartML[req, kv_head, chunk, 0, i] = scores_max[i]
                    PartML[req, kv_head, chunk, 1, i] = logsum[i]
                # The barrier orders every writer's partial before the count's release, and the
                # count's acquire before the combine's reads.
                T.sync_threads(4, half * 2)
                if T.get_thread_binding() == 0:
                    item_slot[0, meta_count + 1] = T.atomic_add(
                        Arrive[req * heads_kv + kv_head],
                        1,
                        memory_order="acq_rel",
                        return_prev=True,
                    )
                T.sync_threads(4, half * 2)
                if item_slot[0, meta_count + 1] == chunks - 1:
                    # The last run of the request and KV head combines all of them.
                    for i in T.Parallel(half):
                        scores_max_prev[i] = -T.infinity(accum)
                        tile_sums[i] = 0
                    for c in T.unroll(split_chunks):
                        if c < chunks:
                            for i in T.Parallel(half):
                                scores_max_prev[i] = T.max(
                                    scores_max_prev[i], PartML[req, kv_head, c, 0, i]
                                )
                    for c in T.unroll(split_chunks):
                        if c < chunks:
                            for i in T.Parallel(half):
                                tile_sums[i] = (
                                    tile_sums[i]
                                    + T.exp2(
                                        (PartML[req, kv_head, c, 0, i] - scores_max_prev[i])
                                        * item_scale
                                    )
                                    * PartML[req, kv_head, c, 1, i]
                                )
                    T.fill(acc_o, 0)
                    for c in T.unroll(split_chunks):
                        if c < chunks:
                            for i in T.Parallel(half):
                                alpha[i] = (
                                    T.exp2(
                                        (PartML[req, kv_head, c, 0, i] - scores_max_prev[i])
                                        * item_scale
                                    )
                                    * PartML[req, kv_head, c, 1, i]
                                )
                            for i, d in T.Parallel(half, dim):
                                acc_o[i, d] += alpha[i] * T.cast(Part[req, kv_head, c, i, d], accum)
                    for i in T.Parallel(half):
                        alpha[i] = T.if_then_else(tile_sums[i] > 0, v_descale / tile_sums[i], 0)
                    for i, d in T.Parallel(half, dim):
                        if i < rows:
                            O[q_start + i // group, kv_head * group + i % group, d] = T.cast(
                                acc_o[i, d] * alpha[i], dtype
                            )
                    if T.get_thread_binding() == 0:
                        Arrive[req * heads_kv + kv_head] = 0
            else:
                for i, d in T.Parallel(half, dim):
                    if i < rows:
                        O[q_start + i // group, kv_head * group + i % group, d] = T.cast(
                            acc_o[i, d] * alpha[i]
                            + T.cast(handover_rows[i, d], accum) * tile_sums[i],
                            dtype,
                        )
        # Warpgroup 0 has read the handed-over half before the next item reuses it.
        T.sync_threads(3, consumers)

    @T.macro
    def consumer(
        wg: int,
        Q,
        Qs,
        Ks,
        Vs,
        O,
        QS,
        KS,
        VS,
        item_slot,
        q_bar,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        meta,
        handover_stats,
        handover_rows,
        Part,
        PartML,
        Arrive,
        ones,
    ):
        """Consumer warpgroup *wg*: rows ``wg*64`` onward of each claimed item's tile."""
        # 2 x 128 x 224 + 128 x 56 registers: the 64512 the multiprocessor grants.
        T.set_max_nreg(224, 1)
        own_barrier = 1 + wg
        next_barrier = 2 - wg
        # The query tile is the register operand of every key product of the item: read from
        # shared memory once, it leaves the shared-memory port to the key and value tiles.
        q_frag = T.alloc_fragment([half, dim], qk_dtype)
        acc_s = T.alloc_fragment([half, block_n], accum)
        pcast = T.alloc_fragment([half, block_n], wide)
        acc_o = T.alloc_fragment([half, dim], accum)
        acc_l = T.alloc_fragment([half, sum_cols if ones_sums else 16], accum) if row_sums else None
        scores_max = T.alloc_fragment([half], accum)
        scores_max_prev = T.alloc_fragment([half], accum)
        alpha = T.alloc_fragment([half], accum)
        tile_sums = T.alloc_fragment([half], accum)
        red = T.alloc_fragment([half, 8], accum)
        logsum = T.alloc_fragment([half], accum)
        full = T.alloc_var("int32", init=0)
        # Finished key tiles and items: they carry the barrier phases.
        done = T.alloc_var("int32", init=0)
        served = T.alloc_var("int32", init=0)
        work = T.alloc_var("int32", init=0)
        qk_descale = T.alloc_var(accum, init=1.0)
        item_scale = T.alloc_var(accum, init=scale)
        v_descale = T.alloc_var(accum, init=1.0)
        T.mbarrier_wait_parity(q_bar[0], 0)
        work = item_slot[0, meta_count]
        while work >= 0:
            for i in T.unroll(meta_count):
                if q_fp8:
                    # Lane 0's value keeps the derived WGMMA descriptors in uniform registers.
                    meta[i] = T.shfl_sync(item_slot[served % 2, i], 0)
                else:
                    meta[i] = item_slot[served % 2, i]
            kv_head = meta[0]
            req = meta[1]
            q_start = meta[2]
            q_len = meta[3]
            kv_len = meta[4]
            # Query position p of the request is key align + p.
            align = kv_len - q_len
            q0 = meta[5]
            num_key_tiles = meta[6]
            if per_request_kv_scale:
                qk_descale = KS[req, kv_head]
                v_descale = VS[req, kv_head]
            else:
                qk_descale = KS[0]
                v_descale = VS[0]
            if q_fp8:
                qk_descale = qk_descale * QS[req, kv_head]
            # A softcap reads the dequantized score; otherwise the descale joins the exponent.
            item_scale = scale if use_softcap else scale * qk_descale
            # A build without the split traces only the shared scan below.
            split = T.alloc_var("int32", init=0) if split_small else 0
            # Nested: `and` between a Python bool and a TIR comparison is not TIR.
            if split_small:  # noqa: SIM102
                if (
                    (meta[8] > 0)
                    if runs
                    else (q_len * group <= half) & (num_key_tiles >= split_min_tiles)
                ):
                    split = 1
            slot = served % 2
            if split == 1:
                # Position-major rows, row r query r // group of head r % group, all in one
                # warpgroup's half; warpgroup 0 gathers them for both.
                if wg == 0:
                    for i, d in T.Parallel(half, dim):
                        row = T.min(i, q_len * group - 1)
                        Qs[slot, 0, i, d] = T.if_then_else(
                            i < q_len * group,
                            Q[q_start + row // group, kv_head * group + row % group, d],
                            T.cast(0, qk_dtype),
                        )
                T.sync_threads(3, consumers)
                T.copy(Qs[slot, 0, :, :], q_frag)
            else:
                T.copy(Qs[slot, wg, :, :], q_frag)
            # The query is in registers, so the producer may load the next item's.
            T.mbarrier_arrive(qfree[slot])
            T.fill(acc_o, 0)
            if row_sums:
                T.fill(acc_l, 0)
            T.fill(logsum, 0)
            T.fill(alpha, 1.0)
            T.fill(scores_max, -T.infinity(accum))
            if wg == 1 and served == 0:
                T.named_barrier_arrive(1, consumers)  # let warpgroup 0 go first
            if split == 1:
                split_item(
                    wg,
                    q_frag,
                    Ks,
                    Vs,
                    O,
                    kready,
                    kfree,
                    vready,
                    vfree,
                    handover_stats,
                    handover_rows,
                    acc_s,
                    pcast,
                    acc_o,
                    scores_max,
                    scores_max_prev,
                    alpha,
                    tile_sums,
                    red,
                    logsum,
                    kv_head,
                    q_start,
                    q_len,
                    kv_len,
                    num_key_tiles,
                    done,
                    item_scale,
                    qk_descale,
                    v_descale,
                    req,
                    meta[7] if runs else 0,
                    meta[8] if runs else 1,
                    meta[9] if runs else 0,
                    Part,
                    PartML,
                    Arrive,
                    item_slot,
                )
            else:
                first_stage = done % kstages
                T.sync_threads(own_barrier, consumers)
                T.mbarrier_wait_parity(kready[first_stage], (done // kstages) % 2)
                T.wgmma_gemm(
                    q_frag,
                    Ks[first_stage, :, :],
                    acc_s,
                    transpose_B=True,
                    policy=policy,
                    clear_accum=True,
                )
                T.named_barrier_arrive(next_barrier, consumers)
                T.wait_wgmma(0)
                T.mbarrier_arrive(kfree[first_stage])
                # Tiles before `full` are inside every row's visible range and need no mask.
                if is_causal:
                    # The warpgroup's first row holds its earliest query.
                    first_q = q0 + (wg * half) % span + align
                    full = T.min(num_key_tiles, T.max(0, (first_q + 1) // block_n))
                else:
                    full = T.min(num_key_tiles, kv_len // block_n)
                if use_softcap:
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] *= qk_descale
                if full < 1:
                    for i, j in T.Parallel(half, block_n):
                        if is_causal:
                            hidden = (j >= kv_len) | (j > q0 + (wg * half + i) % span + align)
                        else:
                            hidden = j >= kv_len
                        acc_s[i, j] = T.if_then_else(hidden, -T.infinity(accum), acc_s[i, j])
                if use_softcap:
                    apply_softcap(acc_s)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                for i, j in T.Parallel(half, block_n):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * item_scale - scores_max[i] * item_scale)
                if not row_sums:
                    T.reduce_sum(acc_s, tile_sums, dim=1, batch=2)
                    for i in T.Parallel(half):
                        logsum[i] = tile_sums[i]
                elif partial_sums:
                    add_partial_sums(acc_s, acc_l)
                T.copy(acc_s, pcast)

                step = (
                    Ks,
                    Vs,
                    kready,
                    kfree,
                    vready,
                    vfree,
                    acc_s,
                    pcast,
                    acc_o,
                    scores_max,
                    scores_max_prev,
                )
                for k in T.serial(1, T.max(1, full)):
                    kv_step(
                        q_frag,
                        *step,
                        alpha,
                        tile_sums,
                        red,
                        logsum,
                        own_barrier,
                        next_barrier,
                        k,
                        done + k,
                        q0,
                        wg,
                        align,
                        kv_len,
                        False,
                        item_scale,
                        qk_descale,
                        ones,
                        acc_l,
                        handover_rows,  # anchor store: the idle split handover
                    )
                for k in T.serial(T.max(1, full), num_key_tiles):
                    kv_step(
                        q_frag,
                        *step,
                        alpha,
                        tile_sums,
                        red,
                        logsum,
                        own_barrier,
                        next_barrier,
                        k,
                        done + k,
                        q0,
                        wg,
                        align,
                        kv_len,
                        True,
                        item_scale,
                        qk_descale,
                        ones,
                        acc_l,
                        handover_rows,
                    )

                v_stage = (done + num_key_tiles - 1) % cstages
                for i, j in T.Parallel(half, dim):
                    acc_o[i, j] *= alpha[i]
                if ones_sums:
                    for i, j in T.Parallel(half, sum_cols):
                        acc_l[i, j] *= alpha[i]
                T.mbarrier_wait_parity(vready[v_stage], ((done + num_key_tiles - 1) // cstages) % 2)
                T.wgmma_gemm(pcast, Vs[v_stage, :, :], acc_o, policy=policy, clear_accum=False)
                if ones_sums:
                    T.wgmma_gemm(
                        pcast, ones, acc_l, transpose_B=True, policy=policy, clear_accum=False
                    )
                T.wait_wgmma(0)
                T.mbarrier_arrive(vfree[v_stage])
                if ones_sums:
                    # Every column of the ones product holds the row sum.
                    T.reduce_max(acc_l, logsum, dim=1)
                elif partial_sums:
                    T.reduce_sum(acc_l, logsum, dim=1)

                for i in T.Parallel(half):
                    alpha[i] = v_descale / logsum[i]
                for i, d in T.Parallel(half, dim):
                    row = wg * half + i
                    if q0 + row % span < q_len:
                        O[q_start + q0 + row % span, kv_head * group + row // span, d] = T.cast(
                            acc_o[i, d] * alpha[i], dtype
                        )
            done += num_key_tiles
            served += 1
            T.mbarrier_wait_parity(q_bar[served % 2], (served // 2) % 2)
            work = item_slot[served % 2, meta_count]

    @T.prim_func
    def main(
        Q: T.Tensor([total_q, heads, dim], q_dtype),
        K: kv_pool_type(shape_kv, fp8_dtype, row_stride, head_stride),
        V: kv_pool_type(shape_kv, fp8_dtype, row_stride, head_stride),
        cache_seqlens: T.Tensor([batch], "int32"),
        page_table: T.Tensor([batch, max_pages_per_req], "int32"),
        CuQ: T.Tensor([batch + 1], "int32"),
        QS: T.Tensor([batch, heads_kv], accum),
        KS: T.Tensor(kv_scale_shape, accum),
        VS: T.Tensor(kv_scale_shape, accum),
        O: T.Tensor([total_q, heads, dim], dtype),
        Sched: T.Tensor([2], "int32"),
        Part: T.Tensor(part_shape + [split_chunks, half, dim], wide),
        PartML: T.Tensor(part_shape + [split_chunks, 2, half], accum),
        Arrive: T.Tensor([part_shape[0] * part_shape[1]], "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads):
            # With shared-memory reuse off, the planner places the buffers in the order of
            # their names; the prefixes keep the layout the 16-bit query runs fastest at.
            sa_tile_cum = T.alloc_shared([batch + 1], "int32")
            # Per slot: the item's geometry and its claim number; [0, meta_count + 1] holds a
            # split run's arrival count.
            sb_item_slot = T.alloc_shared([2, meta_count + (2 if runs else 1)], "int32")
            # A split item's warpgroup 1 hands warpgroup 0 its row maxima and sums, and its
            # normalized rows, in sc_mrg and sg_mrg_o.
            sc_mrg = T.alloc_shared([2, half], accum)
            sd_valid = T.alloc_shared([stages], "int32")
            se_Qs = T.alloc_shared([2, 2, half, dim], qk_dtype)
            sf_Kr = T.alloc_shared([stages, block_n, dim], fp8_dtype)
            sg_mrg_o = T.alloc_shared([half, dim], wide)
            sh_Vr = T.alloc_shared([stages, block_n, dim], fp8_dtype)
            # An FP8 query multiplies the stored keys; a 16-bit one, their conversion.
            si_Kc = sf_Kr if q_fp8 else T.alloc_shared([cstages, block_n, dim], wide)
            sj_Vc = T.alloc_shared([cstages, block_n, dim], wide)
            # The B operand that turns the value product's probabilities into row sums.
            sk_ones = T.alloc_shared([sum_cols, block_n], wide) if row_sums else None
            layouts = {
                se_Qs: make_swizzled_layout(se_Qs),
                sf_Kr: make_swizzled_layout(sf_Kr),
                sh_Vr: make_swizzled_layout(sh_Vr),
                sj_Vc: make_swizzled_layout(sj_Vc),
            }
            if not q_fp8:
                layouts[si_Kc] = make_swizzled_layout(si_Kc)
            T.annotate_layout(layouts)
            q_bar = T.alloc_barrier([32, 32])
            qfree = T.alloc_barrier([consumers, consumers])
            kr_ready = T.alloc_barrier([32] * stages)
            # The stored keys are released by whoever reads them.
            kr_free = T.alloc_barrier([consumers if q_fp8 else converters] * stages)
            vr_ready = T.alloc_barrier([32] * stages)
            vr_free = T.alloc_barrier([converters] * stages)
            kc_ready = kr_ready if q_fp8 else T.alloc_barrier([converters] * cstages)
            kc_free = kr_free if q_fp8 else T.alloc_barrier([consumers] * cstages)
            vc_ready = T.alloc_barrier([converters] * cstages)
            vc_free = T.alloc_barrier([consumers] * cstages)
            lo = T.alloc_local([1], "int32")
            hi = T.alloc_local([1], "int32")
            q_row = T.alloc_local([1], "int32")
            request = T.alloc_local([1], "int32")
            meta = T.alloc_local([meta_count], "int32")

            if split_chunks > 1:
                request_prefix((CuQ, cache_seqlens), sa_tile_cum)
            else:
                tiling.cumsum_offsets(CuQ, sa_tile_cum)
            tx = T.get_thread_binding()
            if row_sums:
                for u in T.serial(T.ceildiv(block_n * sum_cols, threads)):
                    element = u * threads + tx
                    if element < block_n * sum_cols:
                        sk_ones[element % sum_cols, element // sum_cols] = T.cast(1.0, wide)
                # The consumers read the ones through the async proxy.
                T.fence_proxy_async()
            T.sync_threads()
            if tx >= consumers:
                T.set_max_nreg(56, 0)  # the producer warpgroup only copies and converts
            if tx >= consumers and tx < consumers + 32:
                producer(
                    Q,
                    K,
                    V,
                    CuQ,
                    cache_seqlens,
                    page_table,
                    Sched,
                    se_Qs,
                    sf_Kr,
                    sh_Vr,
                    sb_item_slot,
                    sd_valid,
                    q_bar,
                    qfree,
                    kr_ready,
                    kr_free,
                    vr_ready,
                    vr_free,
                    sa_tile_cum[batch] * heads_kv,
                    sa_tile_cum,
                    lo,
                    hi,
                    request,
                    q_row,
                    meta,
                    tx - consumers,
                )
            if tx >= consumers + 32:
                converter(
                    sf_Kr,
                    sh_Vr,
                    si_Kc,
                    sj_Vc,
                    sd_valid,
                    kr_ready,
                    kr_free,
                    kc_ready,
                    kc_free,
                    vr_ready,
                    vr_free,
                    vc_ready,
                    vc_free,
                    tx - consumers - 32,
                )
            args = (
                Q,
                se_Qs,
                si_Kc,
                sj_Vc,
                O,
                QS,
                KS,
                VS,
                sb_item_slot,
                q_bar,
                qfree,
                kc_ready,
                kc_free,
                vc_ready,
                vc_free,
                meta,
                sc_mrg,
                sg_mrg_o,
                Part,
                PartML,
                Arrive,
                sk_ones,
            )
            with T.ws(0):
                consumer(0, *args)
            with T.ws(1):
                consumer(1, *args)

    return main


class GQAPagedFP8WSKernel(Kernel, GQAPagedFwdInterface):
    """SM90 warp-specialized paged attention over an FP8 cache for packings whose requests
    fill query tiles.

    It serves a float16 or bfloat16 output over an FP8 cache, the query 16-bit in that dtype
    or FP8, at head dimension 128, over pages of a multiple of 16 rows, causal or
    bidirectional, with a positive scale and an optional softcap, when the packed query rows
    average at least one 128-row tile a request. Windows, sinks and RoPE stay on
    ``GQAPagedFwdKernel``. The partials of a split request's key-tile runs take up to
    _SPLIT_WORKSPACE bytes per kernel instance and stream, allocated on its first call.
    """

    # Host eligibility and the device split schedule must use the same threshold.
    _SPLIT_MIN_TILES = 8

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"gqa_paged_varlen_kernel", "gqa_paged_fp8_decode_kernel"})
    _DIMS: tuple[int, ...] = (128,)
    # A tile's 128 rows are whole heads' query runs, each at least the 8 rows of a swizzle
    # atom so that its TMA box starts on one.
    _GROUPS: tuple[int, ...] = (1, 2, 4, 8, 16)
    # Key tiles in flight: three where the rings fit, which lets the converters run two tiles
    # ahead of the consumers; two otherwise.
    _STAGE_CHOICES: tuple[int, ...] = (3, 2)
    _TILE_ROWS: int = 128
    # Allocation and capacity checks share this kernel's split-item layout.
    _ITEM_META_WORDS: int = 10
    _ROW_SUM_COLS: int = 8
    # The per-request tile prefix shares shared memory with the tiles; 4096 requests take
    # 16 KB of what they leave.
    _MAX_BATCH: int = 4096
    # Bytes the partials of split requests' key-tile runs may take.
    _SPLIT_WORKSPACE: int = 64 << 20

    @classmethod
    def shared_bytes(
        cls,
        dim: int,
        block_n: int,
        stages: int,
        cstages: int,
        q_fp8: bool,
        batch: int,
        row_sums: bool,
    ) -> int:
        """Shared memory the program allocates, with shared-memory reuse off."""

        def padded(nbytes: int) -> int:
            return align_up(nbytes, 16)

        query_bytes = 2 * cls._TILE_ROWS * dim * (1 if q_fp8 else 2)
        stored = 2 * stages * block_n * dim
        converted = (1 if q_fp8 else 2) * cstages * block_n * dim * 2
        # A split item's handover: 64 normalized 16-bit rows.
        merge = cls._TILE_ROWS // 2 * dim * 2
        # Tile offsets; two item slots with two control words each; handover maxima and sums;
        # ring flags, one int32 a stage. They come first, and the query slots after them start
        # on a kilobyte.
        small = (
            padded(4 * (batch + 1))
            + padded(2 * (cls._ITEM_META_WORDS + 2) * 4)
            + padded(cls._TILE_ROWS // 2 * 8)
            + padded(4 * stages)
        )
        flags = align_up(small, 1024)
        # The barriers are static shared memory, which the build reserves as one kilobyte.
        barriers = 1024
        # A WGMMA operand starts on a kilobyte, so the ones may follow up to one of padding.
        ones = (align_up(cls._ROW_SUM_COLS * block_n * 2, 1024) + 1024) if row_sums else 0
        return query_bytes + stored + converted + merge + flags + barriers + ones

    @classmethod
    def tiling_for(cls, call: AttentionCall) -> tuple[int, int, int, bool] | None:
        """The key tile, the stored and converted ring depths, and whether an FP8 query's row
        sums skip the per-tile reduction: the page's tile at the deepest ring that fits, else
        the tile halved down to 64 rows."""
        block_n = GQAPagedFwdWSKernel.block_n_for(call.page_size, call.dim)
        if block_n is None:
            return None
        q_fp8 = call.query_dtype == torch.float8_e4m3fn
        cap = call.smem_budget

        while True:
            for stages in cls._STAGE_CHOICES:
                shape = (call.dim, block_n, stages, stages, q_fp8, call.batch)
                if cls.shared_bytes(*shape, False) <= cap:
                    row_sums = q_fp8 and cls.shared_bytes(*shape, True) <= cap
                    # Same bytes: a deeper stored ring paces the split runs below 128 keys.
                    if q_fp8 and block_n < 128 and stages > 2:
                        return block_n, stages + 1, stages - 1, row_sums
                    return block_n, stages, stages, row_sums
            if block_n <= 64:
                stages = cls._STAGE_CHOICES[-1]
                return block_n, stages, stages, False
            block_n //= 2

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
        if not call.whole_head_groups or call.heads // call.heads_kv not in cls._GROUPS:
            return f"requires a query group of {cls._GROUPS} heads"
        if (reason := nonpositive_scale_refusal(call)) is not None:
            return reason
        if call.page_size <= 0 or GQAPagedFwdWSKernel.block_n_for(call.page_size, call.dim) is None:
            return "requires a page size that is a multiple of 16 rows"
        if call.uses_sliding_window or call.has_sinks or call.fuse_rope:
            return "does not serve windows, sinks or RoPE"
        if call.max_seqlen_q * (call.heads // call.heads_kv) < cls._TILE_ROWS * call.batch:
            return "requires packed query rows averaging one 128-row tile a request"
        if call.batch > cls._MAX_BATCH:
            return f"serves at most {cls._MAX_BATCH} requests"
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """The packed totals are read from the tensors, so one object serves every packing of
        these call facts; the device index is in the identity, as the SM count is."""
        index = call.device_index
        args = dict(
            **paged_args(call),
            tiling=cls.tiling_for(call),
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
        dtype: torch.dtype = torch.float16,
        query_dtype: torch.dtype | None = None,
        per_request_kv_scale: bool = False,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        tiling: "tuple[int, int, int, bool]" = (128, 2, 2, False),
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.dim = dim
        self.page_size = page_size
        self.max_pages_per_req = max_pages_per_req
        self.is_causal = is_causal
        self.dtype = dtype
        self.query_dtype = query_dtype or dtype
        self.per_request_kv_scale = per_request_kv_scale
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.block_n, self.stages, self.cstages, self.row_sums = tiling
        # Whether a request's key tiles split between the warpgroups; a table too short for
        # _SPLIT_MIN_TILES tiles builds without the split.
        table_rows = max_pages_per_req * page_size
        self.split_small = table_rows >= self._SPLIT_MIN_TILES * self.block_n
        # Runs a split request's key tiles divide into. An FP8 query takes two, letting the
        # consumer warpgroups overlap long requests, when the table holds two runs of
        # _SPLIT_MIN_TILES tiles and every request and KV head's partials fit _SPLIT_WORKSPACE
        # bytes; a 16-bit query keeps one.
        runs, partial = 2, self._TILE_ROWS // 2 * (dim * 2 + 8)
        long_table = table_rows >= runs * self._SPLIT_MIN_TILES * self.block_n
        fits = batch * heads_kv * runs * partial <= self._SPLIT_WORKSPACE
        q_fp8 = self.query_dtype == torch.float8_e4m3fn
        self.split_chunks = runs if q_fp8 and long_table and fits else 1
        device = torch.device("cuda", self.device_index)
        self._unit_q_scale = torch.ones((batch, heads_kv), dtype=torch.float32, device=device)
        self._counters: dict = {}
        self.init_config()

    @property
    def kernel(self):
        """The persistent program, which profiling reads."""
        return self.program(self._compile, self.page_size, 0, 0)

    def _compile(self, cfg: dict, page_rows: int, row_stride: int, head_stride: int):
        """The persistent program for this geometry."""
        return _gqa_paged_fp8_ws_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.dim,
            self.page_size,
            self.max_pages_per_req,
            self.is_causal,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
            self.dtype_to_str(self.query_dtype),
            self.per_request_kv_scale,
            self.block_n,
            self.stages,
            self.cstages,
            self.build_target.sm_count,
            self.split_small,
            self.split_chunks,
            self.row_sums,
            self._ITEM_META_WORDS,
            self._ROW_SUM_COLS,
            self._SPLIT_MIN_TILES,
            page_rows,
            row_stride,
            head_stride,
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
        if q.shape[0] == 0:
            return torch.empty(q.shape, dtype=self.dtype, device=q.device)
        q = q.contiguous()
        out = torch.empty(q.shape, dtype=self.dtype, device=q.device)
        # The split runs' partials and arrival counts of the stream's launches: the counts
        # return to zero as each request and KV head combines, so they are zeroed once. A
        # program that keeps one run a request takes placeholders it never reads.
        chunks, rows = self.split_chunks, self._TILE_ROWS // 2
        batch, heads_kv = (self.batch, self.heads_kv) if chunks > 1 else (1, 1)
        wide = torch.float16 if q.dtype == torch.float8_e4m3fn else self.dtype
        capturing = torch.cuda.is_current_stream_capturing()
        key = ("split", torch.cuda.current_stream(q.device).cuda_stream, wide)
        workspace = None if capturing else self._counters.get(key)
        if workspace is None:
            workspace = (
                torch.empty((batch, heads_kv, chunks, rows, self.dim), dtype=wide, device=q.device),
                torch.empty(
                    (batch, heads_kv, chunks, 2, rows), dtype=torch.float32, device=q.device
                ),
                torch.zeros(batch * heads_kv, dtype=torch.int32, device=q.device),
            )
            if not capturing:
                self._counters[key] = workspace
        k_pool, v_pool, layout = kv_pool_views(k_pool, v_pool)
        self.program(self._compile, *layout)(
            q,
            k_pool,
            v_pool,
            cache_seqlens,
            page_table,
            cu_seqlens_q,
            q_scale if q_scale is not None else self._unit_q_scale,
            k_scale,
            v_scale,
            out,
            stream_counter(self._counters, q.device),
            *workspace,
        )
        return out
