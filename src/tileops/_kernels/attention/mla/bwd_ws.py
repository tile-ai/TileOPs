"""SM90 warp-specialized MLA prefill backward for ``dim_qk = 192``, ``dim_v = 128``.

Fixed and packed calls share packed ``(T, H, D)`` inputs; only ``lse`` and ``delta``
layouts differ.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm
from tilelang.layout import (
    make_quarter_bank_swizzled_layout,
    make_swizzled_layout,
)

from tileops._kernels.attention.call_spec import (
    ATTENTION_DTYPES,
    MLABwdCall,
    MLADenseBwdInterface,
    MLAVarlenBwdInterface,
)
from tileops._kernels.attention.mla.bwd import _delta_kernel, _MLABwdBase, packed_dense_call
from tileops._kernels.attention.ws_schedule import claim_work, release_work
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.tiling import one_wave_divisor

__all__ = ["MLADenseBwdWSKernel", "MLAVarlenBwdWSKernel"]


@target_cache(maxsize=32)
def _dq_land_kernel(
    batch: int, heads: int, dim_qk: int, block_m: int, dq_split: int, scale: float, dtype: str
) -> Callable:
    """``dq = scale * dq_acc``, read from the accumulator's per-request register-order tiles."""
    tile = block_m * dim_qk

    # The race check does not model that ``dq_element`` is a bijection.
    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True},
        compile_flags=[*CUDA_COMPILE_FLAGS],
    )
    def _dq_land_func() -> Callable:
        total = T.dynamic("total_q")
        q_tiles = T.dynamic("q_tiles")

        def dq_element(e):
            """``(i, d)`` of offset ``e`` of a dQ accumulator tile, the inverse of the main kernel's
            ``dq_slot``: part 0's ``[dq_split // 2, 128]`` register-by-thread block, then part 1's."""
            r = e // 128 - T.if_then_else(e < block_m * dq_split, 0, dq_split // 2)
            t = e % 128
            lane = t % 32
            i = (t // 32) * 16 + lane // 4 + ((r % 4) // 2) * 8
            c = (r // 4) * 8 + (lane % 4) * 2 + r % 2
            return i, c + T.if_then_else(e < block_m * dq_split, 0, dq_split)

        @T.prim_func
        def _dq_land_main(
            dq_acc: T.Tensor((heads, q_tiles, tile), "float32"),  # type: ignore
            cu_seqlens_q: T.Tensor([batch + 1], T.int32),  # type: ignore
            dq: T.Tensor((total, heads, dim_qk), dtype),  # type: ignore
        ) -> None:
            with T.Kernel(q_tiles, heads, threads=256) as (qt, h):
                out_s = T.alloc_shared([block_m, dim_qk], dtype)
                # The request owning query tile qt, and the tiles of the requests before it.
                b = T.alloc_var("int32", init=batch)
                before = T.alloc_var("int32", init=0)
                cum = T.alloc_var("int32", init=0)
                for r in T.serial(batch):
                    step = T.ceildiv(cu_seqlens_q[r + 1] - cu_seqlens_q[r], block_m)
                    if (b == batch) & (qt < cum + step):
                        b = r
                        before = cum
                    cum = cum + step
                if b < batch:
                    row0 = (qt - before) * block_m
                    q_start = cu_seqlens_q[b]
                    len_q = cu_seqlens_q[b + 1] - q_start
                    # Read the tile in storage order and turn it into rows in shared memory.
                    for e in T.Parallel(tile):
                        i, d = dq_element(e)
                        out_s[i, d] = T.cast(dq_acc[h, qt, e] * scale, dtype)
                    for i, d in T.Parallel(block_m, dim_qk):
                        if row0 + i < len_q:
                            dq[q_start + row0 + i, h, d] = out_s[i, d]

        return _dq_land_main

    return _dq_land_func()


@target_cache(maxsize=32)
def _bwd_ws_kernel(
    batch: int,
    heads: int,
    dim_qk: int,
    dim_v: int,
    block_m: int,
    block_n: int,
    dq_split: int,
    dense_seqlen: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_ctas: int,
    group: int,
) -> Callable:
    """The main backward; ``dense_seqlen`` is the query length of a fixed-length call (its
    key length rides in ``cu_seqlens_kv``), ``0`` for a packed call."""
    accum = "float32"
    scale_log2 = scale * LOG2E
    mma_dtype = "bf16" if dtype == "bfloat16" else "fp16"
    stmatrix = tvm.ir.Op.get("tl.ptx_stmatrix")
    pack = tvm.ir.Op.get("tl.pack_b16")
    hn = block_n // 2  # keys per consumer warpgroup
    c0, c1 = dq_split, dim_qk - dq_split  # dQ columns of consumer warpgroups 0 and 1
    tile = block_m * dim_qk
    dense = dense_seqlen > 0
    # Requests are visited longest first: a CTA ranks every request in one pass.
    assert batch <= 256, "requests are ranked one per consumer thread"

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            # A sync inserted into one role would wait for threads of the others forever;
            # explicit barriers order every shared-memory handoff.
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            # The race check does not model which thread owns a fragment element, so it
            # reports the register-order dQ stores as races.
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _bwd_ws_func() -> Callable:
        total_q = T.dynamic("total_q")
        total_kv = T.dynamic("total_kv")
        q_tiles = T.dynamic("q_tiles")
        stat_shape = (batch, heads, dense_seqlen) if dense else (heads, total_q)

        def acc_element(r, t):
            """``(row, column)`` of register ``r`` of warpgroup thread ``t`` in a ``rows x hn``
            m64 WGMMA accumulator, the registers the n48 WGMMAs write: each 64 rows hold
            ``hn // 2`` registers a thread, four a column octet."""
            half = hn // 2
            row = r // half * 64 + t // 32 * 16 + r % 4 // 2 * 8 + t % 32 // 4
            col = r % half // 4 * 8 + t % 4 * 2 + r % 2
            return row, col

        def dq_slot(i, d):
            """``(reg, thread)`` of element ``(i, d)`` of a dQ tile in the consumers' WGMMA
            accumulators, for part ``d // c0``: thread ``t`` of the part's warpgroup stores register
            ``r`` at ``[r, t]``, so each store instruction writes 128 consecutive f32."""
            c = d % c0
            t = (i // 16) * 32 + (i % 8) * 4 + (c % 8) // 2
            r = (c // 8) * 4 + ((i % 16) // 8) * 2 + c % 2
            return r, t

        @T.macro
        def decode(t, kv_cum, order, dec):
            """Tile ``t`` -> ``dec = (head, request, key block)``. Groups of ``group`` heads
            interleave over the (request, key block) pairs, requests longest first."""
            rt = (t // group) % kv_cum[batch]
            dec[0] = (t // (group * kv_cum[batch])) * group + t % group
            dec[1] = 0
            for r in T.serial(batch):
                if kv_cum[r + 1] <= rt:
                    dec[1] = r + 1
            dec[2] = rt - kv_cum[dec[1]]
            dec[1] = order[dec[1]]

        def first_q_block(kb, shift):
            if is_causal:
                return T.max(0, T.floordiv(kb * block_n - shift, block_m))
            return 0

        @T.macro
        def schedule_prologue(cu_q, cu_kv, order, kv_cum, q_cum, tx):
            """Rank the requests by key length, longest first, and prefix-sum their key blocks
            in that order and their query blocks in packed order."""
            if tx < batch:
                mine = cu_kv[tx + 1] - cu_kv[tx]
                rank = T.alloc_var("int32", init=0)
                for r in T.serial(batch):
                    other = cu_kv[r + 1] - cu_kv[r]
                    if (other > mine) | ((other == mine) & (r < tx)):
                        rank = rank + 1
                order[rank] = tx
            T.sync_threads()
            if tx == 0:
                kv_cum[0] = 0
                q_cum[0] = 0
                for r in T.serial(batch):
                    b = order[r]
                    kv_cum[r + 1] = kv_cum[r] + T.ceildiv(cu_kv[b + 1] - cu_kv[b], block_n)
                    q_cum[r + 1] = q_cum[r] + T.ceildiv(cu_q[r + 1] - cu_q[r], block_m)
            T.sync_threads()

        @T.macro
        def stat_rows(src, dst, slot, b, h, n, rows, end, lane):
            """One lane's two of the 64 per-row statistics of a step; rows past the request
            read as zero."""
            for e in T.unroll(2):
                i = lane + 32 * e
                if dense:
                    dst[slot, i] = T.if_then_else(rows + i < end, src[b, h, n * block_m + i], 0.0)
                else:
                    dst[slot, i] = T.if_then_else(rows + i < end, src[h, rows + i], 0.0)

        @T.macro
        def dq_writer(
            w,
            dq_s0,
            dq_s1,
            dq_acc,
            cu_q,
            cu_kv,
            order,
            kv_cum,
            q_cum,
            tile_s,
            tile_full,
            tile_empty,
            dq_full,
            dq_empty,
            tx,
        ):
            ti = T.alloc_var("int32", init=0)
            g = T.alloc_var("int32", init=0)
            run = T.alloc_var("int32", init=1)
            dec = T.alloc_local([3], "int32")
            while run == 1:
                T.barrier_wait(tile_full[ti & 1], (ti >> 1) & 1)
                t = T.alloc_var("int32")
                t = tile_s[ti & 1]
                T.barrier_arrive(tile_empty[ti & 1])
                if t < 0:
                    run = 0
                else:
                    decode(t, kv_cum, order, dec)
                    h, b, kb = dec[0], dec[1], dec[2]
                    len_q = cu_q[b + 1] - cu_q[b]
                    shift = (cu_kv[b + 1] - cu_kv[b]) - len_q
                    for n in T.serial(first_q_block(kb, shift), T.ceildiv(len_q, block_m)):
                        T.barrier_wait(dq_full[w], g & 1)
                        if tx == 32 * (w + 1):
                            if w == 0:
                                T.call_extern(
                                    "handle",
                                    "tl::tma_store_add",
                                    T.access_ptr(dq_s0[0, 0], "r"),
                                    T.access_ptr(dq_acc[h, q_cum[b] + n, 0], "w"),
                                    block_m * c0 * 4,
                                )
                            else:
                                T.call_extern(
                                    "handle",
                                    "tl::tma_store_add",
                                    T.access_ptr(dq_s1[0, 0], "r"),
                                    T.access_ptr(dq_acc[h, q_cum[b] + n, block_m * c0], "w"),
                                    block_m * c1 * 4,
                                )
                            T.tma_store_arrive()
                            T.tma_store_wait(0)
                            T.barrier_arrive(dq_empty[w])
                        g = g + 1
                    ti = ti + 1

        @T.macro
        def wgmma_nt_x48(acc, a, b, k_dim):
            """``acc[64 x 48] = A[64 x K] B[48 x K]^T``: one n48 WGMMA per 16 of K. ``a`` and ``b``
            are K-major tiles of ``block_m`` and ``hn`` rows with 128-byte swizzle, whose
            64-column atoms lie ``rows * 128`` bytes apart."""
            with T.sblock("wgmma_nt"):
                T.reads()
                T.writes()
                T.sblock_attr({"lexical_alloc_scope": 1})
                desc_a = T.alloc_wgmma_desc()
                desc_b = T.alloc_wgmma_desc()
                T.initialize_wgmma_descriptor(desc_a, T.access_ptr(a, "r"), 1, 1, 64)
                T.initialize_wgmma_descriptor(desc_b, T.access_ptr(b, "r"), 1, 1, 64)
                T.warpgroup_fence_operand(acc, num_regs=24)
                T.warpgroup_arrive()
                for ki in T.unroll(k_dim // 16):
                    T.ptx_wgmma_ss(
                        accum,
                        "m64n48k16",
                        True,
                        True,
                        mma_dtype,
                        mma_dtype,
                        "fp32",
                        desc_a.data,
                        ki // 4 * block_m * 8 + ki % 4 * 2,
                        desc_b.data,
                        ki // 4 * hn * 8 + ki % 4 * 2,
                        acc.data,
                        0,
                        T.Select(ki > 0, 1, 0),
                        1,
                        1,
                    )
                T.warpgroup_commit_batch()
                T.warpgroup_fence_operand(acc, num_regs=24)

        @T.macro
        def wgmma_tn_x48(acc, a, b, m_dim):
            """``acc[M x 48] += A[64 x M]^T B[64 x 48]``: ``a`` is a 64-row tile with 128-byte
            swizzle read M-major, ``b`` a 64 x 48 tile with 32-byte swizzle read N-major; 24
            accumulator registers per 64 of M."""
            with T.sblock("wgmma_tn"):
                T.reads()
                T.writes()
                T.sblock_attr({"lexical_alloc_scope": 1})
                desc_a = T.alloc_wgmma_desc()
                desc_b = T.alloc_wgmma_desc()
                T.initialize_wgmma_descriptor(desc_a, T.access_ptr(a, "r"), 1, 512, 64)
                T.initialize_wgmma_descriptor(desc_b, T.access_ptr(b, "r"), 3, 128, 16)
                T.warpgroup_fence_operand(acc, num_regs=m_dim // 64 * 24)
                T.warpgroup_arrive()
                for mi in T.unroll(m_dim // 64):
                    for ki in T.unroll(4):
                        T.ptx_wgmma_ss(
                            accum,
                            "m64n48k16",
                            False,
                            False,
                            mma_dtype,
                            mma_dtype,
                            "fp32",
                            desc_a.data,
                            mi * 512 + ki * 128,
                            desc_b.data,
                            ki * 32,
                            acc.data,
                            mi * 24,
                            1,
                            1,
                            1,
                        )
                T.warpgroup_commit_batch()
                T.warpgroup_fence_operand(acc, num_regs=m_dim // 64 * 24)

        @T.macro
        def stsm_64x48(acc, acc16, tile, w, t):
            """Store warpgroup thread ``t``'s part of a 64 x 48 n48 accumulator into ``tile[w]``,
            one stmatrix.x4 per 16 x 16 block: its register quads are the block's 8 x 8
            matrices."""
            for r in T.unroll(12):
                for v in T.vectorized(2):
                    acc16[r * 2 + v] = T.cast(acc[r * 2 + v], dtype)
            lane = t % 32
            row = t // 32 * 16 + lane // 8 % 2 * 8 + lane % 8
            for c in T.unroll(3):
                T.call_intrin(
                    "handle",
                    stmatrix,
                    0,
                    4,
                    T.access_ptr(tile[w, row, c * 16 + lane // 16 * 8], "w", extent=8),
                    T.call_intrin("uint32", pack, acc16[c * 8], acc16[c * 8 + 1]),
                    T.call_intrin("uint32", pack, acc16[c * 8 + 2], acc16[c * 8 + 3]),
                    T.call_intrin("uint32", pack, acc16[c * 8 + 4], acc16[c * 8 + 5]),
                    T.call_intrin("uint32", pack, acc16[c * 8 + 6], acc16[c * 8 + 7]),
                )

        @T.macro
        def ep_chunk(w, ep_s, acc, col0, mul, out, row0, len_kv, key0, h):
            """Stage 64 columns of a transposed accumulator as rows and store them."""
            t = T.get_thread_binding() - 128 * (w + 1)
            for r in T.unroll(acc.shape[0]):
                d, j = acc_element(r, t)
                if (d >= col0) & (d < col0 + 64):
                    ep_s[w, j, d - col0] = T.cast(acc[r] * mul, dtype)
            T.fence_proxy_async()
            T.sync_threads(barrier_id=3 + w, arrive_count=128)
            if key0 + hn <= len_kv:
                T.copy(ep_s[w, :, :], out[row0 : row0 + hn, h, col0 : col0 + 64])
            else:
                # The tile ends past its request: a box store would write the next one.
                for j, d in T.Parallel(hn, 64):
                    if key0 + j < len_kv:
                        out[row0 + j, h, col0 + d] = ep_s[w, j, d]
            T.sync_threads(barrier_id=3 + w, arrive_count=128)

        @T.macro
        def consumer(
            w,
            k_s,
            v_s,
            q_s,
            do_s,
            lse_s,
            dl_s,
            p_s,
            ds_s,
            dq_s0,
            dq_s1,
            ep_s,
            cu_q,
            cu_kv,
            order,
            kv_cum,
            tile_s,
            tile_full,
            tile_empty,
            kv_full,
            kv_empty,
            q_full,
            do_full,
            q_empty,
            do_empty,
            ds_ready,
            ds_free,
            dq_full,
            dq_empty,
            dk,
            dv,
        ):
            # FIXME(staged-rollout): the WGMMA accumulators are plain registers.
            #
            # Broken invariant: a consumer warpgroup's accumulator is a TileLang fragment.
            # Why: TileLang refuses to invert a fragment layout of over 64 rows offset to a
            #      later warpgroup.
            # Cleanup: return to fragments with the offset layout once TileLang inverts it.
            s = T.alloc_local([block_m * hn // 128], accum)
            dp = T.alloc_local([block_m * hn // 128], accum)
            dvt = T.alloc_local([dim_v * hn // 128], accum)
            dkt = T.alloc_local([dim_qk * hn // 128], accum)
            acc16 = T.alloc_local([block_m * hn // 128], dtype)
            dq_f = T.alloc_fragment([block_m, 64], accum)
            dq_g = T.alloc_fragment([block_m, 64], accum)
            tid = T.get_thread_binding() - 128 * (w + 1)
            ti = T.alloc_var("int32", init=0)
            g = T.alloc_var("int32", init=0)
            run = T.alloc_var("int32", init=1)
            dec = T.alloc_local([3], "int32")
            # Fence the prologue's shared writes once, so no key step starts with a fence.
            T.fence_proxy_async()
            while run == 1:
                T.barrier_wait(tile_full[ti & 1], (ti >> 1) & 1)
                t = T.alloc_var("int32")
                t = tile_s[ti & 1]
                T.barrier_arrive(tile_empty[ti & 1])
                if t < 0:
                    run = 0
                else:
                    decode(t, kv_cum, order, dec)
                    h, b, kb = dec[0], dec[1], dec[2]
                    kv_start = cu_kv[b]
                    len_q = cu_q[b + 1] - cu_q[b]
                    len_kv = cu_kv[b + 1] - kv_start
                    shift = len_kv - len_q
                    key0 = kb * block_n + w * hn
                    for r in T.unroll(dim_v * hn // 128):
                        dvt[r] = 0.0
                    for r in T.unroll(dim_qk * hn // 128):
                        dkt[r] = 0.0
                    T.barrier_wait(kv_full, ti & 1)
                    for n in T.serial(first_q_block(kb, shift), T.ceildiv(len_q, block_m)):
                        slot = g % 2
                        phase = (g >> 1) & 1
                        q0 = n * block_m
                        T.barrier_wait(q_full[slot], phase)
                        wgmma_nt_x48(s, q_s[slot, 0, 0], k_s[w, 0, 0], dim_qk)
                        T.barrier_wait(do_full[slot], phase)
                        wgmma_nt_x48(dp, do_s[slot, 0, 0], v_s[w, 0, 0], dim_v)
                        T.wait_wgmma(1)
                        T.warpgroup_fence_operand(s, num_regs=24)
                        for r in T.unroll(block_m * hn // 128):
                            i, j = acc_element(r, tid)
                            key = key0 + j
                            row = q0 + i
                            in_range = (key < len_kv) & (row < len_q)
                            visible = in_range & (key <= row + shift) if is_causal else in_range
                            s[r] = T.if_then_else(
                                visible,
                                T.exp2(s[r] * scale_log2 - lse_s[slot, i] * LOG2E),
                                0,
                            )
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(dp, num_regs=24)
                        # Both warpgroups' previous dQ has read this warpgroup's dS.
                        T.barrier_wait(ds_free[w], (g + 1) & 1)
                        for r in T.unroll(block_m * hn // 128):
                            i, _ = acc_element(r, tid)
                            dp[r] = s[r] * (dp[r] - dl_s[slot, i])
                        stsm_64x48(s, acc16, p_s, w, tid)
                        stsm_64x48(dp, acc16, ds_s, w, tid)
                        T.fence_proxy_async()
                        T.sync_threads(barrier_id=3 + w, arrive_count=128)
                        T.barrier_arrive(ds_ready[w])
                        wgmma_tn_x48(dvt, do_s[slot, 0, 0], p_s[w, 0, 0], dim_v)
                        T.barrier_wait(ds_ready[1 - w], g & 1)
                        if w == 0:
                            # Warpgroup 0's 128 columns as two 64-column atoms of K.
                            T.wgmma_gemm(
                                ds_s[0, :, :],
                                k_s[0, :, 0:64],
                                dq_f,
                                policy=T.GemmWarpPolicy.FullRow,
                                clear_accum=True,
                            )
                            T.wgmma_gemm(
                                ds_s[1, :, :],
                                k_s[1, :, 0:64],
                                dq_f,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                            T.wgmma_gemm(
                                ds_s[0, :, :],
                                k_s[0, :, 64:128],
                                dq_g,
                                policy=T.GemmWarpPolicy.FullRow,
                                clear_accum=True,
                            )
                            T.wgmma_gemm(
                                ds_s[1, :, :],
                                k_s[1, :, 64:128],
                                dq_g,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                        else:
                            T.wgmma_gemm(
                                ds_s[0, :, :],
                                k_s[0, :, c0:dim_qk],
                                dq_f,
                                policy=T.GemmWarpPolicy.FullRow,
                                clear_accum=True,
                            )
                            T.wgmma_gemm(
                                ds_s[1, :, :],
                                k_s[1, :, c0:dim_qk],
                                dq_f,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                        # dK runs while dQ is staged.
                        wgmma_tn_x48(dkt, q_s[slot, 0, 0], ds_s[w, 0, 0], dim_qk)
                        T.wait_wgmma(1)
                        T.warpgroup_fence_operand(dvt, num_regs=48)
                        T.warpgroup_fence_operand(dq_f, num_regs=32)
                        if w == 0:
                            T.warpgroup_fence_operand(dq_g, num_regs=32)
                        T.barrier_wait(dq_empty[w], (g + 1) & 1)
                        if w == 0:
                            for i, d in T.Parallel(block_m, 64):
                                r, tt = dq_slot(i, d)
                                dq_s0[r, tt] = dq_f[i, d]
                            for i, d in T.Parallel(block_m, 64):
                                r, tt = dq_slot(i, d + 64)
                                dq_s0[r, tt] = dq_g[i, d]
                        else:
                            for i, d in T.Parallel(block_m, c1):
                                r, tt = dq_slot(i, d)
                                dq_s1[r, tt] = dq_f[i, d]
                        T.fence_proxy_async()
                        T.barrier_arrive(dq_full[w])
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(dkt, num_regs=72)
                        T.barrier_arrive(ds_free[0])
                        T.barrier_arrive(ds_free[1])
                        T.barrier_arrive(q_empty[slot])
                        T.barrier_arrive(do_empty[slot])
                        g = g + 1
                    # K and V are free: the next tile's load overlaps this epilogue.
                    T.barrier_arrive(kv_empty)
                    row0 = kv_start + key0
                    for c in T.unroll(5):
                        if c == 0:
                            ep_chunk(w, ep_s, dkt, 0, scale, dk, row0, len_kv, key0, h)
                        elif c == 1:
                            ep_chunk(w, ep_s, dkt, 64, scale, dk, row0, len_kv, key0, h)
                        elif c == 2:
                            ep_chunk(w, ep_s, dkt, 128, scale, dk, row0, len_kv, key0, h)
                        elif c == 3:
                            ep_chunk(w, ep_s, dvt, 0, 1.0, dv, row0, len_kv, key0, h)
                        else:
                            ep_chunk(w, ep_s, dvt, 64, 1.0, dv, row0, len_kv, key0, h)
                    ti = ti + 1

        @T.prim_func
        def _bwd_ws_main(
            q: T.Tensor((total_q, heads, dim_qk), dtype),  # type: ignore
            k: T.Tensor((total_kv, heads, dim_qk), dtype),  # type: ignore
            v: T.Tensor((total_kv, heads, dim_v), dtype),  # type: ignore
            do: T.Tensor((total_q, heads, dim_v), dtype),  # type: ignore
            lse: T.Tensor(stat_shape, accum),  # type: ignore
            delta: T.Tensor(stat_shape, accum),  # type: ignore
            cu_q: T.Tensor([batch + 1], T.int32),  # type: ignore
            cu_kv: T.Tensor([batch + 1], T.int32),  # type: ignore
            dq_acc: T.Tensor((heads, q_tiles, tile), accum),  # type: ignore
            dk: T.Tensor((total_kv, heads, dim_qk), dtype),  # type: ignore
            dv: T.Tensor((total_kv, heads, dim_v), dtype),  # type: ignore
            sched: T.Tensor([2], "int32"),  # type: ignore
        ) -> None:
            with T.Kernel(num_ctas, threads=384) as bid:
                k_s = T.alloc_shared([2, hn, dim_qk], dtype)
                v_s = T.alloc_shared([2, hn, dim_v], dtype)
                q_s = T.alloc_shared([2, block_m, dim_qk], dtype)
                do_s = T.alloc_shared([2, block_m, dim_v], dtype)
                lse_s = T.alloc_shared([2, block_m], accum)
                dl_s = T.alloc_shared([2, block_m], accum)
                p_s = T.alloc_shared([2, block_m, hn], dtype)
                ds_s = T.alloc_shared([2, block_m, hn], dtype)
                dq_s0 = T.alloc_shared([c0 // 2, 128], accum)
                dq_s1 = T.alloc_shared([c1 // 2, 128], accum)
                ep_s = T.alloc_shared([2, hn, 64], dtype)
                tile_s = T.alloc_shared([2], "int32")
                order = T.alloc_shared([batch], "int32")
                kv_cum = T.alloc_shared([batch + 1], "int32")
                q_cum = T.alloc_shared([batch + 1], "int32")
                T.annotate_layout(
                    {
                        k_s: make_swizzled_layout(k_s),
                        v_s: make_swizzled_layout(v_s),
                        q_s: make_swizzled_layout(q_s),
                        do_s: make_swizzled_layout(do_s),
                        p_s: make_quarter_bank_swizzled_layout(p_s),
                        ds_s: make_quarter_bank_swizzled_layout(ds_s),
                        ep_s: make_swizzled_layout(ep_s),
                    }
                )

                tile_full = T.alloc_barrier(arrive_count=[32, 32])
                tile_empty = T.alloc_barrier(arrive_count=[320, 320])
                kv_full = T.alloc_barrier(arrive_count=32)
                kv_empty = T.alloc_barrier(arrive_count=256)
                q_full = T.alloc_barrier(arrive_count=[32, 32])
                do_full = T.alloc_barrier(arrive_count=[32, 32])
                q_empty = T.alloc_barrier(arrive_count=[256, 256])
                do_empty = T.alloc_barrier(arrive_count=[256, 256])
                ds_ready = T.alloc_barrier(arrive_count=[128, 128])
                ds_free = T.alloc_barrier(arrive_count=[256, 256])
                dq_full = T.alloc_barrier(arrive_count=[128, 128])
                dq_empty = T.alloc_barrier(arrive_count=[1, 1])
                tx = T.get_thread_binding()
                schedule_prologue(cu_q, cu_kv, order, kv_cum, q_cum, tx)
                n_tiles = heads * kv_cum[batch]

                if tx < 128:
                    T.dec_max_nreg(24)
                    if tx < 32:
                        tcur = T.alloc_var("int32", init=bid)
                        claimed = T.alloc_local([1], "int32")
                        ti = T.alloc_var("int32", init=0)
                        g = T.alloc_var("int32", init=0)
                        dec = T.alloc_local([3], "int32")
                        while tcur < n_tiles:
                            T.barrier_wait(tile_empty[ti & 1], ((ti >> 1) + 1) & 1)
                            if tx == 0:
                                tile_s[ti & 1] = tcur
                            T.barrier_arrive(tile_full[ti & 1])
                            decode(tcur, kv_cum, order, dec)
                            h, b, kb = dec[0], dec[1], dec[2]
                            q_start = cu_q[b]
                            kv_start = cu_kv[b]
                            len_q = cu_q[b + 1] - q_start
                            shift = (cu_kv[b + 1] - kv_start) - len_q
                            T.barrier_wait(kv_empty, (ti + 1) & 1)
                            for hh in T.unroll(2):
                                rows = kv_start + kb * block_n + hh * hn
                                T.tma_copy(
                                    k[rows : rows + hn, h, :], k_s[hh, :, :], barrier=kv_full
                                )
                                T.tma_copy(
                                    v[rows : rows + hn, h, :], v_s[hh, :, :], barrier=kv_full
                                )
                            T.barrier_arrive(kv_full)
                            for n in T.serial(first_q_block(kb, shift), T.ceildiv(len_q, block_m)):
                                slot = g % 2
                                rows = q_start + n * block_m
                                T.barrier_wait(q_empty[slot], ((g >> 1) + 1) & 1)
                                T.tma_copy(
                                    q[rows : rows + block_m, h, :],
                                    q_s[slot, :, :],
                                    barrier=q_full[slot],
                                )
                                # lse and delta rows are 4 bytes apart and a request starts
                                # anywhere, so TMA's 16-byte stride rule does not hold: each
                                # lane loads two, released to the consumers by its arrival.
                                stat_rows(lse, lse_s, slot, b, h, n, rows, q_start + len_q, tx)
                                T.barrier_arrive(q_full[slot])
                                T.barrier_wait(do_empty[slot], ((g >> 1) + 1) & 1)
                                T.tma_copy(
                                    do[rows : rows + block_m, h, :],
                                    do_s[slot, :, :],
                                    barrier=do_full[slot],
                                )
                                stat_rows(delta, dl_s, slot, b, h, n, rows, q_start + len_q, tx)
                                T.barrier_arrive(do_full[slot])
                                g = g + 1
                            claim_work(sched, tx, claimed)
                            tcur = claimed[0] + num_ctas
                            ti = ti + 1
                        # A negative tile tells every role the list is done.
                        T.barrier_wait(tile_empty[ti & 1], ((ti >> 1) + 1) & 1)
                        if tx == 0:
                            tile_s[ti & 1] = -1
                        T.barrier_arrive(tile_full[ti & 1])
                    elif tx < 64:
                        dq_writer(
                            0,
                            dq_s0,
                            dq_s1,
                            dq_acc,
                            cu_q,
                            cu_kv,
                            order,
                            kv_cum,
                            q_cum,
                            tile_s,
                            tile_full,
                            tile_empty,
                            dq_full,
                            dq_empty,
                            tx,
                        )
                    elif tx < 96:
                        dq_writer(
                            1,
                            dq_s0,
                            dq_s1,
                            dq_acc,
                            cu_q,
                            cu_kv,
                            order,
                            kv_cum,
                            q_cum,
                            tile_s,
                            tile_full,
                            tile_empty,
                            dq_full,
                            dq_empty,
                            tx,
                        )
                elif tx < 256:
                    T.inc_max_nreg(240)
                    consumer(
                        0,
                        k_s,
                        v_s,
                        q_s,
                        do_s,
                        lse_s,
                        dl_s,
                        p_s,
                        ds_s,
                        dq_s0,
                        dq_s1,
                        ep_s,
                        cu_q,
                        cu_kv,
                        order,
                        kv_cum,
                        tile_s,
                        tile_full,
                        tile_empty,
                        kv_full,
                        kv_empty,
                        q_full,
                        do_full,
                        q_empty,
                        do_empty,
                        ds_ready,
                        ds_free,
                        dq_full,
                        dq_empty,
                        dk,
                        dv,
                    )
                else:
                    T.inc_max_nreg(240)
                    consumer(
                        1,
                        k_s,
                        v_s,
                        q_s,
                        do_s,
                        lse_s,
                        dl_s,
                        p_s,
                        ds_s,
                        dq_s0,
                        dq_s1,
                        ep_s,
                        cu_q,
                        cu_kv,
                        order,
                        kv_cum,
                        tile_s,
                        tile_full,
                        tile_empty,
                        kv_full,
                        kv_empty,
                        q_full,
                        do_full,
                        q_empty,
                        do_empty,
                        ds_ready,
                        ds_free,
                        dq_full,
                        dq_empty,
                        dk,
                        dv,
                    )
                T.sync_threads()
                release_work(sched, tx, num_ctas)

        return _bwd_ws_main

    return _bwd_ws_func()


class _MLABwdWSKernelBase(_MLABwdBase):
    """The three launches of one backward call over packed tensors."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: MLABwdCall) -> str | None:
        # The kernel's WGMMAs are laid out for this head only.
        if (call.dim_qk, call.dim_v) != (192, 128):
            return (
                "serves dim_qk 192 and dim_v 128, the decompressed MLA head, got "
                f"{call.dim_qk} and {call.dim_v}"
            )
        if call.dtype not in ATTENTION_DTYPES:
            return f"runs float16 and bfloat16, got {call.dtype}"
        if call.batch > 256:
            return f"ranks at most 256 requests per call, got {call.batch}"
        return super().refusal(call)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # [next tile, CTAs retired]; the kernel returns both to zero.
        self.sched = torch.zeros(2, dtype=torch.int32, device=self._build_device)

    # Fixed by the kernel's WGMMAs, not tunable: they are m64 n48, two consumer
    # warpgroups of 48 keys make the 96-key tile, and their dQ register order gives
    # warpgroup 0 the first 128 dQ columns (two 64-column atoms of K).
    _BLOCK_M, _BLOCK_N, _DQ_SPLIT = 64, 96, 128

    def _run(self, q, k, v, o, do, lse, cu_q, cu_kv, dense_seqlen):
        block_m, block_n = self._BLOCK_M, self._BLOCK_N
        total_q = q.shape[0]
        if dense_seqlen:
            kv_blocks = -(-self.seqlen_kv // block_n)
        else:
            kv_blocks = -(-k.shape[0] // (block_n * self.batch))
        # Heads interleaved per group.
        num_sms = self.build_target.sm_count
        group = one_wave_divisor(self.heads, kv_blocks, num_sms)
        tiles_bound = self.heads * (k.shape[0] // block_n + self.batch)
        num_ctas = min(num_sms, tiles_bound)
        prep, main, land = self.program(self._compile, dense_seqlen, num_ctas, group)
        delta = prep(o, do)
        q_tiles = total_q // block_m + self.batch
        dq_acc = torch.zeros(
            self.heads, q_tiles, block_m * self.dim_qk, dtype=torch.float32, device=q.device
        )
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        main(q, k, v, do, lse, delta, cu_q, cu_kv, dq_acc, dk, dv, self.sched)
        dq = torch.empty_like(q)
        land(dq_acc, cu_q, dq)
        return dq, dk, dv

    def _compile(self, cfg: dict, dense_seqlen: int, num_ctas: int, group: int):
        """The three programs of one backward call: the delta, the main pass over *num_ctas*
        CTAs interleaving *group* heads, and the dQ landing; *dense_seqlen* is the query length
        of a fixed-length call, ``0`` for a packed one."""
        block_m, block_n, dq_split = self._BLOCK_M, self._BLOCK_N, self._DQ_SPLIT
        prep = _delta_kernel(self.batch, self.heads, self.dim_v, dense_seqlen, self.dtype_str, True)
        main = _bwd_ws_kernel(
            self.batch,
            self.heads,
            self.dim_qk,
            self.dim_v,
            block_m,
            block_n,
            dq_split,
            dense_seqlen,
            self.is_causal,
            self.scale,
            self.dtype_str,
            num_ctas,
            group,
        )
        land = _dq_land_kernel(
            self.batch, self.heads, self.dim_qk, block_m, dq_split, self.scale, self.dtype_str
        )
        return CompiledProgram(prep), CompiledProgram(main), CompiledProgram(land)


class MLADenseBwdWSKernel(_MLABwdWSKernelBase, MLADenseBwdInterface):
    """Warp-specialized MLA prefill backward over fixed-length requests (BSHD)."""

    def forward(self, q, k, v, o, do, lse):
        self._require_devices(q=q, k=k, v=v, o=o, do=do, lse=lse)
        dq, dk, dv = self._run(*packed_dense_call(q, k, v, o, do, lse), q.shape[1])
        return dq.view(q.shape), dk.view(k.shape), dv.view(v.shape)


class MLAVarlenBwdWSKernel(_MLABwdWSKernelBase, MLAVarlenBwdInterface):
    """Warp-specialized MLA prefill backward over packed requests (THD)."""

    def forward(self, q, k, v, o, do, lse, cu_seqlens_q, cu_seqlens_kv):
        self._require_devices(q=q, k=k, v=v, o=o, do=do, lse=lse)
        return self._run(q, k, v, o, do, lse, cu_seqlens_q, cu_seqlens_kv, 0)
