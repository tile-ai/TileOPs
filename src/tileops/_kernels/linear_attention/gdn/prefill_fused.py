"""Gated DeltaNet (GDN) prefill in one kernel: the chunk inverse, the state walk and the output."""

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    LOG2E,
    NAMED_BARRIERS,
    SETMAXNREG_GRANULARITY,
    SM90_REGISTERS,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.gdn.prefill_common import (
    L2NORM_EPS,
    softplus,
    step_size,
    token_tensor,
)
from tileops._kernels.state_pool import state_row

__all__ = [
    "FUSED_PREFILL_DIM",
    "chunk_products_program",
    "fused_gdr_prefill",
    "fused_gdr_prefill_program",
]

# Key and value width the kernel and its helpers are written for: the 128-byte swizzle holds
# 64 of the 128 columns an atom, and two state warp groups hold 64 value rows each. The
# dispatcher reads it to route a call here.
FUSED_PREFILL_DIM = 128


class _ProductTile:
    """The tiles of a chunk's products record, which :func:`chunk_products_program` writes and
    the walk copies in: T, which forms Vn from X, and P, which forms O from Vn; ``COUNT`` of
    them."""

    INVERSE, SCORES, COUNT = range(3)


class _FactorRow:
    """The rows of a chunk's token-factor record, which :func:`chunk_products_program` writes
    and the walk copies in, one value a token: e^gc times the key's reciprocal norm, e^gc times
    the query's, e^(gl - gc) times the key's (each norm 1 unless Q and K are normalized in
    kernel) and e^gl; ``COUNT`` of them."""

    EG, EGQ, GREV, GLAST, COUNT = range(5)


def form_chunk_products(
    q, k, gate, beta, nb, xb, t_out, p_out, scale, tx, barrier_id, dtype,
    mode=None, rq=None, rk=None, eg=None, egq=None, grev=None,
):  # fmt: skip
    """The call of ``gdn_chunk_tp`` that forms one chunk's T and P by one warp group over
    *dtype* tiles, each tile or vector given by its first element; the kernel states it as a
    statement of its own. With
    *mode*, Q and K are normalized: 1 forms their reciprocal norms into *rq* and *rk*, 2 reads
    them there, and *eg*, *egq* and *grev* are rescaled as ``gdn_chunk_tp`` states. A plain
    function rather than a macro, which would bind each element to a variable of its own."""
    tiles = (T.address_of(q), T.address_of(k), T.address_of(gate), T.address_of(beta))
    exchange = (T.address_of(nb), T.address_of(xb), T.address_of(t_out), T.address_of(p_out))
    if mode is None:
        return T.call_extern(
            "handle",
            "tileops::gdn_chunk_tp_" + ("bf16" if dtype == "bfloat16" else "fp16"),
            *tiles,
            T.float32(scale),
            *exchange,
            tx,
            barrier_id,
        )
    norms = (T.address_of(rq), T.address_of(rk), T.address_of(eg), T.address_of(egq))
    return T.call_extern(
        "handle",
        "tileops::gdn_chunk_tp_l2_" + ("bf16" if dtype == "bfloat16" else "fp16"),
        *tiles,
        T.float32(scale),
        mode,
        T.float32(L2NORM_EPS),
        *norms,
        T.address_of(grev),
        *exchange,
        tx,
        barrier_id,
    )


def gate_factors(gate, last, valid, step):
    """What one token gives its chunk's products and walk, from its cumulative log gate
    *gate*, the chunk's last *last*, whether it lies inside its sequence, and its step size:
    the gate in log2 units, the step size, e^gc, e^(gl - gc) and e^gl. A token past the
    sequence's end takes a zero step size and a zero e^(gl - gc), so it moves neither the state
    nor a valid output."""
    return (
        gate * LOG2E,
        T.if_then_else(valid, step, 0.0),
        T.exp2(gate * LOG2E),
        T.if_then_else(valid, T.exp2((last - gate) * LOG2E), 0.0),
        T.exp2(last * LOG2E),
    )


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
    compile_flags=[
        *CUDA_COMPILE_FLAGS,
        "-DENABLE_BF16",
        *csrc_include("gdn_inverse_helper.h", "gdn_scan_helper.h"),
    ],
)
def _build_fused_prefill_kernel(
    heads: int,
    key_heads: int,
    scale: float,
    dtype: str,
    gate_dtype: str | None,
    beta_dtype: str | None,
    seqlen_dtype: str,
    use_initial_state: bool,
    is_cp: bool,
    state_v_first: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    pooled: bool = False,
    l2norm: bool = False,
    q_stride: int | None = None,
    k_stride: int | None = None,
    v_stride: int | None = None,
    b_stride: int | None = None,
    products: bool = False,
):
    """One CTA walks one (sequence, value head), its 128 x 128 state value-major in registers,
    or under *products* half of it.

    Per 64-token chunk, with gc the within-chunk cumulative log gate, gl its last entry and
    G[s, t] = e^(gc_s - gc_t):

        T   = (I + strict_lower(diag(beta) (G * K K^T)))^-1 diag(beta)
        P   = scale lower(G * Q K^T)
        X^T = V^T - (S^T K^T) diag(e^gc)                     Vn^T = X^T T^T
        O^T = scale (S^T Q^T) diag(e^gc) + Vn^T P^T
        S^T = e^gl S^T + Vn^T diag(e^(gl - gc)) K

    Two state warp groups hold 64 value rows of S^T each; an auxiliary group forms T and P a
    chunk ahead, and a producer group copies tiles in and the output out. Under *products*,
    :func:`chunk_products_program` has formed T, P and the gate factors, which the producer
    copies in, and two CTAs walk a head: one state group holds the CTA's 64 value rows and
    hands S^T and Vn^T to an output group, which forms O^T. Its copies are issued by one warp,
    which alone waits on a stage's release, so no producer thread can lag a whole ring of
    stages behind and wait on a release that never comes.
    """
    num_tokens = T.dynamic("num_tokens")
    batch_size = T.dynamic("batch_size")
    raw_batch_size = T.dynamic("raw_batch_size")
    dim = FUSED_PREFILL_DIM
    # One WGMMA M extent per chunk, the size gdn_inverse_helper.h inverts.
    chunk = WGMMA_ROWS
    accum_dtype = "float32"
    inv_dtype = "float16"
    group = heads // key_heads
    state_shape = (batch_size, heads, dim, dim)
    final_shape = (raw_batch_size, heads, dim, dim)
    pool_shape = (T.dynamic("pool_size"), heads, dim, dim)
    q_type = token_tensor((1, num_tokens, key_heads, dim), q_stride, dtype)
    k_type = token_tensor((1, num_tokens, key_heads, dim), k_stride, dtype)
    v_type = token_tensor((1, num_tokens, heads, dim), v_stride, dtype)
    if products:
        num_tiles = T.dynamic("num_tiles")
        x1_type = T.Tensor((num_tiles, heads, _ProductTile.COUNT, WGMMA_ROWS, WGMMA_ROWS), dtype)
        x2_type = T.Tensor((num_tiles, heads, _FactorRow.COUNT, WGMMA_ROWS), "float32")
    else:
        x1_type = T.Tensor((1, num_tokens, heads), gate_dtype)
        x2_type = token_tensor((1, num_tokens, heads), b_stride, beta_dtype)

    def inputs(x1, x2):
        return (None, None, x1, x2) if products else (x1, x2, None, None)

    # A partitioned walk starts from corrected states, one a partition, not from the pool.
    assert not (pooled and is_cp), "a pooled build walks whole sequences"
    suffix = "bf16" if dtype == "bfloat16" else "fp16"
    # Value rows of S^T one state group holds.
    rows = dim // 2
    groups = 1 if products else 2
    value_split = 2 // groups
    width = groups * rows
    stages = 3
    threads = (groups + 2) * WARPGROUP_THREADS
    state_threads = groups * WARPGROUP_THREADS
    aux_threads = WARPGROUP_THREADS
    tp_stages = stages if products else 2
    producer_lanes = 32 if products else chunk

    # Registers a thread of each group may hold. A state group keeps S^T (64 floats), its
    # bfloat16 copy and three 64 x 64 accumulators live at once; the auxiliary group's inverse
    # fits in 104 without spilling, and with Q/K normalized in kernel spills a few registers a
    # chunk at no measured cost; the producer only issues copies and scalar work. Under
    # products the lone state group and the output group, which holds one accumulator, share
    # what the second state group and the inverse leave.
    state_regs, aux_regs, producer_regs = 192, 104, 24
    if products:
        state_regs, aux_regs, producer_regs = 232, 160, 40
    for regs in (state_regs, aux_regs, producer_regs):
        assert regs % SETMAXNREG_GRANULARITY == 0, regs
    assert (groups * state_regs + aux_regs + producer_regs) * WARPGROUP_THREADS <= SM90_REGISTERS

    # Named barriers: two that order the state groups' products, one for the inverse's
    # exchange. TileLang's own synchronization takes lower ids.
    order_barrier = 8
    inverse_barrier = 13
    assert order_barrier + 1 < NAMED_BARRIERS and inverse_barrier < NAMED_BARRIERS
    assert inverse_barrier not in (order_barrier, order_barrier + 1)

    @T.macro
    def produce_gates(
        i_s, left, ds, seq_end, bh, g, b, g_shared, b_shared, eg_shared, grev_shared,
        glast_shared, data_ready, ptx,
    ):  # fmt: skip
        gate = T.cast(g[0, T.min(left + ptx, seq_end - 1), bh], accum_dtype)
        last = T.cast(g[0, T.min(left + chunk, seq_end) - 1, bh], accum_dtype)
        factors = gate_factors(
            gate,
            last,
            left + ptx < seq_end,
            T.cast(
                step_size(b[0, T.min(left + ptx, seq_end - 1), bh], beta_sigmoid, allow_neg_eigval),
                accum_dtype,
            ),
        )
        g_shared[ds, ptx] = factors[0]
        b_shared[ds, ptx] = factors[1]
        eg_shared[ds, ptx] = factors[2]
        grev_shared[ds, ptx] = factors[3]
        if ptx == 0:
            glast_shared[ds, 0] = factors[4]
        T.barrier_arrive(data_ready[ds])

    @T.macro
    def produce(
        i_s,
        seq_start,
        seq_end,
        bh,
        bhg,
        col0,
        q,
        k,
        v,
        g,
        b,
        q_shared,
        k_shared,
        v_shared,
        g_shared,
        b_shared,
        eg_shared,
        grev_shared,
        glast_shared,
        data_ready,
        data_free,
        ptx,
        tile,
        tp,
        f,
        t_shared,
        p_shared,
        egq_shared,
    ):
        # Chunk i_s's tiles and gate vectors into stage i_s % stages once every consumer has
        # left the chunk it held, one token a thread. Rows past the sequence's end take a zero
        # step size and repeat its last gate, so they move neither the state nor a valid output.
        left = seq_start + i_s * chunk
        ds = i_s % stages
        T.barrier_wait(data_free[ds], ((i_s // stages) % 2) ^ 1)
        if ptx < 32:
            T.tma_copy(
                q[0, left : left + chunk, bhg, 0:dim],
                q_shared[ds, :, :],
                barrier=data_ready[ds],
                leader_scope_threads=32,
            )
            T.tma_copy(
                k[0, left : left + chunk, bhg, 0:dim],
                k_shared[ds, :, :],
                barrier=data_ready[ds],
                leader_scope_threads=32,
            )
            T.tma_copy(
                v[0, left : left + chunk, bh, col0 : col0 + width],
                v_shared[ds, :, :],
                barrier=data_ready[ds],
                leader_scope_threads=32,
            )
            if products:
                T.tma_copy(
                    tp[tile + i_s, bh, _ProductTile.INVERSE, :, :],
                    t_shared[ds, :, :],
                    barrier=data_ready[ds],
                    leader_scope_threads=32,
                )
                T.tma_copy(
                    tp[tile + i_s, bh, _ProductTile.SCORES, :, :],
                    p_shared[ds, :, :],
                    barrier=data_ready[ds],
                    leader_scope_threads=32,
                )
                for row, buf in (
                    (_FactorRow.EG, eg_shared),
                    (_FactorRow.EGQ, egq_shared),
                    (_FactorRow.GREV, grev_shared),
                    (_FactorRow.GLAST, glast_shared),
                ):
                    T.tma_copy(
                        f[tile + i_s, bh, row, :],
                        buf[ds, :],
                        barrier=data_ready[ds],
                        leader_scope_threads=32,
                    )
                T.barrier_arrive(data_ready[ds])
        if not products:
            produce_gates(
                i_s, left, ds, seq_end, bh, g, b, g_shared, b_shared, eg_shared, grev_shared,
                glast_shared, data_ready, ptx,
            )  # fmt: skip

    @T.macro
    def store_output(i_s, seq_start, seq_end, bh, col0, o, o_shared, o_full, o_empty, half, lane):
        # One state group's 64 output columns of chunk i_s, by one warp: whole chunks by the
        # copy engine, the sequence's last rows by the warp, so no row of the next sequence is
        # written.
        left = seq_start + i_s * chunk
        T.barrier_wait(o_full[half], i_s % 2)
        if left + chunk <= seq_end:
            T.tma_copy(
                o_shared[:, half * rows : half * rows + rows],
                o[0, left : left + chunk, bh, col0 + half * rows : col0 + half * rows + rows],
                leader_scope_threads=32,
            )
            T.tma_store_wait()
        else:
            T.call_extern(
                "handle",
                "tileops::gdn_copy_rows_" + suffix,
                T.address_of(o_shared[0, 0]),
                half,
                T.address_of(o[0, left, bh, col0 + half * rows]),
                heads * dim,
                seq_end - left,
                lane,
            )
        T.sync_warp()
        if lane == 0:
            T.barrier_arrive(o_empty[half])

    @T.macro
    def state_walk(
        row,
        tile_row,
        bb,
        bh,
        raw_idx,
        num_iters,
        q_shared,
        k_shared,
        v_shared,
        t_shared,
        p_shared,
        eg_shared,
        grev_shared,
        glast_shared,
        egq_shared,
        o_shared,
        h0,
        ht,
        data_ready,
        data_free,
        aux_ready,
        aux_free,
        o_full,
        o_empty,
        store_state,
        handoff,
    ):
        # One state group walks value rows row to row + 63 of S^T.
        group = tile_row // rows
        tx = T.get_thread_binding()
        s_fragment = T.alloc_fragment((rows, dim), accum_dtype)
        s_operand = T.alloc_fragment((rows, dim), dtype)
        sk_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
        # X^T's A operand, in the registers gdn_scan_helper.h fills: 64 x 64 over 128 threads.
        x_operand = T.alloc_local((rows * chunk // WARPGROUP_THREADS,), dtype)
        vn_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
        vd_operand = T.alloc_fragment((rows, chunk), dtype)
        if not products:
            vn_operand = T.alloc_fragment((rows, chunk), dtype)
            o_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
        glast = T.alloc_var(accum_dtype)

        if use_initial_state:
            for i, j in T.Parallel(rows, dim):
                s_fragment[i, j] = (
                    h0[bb, bh, row + i, j] if state_v_first else h0[bb, bh, j, row + i]
                )
        else:
            T.clear(s_fragment)

        # The state groups take the tensor cores in turn, the first group first: each waits on
        # its own barrier before issuing a product and arrives at the other's after.
        own_turn = order_barrier + group
        other_turn = order_barrier + 1 - group
        if groups == 2 and group == 1:
            T.call_extern("handle", "tileops::gdn_bar_arrive", order_barrier, state_threads)
        for i_s in T.serial(num_iters):
            st = i_s % tp_stages
            phase = (i_s // tp_stages) % 2
            ds = i_s % stages
            T.barrier_wait(data_ready[ds], (i_s // stages) % 2)
            T.copy(s_fragment, s_operand)
            if products:
                s_shared, vn_shared, s_ready, s_free, vn_ready, vn_free = handoff
                T.barrier_wait(s_free, (i_s % 2) ^ 1)
                T.call_extern(
                    "handle",
                    "tileops::gdn_store_state_" + suffix,
                    s_fragment.data,
                    T.address_of(s_shared[0, 0]),
                    tx,
                )
                T.fence_proxy_async()
                T.barrier_arrive(s_ready)
            # S^T K^T and S^T Q^T, both done before X^T forms so the state's operand copy is
            # not live beside X^T.
            if groups == 2:
                T.sync_threads(own_turn, state_threads)
            T.wgmma_gemm(
                s_operand, k_shared[ds, :, :], sk_fragment, transpose_B=True, clear_accum=True
            )
            T.wait_wgmma(0)
            if not products:
                T.wgmma_gemm(
                    s_operand, q_shared[ds, :, :], o_fragment, transpose_B=True, clear_accum=True
                )
                if groups == 2:
                    T.call_extern("handle", "tileops::gdn_bar_arrive", other_turn, state_threads)
                T.wait_wgmma(0)
            if not products:
                T.barrier_wait(aux_ready[st], phase)
            T.call_extern(
                "handle",
                "tileops::gdn_form_x_" + suffix,
                x_operand.data,
                sk_fragment.data,
                T.address_of(v_shared[ds, 0, 0]),
                tile_row,
                T.address_of(eg_shared[ds, 0]),
                tx,
            )
            if groups == 2:
                T.sync_threads(own_turn, state_threads)
            T.call_extern(
                "handle",
                "tileops::gdn_issue_xt_" + suffix,
                vn_fragment.data,
                x_operand.data,
                T.address_of(t_shared[st, 0, 0]),
            )
            if groups == 2:
                T.call_extern("handle", "tileops::gdn_bar_arrive", other_turn, state_threads)
            T.wait_wgmma(0)
            glast = glast_shared[ds, 0]
            for i_v, j_s in T.Parallel(rows, chunk):
                vd_operand[i_v, j_s] = T.cast(vn_fragment[i_v, j_s] * grev_shared[ds, j_s], dtype)
            if not products:
                for i_v, j_s in T.Parallel(rows, chunk):
                    vn_operand[i_v, j_s] = T.cast(vn_fragment[i_v, j_s], dtype)
                for i_v, j_s in T.Parallel(rows, chunk):
                    o_fragment[i_v, j_s] *= scale * (egq_shared if l2norm else eg_shared)[ds, j_s]
            for i_v, i_k in T.Parallel(rows, dim):
                s_fragment[i_v, i_k] *= glast
            if groups == 2:
                T.sync_threads(own_turn, state_threads)
            T.wgmma_gemm(vd_operand, k_shared[ds, :, :], s_fragment, clear_accum=False)
            if products:
                T.barrier_wait(vn_free, (i_s % 2) ^ 1)
                T.call_extern(
                    "handle",
                    "tileops::gdn_store64_" + suffix,
                    vn_fragment.data,
                    T.address_of(vn_shared[0, 0]),
                    tx,
                )
                T.fence_proxy_async()
                T.barrier_arrive(vn_ready)
                T.wait_wgmma(0)
                T.barrier_arrive(data_free[ds])
            else:
                T.wait_wgmma(0)
                T.wgmma_gemm(
                    vn_operand, p_shared[st, :, :], o_fragment, transpose_B=True, clear_accum=False
                )
                if groups == 2:
                    T.call_extern("handle", "tileops::gdn_bar_arrive", other_turn, state_threads)
                T.wait_wgmma(0)
                T.barrier_arrive(data_free[ds])
                T.barrier_arrive(aux_free[st])
                # This group's 64 output columns, transposed into the tile once the producer has
                # copied out the previous chunk's.
                T.barrier_wait(o_empty[group], (i_s % 2) ^ 1)
                T.call_extern(
                    "handle",
                    "tileops::gdn_store_ot_" + suffix,
                    o_fragment.data,
                    T.address_of(o_shared[0, 0]),
                    tile_row,
                    tx,
                )
                T.fence_proxy_async()
                T.barrier_arrive(o_full[group])

        if store_state:
            for i, j in T.Parallel(rows, dim):
                if state_v_first:
                    ht[raw_idx, bh, row + i, j] = s_fragment[i, j]
                else:
                    ht[raw_idx, bh, j, row + i] = s_fragment[i, j]

    @T.macro
    def prefill(q, k, v, g, b, tp, f, h0, slots, cu_seqlens, cp_seq_map, raw_cu_seqlens, o, ht):
        with T.Kernel(batch_size * heads * value_split, threads=threads) as (bbhp,):
            bbh, part = bbhp // value_split, bbhp % value_split
            bb, bh = bbh // heads, bbh % heads
            bhg = bh // group
            col0 = part * width

            seq_start = T.alloc_var("int32")
            seq_end = T.alloc_var("int32")
            seq_start = cu_seqlens[bb]
            seq_end = cu_seqlens[bb + 1]
            raw_idx = T.alloc_var("int32")
            raw_idx = cp_seq_map[bb] if is_cp else bb
            store_state = T.alloc_var("bool")
            store_state = (raw_cu_seqlens[raw_idx + 1] == seq_end) if is_cp else True
            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end - seq_start, chunk)
            tile = None
            if products:
                tile = T.alloc_var("int32")
                tile = 0
                for s in T.serial(bb):
                    tile += T.ceildiv(T.cast(cu_seqlens[s + 1] - cu_seqlens[s], "int32"), chunk)

            q_shared = T.alloc_shared((stages, chunk, dim), dtype)
            k_shared = T.alloc_shared((stages, chunk, dim), dtype)
            v_shared = T.alloc_shared((stages, chunk, width), dtype)
            g_shared = b_shared = egq_shared = None
            if products:
                eg_shared = T.alloc_shared((stages, chunk), accum_dtype)
                egq_shared = T.alloc_shared((stages, chunk), accum_dtype)
                grev_shared = T.alloc_shared((stages, chunk), accum_dtype)
                glast_shared = T.alloc_shared((stages, chunk), accum_dtype)
            else:
                g_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                b_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                eg_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                grev_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                glast_shared = T.alloc_shared((stages, 1), accum_dtype, scope="shared")
                if l2norm:
                    egq_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
            t_shared = T.alloc_shared((tp_stages, chunk, chunk), dtype)
            p_shared = T.alloc_shared((tp_stages, chunk, chunk), dtype)
            o_shared = T.alloc_shared((chunk, width), dtype)
            layouts = {
                q_shared: tilelang.layout.make_wgmma_swizzled_layout(q_shared, continuity=64),
                k_shared: tilelang.layout.make_wgmma_swizzled_layout(k_shared, continuity=64),
                v_shared: tilelang.layout.make_wgmma_swizzled_layout(v_shared, continuity=64),
                o_shared: tilelang.layout.make_wgmma_swizzled_layout(o_shared, continuity=64),
                t_shared: tilelang.layout.make_swizzled_layout(t_shared),
                p_shared: tilelang.layout.make_swizzled_layout(p_shared),
            }
            aux_ready = aux_free = rq_shared = rk_shared = n_shared = xd_shared = handoff = None
            if products:
                s_shared = T.alloc_shared((rows, dim), dtype)
                vn_shared = T.alloc_shared((rows, chunk), dtype)
                layouts[s_shared] = tilelang.layout.make_wgmma_swizzled_layout(
                    s_shared, continuity=64
                )
                layouts[vn_shared] = tilelang.layout.make_swizzled_layout(vn_shared)
                handoff = (
                    s_shared,
                    vn_shared,
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                )
            else:
                if l2norm:
                    rq_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
                    rk_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
                # The inverse's exchange tiles, float16 in the swizzle gdn_inverse_helper.h reads.
                n_shared = T.alloc_shared((chunk, chunk), inv_dtype)
                xd_shared = T.alloc_shared((chunk, chunk), inv_dtype)
                layouts[n_shared] = tilelang.layout.make_swizzled_layout(n_shared)
                layouts[xd_shared] = tilelang.layout.make_swizzled_layout(xd_shared)

            # Stage i % stages holds chunk i's inputs and buffer i % tp_stages its T and P.
            data_ready = T.alloc_barrier(arrive_count=[(1 if products else 2) * 32] * stages)
            data_free = T.alloc_barrier(arrive_count=[state_threads + aux_threads] * stages)
            if not products:
                aux_ready = T.alloc_barrier(arrive_count=[WARPGROUP_THREADS] * tp_stages)
                aux_free = T.alloc_barrier(arrive_count=[state_threads] * tp_stages)
            # State group h's half of the output tile is written, and copied out.
            o_full = T.alloc_barrier(arrive_count=[WARPGROUP_THREADS] * groups)
            o_empty = T.alloc_barrier(arrive_count=[1] * groups)

            # Tiles the hand-written code addresses: the 128-byte swizzle, in 64-column atoms.
            T.annotate_layout(layouts)

            tx = T.get_thread_binding()

            if tx < WARPGROUP_THREADS:
                T.set_max_nreg(state_regs, 1)
                state_walk(
                    col0,
                    0,
                    state_row(slots, bb),
                    bh,
                    state_row(slots, raw_idx),
                    num_iters,
                    q_shared,
                    k_shared,
                    v_shared,
                    t_shared,
                    p_shared,
                    eg_shared,
                    grev_shared,
                    glast_shared,
                    egq_shared,
                    o_shared,
                    h0,
                    ht,
                    data_ready,
                    data_free,
                    aux_ready,
                    aux_free,
                    o_full,
                    o_empty,
                    store_state,
                    handoff,
                )
            elif groups == 2 and tx < state_threads:
                T.set_max_nreg(state_regs, 1)
                state_walk(
                    rows,
                    rows,
                    state_row(slots, bb),
                    bh,
                    state_row(slots, raw_idx),
                    num_iters,
                    q_shared,
                    k_shared,
                    v_shared,
                    t_shared,
                    p_shared,
                    eg_shared,
                    grev_shared,
                    glast_shared,
                    egq_shared,
                    o_shared,
                    h0,
                    ht,
                    data_ready,
                    data_free,
                    aux_ready,
                    aux_free,
                    o_full,
                    o_empty,
                    store_state,
                    handoff,
                )
            elif products and tx < state_threads + aux_threads:
                T.set_max_nreg(aux_regs, 0)
                s_shared, vn_shared, s_ready, s_free, vn_ready, vn_free = handoff
                out_tx = tx - state_threads
                o_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
                for i_s in T.serial(num_iters):
                    ds = i_s % stages
                    T.barrier_wait(data_ready[ds], (i_s // stages) % 2)
                    T.barrier_wait(s_ready, i_s % 2)
                    T.wgmma_gemm(
                        s_shared, q_shared[ds, :, :], o_fragment, transpose_B=True, clear_accum=True
                    )
                    T.wait_wgmma(0)
                    T.barrier_arrive(s_free)
                    T.barrier_wait(vn_ready, i_s % 2)
                    for i_v, j_s in T.Parallel(rows, chunk):
                        o_fragment[i_v, j_s] *= scale * egq_shared[ds, j_s]
                    T.wgmma_gemm(
                        vn_shared,
                        p_shared[ds, :, :],
                        o_fragment,
                        transpose_B=True,
                        clear_accum=False,
                    )
                    T.wait_wgmma(0)
                    T.barrier_arrive(vn_free)
                    T.barrier_arrive(data_free[ds])
                    T.barrier_wait(o_empty[0], (i_s % 2) ^ 1)
                    T.call_extern(
                        "handle",
                        "tileops::gdn_store_ot_" + suffix,
                        o_fragment.data,
                        T.address_of(o_shared[0, 0]),
                        0,
                        out_tx,
                    )
                    T.fence_proxy_async()
                    T.barrier_arrive(o_full[0])
            elif not products and tx < state_threads + aux_threads:
                # T and P a chunk ahead of the state.
                T.set_max_nreg(aux_regs, 0)
                aux_tx = tx - state_threads
                for i_s in T.serial(num_iters):
                    st = i_s % tp_stages
                    phase = (i_s // tp_stages) % 2
                    ds = i_s % stages
                    T.barrier_wait(aux_free[st], phase ^ 1)
                    T.barrier_wait(data_ready[ds], (i_s // stages) % 2)
                    norms = (
                        dict(
                            mode=T.int32(1),
                            rq=rq_shared[0],
                            rk=rk_shared[0],
                            eg=eg_shared[ds, 0],
                            egq=egq_shared[ds, 0],
                            grev=grev_shared[ds, 0],
                        )
                        if l2norm
                        else {}
                    )
                    form_chunk_products(
                        q_shared[ds, 0, 0],
                        k_shared[ds, 0, 0],
                        g_shared[ds, 0],
                        b_shared[ds, 0],
                        n_shared[0, 0],
                        xd_shared[0, 0],
                        t_shared[st, 0, 0],
                        p_shared[st, 0, 0],
                        scale,
                        aux_tx,
                        inverse_barrier,
                        dtype,
                        **norms,
                    )
                    T.barrier_arrive(aux_ready[st])
                    T.barrier_arrive(data_free[ds])
            else:
                # Copies in by the first two warps, or the first under products, the output's
                # copies out by the next.
                T.set_max_nreg(producer_regs, 0)
                ptx = tx - state_threads - aux_threads
                if ptx < producer_lanes:
                    for i_s in T.serial(num_iters):
                        produce(
                            i_s,
                            seq_start,
                            seq_end,
                            bh,
                            bhg,
                            col0,
                            q,
                            k,
                            v,
                            g,
                            b,
                            q_shared,
                            k_shared,
                            v_shared,
                            g_shared,
                            b_shared,
                            eg_shared,
                            grev_shared,
                            glast_shared,
                            data_ready,
                            data_free,
                            ptx,
                            tile,
                            tp,
                            f,
                            t_shared,
                            p_shared,
                            egq_shared,
                        )
                elif ptx < producer_lanes + 32:
                    for i_s in T.serial(num_iters):
                        store_output(
                            i_s,
                            seq_start,
                            seq_end,
                            bh,
                            col0,
                            o,
                            o_shared,
                            o_full,
                            o_empty,
                            0,
                            ptx - producer_lanes,
                        )
                        if groups == 2:
                            store_output(
                                i_s,
                                seq_start,
                                seq_end,
                                bh,
                                col0,
                                o,
                                o_shared,
                                o_full,
                                o_empty,
                                1,
                                ptx - producer_lanes,
                            )

    if pooled:
        # Each sequence starts from its slot and writes its final state back to it, through
        # the one buffer.

        @T.prim_func
        def fused_gdr_prefill_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            x1: x1_type,
            x2: x2_type,
            h0: T.Tensor(pool_shape, accum_dtype),
            slots: T.Tensor([batch_size], "int32"),
            cu_seqlens: T.Tensor([batch_size + 1], seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], seqlen_dtype),
            o: T.Tensor((1, num_tokens, heads, dim), dtype),
        ):
            prefill(
                q, k, v, *inputs(x1, x2), h0, slots, cu_seqlens, cp_seq_map, raw_cu_seqlens, o, h0
            )

    else:

        @T.prim_func
        def fused_gdr_prefill_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            x1: x1_type,
            x2: x2_type,
            h0: T.Tensor(state_shape, accum_dtype),
            cu_seqlens: T.Tensor([batch_size + 1], seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], seqlen_dtype),
            o: T.Tensor((1, num_tokens, heads, dim), dtype),
            ht: T.Tensor(final_shape, accum_dtype),
        ):
            prefill(
                q, k, v, *inputs(x1, x2), h0, None, cu_seqlens, cp_seq_map, raw_cu_seqlens, o, ht
            )

    return fused_gdr_prefill_kernel


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    },
    compile_flags=[*CUDA_COMPILE_FLAGS, "-DENABLE_BF16", *csrc_include("gdn_inverse_helper.h")],
)
def _build_chunk_products_kernel(
    heads: int,
    key_heads: int,
    num_sequences: int,
    scale: float,
    dtype: str,
    gate_dtype: str,
    beta_dtype: str,
    seqlen_dtype: str,
    gate_in_kernel: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    l2norm: bool,
    heads_per_cta: int,
    q_stride: int | None = None,
    k_stride: int | None = None,
    g_stride: int | None = None,
    b_stride: int | None = None,
):
    """One CTA forms one chunk's T and P and the token factors the walk scales by, for
    *heads_per_cta* value heads of one key head, from one copy of the chunk's queries and keys.

    The CTA accumulates the chunk's log-space decays itself, in float32, forming them from the
    raw gate under *gate_in_kernel*. ``tp[c, h]`` holds T and P of chunk ``c`` for value head
    ``h``; ``f[c, h]`` holds e^gc, e^gc (both times the key's or the query's reciprocal norm
    under *l2norm*), e^(gl - gc) (times the key's reciprocal norm, zero past the sequence's end)
    and e^gl. The chunks are numbered sequence by sequence, each sequence's from its first
    token. The inverse's exchange syncs the CTA's one warp group on named barrier 8, above the
    ids TileLang's own synchronization takes.
    """
    num_tokens = T.dynamic("num_tokens")
    num_tiles = T.dynamic("num_tiles")
    dim = FUSED_PREFILL_DIM
    chunk = WGMMA_ROWS
    accum_dtype = "float32"
    inv_dtype = "float16"
    group = heads // key_heads
    assert group % heads_per_cta == 0
    tiling = GroupTiling(num_sequences, chunk)
    inverse_barrier = 8
    assert inverse_barrier < NAMED_BARRIERS
    q_type = token_tensor((1, num_tokens, key_heads, dim), q_stride, dtype)
    k_type = token_tensor((1, num_tokens, key_heads, dim), k_stride, dtype)
    g_type = token_tensor((1, num_tokens, heads), g_stride, gate_dtype)
    b_type = token_tensor((1, num_tokens, heads), b_stride, beta_dtype)

    @T.macro
    def products(q, k, g, b, a_log, dt_bias, cu_seqlens, tp, f):
        with T.Kernel(num_tiles, heads // heads_per_cta, threads=WARPGROUP_THREADS) as (cid, hid):
            tile_cum = T.alloc_shared([num_sequences + 1], "int32")
            lo = T.alloc_local([1], "int32")
            hi = T.alloc_local([1], "int32")
            seq = T.alloc_local([1], "int32")
            first = T.alloc_local([1], "int32")
            q_shared = T.alloc_shared((chunk, dim), dtype)
            k_shared = T.alloc_shared((chunk, dim), dtype)
            gc_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype)
            g_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            b_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            eg_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            egq_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            grev_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            if l2norm:
                rq_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
                rk_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
            t_shared = T.alloc_shared((chunk, chunk), dtype)
            p_shared = T.alloc_shared((chunk, chunk), dtype)
            n_shared = T.alloc_shared((chunk, chunk), inv_dtype)
            xd_shared = T.alloc_shared((chunk, chunk), inv_dtype)
            tiles_ready = T.alloc_barrier(arrive_count=32)
            T.annotate_layout(
                {
                    q_shared: tilelang.layout.make_wgmma_swizzled_layout(q_shared, continuity=64),
                    k_shared: tilelang.layout.make_wgmma_swizzled_layout(k_shared, continuity=64),
                    t_shared: tilelang.layout.make_swizzled_layout(t_shared),
                    p_shared: tilelang.layout.make_swizzled_layout(p_shared),
                    n_shared: tilelang.layout.make_swizzled_layout(n_shared),
                    xd_shared: tilelang.layout.make_swizzled_layout(xd_shared),
                }
            )
            tx = T.get_thread_binding()
            first_head = hid * heads_per_cta
            bhg = first_head // group
            tiling.cumsum_offsets(cu_seqlens, tile_cum)
            if cid < tile_cum[num_sequences]:
                tiling.decode(cid, tile_cum, lo, hi, seq, first)
                left = T.cast(cu_seqlens[seq[0]], "int32") + first[0]
                seq_end = T.cast(cu_seqlens[seq[0] + 1], "int32")
                if tx < 32:
                    T.tma_copy(
                        q[0, left : left + chunk, bhg, 0:dim],
                        q_shared,
                        barrier=tiles_ready,
                        leader_scope_threads=32,
                    )
                    T.tma_copy(
                        k[0, left : left + chunk, bhg, 0:dim],
                        k_shared,
                        barrier=tiles_ready,
                        leader_scope_threads=32,
                    )
                    T.barrier_arrive(tiles_ready)
                for i_h, i in T.Parallel(heads_per_cta, chunk):
                    bh = first_head + i_h
                    raw = T.if_then_else(
                        left + i < seq_end, T.cast(g[0, left + i, bh], accum_dtype), 0.0
                    )
                    if gate_in_kernel:
                        gc_shared[i_h, i] = T.if_then_else(
                            left + i < seq_end,
                            -T.exp(a_log[bh]) * softplus(raw + dt_bias[bh]),
                            0.0,
                        )
                    else:
                        gc_shared[i_h, i] = raw
                T.cumsum(gc_shared, dim=1)
                if tx < chunk:
                    for i_h in T.unroll(heads_per_cta):
                        bh = first_head + i_h
                        factors = gate_factors(
                            gc_shared[i_h, tx],
                            gc_shared[i_h, chunk - 1],
                            left + tx < seq_end,
                            T.cast(
                                step_size(
                                    b[0, T.min(left + tx, seq_end - 1), bh],
                                    beta_sigmoid,
                                    allow_neg_eigval,
                                ),
                                accum_dtype,
                            ),
                        )
                        g_shared[i_h, tx] = factors[0]
                        b_shared[i_h, tx] = factors[1]
                        eg_shared[i_h, tx] = factors[2]
                        egq_shared[i_h, tx] = factors[2]
                        grev_shared[i_h, tx] = factors[3]
                        f[cid, bh, _FactorRow.GLAST, tx] = factors[4]
                T.barrier_wait(tiles_ready, 0)
                T.sync_threads()
                for i_h in T.serial(heads_per_cta):
                    bh = first_head + i_h
                    norms = (
                        dict(
                            mode=T.if_then_else(i_h == 0, 1, 2),
                            rq=rq_shared[0],
                            rk=rk_shared[0],
                            eg=eg_shared[i_h, 0],
                            egq=egq_shared[i_h, 0],
                            grev=grev_shared[i_h, 0],
                        )
                        if l2norm
                        else {}
                    )
                    form_chunk_products(
                        q_shared[0, 0],
                        k_shared[0, 0],
                        g_shared[i_h, 0],
                        b_shared[i_h, 0],
                        n_shared[0, 0],
                        xd_shared[0, 0],
                        t_shared[0, 0],
                        p_shared[0, 0],
                        scale,
                        tx,
                        inverse_barrier,
                        dtype,
                        **norms,
                    )
                    T.sync_threads()
                    for i, j in T.Parallel(chunk, chunk):
                        tp[cid, bh, _ProductTile.INVERSE, i, j] = t_shared[i, j]
                    for i, j in T.Parallel(chunk, chunk):
                        tp[cid, bh, _ProductTile.SCORES, i, j] = p_shared[i, j]
                    T.sync_threads()
                    if tx < chunk:
                        f[cid, bh, _FactorRow.EG, tx] = eg_shared[i_h, tx]
                        f[cid, bh, _FactorRow.EGQ, tx] = egq_shared[i_h, tx]
                        f[cid, bh, _FactorRow.GREV, tx] = grev_shared[i_h, tx]

    tp_type = T.Tensor((num_tiles, heads, _ProductTile.COUNT, chunk, chunk), dtype)
    f_type = T.Tensor((num_tiles, heads, _FactorRow.COUNT, chunk), accum_dtype)
    offsets_type = T.Tensor([num_sequences + 1], seqlen_dtype)

    if gate_in_kernel:

        @T.prim_func
        def gdn_chunk_products_kernel(
            q: q_type,
            k: k_type,
            g: g_type,
            b: b_type,
            a_log: T.Tensor([heads], accum_dtype),
            dt_bias: T.Tensor([heads], accum_dtype),
            cu_seqlens: offsets_type,
            tp: tp_type,
            f: f_type,
        ):
            products(q, k, g, b, a_log, dt_bias, cu_seqlens, tp, f)

    else:

        @T.prim_func
        def gdn_chunk_products_kernel(
            q: q_type,
            k: k_type,
            g: g_type,
            b: b_type,
            cu_seqlens: offsets_type,
            tp: tp_type,
            f: f_type,
        ):
            products(q, k, g, b, None, None, cu_seqlens, tp, f)

    return gdn_chunk_products_kernel


def _check_inputs(q, k, v, g, b, cu_seqlens, initial_state, cp_seq_map, raw_cu_seqlens):
    """Raise ValueError for a call the kernel does not serve."""
    if q.dim() != 4 or k.shape != q.shape or v.dim() != 4 or q.shape[0] != 1:
        raise ValueError(
            "q and k must be [1, num_tokens, key_heads, D] and v [1, num_tokens, "
            f"heads, D]; got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    _, num_tokens, key_heads, dim = q.shape
    heads = v.shape[2]
    if dim != FUSED_PREFILL_DIM or v.shape[3] != FUSED_PREFILL_DIM:
        raise ValueError(f"the fused prefill serves D = {FUSED_PREFILL_DIM}, got {dim}")
    if v.shape[:2] != q.shape[:2] or key_heads < 1 or heads % key_heads != 0:
        raise ValueError(f"value heads {heads} must be a multiple of key heads {key_heads}")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"q, k and v must share bfloat16 or float16, got {q.dtype}")
    if g.shape != (1, num_tokens, heads) or b.shape != (1, num_tokens, heads):
        raise ValueError("g and b must be [1, num_tokens, heads]")
    tensors = [q, k, v, g, b, cu_seqlens]
    for tensor in tensors:
        if not tensor.is_cuda or tensor.device != q.device:
            raise ValueError("every tensor must be on q's CUDA device")
    if cu_seqlens.dtype not in (torch.int32, torch.int64) or cu_seqlens.dim() != 1:
        raise ValueError("cu_seqlens must be a 1-D int32 or int64 tensor")
    if (cp_seq_map is None) != (raw_cu_seqlens is None):
        raise ValueError("cp_seq_map and raw_cu_seqlens come together")
    if cp_seq_map is not None:
        for name, tensor in (("cp_seq_map", cp_seq_map), ("raw_cu_seqlens", raw_cu_seqlens)):
            if tensor.dtype != cu_seqlens.dtype or tensor.device != q.device:
                raise ValueError(f"{name} must match cu_seqlens's dtype and device")
        if cp_seq_map.shape != (cu_seqlens.shape[0] - 1,):
            raise ValueError("cp_seq_map holds one entry a row of cu_seqlens")
    if initial_state is not None:
        rows = cu_seqlens.shape[0] - 1
        expected = (rows, heads, FUSED_PREFILL_DIM, FUSED_PREFILL_DIM)
        if tuple(initial_state.shape) != expected or initial_state.dtype != torch.float32:
            raise ValueError(f"initial_state must be float32 {expected}")
        if initial_state.device != q.device:
            raise ValueError("initial_state must be on q's device")


def fused_gdr_prefill_program(
    heads: int,
    key_heads: int,
    scale: float,
    dtype: torch.dtype,
    gate_dtype: torch.dtype | None,
    beta_dtype: torch.dtype | None,
    seqlen_dtype: torch.dtype,
    use_initial_state: bool,
    is_cp: bool,
    state_v_first: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    pooled: bool = False,
    l2norm: bool = False,
    strides: tuple = (None, None, None, None),
    products: bool = False,
):
    """The program :func:`fused_gdr_prefill` launches for these heads, dtypes and flags;
    under *pooled*, each sequence's state is its slot of a state pool, updated in place.
    Under *products* the walk reads neither the gate nor beta, so their dtypes and beta's
    stride are ``None``."""
    return _build_fused_prefill_kernel(
        heads,
        key_heads,
        float(scale),
        str(dtype).removeprefix("torch."),
        None if gate_dtype is None else str(gate_dtype).removeprefix("torch."),
        None if beta_dtype is None else str(beta_dtype).removeprefix("torch."),
        str(seqlen_dtype).removeprefix("torch."),
        use_initial_state,
        is_cp,
        state_v_first,
        beta_sigmoid,
        allow_neg_eigval,
        pooled,
        l2norm,
        *strides,
        products,
    )


def chunk_products_program(
    heads: int,
    key_heads: int,
    num_sequences: int,
    scale: float,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    seqlen_dtype: torch.dtype,
    gate_in_kernel: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    l2norm: bool = False,
    heads_per_cta: int = 1,
    strides: tuple = (None, None, None, None),
):
    """The program forming every chunk's T, P and token factors for a walk built with
    *products*, over the rows of *num_sequences* offsets; *gate_dtype* is the raw gate's."""
    return _build_chunk_products_kernel(
        heads,
        key_heads,
        num_sequences,
        float(scale),
        str(dtype).removeprefix("torch."),
        str(gate_dtype).removeprefix("torch."),
        str(beta_dtype).removeprefix("torch."),
        str(seqlen_dtype).removeprefix("torch."),
        gate_in_kernel,
        beta_sigmoid,
        allow_neg_eigval,
        l2norm,
        heads_per_cta,
        *strides,
    )


def fused_gdr_prefill(
    program,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    cp_seq_map: torch.Tensor | None = None,
    raw_cu_seqlens: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    products=None,
    gate_parameters: tuple = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed GDN prefill output and final state in one kernel, one CTA a (sequence, value head),
    or under *products* the chunk-products pass and a walk of two CTAs a (sequence, value head).

    Args:
        program: What :func:`fused_gdr_prefill_program` built for these tensors.
        q, k: ``[1, num_tokens, key_heads, 128]`` queries and keys, each token's row packed.
        v: ``[1, num_tokens, heads, 128]`` values, each token's row packed.
        g: ``[1, num_tokens, heads]`` gate, accumulated within each 64-token chunk; under
            *products*, the log-space decay, or the raw gate where *products* forms the decay.
        b: ``[1, num_tokens, heads]`` step sizes, or their logits where the program reading
            them applies the sigmoid.
        cu_seqlens: Offsets of the rows each CTA walks: from 0, non-decreasing, ending at
            ``num_tokens``. Their values stay on the device and are not checked.
        initial_state: ``[rows, heads, 128, 128]`` float32 starting state, or ``None``.
        cp_seq_map: The sequence each row belongs to where sequences are partitioned.
        raw_cu_seqlens: The sequences' offsets where they are partitioned.
        state_indices: ``int32`` ``[rows]`` slots, where *initial_state* is a state pool: row
            ``r`` starts from ``initial_state[state_indices[r]]`` and ends in it.
        products: What :func:`chunk_products_program` built for these tensors, where
            *program* was built with ``products``, else ``None``.
        gate_parameters: ``(A_log, dt_bias)`` where *products* forms the decay from the raw
            gate, else empty.

    Returns:
        The output, like ``v``, and the float32 final state of every sequence: the pool itself,
        updated in place, under *state_indices*.

    Raises:
        ValueError: A shape, dtype, layout or device the kernel does not serve.
    """
    _check_inputs(
        q, k, v, g, b, cu_seqlens, None if state_indices is not None else initial_state,
        cp_seq_map, raw_cu_seqlens,
    )  # fmt: skip
    if initial_state is not None:
        initial_state = initial_state.contiguous()
    dim = k.shape[3]
    heads = v.shape[2]
    rows = cu_seqlens.shape[0] - 1
    if cp_seq_map is None:
        cp_seq_map = cu_seqlens[:-1]
        raw_cu_seqlens = cu_seqlens
    o = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if products is not None:
        tiles = GroupTiling(rows, WGMMA_ROWS).tile_upper_bound(q.shape[1])
        tp = torch.empty(
            (tiles, heads, _ProductTile.COUNT, WGMMA_ROWS, WGMMA_ROWS),
            dtype=q.dtype,
            device=q.device,
        )
        f = torch.empty(
            (tiles, heads, _FactorRow.COUNT, WGMMA_ROWS), dtype=torch.float32, device=q.device
        )
        products(q, k, g, b, *gate_parameters, cu_seqlens, tp, f)
        g, b = tp, f
    if state_indices is not None:
        program(
            q, k, v, g, b, initial_state, state_indices, cu_seqlens, cp_seq_map, raw_cu_seqlens, o
        )
        return o, initial_state
    if initial_state is None:
        initial_state = torch.empty((rows, heads, dim, dim), dtype=torch.float32, device=k.device)
    final_state = torch.empty(
        (raw_cu_seqlens.shape[0] - 1, heads, dim, dim), dtype=torch.float32, device=k.device
    )
    program(q, k, v, g, b, initial_state, cu_seqlens, cp_seq_map, raw_cu_seqlens, o, final_state)
    return o, final_state
