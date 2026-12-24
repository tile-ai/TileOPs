"""One-launch KDA chunk preparation: the split preparation's arithmetic, kept on chip.

The split preparation (``prepare_split``) forms each chunk's normalized rows, its FP32
gate prefix and both FP32 Gram matrices in four launches that hand each other their
results through global memory, and a fifth that reads them all back to form the inverse
and the WY vectors. This program runs every one of those steps for one chunk head in one
CTA and keeps the normalized rows, the prefix and the Gram matrices in shared memory. Each
value is formed by the same operations in the same order as there, so the outputs are the
split preparation's:

- the rows are normalized as ``_staged_norm_program`` does, one warp a row;
- each channel's prefix adds its tokens left to right in FP32, as ``_gate_program`` does;
- the diagonal blocks are ``diagonal_row_gram``'s per-pair FP32 products;
- the off-diagonal tiles are ``_offdiagonal_program``'s exactly rounded FP32 chains of the
  boundary-referenced factors, through the same ``offdiagonal_left_factors`` and
  ``offdiagonal_columns`` passes;
- the Gram entries are rounded to the activation dtype as they are stored, where the
  split inverse rounds them as it reads them, and the inverse and the WY products are
  ``_inverse_wy_program``'s ``inverse_wy_pass``, reading the staged rows.
"""

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.linear_attention.channel_gate import (
    DIAGONAL_LANES,
    OFFDIAGONAL_COLUMNS,
    OFFDIAGONAL_VECTOR,
    attention_entry,
    chunk_step_sizes,
    coefficient_entry,
    diagonal_entry,
    diagonal_row_gram,
    inverse_wy_pass,
    log_decay,
    offdiagonal_columns,
    offdiagonal_left_factors,
)
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE
from tileops._kernels.linear_attention.chunk_programs import REFERENCE_BLOCK
from tileops._kernels.linear_attention.prefill_common import (
    L2NORM_EPS,
    SMALL_GRID_CHUNK_HEADS,
    key_head,
    locate_live_chunk,
    token_tensor,
)

__all__ = ["fused_prepare_program", "fused_prepare_serves", "prepare_entry"]


# The program holds MAX_SEQUENCES + 1 chunk offsets whatever the call's sequence count,
# since the plan orders its buffers by size and fewer offsets can take more memory. 255
# sequences' offsets keep the plan within two CTAs an SM90 SM; 256 push it past, and one CTA
# an SM is slower than the split launches.
MAX_SEQUENCES = 255


def fused_prepare_serves(total_tokens, num_seqs, heads, dim_k, dim_v, l2norm):
    """Whether the one-launch preparation serves a split-preparation call, with its outputs.

    It covers 128-wide keys and values of up to MAX_SEQUENCES sequences. Normalized rows on
    a grid of fewer than SMALL_GRID_CHUNK_HEADS chunk heads take the split's 32-lane
    diagonal form, which rounds otherwise, so they keep the split launches.
    """
    if dim_k != 128 or dim_v != 128 or num_seqs > MAX_SEQUENCES:
        return False
    chunks = GroupTiling(num_seqs, CHUNK_SIZE).tile_upper_bound(total_tokens)
    return not (l2norm and chunks * heads < SMALL_GRID_CHUNK_HEADS)


def prepare_entry(
    body,
    total_tokens,
    num_seqs,
    heads,
    key_heads,
    dim_k,
    dim_v,
    dtype,
    raw,
    has_bias,
    q_stride,
    k_stride,
    v_stride,
    g_stride,
    beta_stride,
):
    """The entry of a one-launch preparation whose kernel is the macro *body*.

    It takes ``(q, k, v, g, beta, cu_seqlens)`` and, for a *raw* gate, ``A_log`` and
    ``dt_bias`` after them, and returns ``(w, u, qg, kg, aqk, dec)``; *body* takes them all in
    that order, ``None`` for a given gate's two. The five strides are the elements between two
    tokens of ``q``, ``k``, ``v``, ``g`` and ``beta``, as ``fused_prepare_program``'s *strides*.
    """
    BT, K, V, HV = CHUNK_SIZE, dim_k, dim_v, heads
    G = HV // key_heads
    accum = "float32"
    tiling = GroupTiling(num_seqs, BT)
    outputs = (
        T.Tensor([1, total_tokens, HV, K], dtype),
        T.Tensor([1, total_tokens, HV, V], dtype),
        T.Tensor([1, total_tokens, HV, K], dtype),
        T.Tensor([1, total_tokens, HV, K], dtype),
        T.Tensor([1, total_tokens, HV, BT], dtype),
        # Shaped by the bound the state walk declares, whatever the grid.
        T.Tensor([tiling.tile_upper_bound(total_tokens), HV, K], accum),
    )
    w_t, u_t, qg_t, kg_t, aqk_t, dec_t = outputs

    if raw:

        @T.prim_func
        def main(
            q: token_tensor((1, total_tokens, HV // G, K), q_stride, dtype),
            k: token_tensor((1, total_tokens, HV // G, K), k_stride, dtype),
            v: token_tensor((1, total_tokens, HV, V), v_stride, dtype),
            g: token_tensor((1, total_tokens, HV, K), g_stride, dtype),
            beta: token_tensor((1, total_tokens, HV), beta_stride, dtype),
            cu: T.Tensor([num_seqs + 1], "int64"),
            a: T.Tensor([HV], accum),
            bias: T.Tensor([HV * K if has_bias else HV], accum),
            w: w_t,
            u: u_t,
            qg: qg_t,
            kg: kg_t,
            aqk: aqk_t,
            dec: dec_t,
        ):
            body(q, k, v, g, beta, cu, a, bias, w, u, qg, kg, aqk, dec)

    else:

        @T.prim_func
        def main(
            q: token_tensor((1, total_tokens, HV // G, K), q_stride, dtype),
            k: token_tensor((1, total_tokens, HV // G, K), k_stride, dtype),
            v: token_tensor((1, total_tokens, HV, V), v_stride, dtype),
            g: token_tensor((1, total_tokens, HV, K), g_stride, dtype),
            beta: token_tensor((1, total_tokens, HV), beta_stride, dtype),
            cu: T.Tensor([num_seqs + 1], "int64"),
            w: w_t,
            u: u_t,
            qg: qg_t,
            kg: kg_t,
            aqk: aqk_t,
            dec: dec_t,
        ):
            body(q, k, v, g, beta, cu, None, None, w, u, qg, kg, aqk, dec)

    return main


@target_cache(maxsize=64)
def fused_prepare_program(
    total_tokens,
    num_seqs,
    heads,
    key_heads,
    dim_k,
    dim_v,
    dtype,
    scale,
    l2norm,
    raw,
    has_bias,
    bound,
    beta_sigmoid,
    allow_neg_eigval,
    grid_chunks=None,
    strides=(None,) * 5,
):
    """The program forming ``(w, u, qg, kg, aqk, dec)`` of every chunk head in one launch.

    It takes ``(q, k, v, g, beta, cu_seqlens)`` and, for a raw gate, ``A_log`` and
    ``dt_bias`` after them, as the split preparation's ``run`` does. *strides* holds the
    elements between two tokens of ``q``, ``k``, ``v``, ``g`` and ``beta``, each ``None``
    where that tensor is packed.
    """
    q_stride, k_stride, v_stride, g_stride, beta_stride = strides
    BT, BC, K, V, HV = CHUNK_SIZE, REFERENCE_BLOCK, dim_k, dim_v, heads
    assert K == 128 and V == 128, "the lane mappings below cover 128 channels"
    assert num_seqs <= MAX_SEQUENCES, "the offsets buffer holds MAX_SEQUENCES sequences"
    G = HV // key_heads
    qscale = None if l2norm else scale
    accum = "float32"
    threads = 256
    # The CTA's two halves run different phases side by side.
    half = threads // 2
    # The gate half's threads take one channel each.
    assert half == K, "the gate half covers the K channels, a thread each"
    half_warps = half // 32
    chunks = grid_chunks or GroupTiling(num_seqs, BT).tile_upper_bound(total_tokens)

    # The diagonal blocks: one 64-thread lane-group set a block, as _diagonal_program.
    GROUP = DIAGONAL_LANES
    # The off-diagonal tiles: _offdiagonal_program's lanes, one warp pair a 16-row block.
    VEC = OFFDIAGONAL_VECTOR
    COLS = OFFDIAGONAL_COLUMNS
    # The inverse and WY passes: _inverse_wy_program's lanes.
    lanes = 8
    # Tokens per register block of the gate prefix: enough to keep its loads ahead of its
    # stores without the registers of a larger block.
    GATE_SUB = 16
    # Key rows the gate's warps normalize after the prefix, to even out the two halves: the
    # other half's warps normalize every query row and the rest of the key rows meanwhile.
    # normalize_rows gives each warp whole rows, so both shares divide by half_warps.
    NORM_TAIL = 16
    assert NORM_TAIL % half_warps == 0 and (BT - NORM_TAIL) % half_warps == 0
    gram_row_threads = BT // lanes

    @tilelang.jit(
        out_idx=[-6, -5, -4, -3, -2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            # Every barrier below is placed by hand: the automatic pass cannot see that
            # each thread rewrites only what it read and puts barriers in the gate, the
            # normalization and the right factors. Tiles share memory only across the
            # top-level statements the shared-memory plan sees, and a barrier separates
            # each tile's last statement from the first of any that may take its memory.
            # The aggressive plan, which also shares within a loop's body, would not.
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS, "--use_fast_math"],
    )
    def build():
        tiling = GroupTiling(num_seqs, BT)
        buffers, row_gram = diagonal_row_gram(K, dtype, qscale)
        left_factors = offdiagonal_left_factors(K, BC, qscale)
        column_buffers, columns = offdiagonal_columns(K, BC, dtype)
        wy_buffers, inverse_wy = inverse_wy_pass(BT, BC, K, V, dtype, qscale, threads, lanes)

        @T.macro
        def gate_prefix(g_s, gc_s, a, bias, ihv, rows, tx, raw_tile):
            # Thread tx < half (== K) adds channel tx's staged tokens left to right in FP32;
            # padded rows add zero. A register block of tokens is read before any of its
            # prefixes is stored, so the reads do not wait behind the stores.
            log_rate = T.alloc_var(accum)
            offset = T.alloc_var(accum)
            running = T.alloc_var(accum)
            if raw:
                log_rate = a[ihv]
                offset = bias[ihv * K + tx] if has_bias else T.float32(0)
            running = T.float32(0)
            rate = T.alloc_var(accum)
            if raw:
                rate = T.exp(log_rate)
            for sb in T.unroll(BT // GATE_SUB):
                for t in T.unroll(GATE_SUB):
                    raw_tile[t] = g_s[sb * GATE_SUB + t, tx]
                for t in T.unroll(GATE_SUB):
                    token = sb * GATE_SUB + t
                    if raw:
                        decay = log_decay(raw_tile[t], log_rate, offset, bound, rate=rate)
                        running = running + T.if_then_else(token < rows, decay, 0.0)
                    else:
                        running = running + T.if_then_else(
                            token < rows, T.cast(raw_tile[t], accum), 0.0
                        )
                    gc_s[token, tx] = running * LOG2E

        @T.macro
        def clear_tiles(m_s, a_s, d_s, chan):
            # Thread chan of half zeroes its share of the coefficient, attention and diagonal tiles.
            for e in T.unroll(BT * BT // half // lanes):
                i = (e * half + chan) // (BT // lanes)
                j = (e * half + chan) % (BT // lanes) * lanes
                for v in T.vectorized(lanes):
                    m_s[i, j + v] = T.cast(0, dtype)
                for v in T.vectorized(lanes):
                    a_s[i, j + v] = T.cast(0, dtype)
            for e in T.unroll(BT * BC // half // lanes):
                i = (e * half + chan) // (BC // lanes)
                j = (e * half + chan) % (BC // lanes) * lanes
                for v in T.vectorized(lanes):
                    d_s[i, j + v] = T.cast(0, accum)

        @T.macro
        def normalize_rows(x_s, first, count, warp, lane, factor, xv):
            # Warp `warp` of a half's half_warps normalizes rows first + warp,
            # first + warp + half_warps, ... of the *count* from *first* as
            # _staged_norm_program: lane l holds channels l + 32 j, sums their squares in
            # order and reduces along the warp butterfly.
            for i in T.serial(count // half_warps):
                r = first + i * half_warps + warp
                total = T.alloc_var(accum)
                total = T.float32(0)
                for j in T.unroll(K // 32):
                    xv[j] = T.cast(x_s[r, lane + 32 * j], accum)
                for j in T.unroll(K // 32):
                    total = total + xv[j] * xv[j]
                for o in T.unroll(5):
                    total = total + T.shfl_xor(total, 16 >> o)
                for j in T.unroll(K // 32):
                    if factor is None:
                        x_s[r, lane + 32 * j] = T.cast(xv[j] * T.rsqrt(total + L2NORM_EPS), dtype)
                    else:
                        x_s[r, lane + 32 * j] = T.cast(
                            xv[j] * T.rsqrt(total + L2NORM_EPS) * factor, dtype
                        )

        @T.macro
        def right_factors(k_s, gc_s, rs, rb, roff, chan):
            # Row block rb's right factors k_s * exp2(g_rb - g_s), one row per earlier token;
            # thread chan of 128 forms channel chan.
            reference = T.alloc_var(accum)
            reference = gc_s[rb, chan]
            for s in T.unroll(rb):
                rs[roff + s, chan] = T.cast(k_s[s, chan], accum) * T.exp2(reference - gc_s[s, chan])

        @T.macro
        def staged_rows(i, j0, gate, key, query, gc_s, k_s, q_s):
            for e in T.vectorized(lanes):
                gate[e] = gc_s[i, j0 + e]
            for e in T.vectorized(lanes):
                key[e] = k_s[i, j0 + e]
            for e in T.vectorized(lanes):
                query[e] = q_s[i, j0 + e]

        @T.macro
        def staged_factor_rows(row, rb, c0, tq, tk, tg, tr, q_s, k_s, gc_s):
            for v in T.vectorized(VEC):
                tq[v] = q_s[row, c0 + v]
            for v in T.vectorized(VEC):
                tk[v] = k_s[row, c0 + v]
            for v in T.vectorized(VEC):
                tg[v] = gc_s[row, c0 + v]
            for v in T.vectorized(VEC):
                tr[v] = gc_s[rb, c0 + v]

        @T.macro
        def tile_store(row, column, acc, m_s, a_s, bt_s, rows):
            # The coefficient and the attention entry as the split inverse rounds them.
            if row < rows:
                m_s[row, column] = coefficient_entry(acc[0], bt_s[row], dtype)
                a_s[row, column] = attention_entry(acc[1], dtype)

        @T.macro
        def diagonal_store(column, part, value, d_s, a_s, bt_s, base, row, rows):
            # Column `column` of the block: the coefficient's diagonal entry as the split
            # inverse stages it, or the attention entry.
            if base + row < rows:
                if part % 2 == 0:
                    d_s[base + row, column] = diagonal_entry(
                        value, bt_s[base + row], row > column, dtype
                    )
                else:
                    a_s[base + row, base + column] = attention_entry(value, dtype, row >= column)

        @T.macro
        def body(q, k, v, g, beta, cu, a, bias, w, u, qg, kg, aqk, dec):
            with T.Kernel(chunks, HV, threads=threads) as (ic, ihv):
                T.annotate_min_blocks_per_sm(2)
                tx = T.get_thread_binding()
                cum = T.alloc_shared([MAX_SEQUENCES + 1], "int32")
                bt_s = T.alloc_shared([BT], accum)
                last_s = T.alloc_shared([K], accum)
                q_s = T.alloc_shared([BT, K], dtype)
                k_s = T.alloc_shared([BT, K], dtype)
                gc_s = T.alloc_shared([BT, K], accum)
                rs = T.alloc_shared([BT - BC, K], accum)
                m_s = T.alloc_shared([BT, BT], dtype)
                a_s = T.alloc_shared([BT, BT], dtype)
                d_s = T.alloc_shared([BT, BC], accum)
                p_s = T.alloc_shared([BT, BT], dtype)
                bk_s = T.alloc_shared([BT, K], dtype)
                bv_s = T.alloc_shared([BT, V], dtype)

                xv = T.alloc_local([K // 32], accum)
                regs = buffers()
                raw_tile = T.alloc_local([GATE_SUB], dtype)
                obufs = column_buffers()
                frags, wy_regs = wy_buffers()

                tiling.cumsum_offsets(cu, cum)
                T.sync_threads()
                live = cum[num_seqs]
                bos, rows = locate_live_chunk(tiling, BT, ic, cu, cum, live)
                last = T.max(rows - 1, 0)
                kh = key_head(ihv, G)
                # The offsets' memory may go to the tiles below.
                T.sync_threads()
                # Rows past the tensor arrive as zeros; rows past the chunk feed only
                # entries that are masked or never stored.
                T.async_copy(q[0, bos : bos + BT, kh, :], q_s)
                T.async_copy(k[0, bos : bos + BT, kh, :], k_s)
                # The raw gate is staged in the off-diagonal factors' tile, free until the
                # prefix is formed.
                g_s = T.view(rs, [2 * (BT - BC), K], dtype)
                T.async_copy(g[0, bos : bos + BT, ihv, :], g_s[0:BT, :])
                chunk_step_sizes(bt_s, beta, bos, ihv, rows, beta_sigmoid, allow_neg_eigval)
                T.ptx_wait_group(0)
                T.sync_threads()
                # The gate on one half's warps; the normalization on the other half's, which
                # leave the last key rows to the gate's warps to even out the two.
                if tx < half:
                    gate_prefix(g_s, gc_s, a, bias, ihv, rows, tx, raw_tile)
                    if l2norm:
                        normalize_rows(k_s, BT - NORM_TAIL, NORM_TAIL, tx // 32, tx % 32, None, xv)
                else:
                    if l2norm:
                        normalize_rows(q_s, 0, BT, (tx - half) // 32, tx % 32, scale, xv)
                        normalize_rows(k_s, 0, BT - NORM_TAIL, (tx - half) // 32, tx % 32, None, xv)
                    clear_tiles(m_s, a_s, d_s, tx - half)
                T.sync_threads()
                for j in T.Parallel(K):
                    last_s[j] = T.if_then_else(rows > 0, gc_s[last, j], 0.0)

                if tx < half:
                    # The four diagonal blocks, two at a time: lane group gi of a block's
                    # 64 threads takes rows gi and 15 - gi.
                    part = tx % GROUP
                    gi = (tx % (BC // 2 * GROUP)) // GROUP
                    for h in T.serial(2):
                        base = (h * 2 + tx // (BC // 2 * GROUP)) * BC
                        if rows > base:
                            for r in T.serial(2):
                                row = T.if_then_else(r == 0, gi, BC - 1 - gi)
                                row_gram(
                                    q_s,
                                    k_s,
                                    gc_s,
                                    base,
                                    row,
                                    part,
                                    regs,
                                    diagonal_store,
                                    d_s,
                                    a_s,
                                    bt_s,
                                    base,
                                    row,
                                    rows,
                                )
                else:
                    # The six off-diagonal tiles on the other four warps, in two phases of
                    # 48 right-factor rows: block 3's twelve column batches, six a warp
                    # pair; then block 2's eight and block 1's four, block 2's right factors
                    # in rows 0-31 and block 1's in 32-47. One loop holds every phase, so
                    # the code stays short.
                    chan = tx - half
                    # Column batches a warp pair takes: half of block 3's, then the rest of
                    # block 2's beside the other pair's, then all of block 1's.
                    block3 = 3 * BC // COLS // 2
                    block2_rest = 2 * BC // COLS - block3
                    block1 = BC // COLS
                    pair = chan // 64
                    for ph in T.serial(2):
                        T.sync_threads(1, half)
                        if ph == 0:
                            right_factors(k_s, gc_s, rs, 3 * BC, 0, chan)
                        else:
                            right_factors(k_s, gc_s, rs, 2 * BC, 0, chan)
                            right_factors(k_s, gc_s, rs, BC, 2 * BC, chan)
                        T.sync_threads(1, half)
                        for sub in T.serial(2):
                            # (row block, right-factor row, first column, batches)
                            first = sub == 0
                            rb = T.if_then_else(ph == 0, 3 * BC, T.if_then_else(first, 2 * BC, BC))
                            roff = T.if_then_else((ph == 1) & (sub == 1), 2 * BC, 0)
                            col0 = T.if_then_else(first, block3 * pair * COLS, 0)
                            batches = T.if_then_else(
                                first,
                                T.if_then_else((ph == 1) & (pair == 1), block2_rest, block3),
                                T.if_then_else((ph == 1) & (pair == 1), block1, 0),
                            )
                            if batches > 0 and rows > rb:
                                # The warp pair's sixteen rows of row block rb against
                                # right-factor rows roff + col0 onward.
                                left_factors(
                                    obufs, chan, rb, rows, staged_factor_rows, q_s, k_s, gc_s
                                )
                                columns(
                                    rs,
                                    obufs,
                                    chan,
                                    rb,
                                    roff,
                                    col0,
                                    batches,
                                    tile_store,
                                    m_s,
                                    a_s,
                                    bt_s,
                                    rows,
                                )
                T.sync_threads()
                for i, j in T.Parallel(BT, BT):
                    p_s[i, j] = T.cast(0, dtype)

                # The intra-chunk attention leaves in 16 B rows.
                c0 = (tx % gram_row_threads) * lanes
                for step in T.unroll(BT // (threads // gram_row_threads)):
                    i = step * (threads // gram_row_threads) + tx // gram_row_threads
                    if i < rows:
                        for e in T.vectorized(lanes):
                            aqk[0, bos + i, ihv, c0 + e] = a_s[i, c0 + e]
                T.sync_threads()

                # _inverse_wy_program's inverse and WY products, from the staged rows. The
                # value tile may share the query tile's memory.
                inverse_wy(
                    tx,
                    (m_s, p_s, d_s, bk_s, bv_s, bt_s, last_s),
                    frags,
                    wy_regs,
                    v,
                    (w, u, qg, kg, dec),
                    ic,
                    ihv,
                    bos,
                    rows,
                    True,
                    staged_rows,
                    gc_s,
                    k_s,
                    q_s,
                )

        return prepare_entry(
            body,
            total_tokens,
            num_seqs,
            heads,
            key_heads,
            K,
            V,
            dtype,
            raw,
            has_bias,
            q_stride,
            k_stride,
            v_stride,
            g_stride,
            beta_stride,
        )

    return build()
