"""FP32 raw channel gates, chunk-local prefixes, causal Gram matrices and their inverse.

The split and the one-launch KDA preparations share the Gram and inverse passes here, so
they round alike.
"""

import tilelang.language as T

from tileops._kernels.linear_attention.chunk_inverse import substitute_diagonal
from tileops._kernels.linear_attention.prefill_common import softplus, step_size


def raw_gate_arguments(gate_in_kernel, a_log, dt_bias):
    """The tensors a raw-gate program takes after its other operands; none for a given gate.

    A program built without ``dt_bias`` never reads that operand, so ``a_log`` fills its slot.
    """
    if not gate_in_kernel:
        return ()
    return a_log, a_log if dt_bias is None else dt_bias


def log_decay(raw, log_rate, bias, lower_bound, *, rate=None):
    """The channel's log-space decay, with an optional bounded sigmoid gate.

    *rate* is ``exp(log_rate)`` when the caller has formed it once for many tokens.
    """
    shifted = T.cast(raw, "float32") + bias
    if rate is None:
        rate = T.exp(log_rate)
    if lower_bound is not None:
        # exp(A_log) can overflow FP32, and inf * 0 is NaN: a zero shifted gate takes the
        # sigmoid's value at zero directly instead of through rate * shifted.
        return T.if_then_else(
            shifted == 0.0, lower_bound * 0.5, lower_bound / (1.0 + T.exp(-rate * shifted))
        )
    # Below -20, softplus(x)/exp(x) differs from 1 by less than exp(-20)/2 < 2e-9.
    # Combining exponents preserves a small tail before a large rate scales it.
    return T.if_then_else(shifted < -20.0, -T.exp(log_rate + shifted), -rate * softplus(shifted))


def raw_gate_prefix(chunk_size, dim_k, has_bias, lower_bound):
    """An FP32 inclusive prefix whose padded rows contribute zero log decay."""

    @T.macro
    def prefix(g, a_log, dt_bias, destination, base, head, rows):
        for token, channel in T.Parallel(chunk_size, dim_k):
            if token < rows:
                bias = dt_bias[head * dim_k + channel] if has_bias else T.float32(0.0)
                destination[token, channel] = log_decay(
                    g[0, base + token, head, channel], a_log[head], bias, lower_bound
                )
            else:
                destination[token, channel] = 0.0
        T.sync_threads()
        running = T.alloc_fragment([dim_k], "float32")
        T.clear(running)
        if T.get_thread_binding() < dim_k:
            for token in T.serial(chunk_size):
                for channel in T.Parallel(dim_k):
                    running[channel] += destination[token, channel]
                    destination[token, channel] = running[channel]
        T.sync_threads()

    return prefix


def raw_gate_gram(chunk_size, dim_k, load=lambda buffer, i, j: buffer[i, j]):
    """Causal channel-gated Gram matrices without reciprocal decay factors.

    *load* reads one FP32 prefix element; the compact fused program stores it split in two.
    """

    @T.macro
    def gram(q, k, cumulative, kk, qk):
        totals = T.alloc_local([2], "float32")
        for row, column in T.Parallel(chunk_size, chunk_size):
            totals[0] = 0.0
            totals[1] = 0.0
            if row >= column:
                for channel in T.serial(dim_k):
                    decay = T.exp2(
                        load(cumulative, row, channel) - load(cumulative, column, channel)
                    )
                    weighted_key = T.cast(k[column, channel], "float32") * decay
                    totals[0] += T.cast(k[row, channel], "float32") * weighted_key
                    totals[1] += T.cast(q[row, channel], "float32") * weighted_key
            kk[row, column] = totals[0]
            qk[row, column] = totals[1]

    return gram


# Lanes sharing a row, and columns sharing a batch, in `diagonal_row_gram`.
DIAGONAL_LANES = 8
DIAGONAL_COLUMNS = 4
# Lanes sharing a row pair, channels a vector, rows a lane and columns a batch in
# `offdiagonal_left_factors` and `offdiagonal_columns`. Every program forming the
# off-diagonal tiles reads these, so their FMA chains group, and round, alike. Eight lanes
# share a row pair, each holding K / 32 4-channel vectors {32 m + 4 part}, so a lane group's
# 16-byte reads of a right-factor row fill distinct banks. Two rows a lane: every shared
# right-factor vector feeds four FMAs. A batch of four columns: two rows of two Gram entries
# fill the sixteen partials of a butterfly.
OFFDIAGONAL_LANES = 8
OFFDIAGONAL_VECTOR = 4
OFFDIAGONAL_ROWS = 2
OFFDIAGONAL_COLUMNS = 4


def scaled_query(query, qscale):
    """An FP32 query value times *qscale*, or unchanged when the staged query carries its scale."""
    return query if qscale is None else query * qscale


def exact_fma(a, b, c):
    """``a * b + c`` rounded once to FP32, keeping subnormal values under fast math."""
    # T.ieee_fmaf emits __fmaf_rn, which -ftz flushes; __fmaf_ieee_rn ignores the flag.
    return T.call_extern(  # lint: extern-target allow: no T.* intrinsic ignores -ftz
        "float32", "__fmaf_ieee_rn", a, b, c
    )


def coefficient_entry(gram, step, dtype):
    """A strictly lower coefficient entry ``-gram * step`` rounded to *dtype*.

    The split and the one-launch preparations stage the inverse's coefficient tiles,
    diagonal and attention entries through these helpers, so they round alike.
    """
    return T.cast(-gram * step, dtype)


def diagonal_entry(gram, step, below, dtype):
    """A diagonal block's coefficient entry, zero unless *below*, rounded to *dtype* in FP32."""
    return T.cast(T.cast(T.if_then_else(below, -gram * step, 0.0), dtype), "float32")


def attention_entry(score, dtype, causal=None):
    """An attention entry rounded to *dtype*, zero where *causal* is false when it is given."""
    if causal is None:
        return T.cast(score, dtype)
    return T.cast(T.if_then_else(causal, score, 0.0), dtype)


@T.macro
def group_sum(values, part, entries):
    """Sums of *entries* per-lane partials over the eight lanes of a lane group.

    Each xor step (4, 2, 1) keeps the half of the partials its lane bit selects and adds
    the partner lane's partial of the same entry, so lane ``part`` of the group ends with
    the ``entries // 8`` entries from ``part * entries // 8``. The additions round like the
    products' chains.
    """
    for m in T.unroll(entries // 2):
        values[m] = exact_fma(
            1.0,
            T.if_then_else((part >> 2) & 1 == 1, values[m + entries // 2], values[m]),
            T.shfl_xor(
                T.if_then_else((part >> 2) & 1 == 1, values[m], values[m + entries // 2]), 4
            ),
        )
    for m in T.unroll(entries // 4):
        values[m] = exact_fma(
            1.0,
            T.if_then_else((part >> 1) & 1 == 1, values[m + entries // 4], values[m]),
            T.shfl_xor(
                T.if_then_else((part >> 1) & 1 == 1, values[m], values[m + entries // 4]), 2
            ),
        )
    for m in T.unroll(entries // 8):
        values[m] = exact_fma(
            1.0,
            T.if_then_else(part & 1 == 1, values[m + entries // 8], values[m]),
            T.shfl_xor(T.if_then_else(part & 1 == 1, values[m], values[m + entries // 8]), 1),
        )


def diagonal_row_gram(dim_k, dtype, qscale=None, unroll_columns=True):
    """One row of a 16-row diagonal block of both causal Gram matrices, per pair in FP32.

    Every pair keeps its own exp2(g_r - g_s): kv * (key * exp2(gv - gk)) with both products
    rounded once and no flushed subnormals. Eight lanes share a row and hold K / 8 channels
    as 4-channel vectors {32 m + 4 part}, so a lane group's reads of a staged row fill
    distinct banks. A lane sums four channels per segment, the segments pairwise and the
    eight lanes along a butterfly. Column batches past the row hold only zeros and are
    skipped. *qscale* multiplies each query value where it is read. Without
    *unroll_columns* the four columns of a batch run in a loop, which keeps the code short
    in a program that holds this pass in a branch it seldom takes.

    Returns ``(buffers, row_gram)``: ``buffers()`` allocates the lane's registers, and
    ``row_gram(q, k, cumulative, base, row, part, regs, store, *store_args)`` forms row
    ``base + row`` of the staged tiles against their rows from *base*, calling
    ``store(column, part, value, *store_args)`` once per four columns: lane *part* holds
    column ``column`` of kk (even *part*) or of qk (odd *part*).
    """
    GROUP = DIAGONAL_LANES
    VEC = 4
    SEGS = dim_k // (GROUP * VEC)
    CH = SEGS * VEC
    BW = DIAGONAL_COLUMNS
    assert SEGS in (2, 4) and GROUP == 8 and 2 * BW == GROUP, (
        "the widths group_sum and the segment sums take"
    )

    def buffers():
        return (
            T.alloc_local([VEC], dtype),
            T.alloc_local([VEC], dtype),
            T.alloc_local([CH], "float32"),
            T.alloc_local([CH], "float32"),
            T.alloc_local([CH], "float32"),
            T.alloc_local([CH], "float32"),
            T.alloc_local([CH], "float32"),
            T.alloc_local([2 * BW], "float32"),
            T.alloc_local([2 * SEGS], "float32"),
        )

    @T.macro
    def row_gram(q, k, cumulative, base, row, part, regs, store, *store_args):
        tq, tk, qv, kv, gv, key, gk, acc, sub = regs
        for m in T.unroll(SEGS):
            c0 = m * GROUP * VEC + part * VEC
            for v in T.vectorized(VEC):
                tq[v] = q[base + row, c0 + v]
            for v in T.vectorized(VEC):
                tk[v] = k[base + row, c0 + v]
            for v in T.vectorized(VEC):
                gv[m * VEC + v] = cumulative[base + row, c0 + v]
            for v in T.unroll(VEC):
                qv[m * VEC + v] = scaled_query(T.cast(tq[v], "float32"), qscale)
                kv[m * VEC + v] = T.cast(tk[v], "float32")
        for b in T.serial(row // BW + 1):
            for e in T.unroll(2 * BW):
                acc[e] = 0.0
            for j in T.unroll(BW) if unroll_columns else T.serial(BW):
                for m in T.unroll(SEGS):
                    c0 = m * GROUP * VEC + part * VEC
                    for v in T.vectorized(VEC):
                        tk[v] = k[base + b * BW + j, c0 + v]
                    for v in T.vectorized(VEC):
                        gk[m * VEC + v] = cumulative[base + b * BW + j, c0 + v]
                    for v in T.unroll(VEC):
                        key[m * VEC + v] = T.cast(tk[v], "float32")
                for m in T.unroll(SEGS):
                    sub[m] = 0.0
                    sub[SEGS + m] = 0.0
                    for v in T.unroll(VEC):
                        # key * exp2(g_r - g_s) rounded once, then the two products;
                        # one chain of four channels per segment.
                        i = m * VEC + v
                        gk[i] = exact_fma(key[i], T.exp2(gv[i] - gk[i]), -0.0)
                        sub[m] = exact_fma(kv[i], gk[i], sub[m])
                        sub[SEGS + m] = exact_fma(qv[i], gk[i], sub[SEGS + m])
                # Pairwise over the segments, as the warp butterfly pairs lanes.
                if SEGS == 4:
                    acc[2 * j] = exact_fma(
                        1.0,
                        exact_fma(1.0, sub[0], sub[1]),
                        exact_fma(1.0, sub[2], sub[3]),
                    )
                    acc[2 * j + 1] = exact_fma(
                        1.0,
                        exact_fma(1.0, sub[SEGS], sub[SEGS + 1]),
                        exact_fma(1.0, sub[SEGS + 2], sub[SEGS + 3]),
                    )
                else:
                    acc[2 * j] = exact_fma(1.0, sub[0], sub[1])
                    acc[2 * j + 1] = exact_fma(1.0, sub[SEGS], sub[SEGS + 1])
                acc[2 * j] = T.if_then_else(b * BW + j <= row, acc[2 * j], 0.0)
                acc[2 * j + 1] = T.if_then_else(b * BW + j <= row, acc[2 * j + 1], 0.0)
            group_sum(acc, part, 8)
            store(b * BW + part // 2, part, acc[0], *store_args)

    return buffers, row_gram


def offdiagonal_columns(dim_k, block_size, dtype):
    """A warp pair's sixteen rows of an off-diagonal block against right-factor columns.

    Lane ``part`` of each ``OFFDIAGONAL_LANES``-lane group holds the left factors of
    ``OFFDIAGONAL_ROWS`` rows as ``OFFDIAGONAL_VECTOR``-channel vectors {32 m + 4 part}, and
    every column's entry is an exactly rounded FP32 fused multiply-add chain over the lane's
    channels, summed along ``group_sum``.

    Returns ``(buffers, columns)``: ``buffers()`` allocates the lane's registers *bufs*,
    ``(tq, tk, tg, tr, lq, lk, rv, acc)``, which ``offdiagonal_left_factors`` fills, and
    ``columns(rs, bufs, tx, rb, roff, col0, batches, store, *store_args)`` forms thread
    *tx*'s rows of row block *rb* against right-factor rows ``roff + col0`` onward,
    ``OFFDIAGONAL_COLUMNS`` a batch, from the left factors in *bufs*. It calls
    ``store(row, column, acc, *store_args)`` once per batch, where ``acc[0]`` is the key
    entry and ``acc[1]`` the query entry.
    """
    group, vec = OFFDIAGONAL_LANES, OFFDIAGONAL_VECTOR
    pair, cols = OFFDIAGONAL_ROWS, OFFDIAGONAL_COLUMNS
    segs = dim_k // (group * vec)
    ch = segs * vec
    accum = "float32"
    assert group == 8 and 2 * pair * cols == 16, "the widths group_sum reduces"

    def buffers():
        return (
            T.alloc_local([vec], dtype),
            T.alloc_local([vec], dtype),
            T.alloc_local([vec], accum),
            T.alloc_local([vec], accum),
            T.alloc_local([pair * ch], accum),
            T.alloc_local([pair * ch], accum),
            T.alloc_local([cols * vec], accum),
            T.alloc_local([2 * pair * cols], accum),
        )

    @T.macro
    def columns(rs, bufs, tx, rb, roff, col0, batches, store, *store_args):
        tq, tk, tg, tr, lq, lk, rv, acc = bufs
        lane = tx % 32
        warp = tx // 32
        part = lane % group
        slot = lane // group
        row0 = rb + (warp % 2) * (block_size // 2) + slot * pair
        for cg in T.serial(batches):
            for e in T.unroll(2 * pair * cols):
                acc[e] = 0.0
            for m in T.unroll(segs):
                # All columns' vectors first: sixteen independent chains per channel.
                for j in T.unroll(cols):
                    for v in T.vectorized(vec):
                        rv[j * vec + v] = rs[
                            roff + col0 + cg * cols + j, m * group * vec + part * vec + v
                        ]
                for v in T.unroll(vec):
                    for j in T.unroll(cols):
                        for p in T.unroll(pair):
                            acc[p * 2 * cols + j * 2] = exact_fma(
                                lk[p * ch + m * vec + v],
                                rv[j * vec + v],
                                acc[p * 2 * cols + j * 2],
                            )
                            acc[p * 2 * cols + j * 2 + 1] = exact_fma(
                                lq[p * ch + m * vec + v],
                                rv[j * vec + v],
                                acc[p * 2 * cols + j * 2 + 1],
                            )
            group_sum(acc, part, 16)
            # Lane part now holds row part // cols, column part % cols of the batch.
            store(row0 + part // cols, col0 + cg * cols + part % cols, acc, *store_args)

    return buffers, columns


def offdiagonal_left_factors(dim_k, block_size, qscale):
    """A warp pair's left factors of an off-diagonal block, as ``offdiagonal_columns`` reads them.

    Row r of row block rb gives the FP32 factors x_r * exp2(g_r - g_rb) of its query and key,
    zero for rows past the chunk, in the ``OFFDIAGONAL_VECTOR``-channel vectors
    {32 m + 4 part} of ``OFFDIAGONAL_ROWS`` rows a lane.

    Returns ``left_factors(bufs, tx, rb, rows, load, *load_args)``: thread *tx*'s rows of row
    block *rb* into the ``lq`` and ``lk`` of *bufs*, as ``offdiagonal_columns`` lays out
    *bufs*. ``load(row, rb, c0, tq, tk, tg, tr, *load_args)`` reads chunk row *row*'s query,
    key and gate prefix and row *rb*'s gate prefix from channel *c0* into their vectors.
    """
    group, vec, pair = OFFDIAGONAL_LANES, OFFDIAGONAL_VECTOR, OFFDIAGONAL_ROWS
    segs = dim_k // (group * vec)
    ch = segs * vec
    accum = "float32"

    @T.macro
    def left_factors(bufs, tx, rb, rows, load, *load_args):
        tq, tk, tg, tr, lq, lk, rv, acc = bufs
        lane = tx % 32
        warp = tx // 32
        part = lane % group
        slot = lane // group
        row0 = rb + (warp % 2) * (block_size // 2) + slot * pair
        for p in T.unroll(pair):
            for m in T.unroll(segs):
                c0 = m * group * vec + part * vec
                load(row0 + p, rb, c0, tq, tk, tg, tr, *load_args)
                for v in T.unroll(vec):
                    lq[p * ch + m * vec + v] = T.if_then_else(
                        row0 + p < rows,
                        scaled_query(T.cast(tq[v], accum), qscale) * T.exp2(tg[v] - tr[v]),
                        0.0,
                    )
                    lk[p * ch + m * vec + v] = T.if_then_else(
                        row0 + p < rows, T.cast(tk[v], accum) * T.exp2(tg[v] - tr[v]), 0.0
                    )

    return left_factors


@T.macro
def chunk_step_sizes(bt_s, beta, bos, ihv, rows, beta_sigmoid, allow_neg_eigval):
    """The chunk's FP32 step sizes, zero for rows past *rows*, into *bt_s*."""
    for i in T.Parallel(bt_s.shape[0]):
        bt_s[i] = T.if_then_else(
            i < rows,
            T.cast(step_size(beta[0, bos + i, ihv], beta_sigmoid, allow_neg_eigval), "float32"),
            T.cast(0, "float32"),
        )


@T.macro
def invert_coefficients(tx, block_size, chunk_size, x, scratch, m_s, p_s, d_s, dtype):
    """The stable inverse of a chunk's staged coefficient tiles into *p_s*: forward
    substitution of the diagonal blocks *d_s* in the FP32 registers *x*, then two doubling
    levels of products of the strictly lower blocks *m_s* in the activation dtype, through the
    FP32 fragment *scratch*. *m_s* is left holding the last level's factor; no barrier follows
    the last store."""
    substitute_diagonal(
        tx,
        block_size,
        chunk_size,
        x,
        lambda base, row, prior: d_s[base + row, prior],
        p_s,
        tx,
        dtype,
    )
    T.clear(scratch)
    T.gemm(m_s, p_s, scratch)
    T.sync_threads()
    # Level 0: the coefficient gains its unit diagonal as it is stored.
    for i, j in T.Parallel(chunk_size, chunk_size):
        m_s[i, j] = T.cast(scratch[i, j], dtype) + T.cast(T.if_then_else(i == j, 1.0, 0.0), dtype)
    T.sync_threads()
    T.clear(scratch)
    T.gemm(p_s, m_s, scratch)
    T.sync_threads()
    # Two loops: one loop with both stores puts a barrier in every iteration.
    for i, j in T.Parallel(chunk_size, chunk_size):
        p_s[i, j] = T.cast(scratch[i, j], dtype)
    for i, j in T.Parallel(chunk_size, chunk_size):
        m_s[i, j] = T.if_then_else(i // block_size > j // block_size, m_s[i, j], T.cast(0, dtype))
    T.sync_threads()
    T.clear(scratch)
    T.gemm(m_s, m_s, scratch)
    T.sync_threads()
    for i, j in T.Parallel(chunk_size, chunk_size):
        m_s[i, j] = T.cast(scratch[i, j], dtype) + T.cast(T.if_then_else(i == j, 1.0, 0.0), dtype)
    T.sync_threads()
    T.clear(scratch)
    T.gemm(p_s, m_s, scratch)
    T.sync_threads()
    for i, j in T.Parallel(chunk_size, chunk_size):
        p_s[i, j] = T.cast(scratch[i, j], dtype)


def inverse_wy_pass(chunk_size, block_size, dim_k, dim_v, dtype, qscale, threads, lanes):
    """The stable inverse of a chunk's staged coefficient tiles and its WY products.

    The split and the one-launch preparations both end in this pass, so they round alike:
    ``invert_coefficients``, then the step-scaled gated keys and values multiplied by the inverse
    in *threads* threads, *lanes* channels a thread.

    Returns ``(buffers, inverse_wy)``. ``buffers()`` allocates and returns ``(frags,
    regs)``: *frags* is ``(x, scratch, acc, accv)`` and *regs* the six *lanes*-wide row
    registers. ``inverse_wy(tx, tiles, frags, regs, v, outputs, ic, ihv, bos, rows,
    fence_values, load, *load_args)`` runs the pass. *tiles* is ``(m_s, p_s, d_s, bk_s,
    bv_s, bt_s, last_s)``: the strictly lower coefficient blocks, the inverse, the diagonal
    blocks, the key and value operand tiles, the step sizes and the last row of the gate
    prefix.
    *outputs* is ``(w, u, qg, kg, dec)``. ``load(i, j0, gate, key, query, *load_args)``
    reads chunk row *i*'s gate prefix, key and query from channel *j0* into their registers;
    rows past *rows* are masked after it. *fence_values* puts a barrier before the value
    tile is written, for a value tile that shares memory with a tile read before it.
    """
    BT, BC, K, V = chunk_size, block_size, dim_k, dim_v
    accum = "float32"
    row_threads = K // lanes
    rows_per_pass = threads // row_threads

    def buffers():
        frags = (
            T.alloc_local([BC], accum),
            T.alloc_fragment([BT, BT], accum),
            T.alloc_fragment([BT, K], accum),
            T.alloc_fragment([BT, V], accum),
        )
        regs = (
            T.alloc_local([lanes], accum),
            T.alloc_local([lanes], dtype),
            T.alloc_local([lanes], dtype),
            T.alloc_local([lanes], dtype),
            T.alloc_local([lanes], dtype),
            T.alloc_local([lanes], dtype),
        )
        return frags, regs

    @T.macro
    def inverse_wy(
        tx, tiles, frags, regs, v, outputs, ic, ihv, bos, rows, fence_values, load, *load_args
    ):
        m_s, p_s, d_s, bk_s, bv_s, bt_s, last_s = tiles
        x, scratch, acc, accv = frags
        gate, key, query, scaled, gated_query, gated_key = regs
        w, u, qg, kg, dec = outputs
        invert_coefficients(tx, BC, BT, x, scratch, m_s, p_s, d_s, dtype)

        for j in T.Parallel(K):
            dec[ic, ihv, j] = T.exp2(last_s[j])
        j0 = (tx % row_threads) * lanes
        for step in T.unroll(BT // rows_per_pass):
            i = step * rows_per_pass + tx // row_threads
            load(i, j0, gate, key, query, *load_args)
            for e in T.vectorized(lanes):
                gate[e] = T.if_then_else(i < rows, gate[e], 0.0)
                key[e] = T.if_then_else(i < rows, key[e], T.cast(0, dtype))
                query[e] = T.if_then_else(i < rows, query[e], T.cast(0, dtype))
            for e in T.vectorized(lanes):
                scaled[e] = T.cast(T.cast(key[e], accum) * T.exp2(gate[e]) * bt_s[i], dtype)
                gated_query[e] = T.cast(
                    scaled_query(T.cast(query[e], accum), qscale) * T.exp2(gate[e]), dtype
                )
                gated_key[e] = T.cast(
                    T.cast(key[e], accum) * T.exp2(last_s[j0 + e] - gate[e]), dtype
                )
            for e in T.vectorized(lanes):
                bk_s[i, j0 + e] = scaled[e]
            if i < rows:
                for e in T.vectorized(lanes):
                    qg[0, bos + i, ihv, j0 + e] = gated_query[e]
                for e in T.vectorized(lanes):
                    kg[0, bos + i, ihv, j0 + e] = gated_key[e]
        if fence_values:
            # The value tile may share a tile's memory that the passes above read.
            T.sync_threads()
        for i, j in T.Parallel(BT, V):
            bv_s[i, j] = T.cast(
                T.if_then_else(i < rows, T.cast(v[0, bos + i, ihv, j], accum), 0.0) * bt_s[i],
                dtype,
            )
        T.sync_threads()
        # Each product goes back through its operand tile so the rows leave in
        # 16 B stores rather than scattered from the accumulator fragment.
        T.clear(acc)
        T.gemm(p_s, bk_s, acc)
        T.sync_threads()
        T.copy(acc, bk_s)
        T.sync_threads()
        for i, j in T.Parallel(BT, K):
            if i < rows:
                w[0, bos + i, ihv, j] = bk_s[i, j]
        T.clear(accv)
        T.gemm(p_s, bv_s, accv)
        T.sync_threads()
        T.copy(accv, bv_s)
        T.sync_threads()
        for i, j in T.Parallel(BT, V):
            if i < rows:
                u[0, bos + i, ihv, j] = bv_s[i, j]

    return buffers, inverse_wy
