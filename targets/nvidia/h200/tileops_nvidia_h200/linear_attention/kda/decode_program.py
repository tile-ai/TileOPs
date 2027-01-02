"""The TileLang program for a single Kimi Delta Attention (KDA) decode step.

One block takes one (sequence, value head) and a slice of the value axis, and holds that
slice of the state in registers for the whole step: the decayed state, the delta correction,
the new state and the output all come off one read of it.

A value-major state keeps a value row's key positions contiguous, so its block
takes whole rows instead: a lane group splits one row's keys in 16-byte vectors,
and the rows of a block are the value slice.
"""

import math

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops_nvidia_h200.constants import WARP_LANES, WARP_SHUFFLE_STAGES
from tileops_nvidia_h200.linear_attention.channel_gate import log_decay
from tileops_nvidia_h200.linear_attention.delta_decode import key_of
from tileops_nvidia_h200.linear_attention.prefill_common import L2NORM_EPS
from tileops_nvidia_h200.state_pool import state_row

__all__ = ["decode_program"]


@target_cache(maxsize=32)
def decode_program(
    heads: int,
    value_heads: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
    scale: float,
    l2norm: bool,
    num_seqs: int,
    value_tile: int = 32,
    threads: int = 256,
    *,
    gate_in_kernel: bool = False,
    has_dt_bias: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    pooled: bool = False,
    rollback: bool = False,
    varlen: bool = False,
    tokens: int = 1,
    drafts: int = 1,
):
    """Build the decode program for one static packed shape.

    *value_tile* is the value columns one block owns. *state_v_first* lays the state
    out value-major, ``[N, HV, V, K]``; *pooled* reads sequence ``n``'s state from slot
    ``slots[n]`` of a state pool and writes the advanced state back there, returning
    only the output.

    *rollback* verifies drafts on the pool: sequence ``n`` starts from slot
    ``slots[n, accepted[n] - 1]``, runs its tokens in turn on the state it holds in
    registers, and writes the state after token ``t`` to slot ``slots[n, t]``; ``slots`` is
    ``[N, drafts]``, which bounds each sequence's tokens. The tokens come *tokens* to a row,
    or packed in one row at the offsets the program reads under *varlen*.
    """
    if rollback and not pooled:
        raise ValueError("a rollback keeps the state after each token in a slot of a pool")
    H, HV, K, V = heads, value_heads, dim_k, dim_v
    BV = min(value_tile, V)
    tiles = V // BV
    group = HV // H
    accum = "float32"
    # Over a value-major state, the lanes that split one value row's keys and the run of
    # contiguous key positions each moves as one vector.
    lane_group = threads // BV
    key_chunk = K // lane_group
    key_run = math.gcd(key_chunk, 4)

    @tilelang.jit(
        out_idx=[-1] if pooled else [-2, -1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS, "--use_fast_math"],
    )
    def build():
        def channel_decay(g, a_log, dt_bias, trow, tcol, ihv, j):
            """The decay factor of key channel *j* of the token at (*trow*, *tcol*)."""
            if gate_in_kernel:
                return T.exp2(
                    log_decay(
                        g[trow, tcol, ihv, j],
                        a_log[ihv],
                        dt_bias[ihv * K + j] if has_dt_bias else T.float32(0.0),
                        lower_bound,
                    )
                    * LOG2E
                )
            return T.exp2(T.cast(g[trow, tcol, ihv, j], accum) * LOG2E)

        def coordinates(block):
            """The value tile, sequence, value head and key head of a block launched in the
            state's memory order."""
            iseq = block // (tiles * HV)
            ihv = block // tiles - iseq * HV
            return block % tiles, iseq, ihv, ihv // group

        @T.macro
        def stage_rows(q, k, g, a_log, dt_bias, trow, tcol, ih, ihv, tx, q_s, k_s, d_s):
            """Stage the token's query, key and decay rows in shared memory."""
            for i in T.serial(T.ceildiv(K, threads)):
                j = tx + i * threads
                if j < K:
                    q_s[j] = T.cast(q[trow, tcol, ih, j], accum)
                    k_s[j] = T.cast(k[trow, tcol, ih, j], accum)
                    d_s[j] = channel_decay(g, a_log, dt_bias, trow, tcol, ihv, j)
            T.sync_threads()

        @T.macro
        def row_gain(row_s, tx):
            """The inverse norm of a staged row. Every warp folds the whole row, so the norm
            lands in every thread with no second pass over shared memory."""
            square = T.alloc_var(accum, init=0.0)
            lane = tx % WARP_LANES
            for i in T.serial(T.ceildiv(K, WARP_LANES)):
                j = lane + i * WARP_LANES
                if j < K:
                    square += row_s[j] * row_s[j]
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                square += T.shfl_xor(square, 1 << stage, width=WARP_LANES)
            return T.rsqrt(square + L2NORM_EPS)

        @T.macro
        def row_gains(q_s, k_s, tx):
            """The query and key gains: the scale, and under l2norm the inverse row norms."""
            if l2norm:
                return row_gain(q_s, tx) * scale, row_gain(k_s, tx)
            return scale, 1.0

        def row_of(slots, iseq, slot):
            """The state row a load or store reads: *slot* under rollback, else the sequence's
            slot or row, formed at its use site so a build without a pool binds no new local."""
            return slot if rollback else state_row(slots, iseq)

        @T.macro
        def load_value_major(h0, slots, start, iseq, ihv, tile):
            """Load the block's value rows of the sequence's starting state."""
            row, rank, _q_s, _k_s, _d_s, state = tile
            for run in T.serial(key_chunk // key_run):
                for e in T.vectorized(key_run):
                    state[run * key_run + e] = h0[
                        row_of(slots, iseq, start),
                        ihv,
                        row,
                        key_of(rank, run * key_run + e, lane_group, key_run),
                    ]

        @T.macro
        def advance_value_major(
            q,
            k,
            v,
            g,
            beta,
            o,
            ht,
            a_log,
            dt_bias,
            trow,
            tcol,
            slots,
            iseq,
            slot,
            ih,
            ihv,
            tx,
            tile,
        ):
            """Advance the block's value rows by the token at (*trow*, *tcol*), write them to
            the state row of its *slot* and its output columns to ``o``."""
            row, rank, q_s, k_s, d_s, state = tile
            old = T.alloc_var(accum, init=0.0)
            out = T.alloc_var(accum, init=0.0)
            stage_rows(q, k, g, a_log, dt_bias, trow, tcol, ih, ihv, tx, q_s, k_s, d_s)
            k_gain = row_gain(k_s, tx) if l2norm else 1.0

            for i in T.serial(key_chunk):
                state[i] = state[i] * d_s[key_of(rank, i, lane_group, key_run)]
                old += state[i] * k_s[key_of(rank, i, lane_group, key_run)]
            for stage in T.unroll(lane_group.bit_length() - 1):
                old += T.shfl_xor(old, 1 << stage, width=lane_group)
            # The sums run over the raw rows and take the gains after, which keeps one
            # rounding in the delta below. Under l2norm, a sum whose gained value passes the
            # FP32 limit is taken again over the normalized row, as the reference sums it;
            # the warp votes, so its lanes shuffle together.
            old_gain = T.alloc_var(accum, init=k_gain)
            if l2norm:  # noqa: SIM102
                if T.all_sync(T.isfinite(old * k_gain)) == 0:
                    old = 0.0
                    for i in T.serial(key_chunk):
                        old += state[i] * (k_s[key_of(rank, i, lane_group, key_run)] * k_gain)
                    for stage in T.unroll(lane_group.bit_length() - 1):
                        old += T.shfl_xor(old, 1 << stage, width=lane_group)
                    old_gain = 1.0
            written = T.cast(beta[trow, tcol, ihv], accum) * (
                T.cast(v[trow, tcol, ihv, row], accum) - old * old_gain
            )
            for i in T.serial(key_chunk):
                state[i] = state[i] + k_s[key_of(rank, i, lane_group, key_run)] * k_gain * written
                out += state[i] * q_s[key_of(rank, i, lane_group, key_run)]
            for run in T.serial(key_chunk // key_run):
                for e in T.vectorized(key_run):
                    ht[
                        row_of(slots, iseq, slot),
                        ihv,
                        row,
                        key_of(rank, run * key_run + e, lane_group, key_run),
                    ] = state[run * key_run + e]
            for stage in T.unroll(lane_group.bit_length() - 1):
                out += T.shfl_xor(out, 1 << stage, width=lane_group)
            # The query norm folds after the state stores, off their path.
            q_gain = row_gain(q_s, tx) * scale if l2norm else scale
            out *= q_gain
            if T.all_sync(T.isfinite(out)) == 0:
                out = 0.0
                for i in T.serial(key_chunk):
                    out += state[i] * (q_s[key_of(rank, i, lane_group, key_run)] * q_gain)
                for stage in T.unroll(lane_group.bit_length() - 1):
                    out += T.shfl_xor(out, 1 << stage, width=lane_group)
            if rank == 0:
                o[trow, tcol, ihv, row] = T.cast(out, dtype)

        # Over a key-major state, a lane owns a run of value columns that moves as one 16-byte
        # vector of FP32; the lanes that share a column run split its key rows.
        vector = 4
        col_lanes = BV // vector
        row_groups = threads // col_lanes
        assert threads % col_lanes == 0 and K % row_groups == 0, (
            f"{threads} threads over {col_lanes} column runs do not split {K} key rows evenly"
        )
        rows_per = K // row_groups

        @T.macro
        def share_sums(part, part_s, rank, lane):
            """Publish a lane's partial sums of its column run for the other ranks."""
            for e in T.unroll(vector):
                part_s[rank, lane * vector + e] = part[e]
            T.sync_threads()

        @T.macro
        def sum_ranks(part_s, lane, total):
            """Sum the partial sums of the lane's column run over every rank."""
            for e in T.unroll(vector):
                total[e] = 0.0
            for r in T.unroll(row_groups):
                for e in T.unroll(vector):
                    total[e] += part_s[r, lane * vector + e]

        @T.macro
        def load_key_major(h0, slots, start, iseq, ihv, tile):
            """Load the block's column runs of the sequence's starting state."""
            lane, rank, v0, _q_s, _k_s, _d_s, _part_s, state, _part, _written = tile
            for r in T.unroll(rows_per):
                for e in T.vectorized(vector):
                    state[r * vector + e] = h0[
                        row_of(slots, iseq, start), ihv, rank + r * row_groups, v0 + e
                    ]

        @T.macro
        def advance_key_major(
            q,
            k,
            v,
            g,
            beta,
            o,
            ht,
            a_log,
            dt_bias,
            trow,
            tcol,
            slots,
            iseq,
            slot,
            ih,
            ihv,
            tx,
            tile,
        ):
            """Advance the block's column runs by the token at (*trow*, *tcol*), write them to
            the state row of its *slot* and its output columns to ``o``."""
            lane, rank, v0, q_s, k_s, d_s, part_s, state, part, written = tile
            stage_rows(q, k, g, a_log, dt_bias, trow, tcol, ih, ihv, tx, q_s, k_s, d_s)
            q_gain, k_gain = row_gains(q_s, k_s, tx)

            for e in T.unroll(vector):
                part[e] = 0.0
            for r in T.unroll(rows_per):
                for e in T.unroll(vector):
                    state[r * vector + e] = state[r * vector + e] * d_s[rank + r * row_groups]
                    # The gains go into each product, as the normalized rows would: a
                    # state near the FP32 limit stays finite.
                    part[e] += state[r * vector + e] * (k_s[rank + r * row_groups] * k_gain)
            share_sums(part, part_s, rank, lane)
            sum_ranks(part_s, lane, written)
            for e in T.unroll(vector):
                written[e] = T.cast(beta[trow, tcol, ihv], accum) * (
                    T.cast(v[trow, tcol, ihv, v0 + e], accum) - written[e]
                )
                part[e] = 0.0
            for r in T.unroll(rows_per):
                for e in T.unroll(vector):
                    state[r * vector + e] = (
                        state[r * vector + e] + k_s[rank + r * row_groups] * k_gain * written[e]
                    )
                    part[e] += state[r * vector + e] * (q_s[rank + r * row_groups] * q_gain)
            for r in T.unroll(rows_per):
                for e in T.vectorized(vector):
                    ht[row_of(slots, iseq, slot), ihv, rank + r * row_groups, v0 + e] = state[
                        r * vector + e
                    ]
            # Every lane has read the first sums before any lane overwrites them.
            T.sync_threads()
            share_sums(part, part_s, rank, lane)
            if rank == 0:
                sum_ranks(part_s, lane, written)
                for e in T.unroll(vector):
                    o[trow, tcol, ihv, v0 + e] = T.cast(written[e], dtype)

        @T.macro
        def load(h0, slots, start, iseq, ihv, tile):
            if state_v_first:
                load_value_major(h0, slots, start, iseq, ihv, tile)
            else:
                load_key_major(h0, slots, start, iseq, ihv, tile)

        @T.macro
        def advance(
            q,
            k,
            v,
            g,
            beta,
            o,
            ht,
            a_log,
            dt_bias,
            trow,
            tcol,
            slots,
            iseq,
            slot,
            ih,
            ihv,
            tx,
            tile,
        ):
            if state_v_first:
                advance_value_major(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    o,
                    ht,
                    a_log,
                    dt_bias,
                    trow,
                    tcol,
                    slots,
                    iseq,
                    slot,
                    ih,
                    ihv,
                    tx,
                    tile,
                )
            else:
                advance_key_major(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    o,
                    ht,
                    a_log,
                    dt_bias,
                    trow,
                    tcol,
                    slots,
                    iseq,
                    slot,
                    ih,
                    ihv,
                    tx,
                    tile,
                )

        @T.macro
        def compute(q, k, v, g, beta, h0, o, ht, a_log, dt_bias, slots, accepted, offsets):
            # The blocks go in the state's memory order, so the blocks resident at once read
            # neighbouring states.
            with T.Kernel(num_seqs * HV * tiles, threads=threads) as (block,):
                tx = T.get_thread_binding()
                iv, iseq, ihv, ih = coordinates(block)
                q_s = T.alloc_shared([K], accum)
                k_s = T.alloc_shared([K], accum)
                d_s = T.alloc_shared([K], accum)
                if state_v_first:
                    # A lane group splits one value row's keys; the rows are the value slice.
                    tile = (
                        iv * BV + tx // lane_group,
                        tx % lane_group,
                        q_s,
                        k_s,
                        d_s,
                        T.alloc_local([key_chunk], accum),
                    )
                else:
                    lane = tx % col_lanes
                    tile = (
                        lane,
                        tx // col_lanes,
                        iv * BV + lane * vector,
                        q_s,
                        k_s,
                        d_s,
                        # One row of partial sums per lane rank; the second product reuses it.
                        T.alloc_shared([row_groups, BV], accum),
                        T.alloc_local([rows_per * vector], accum),
                        T.alloc_local([vector], accum),
                        T.alloc_local([vector], accum),
                    )
                if rollback:
                    # The state starts from the slot of the sequence's last accepted token and
                    # stays in registers across its tokens, each written to the token's slot.
                    load(
                        h0, slots, T.cast(slots[iseq, accepted[iseq] - 1], "int64"), iseq, ihv, tile
                    )
                    first = T.cast(offsets[iseq], "int32") if varlen else 0
                    length = T.cast(offsets[iseq + 1], "int32") - first if varlen else tokens
                    for t in T.serial(drafts):
                        if t < length:
                            # The previous token's lanes have read the rows this one overwrites.
                            T.sync_threads()
                            advance(
                                q,
                                k,
                                v,
                                g,
                                beta,
                                o,
                                ht,
                                a_log,
                                dt_bias,
                                0 if varlen else iseq,
                                first + t,
                                slots,
                                iseq,
                                T.cast(slots[iseq, t], "int64"),
                                ih,
                                ihv,
                                tx,
                                tile,
                            )
                else:
                    # The state loads go out first, so they are in flight while the block forms
                    # its query, key and decay rows.
                    load(h0, slots, None, iseq, ihv, tile)
                    advance(
                        q,
                        k,
                        v,
                        g,
                        beta,
                        o,
                        ht,
                        a_log,
                        dt_bias,
                        0,
                        iseq,
                        slots,
                        iseq,
                        None,
                        ih,
                        ihv,
                        tx,
                        tile,
                    )

        state_shape = [num_seqs, HV, V, K] if state_v_first else [num_seqs, HV, K, V]
        pool_shape = [T.dynamic("pool"), *state_shape[1:]]
        # A gate parameter a build without the raw gate leaves unread is declared one element
        # wide.
        a_log_shape = [HV] if gate_in_kernel else [1]
        dt_bias_shape = [HV * K if has_dt_bias else HV] if gate_in_kernel else [1]
        if rollback:
            # The tokens of every sequence: packed in one row, or `tokens` a row.
            rows = 1 if varlen else num_seqs
            steps = T.dynamic("tokens") if varlen else tokens

            @T.prim_func
            def main(
                q: T.Tensor([rows, steps, H, K], dtype),
                k: T.Tensor([rows, steps, H, K], dtype),
                v: T.Tensor([rows, steps, HV, V], dtype),
                g: T.Tensor([rows, steps, HV, K], dtype),
                beta: T.Tensor([rows, steps, HV], dtype),
                h0: T.Tensor(pool_shape, accum),
                slots: T.Tensor([num_seqs, drafts], "int32"),
                accepted: T.Tensor([num_seqs], "int32"),
                offsets: T.Tensor([num_seqs + 1] if varlen else [1], "int64"),
                a_log: T.Tensor(a_log_shape, "float32"),
                dt_bias: T.Tensor(dt_bias_shape, "float32"),
                o: T.Tensor([rows, steps, HV, V], dtype),
            ):
                compute(q, k, v, g, beta, h0, o, h0, a_log, dt_bias, slots, accepted, offsets)
        elif pooled:

            @T.prim_func
            def main(
                q: T.Tensor([1, num_seqs, H, K], dtype),
                k: T.Tensor([1, num_seqs, H, K], dtype),
                v: T.Tensor([1, num_seqs, HV, V], dtype),
                g: T.Tensor([1, num_seqs, HV, K], dtype),
                beta: T.Tensor([1, num_seqs, HV], dtype),
                h0: T.Tensor(pool_shape, accum),
                slots: T.Tensor([num_seqs], "int32"),
                a_log: T.Tensor(a_log_shape, "float32"),
                dt_bias: T.Tensor(dt_bias_shape, "float32"),
                o: T.Tensor([1, num_seqs, HV, V], dtype),
            ):
                compute(q, k, v, g, beta, h0, o, h0, a_log, dt_bias, slots, None, None)
        else:

            @T.prim_func
            def main(
                q: T.Tensor([1, num_seqs, H, K], dtype),
                k: T.Tensor([1, num_seqs, H, K], dtype),
                v: T.Tensor([1, num_seqs, HV, V], dtype),
                g: T.Tensor([1, num_seqs, HV, K], dtype),
                beta: T.Tensor([1, num_seqs, HV], dtype),
                h0: T.Tensor(state_shape, accum),
                a_log: T.Tensor(a_log_shape, "float32"),
                dt_bias: T.Tensor(dt_bias_shape, "float32"),
                o: T.Tensor([1, num_seqs, HV, V], dtype),
                ht: T.Tensor(state_shape, accum),
            ):
                compute(q, k, v, g, beta, h0, o, ht, a_log, dt_bias, None, None, None)

        return main

    return build()
