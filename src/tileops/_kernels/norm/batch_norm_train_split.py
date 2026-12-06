"""Batch Normalization training forward with a channel across several blocks: sum, merge, then
map.

The kernel takes the ``(N, C, S)`` view of the ``(N, C, *spatial)`` input, with S the
product of the spatial axes. C is the channel count and L = N * S the reduction length of
one channel, whose element *l* sits at ``[l // S, c, l % S]``.
"""

import functools
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.autotune import TUNING_FATAL, candidate_busy_ms
from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import CompiledProgram, Entry
from tileops._kernels.norm._config import (
    VARIANCE_FLOOR,
    make_raw_sums_hold,
    pairwise_sum,
)
from tileops._kernels.norm.batch_norm import (
    _SplitPath,
    _vector_elements,
)
from tileops._kernels.norm.batch_norm_train import (
    _BatchNormFwdTrain,
    _param,
    _past_range,
    rstd_in_unit,
    split_sum,
    unit_of,
)
from tileops._kernels.norm.call_spec import (
    BatchNormCall,
)

__all__ = ["BatchNormFwdTrainSplitKernel"]


def _ratio(num, den):
    """``num / den`` for powers of two in fp32's normal range, exact by their exponents; zero
    below that range."""
    return T.reinterpret(
        T.max(
            T.reinterpret(T.float32(num), "int32") - T.reinterpret(den, "int32") + (127 << 23), 0
        ),
        "float32",
    )


def _vector_stats(held, lead, n: int, unit) -> tuple:
    """The sum of ``held[:n]`` less *lead* in units of ``unit[0]``, and their square sum around
    their mean in units of ``unit[0]^2``, taken less the first element: Samuelson's inequality
    keeps the cancellation within ``n`` units of rounding."""
    first = T.cast(held[0], "float32")
    e = [T.cast(held[i], "float32") * unit[0] - first * unit[0] for i in range(1, n)]
    ways = min(4, len(e))
    chains = [e[c] * e[c] for c in range(ways)]
    for i in range(ways, len(e)):
        chains[i % ways] = chains[i % ways] + e[i] * e[i]
    total = pairwise_sum(e)
    # The sum times the mean, not the sum squared, which can pass fp32's range.
    m2 = pairwise_sum(chains) - total * (total * (1.0 / n))
    return float(n) * (first * unit[0] - lead * unit[0]) + total, m2


class _Offset:
    """``buffer[base:]``."""

    def __init__(self, buffer, base):
        self.buffer, self.base = buffer, base

    def __getitem__(self, i):
        return self.buffer[self.base + i]


@target_cache(maxsize=32)
def _batch_norm_fwd_train_split_kernel(
    N: int,
    C: int,
    S: int,
    dtype: str,
    eps: float,
    momentum: float,
    has_weight: bool,
    has_bias: bool,
    has_stats: bool,
) -> Callable:
    """Return the three-stage training-forward factories for a long channel.

    The grid is over elements, not channels: *splits* blocks sum each channel,
    one block merges the partial sums into a per-channel scale and shift, and a
    flat map applies them. A shape with fewer channels than SMs still fills the
    device.

    Returns:
        A ``(stats, finalize, apply)`` triple of JIT factories.
    """
    accum_dtype = "float32"
    L = N * S

    @tilelang.jit
    def _stats_func(splits: int, threads: int, num_per_thread: int) -> Callable:
        chunk = -(-L // splits)
        # A vector never straddles two batch items, so its address stays affine.
        vector_holds_one_item = S % num_per_thread == 0 and chunk % num_per_thread == 0
        # Whole pieces of an even step count: no bound test, and a thread reads ahead.
        steps = chunk // (threads * num_per_thread)
        whole_steps = (
            vector_holds_one_item and L % chunk == 0 and chunk % (2 * threads * num_per_thread) == 0
        )
        first_thread = sum(
            min(num_per_thread, chunk - step * threads * num_per_thread)
            for step in range(-(-chunk // (threads * num_per_thread)))
        )
        raw_adds = (
            (
                (num_per_thread - 1).bit_length() + -(-chunk // (threads * num_per_thread))
                if vector_holds_one_item
                else first_thread
            )
            + (threads - 1).bit_length()
            + 2
        )

        def vector_sums(vector):
            """The sum of *vector* and of its squares, each pairwise."""
            values = [T.cast(vector[i], accum_dtype) for i in range(num_per_thread)]
            return pairwise_sum(values), pairwise_sum([v * v for v in values])

        @T.macro
        def take_vector(vector, step, ref, total, m2, count, _i, j, unit):
            """Chan's update of thread *j*'s statistics by its *step*-th full vector; ``total`` is
            in units of ``unit[0]``, ``m2`` of ``unit[0]^2``."""
            vector_sum, vector_m2 = _vector_stats(vector, ref[_i, j], num_per_thread, unit)
            seen = T.cast(step * num_per_thread, accum_dtype)
            delta = vector_sum * (1.0 / num_per_thread) - total[_i, j] * T.fast_rcp(
                T.max(seen, 1.0)
            )
            m2[_i, j] += (
                vector_m2 + seen * T.fast_rcp(seen * (1.0 / num_per_thread) + 1.0) * delta * delta
            )
            total[_i, j] += vector_sum
            count[_i, j] += float(num_per_thread)

        @T.macro
        def move_reference(ref, total, count, _i, j, unit):
            """Thread *j*'s reference moved to its running mean, its sum keeping what the move
            leaves."""
            moved = ref[_i, j] + total[_i, j] * T.fast_rcp(T.max(count[_i, j], 1.0)) * unit[1]
            total[_i, j] -= count[_i, j] * (moved * unit[0] - ref[_i, j] * unit[0])
            ref[_i, j] = moved

        @T.prim_func
        def _bn_train_stats(
            x: T.Tensor([N, C, S], dtype),
            partial_lead: T.Tensor([C, splits], accum_dtype),
            partial_sum: T.Tensor([C, splits], accum_dtype),
            partial_m2: T.Tensor([C, splits], accum_dtype),
            partial_unit: T.Tensor([C, splits], accum_dtype),
        ):
            with T.Kernel(C * splits, threads=threads) as bx:
                bc = bx // splits
                start = (bx % splits) * chunk
                # The last vector step can run past this block's chunk into the next one's.
                end = T.min(start + chunk, L)
                # Raw sums, kept where `make_raw_sums_hold` holds; the block shares one verdict.
                raw_sum = T.alloc_fragment([1, threads], accum_dtype)
                raw_sq = T.alloc_fragment([1, threads], accum_dtype)
                raw = T.alloc_fragment([2, threads], accum_dtype)
                raw_total = T.alloc_fragment([2], accum_dtype)
                T.clear(raw_sum)
                T.clear(raw_sq)
                if whole_steps:
                    ahead = T.alloc_local([2 * num_per_thread], dtype)
                    for _i, j in T.Parallel(1, threads):
                        for i in T.vectorized(num_per_thread):
                            ahead[i] = x[
                                (start + j * num_per_thread) // S,
                                bc,
                                (start + j * num_per_thread) % S + i,
                            ]
                        for pair in T.serial(steps // 2):
                            for u in T.unroll(2):
                                step = pair * 2 + u
                                head = start + (T.min(step + 1, steps - 1) * threads + j) * (
                                    num_per_thread
                                )
                                for i in T.vectorized(num_per_thread):
                                    ahead[(1 - u) * num_per_thread + i] = x[
                                        head // S, bc, head % S + i
                                    ]
                                raw_sum[_i, j] += vector_sums(_Offset(ahead, u * num_per_thread))[0]
                                raw_sq[_i, j] += vector_sums(_Offset(ahead, u * num_per_thread))[1]
                vector = T.alloc_local([num_per_thread], dtype)
                for _i, j in T.Parallel(1, threads):
                    for step in T.serial(
                        0 if whole_steps else T.ceildiv(chunk, threads * num_per_thread)
                    ):
                        head = start + (step * threads + j) * num_per_thread
                        if head + num_per_thread <= end and vector_holds_one_item:
                            for i in T.vectorized(num_per_thread):
                                vector[i] = x[head // S, bc, head % S + i]
                            raw_sum[_i, j] += vector_sums(vector)[0]
                            raw_sq[_i, j] += vector_sums(vector)[1]
                        else:
                            for i in T.serial(num_per_thread):
                                if head + i < end:
                                    raw_sum[_i, j] += T.cast(
                                        x[(head + i) // S, bc, (head + i) % S], accum_dtype
                                    )
                                    raw_sq[_i, j] += T.cast(
                                        x[(head + i) // S, bc, (head + i) % S], accum_dtype
                                    ) * T.cast(x[(head + i) // S, bc, (head + i) % S], accum_dtype)
                for r, j in T.Parallel(2, threads):
                    raw[r, j] = T.if_then_else(r == 0, raw_sum[0, j], raw_sq[0, j])
                T.reduce_sum(raw, raw_total, dim=1)
                held_inverse = 1.0 / T.cast(end - start, accum_dtype)
                raw_mean = raw_total[0] * held_inverse
                raw_square = raw_total[1] * held_inverse
                raw_var = raw_square - raw_mean * raw_mean
                # A NaN fails every comparison, so a sum past fp32's range takes the shifted rule.
                # A shifted piece writes its sums in a power-of-two unit, its square sum negated.
                if make_raw_sums_hold(dtype, raw_adds)(raw_square, raw_var):
                    if T.get_thread_binding() == 0:
                        partial_lead[bc, bx % splits] = raw_mean
                        partial_sum[bc, bx % splits] = (
                            raw_total[0] - T.cast(end - start, accum_dtype) * raw_mean
                        )
                        partial_m2[bc, bx % splits] = T.cast(end - start, accum_dtype) * raw_var
                else:
                    # The piece's first element.
                    lead = T.alloc_local([1], accum_dtype)
                    first = T.min(start, L - 1)
                    lead[0] = T.cast(x[first // S, bc, first % S], accum_dtype)
                    # Each thread's Welford/Chan statistics less a reference that moves to its
                    # running mean after every step. A fixed reduction tree: the running statistics
                    # must not depend on a merge order.
                    count = T.alloc_fragment([1, threads], accum_dtype)
                    ref = T.alloc_fragment([1, threads], accum_dtype)
                    total = T.alloc_fragment([1, threads], accum_dtype)
                    m2 = T.alloc_fragment([1, threads], accum_dtype)
                    T.clear(count)
                    T.clear(total)
                    T.clear(m2)
                    unit = T.alloc_local([2], accum_dtype)
                    unit_of(raw_square, unit)
                    for _i, j in T.Parallel(1, threads):
                        ref[_i, j] = lead[0]
                    # Raw sums past fp32's range pick no unit; 2^-80 keeps every scaled square
                    # normal and in range, as an element below 2^128 with a square sum past it has a
                    # spread of 2^26 or more.
                    if _past_range(raw_square):
                        unit[0] = T.float32(2.0**-80)
                        unit[1] = T.float32(2.0**80)
                    if whole_steps:
                        held = T.alloc_local([2 * num_per_thread], dtype)
                        for _i, j in T.Parallel(1, threads):
                            for i in T.vectorized(num_per_thread):
                                held[i] = x[
                                    (start + j * num_per_thread) // S,
                                    bc,
                                    (start + j * num_per_thread) % S + i,
                                ]
                            for pair in T.serial(steps // 2):
                                for u in T.unroll(2):
                                    step = pair * 2 + u
                                    ahead = start + (T.min(step + 1, steps - 1) * threads + j) * (
                                        num_per_thread
                                    )
                                    for i in T.vectorized(num_per_thread):
                                        held[(1 - u) * num_per_thread + i] = x[
                                            ahead // S, bc, ahead % S + i
                                        ]
                                    take_vector(
                                        _Offset(held, u * num_per_thread),
                                        step,
                                        ref,
                                        total,
                                        m2,
                                        count,
                                        _i,
                                        j,
                                        unit,
                                    )
                                    move_reference(ref, total, count, _i, j, unit)
                    else:
                        held = T.alloc_local([num_per_thread], dtype)
                        for _i, j in T.Parallel(1, threads):
                            for step in T.serial(T.ceildiv(chunk, threads * num_per_thread)):
                                head = start + (step * threads + j) * num_per_thread
                                # The chunk bound is tested once a vector, so the vector loads in
                                # one access.
                                if head + num_per_thread <= end and vector_holds_one_item:
                                    for i in T.vectorized(num_per_thread):
                                        held[i] = x[head // S, bc, head % S + i]
                                    take_vector(held, step, ref, total, m2, count, _i, j, unit)
                                else:
                                    for i in T.serial(num_per_thread):
                                        l = head + i
                                        if l < end:
                                            v = (
                                                T.cast(x[l // S, bc, l % S], accum_dtype) * unit[0]
                                                - ref[_i, j] * unit[0]
                                            )
                                            delta = v - T.if_then_else(
                                                count[_i, j] > 0,
                                                total[_i, j] / count[_i, j],
                                                0.0,
                                            )
                                            m2[_i, j] += (
                                                count[_i, j] / (count[_i, j] + 1.0) * delta * delta
                                            )
                                            total[_i, j] += v
                                            count[_i, j] += 1.0
                                move_reference(ref, total, count, _i, j, unit)
                    # The threads' merge, less a reference near the block's mean.
                    merged = T.alloc_fragment([1, threads], accum_dtype)
                    block = T.alloc_fragment([1], accum_dtype)
                    inverse_held = 1.0 / T.cast(end - start, accum_dtype)
                    for _i, j in T.Parallel(1, threads):
                        merged[_i, j] = total[_i, j] + count[_i, j] * (
                            ref[_i, j] * unit[0] - lead[0] * unit[0]
                        )
                    T.reduce_sum(merged, block, dim=1)
                    reference = lead[0] + block[0] * inverse_held * unit[1]
                    pairs = T.alloc_fragment([2, threads], accum_dtype)
                    sums = T.alloc_fragment([2], accum_dtype)
                    for r, j in T.Parallel(2, threads):
                        pairs[r, j] = T.if_then_else(
                            r == 0,
                            total[0, j] + count[0, j] * (ref[0, j] * unit[0] - reference * unit[0]),
                            m2[0, j]
                            + T.if_then_else(
                                count[0, j] > 0,
                                (
                                    total[0, j]
                                    + count[0, j] * (ref[0, j] * unit[0] - reference * unit[0])
                                )
                                * (
                                    (
                                        total[0, j]
                                        + count[0, j] * (ref[0, j] * unit[0] - reference * unit[0])
                                    )
                                    / count[0, j]
                                ),
                                0.0,
                            ),
                        )
                    T.reduce_sum(pairs, sums, dim=1)
                    if T.get_thread_binding() == 0:
                        partial_lead[bc, bx % splits] = reference
                        partial_sum[bc, bx % splits] = sums[0]
                        # Negated, so the sign bit marks a piece in a unit, even at zero.
                        partial_m2[bc, bx % splits] = -T.max(
                            sums[1] - sums[0] * (sums[0] * inverse_held), 0.0
                        )
                        partial_unit[bc, bx % splits] = unit[1]

        return _bn_train_stats

    @tilelang.jit
    def _finalize_func(splits: int, threads: int) -> Callable:
        chunk = -(-L // splits)

        @T.macro
        def chan_merge(total, lead, piece_lead, piece, apart, piece_sum, piece_m2):
            """Chan's update of ``total`` (count, sum less ``lead[0]``, square sum) by a piece of
            *piece* elements led by *piece_lead*, *apart* from ``lead[0]``, summing *piece_sum*
            less its lead and *piece_m2* about its mean; the lead moves to the piece's where that
            lies nearer the merged mean."""
            # By reciprocals: a divide's slow path sits on the block's serial path.
            grown = total[0] + piece
            inverse_grown = T.fast_rcp(grown)
            delta = (apart + piece_sum * T.fast_rcp(piece)) - total[1] * T.fast_rcp(
                T.max(total[0], 1.0)
            )
            total[2] += piece_m2 + total[0] * piece * inverse_grown * delta * delta
            merged = total[1] + piece_sum + piece * apart
            if T.abs(merged * inverse_grown - apart) < T.abs(merged * inverse_grown):
                total[1] = merged - grown * apart
                lead[0] = piece_lead
            else:
                total[1] = merged
            total[0] = grown

        @T.prim_func
        def _bn_train_finalize(
            partial_lead: T.Tensor([C, splits], accum_dtype),
            partial_sum: T.Tensor([C, splits], accum_dtype),
            partial_m2: T.Tensor([C, splits], accum_dtype),
            partial_unit: T.Tensor([C, splits], accum_dtype),
            weight: T.Tensor([C], accum_dtype),
            bias: T.Tensor([C], accum_dtype),
            running_mean: T.Tensor([C], accum_dtype),
            running_var: T.Tensor([C], accum_dtype),
            mean_out: T.Tensor([C], accum_dtype),
            rstd_out: T.Tensor([C], accum_dtype),
            coef_out: T.Tensor([C, 4], accum_dtype),
        ):
            with T.Kernel(1, threads=threads) as _:
                tx = T.get_thread_binding()
                for step in T.serial(T.ceildiv(C, threads)):
                    bc = step * threads + tx
                    if bc < C:
                        # Chan's merge of the pieces, keeping whichever reference lies nearer the
                        # merged mean.
                        lead = T.alloc_local([1], accum_dtype)
                        total = T.alloc_local([3], accum_dtype)
                        params = T.alloc_local([4], accum_dtype)
                        params[0] = _param(weight, bc, has_weight, 1.0)
                        params[1] = _param(bias, bc, has_bias, 0.0)
                        if has_stats:
                            params[2] = running_mean[bc]
                            params[3] = running_var[bc]
                        signs = T.alloc_local([1], "int32")
                        lead[0] = partial_lead[bc, 0]
                        signs[0] = 0
                        total[0] = T.cast(0, accum_dtype)
                        total[1] = T.cast(0, accum_dtype)
                        total[2] = T.cast(0, accum_dtype)
                        for k in T.serial(splits):
                            piece = T.cast(T.max(T.min(chunk, L - k * chunk), 0), accum_dtype)
                            if piece > 0:
                                signs[0] = T.bitwise_or(
                                    signs[0], T.reinterpret(partial_m2[bc, k], "int32")
                                )
                                apart = partial_lead[bc, k] - lead[0]
                                chan_merge(
                                    total,
                                    lead,
                                    partial_lead[bc, k],
                                    piece,
                                    apart,
                                    partial_sum[bc, k],
                                    partial_m2[bc, k],
                                )
                        n = T.cast(L, accum_dtype)
                        total[1] = total[1] * (1.0 / L)
                        # (variance in a power-of-two unit, rstd, the unit's reciprocal).
                        stat = T.alloc_local([3], accum_dtype)
                        stat[0] = total[2] * (1.0 / L)
                        stat[1] = T.rsqrt(stat[0] + T.cast(eps, accum_dtype))
                        stat[2] = T.cast(1.0, accum_dtype)
                        # A piece in a unit, or a variance or mean out of range: merge again in the
                        # coarsest unit among the pieces.
                        if T.Or(
                            signs[0] < 0,
                            T.Or(
                                T.Or(stat[0] < VARIANCE_FLOOR, _past_range(stat[0])),
                                _past_range(total[1]),
                            ),
                        ):
                            unit = T.alloc_local([2], accum_dtype)
                            own = T.alloc_local([2], accum_dtype)
                            lead[0] = partial_lead[bc, 0]
                            unit[1] = T.cast(0, accum_dtype)
                            total[0] = T.cast(0, accum_dtype)
                            total[1] = T.cast(0, accum_dtype)
                            total[2] = T.cast(0, accum_dtype)
                            for k in T.serial(splits):
                                piece = T.cast(T.max(T.min(chunk, L - k * chunk), 0), accum_dtype)
                                if piece > 0:
                                    in_unit = T.reinterpret(partial_m2[bc, k], "int32") < 0
                                    if T.Not(in_unit):
                                        unit_of(
                                            (
                                                partial_lead[bc, k]
                                                + partial_sum[bc, k] * T.fast_rcp(piece)
                                            )
                                            * (
                                                partial_lead[bc, k]
                                                + partial_sum[bc, k] * T.fast_rcp(piece)
                                            )
                                            + partial_m2[bc, k] * T.fast_rcp(piece),
                                            own,
                                        )
                                    else:
                                        own[0] = _ratio(1.0, partial_unit[bc, k])
                                        own[1] = partial_unit[bc, k]
                                    piece_unit = T.if_then_else(in_unit, 1.0, own[0])
                                    coarser = T.max(unit[1], own[1])
                                    total[1] = total[1] * _ratio(unit[1], coarser)
                                    total[2] = (
                                        total[2]
                                        * _ratio(unit[1], coarser)
                                        * _ratio(unit[1], coarser)
                                    )
                                    unit[1] = coarser
                                    unit[0] = _ratio(1.0, coarser)
                                    scale = _ratio(own[1], coarser)
                                    piece_sum = partial_sum[bc, k] * piece_unit * scale
                                    # Scaled before the difference, which can pass fp32's range.
                                    apart = partial_lead[bc, k] * unit[0] - lead[0] * unit[0]
                                    chan_merge(
                                        total,
                                        lead,
                                        partial_lead[bc, k],
                                        piece,
                                        apart,
                                        piece_sum,
                                        T.abs(partial_m2[bc, k])
                                        * (piece_unit * scale)
                                        * (piece_unit * scale),
                                    )
                            total[1] = total[1] * (1.0 / L) * unit[1]
                            stat[0] = total[2] * (1.0 / L)
                            stat[1] = rstd_in_unit(stat[0], unit, eps)
                            stat[2] = unit[1]
                        rstd_val = stat[1]
                        mean_out[bc] = lead[0] + total[1]
                        rstd_out[bc] = rstd_val
                        # Folded here, the map pass reads three numbers per channel.
                        centre = T.alloc_local([2], accum_dtype)
                        split_sum(lead[0], total[1], centre)
                        scale_val = params[0] * rstd_val
                        coef_out[bc, 0] = centre[0]
                        coef_out[bc, 1] = scale_val
                        coef_out[bc, 2] = params[1] - centre[1] * scale_val
                        # running_var follows PyTorch convention: updated with
                        # unbiased variance (Bessel's correction), in the unit until the
                        # momentum has weighted it.
                        mom = T.cast(momentum, accum_dtype)
                        one = T.cast(1.0, accum_dtype)
                        if has_stats:
                            running_mean[bc] = (one - mom) * params[2] + mom * (lead[0] + total[1])
                            running_var[bc] = (one - mom) * params[3] + mom * (
                                stat[0] * n / (n - one)
                            ) * stat[2] * stat[2]

        return _bn_train_finalize

    @tilelang.jit(out_idx=[-1])
    def _apply_func(blocks: int, threads: int, num_per_thread: int) -> Callable:
        vector_holds_one_channel = S % num_per_thread == 0
        span = threads * num_per_thread
        total = C * L

        @T.prim_func
        def _bn_train_apply(
            x_ncs: T.Tensor([N, C, S], dtype),
            coef: T.Tensor([C, 4], accum_dtype),
            y_ncs: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(blocks, threads=threads) as bx:
                # T.reshape's size check multiplies in int32 and overflows on large tensors.
                x = T.Tensor([total], dtype, x_ncs.data)
                y = T.Tensor([total], dtype, y_ncs.data)
                tx = T.get_thread_binding()
                v = T.alloc_local([num_per_thread], dtype)
                o = T.alloc_local([num_per_thread], dtype)
                held = T.alloc_local([4], accum_dtype)
                base = bx * span + tx * num_per_thread
                if base + num_per_thread <= total:
                    for i in T.vectorized(num_per_thread):
                        v[i] = x[base + i]
                    if vector_holds_one_channel:
                        ch = (base // S) % C
                        for k in T.vectorized(4):
                            held[k] = coef[ch, k]
                        for i in T.serial(num_per_thread):
                            o[i] = T.cast(
                                (T.cast(v[i], accum_dtype) - held[0]) * held[1] + held[2], dtype
                            )
                    else:
                        for i in T.serial(num_per_thread):
                            ch = ((base + i) // S) % C
                            o[i] = T.cast(
                                (T.cast(v[i], accum_dtype) - coef[ch, 0]) * coef[ch, 1]
                                + coef[ch, 2],
                                dtype,
                            )
                    for i in T.vectorized(num_per_thread):
                        y[base + i] = o[i]
                else:
                    for i in T.serial(num_per_thread):
                        if base + i < total:
                            ch = ((base + i) // S) % C
                            y[base + i] = T.cast(
                                (T.cast(x[base + i], accum_dtype) - coef[ch, 0]) * coef[ch, 1]
                                + coef[ch, 2],
                                dtype,
                            )

        return _bn_train_apply

    return _stats_func, _finalize_func, _apply_func


class BatchNormFwdTrainSplitKernel(_SplitPath, _BatchNormFwdTrain):
    """Training forward with a channel across several blocks: sum, merge, then map.

    Serves a channel one block does not hold and that is long enough, among few enough
    channels, to cut across blocks.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: Input/output data type.
        eps: Numerical stability constant.
        momentum: Running-stat update momentum.
        splits: Untuned pieces a channel is cut into.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    _holders = ("split",)

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._train_entry(call, cls._split_seed(call))

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype,
        eps: float,
        momentum: float,
        splits: int,
        presence: tuple[bool, bool, bool] = (True, True, True),
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.N = N
        self.C = C
        self.S = S
        self.L = N * S
        self.splits = splits
        self.dtype = dtype
        self.stages = _batch_norm_fwd_train_split_kernel(
            N, C, S, self.dtype_str, eps, momentum, *presence
        )
        self.init_config()

    @property
    def autotune_configs(self) -> list[dict]:
        # Powers of two either side of the seed, and the seed itself, so tuning that
        # builds no candidate has nothing to fall back to and raises.
        # How far either side of the seed the split count is offered to the tuner.
        search_reach = 4
        # Powers of two only: T.reduce_sum lowers to an XOR butterfly.
        sum_threads = (128, 256, 512, 1024)
        widest = min(self.L, self.splits * search_reach)
        counts = {1 << k for k in range(widest.bit_length())} | {self.splits}
        return [
            {"splits": splits, "threads": threads}
            for splits in sorted(c for c in counts if c <= self.L)
            for threads in sum_threads
        ]

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Read sum, merge and map together per ``(splits, threads)`` and keep the fastest.

        The three launches share the pair, so they are read as one call, by the tuner's
        device-busy reading over *warmup* and then *rep* calls. Runs on tensors of its own
        and settles ``config`` before returning.
        """
        device = torch.cuda.current_device()
        # A caller's next random number must not depend on whether its kernel
        # was tuned.
        seed = torch.Generator(device=device)
        seed.manual_seed(0)
        x = torch.randn(self.N, self.C, self.S, device=device, dtype=self.dtype, generator=seed)
        weight = torch.ones(self.C, device=device, dtype=torch.float32)
        bias = torch.zeros(self.C, device=device, dtype=torch.float32)
        stat = functools.partial(torch.empty, self.C, device=device, dtype=torch.float32)
        timed: list[tuple[float, int, int]] = []
        refused: list[str] = []
        args: tuple = ()
        try:
            for candidate in self.tuning_candidates(self.autotune_configs):
                splits, threads = candidate["splits"], candidate["threads"]
                args = (x, weight, bias, stat(), stat(), stat(), stat())
                try:
                    run = self._launch_of(splits, threads)
                    elapsed = candidate_busy_ms(lambda run=run, args=args: run(*args), warmup, rep)
                except TUNING_FATAL:
                    raise
                except Exception as exc:  # a pair this shape's layout refuses
                    refused.append(f"splits={splits} threads={threads}: {exc}")
                    continue
                timed.append((elapsed, splits, threads))
        finally:
            # The argument tuple holds the input and the last candidate's
            # scratch, so it goes too or the cache reclaims neither.
            del args, x, weight, bias
            torch.cuda.empty_cache()
        if not timed:
            raise RuntimeError(
                f"{type(self).__name__} tuning built no candidate for "
                f"C={self.C} L={self.L}: " + "; ".join(refused)
            )
        # A tie inside the guard band breaks by distance from the seed, then
        # the narrower block, then the smaller count: a total order, so a seed
        # equidistant from two counts still resolves the same way.
        # Relative spread within which two timings tie.
        tie_band = 0.02
        floor = min(timed)[0]
        best = min(
            (c for c in timed if c[0] <= floor * (1.0 + tie_band)),
            key=lambda c: (abs(c[1] - self.splits), c[2], c[1]),
        )
        self._publish_tuned({"splits": best[1], "threads": best[2]})

    def _launch_of(self, splits: int, threads: int) -> Callable:
        """Sum, merge, then map -- three launches over an element-wide grid, run on
        ``(x, weight, bias, running_mean, running_var, mean_out, rstd_out)``."""
        stats, finalize, apply_ = self.stages
        num_per_thread = _vector_elements(self.dtype)
        span = threads * num_per_thread
        blocks = (self.C * self.L + span - 1) // span
        # Two vectors a step, at twice the map's threads: the Chan update is paid once for both.
        stats = CompiledProgram(stats(splits, min(2 * threads, 1024), 2 * num_per_thread))
        finalize = CompiledProgram(finalize(splits, min(256, self.C)))
        apply_ = CompiledProgram(apply_(blocks, threads, num_per_thread))
        C = self.C

        def launch(x, weight, bias, running_mean, running_var, mean_out, rstd_out):
            empty = functools.partial(torch.empty, device=x.device, dtype=torch.float32)
            partial_lead = empty((C, splits))
            partial_sum = empty((C, splits))
            partial_m2 = empty((C, splits))
            partial_unit = empty((C, splits))
            stats(x, partial_lead, partial_sum, partial_m2, partial_unit)
            # Three numbers a channel, padded to four so the map reads them in one vector.
            coef = empty((C, 4))
            finalize(
                partial_lead,
                partial_sum,
                partial_m2,
                partial_unit,
                weight,
                bias,
                running_mean,
                running_var,
                mean_out,
                rstd_out,
                coef,
            )
            return apply_(x, coef)

        return launch

    def _compile(self, cfg: dict) -> Callable:
        """What one launch under *cfg* runs; see :meth:`_launch_of`."""
        return self._launch_of(cfg["splits"], cfg["threads"])
