"""Batch Normalization training forward with one channel per block, held in the block's
registers.

The kernel takes the ``(N, C, S)`` view of the ``(N, C, *spatial)`` input, with S the
product of the spatial axes. C is the channel count and L = N * S the reduction length of
one channel, whose element *l* sits at ``[l // S, c, l % S]``.
"""

import operator
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import WARP_LANES
from tileops._kernels.kernel_base import Entry
from tileops._kernels.norm._config import (
    fold_chains,
    make_raw_sums_hold,
    pairwise_sum,
)
from tileops._kernels.norm.batch_norm_train import (
    _BatchNormFwdTrain,
    _param,
    _past_range,
    rstd_in_unit,
    split_sum,
    unit_of,
    unit_of_spread,
)
from tileops._kernels.norm.call_spec import (
    BatchNormCall,
)
from tileops._kernels.warp_reduce import warp_reduce

__all__ = ["BatchNormFwdTrainWideKernel"]


@target_cache(maxsize=32)
def _batch_norm_fwd_train_wide_kernel(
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
    """Return the JIT-compiled training-forward factory for a channel held in one block's
    registers: one read and one write of the tensor.

    The block sums the raw elements and their squares and keeps those statistics where
    `make_raw_sums_hold` holds; otherwise it merges per-thread sums less each group's first by
    Chan's update. Both orders are fixed, so the running statistics are the same on every run.
    ``num_per_thread`` divides *S*, so a thread's vector never straddles two batch items, and
    ``threads`` is a multiple of the warp width.
    """
    accum_dtype = "float32"
    L = N * S
    lanes = WARP_LANES
    group = BatchNormFwdTrainWideKernel.GROUP_ELEMENTS
    # Independent add chains a thread keeps for each sum, so its adds overlap.
    chains = 4
    # A thread's partial sums: its chains for the sum, then its chains for the square sum.
    sums = 2 * chains

    @tilelang.jit(out_idx=[-1], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _bn_fwd_train_wide_func(threads: int, num_per_thread: int) -> Callable:
        steps = (L + threads * num_per_thread - 1) // (threads * num_per_thread)
        exact = steps * threads * num_per_thread == L
        held_n = steps * num_per_thread
        n_warps = max(threads // lanes, 1)
        # One XOR step per bit of the lane index.
        butterfly_depth = lanes.bit_length() - 1
        full_steps, extra = divmod(L // num_per_thread, threads)

        def held_by(first, size):
            """Elements threads ``first`` to ``first + size - 1`` hold."""
            return num_per_thread * (full_steps * size + T.max(T.min(extra - first, size), 0))

        def warp_count(w: int) -> int:
            """Elements warp *w* holds."""
            return num_per_thread * (full_steps * lanes + max(min(extra - w * lanes, lanes), 0))

        # Steps a group of at most `group` of a thread's elements spans.
        group_steps = max(1, group // num_per_thread)
        groups = -(-steps // group_steps)

        def by_thread(value):
            """``value(steps)`` for this thread: a select between the counts below and past
            `extra`."""
            if not extra:
                return value(full_steps)
            return T.if_then_else(
                T.get_thread_binding() < extra, value(full_steps + 1), value(full_steps)
            )

        def held_before(g, steps):
            """Elements before group *g* a thread holding *steps* vectors holds, in fp32."""
            return T.cast(num_per_thread * T.min(steps, g * group_steps), accum_dtype)

        def inverse_of(count):
            """1 / *count*, zero for none."""
            return T.if_then_else(count > 0, 1.0 / T.max(count, 1.0), 0.0)

        def group_count(g, steps):
            """Elements of group *g* a thread holding *steps* vectors holds, in fp32."""
            return held_before(g + 1, steps) - held_before(g, steps)

        def group_inverse(g):
            """1 / the elements of group *g* this thread holds, zero for none."""
            return by_thread(lambda v: inverse_of(group_count(g, v)))

        @T.macro
        def merge_group(total, part, group_ref, g, unit):
            """Chan's update of ``total`` (sum less the reference ``total[2]``, square sum), in
            units of ``unit[0]``, by group *g*; the reference then moves to the merged mean."""
            # Constants a thread selects, where a divide would sit on its path.
            count = by_thread(lambda v: group_count(g, v))
            seen = by_thread(lambda v: held_before(g + 1, v))
            inverse_seen = by_thread(lambda v: inverse_of(held_before(g + 1, v)))
            inverse_before = by_thread(lambda v: inverse_of(held_before(g, v)))
            weight = by_thread(
                lambda v: held_before(g, v) * group_count(g, v) * inverse_of(held_before(g + 1, v))
            )
            # Scaled before the difference, which can pass fp32's range.
            apart = group_ref[g] * unit[0] - total[2] * unit[0]
            group_sum = fold_chains(part, g * sums, chains)
            group_m2 = fold_chains(part, g * sums + chains, chains) - (
                group_sum * (group_sum * group_inverse(g))
            )
            delta = apart + group_sum * group_inverse(g) - total[0] * inverse_before
            if count > 0:
                total[1] = total[1] + group_m2 + weight * delta * delta
                merged = total[0] + group_sum + count * apart
                moved = total[2] + merged * inverse_seen * unit[1]
                total[0] = merged - seen * (moved * unit[0] - total[2] * unit[0])
                total[2] = moved

        # Warps past which lanes merge them by shuffles.
        lanes_merge = 8
        warp_depth = (n_warps - 1).bit_length()

        def warp_terms(slots, unit):
            """The warps' shares times their means less warp 0's, and times their mean squares
            about it."""
            terms = [
                (
                    warp_count(w),
                    (slots[0, w] * unit[0] - slots[0, 0] * unit[0])
                    + (slots[1, w] - slots[1, 0]) * unit[0],
                    w,
                )
                for w in range(n_warps)
                if warp_count(w)
            ]
            return (
                pairwise_sum([(n / L) * b for n, b, _ in terms]),
                pairwise_sum([(n / L) * slots[2, w] + (n / L) * b * b for n, b, w in terms]),
            )

        def raw_sums(slots, j):
            """The warps' sums of row *j* of *slots*, pairwise."""
            return pairwise_sum([slots[j, w] for w in range(n_warps) if warp_count(w)])

        # A chain's adds, then the pairwise fold of the chains, before the warp and the block.
        raw_adds = (
            -(-held_n // chains)
            + (chains - 1).bit_length()
            + butterfly_depth
            + max(warp_depth, 1)
            + 1
        )

        @T.macro
        def write_output(held, y, bc, tx, scale_val, shift_val, centre):
            for k in T.unroll(steps):
                head = (k * threads + tx) * num_per_thread
                if exact or head < L:
                    out = T.alloc_local([num_per_thread], dtype)
                    for i in T.unroll(num_per_thread):
                        if centre is None:
                            out[i] = T.cast(
                                T.cast(held[k * num_per_thread + i], accum_dtype) * scale_val
                                + shift_val,
                                dtype,
                            )
                        else:
                            out[i] = T.cast(
                                (T.cast(held[k * num_per_thread + i], accum_dtype) - centre)
                                * scale_val
                                + shift_val,
                                dtype,
                            )
                    for i in T.vectorized(num_per_thread):
                        y[head // S, bc, head % S + i] = out[i]

        @T.macro
        def finish(params, result, held, y, bc, tx, centre, outs, unit):
            """Write the channel's statistics from ``result`` (mean, variance, centre, the mean's
            low part, the variance in ``unit``) and the output, centred on ``centre`` unless
            ``None``."""
            if unit is None:
                rstd_val = T.rsqrt(result[1] + T.cast(eps, accum_dtype))
            else:
                rstd_val = rstd_in_unit(result[4], unit, eps)
            scale_val = params[0] * rstd_val
            shift_val = params[1] - result[3] * scale_val
            one = T.cast(1.0, accum_dtype)
            mom = T.cast(momentum, accum_dtype)
            # One writer per block: this running-stat RMW races if every thread runs it.
            if tx == 0:
                outs[0][bc] = result[0]
                outs[1][bc] = rstd_val
                if has_stats:
                    outs[2][bc] = (one - mom) * params[2] + mom * result[0]
                    # running_var takes the unbiased variance, as PyTorch does.
                    if unit is None:
                        outs[3][bc] = (one - mom) * params[3] + mom * (result[1] * (L / (L - 1.0)))
                    else:
                        outs[3][bc] = (one - mom) * params[3] + mom * (
                            result[4] * (L / (L - 1.0))
                        ) * unit[1] * unit[1]
            write_output(held, y, bc, tx, scale_val, shift_val, centre)

        def warp_inverse(w):
            """1 / the elements warp *w* holds, zero for none: a select over constants."""
            inverse = T.float32(0)
            for v in range(n_warps):
                if warp_count(v):
                    inverse = T.if_then_else(w == v, T.float32(1.0 / warp_count(v)), inverse)
            return inverse

        @T.prim_func
        def _bn_fwd_train_wide(
            x: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], accum_dtype),
            bias: T.Tensor([C], accum_dtype),
            running_mean: T.Tensor([C], accum_dtype),
            running_var: T.Tensor([C], accum_dtype),
            mean_out: T.Tensor([C], accum_dtype),
            rstd_out: T.Tensor([C], accum_dtype),
            y: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(C, threads=threads) as bc:
                tx = T.get_thread_binding()
                # Read before the sums so the latency overlaps the element loads.
                params = T.alloc_local([4], accum_dtype)
                params[0] = _param(weight, bc, has_weight, 1.0)
                params[1] = _param(bias, bc, has_bias, 0.0)
                if has_stats:
                    params[2] = running_mean[bc]
                    params[3] = running_var[bc]
                held = T.alloc_local([held_n], dtype)
                part = T.alloc_local([sums * groups], accum_dtype)
                group_ref = T.alloc_local([groups], accum_dtype)
                stats = T.alloc_local([2], accum_dtype)
                # One allocation for both exchanges, so neither waits on the other's reads.
                slots = T.alloc_shared([5, n_warps], accum_dtype)

                for k in T.unroll(steps):
                    head = (k * threads + tx) * num_per_thread
                    if exact or head < L:
                        for i in T.vectorized(num_per_thread):
                            held[k * num_per_thread + i] = x[head // S, bc, head % S + i]
                    else:
                        for i in T.vectorized(num_per_thread):
                            held[k * num_per_thread + i] = T.cast(0, dtype)
                count = num_per_thread * full_steps + T.if_then_else(tx < extra, num_per_thread, 0)
                inverse = T.if_then_else(
                    tx < extra,
                    1.0 / (num_per_thread * (full_steps + 1)),
                    (1.0 / (num_per_thread * full_steps)) if full_steps else 0.0,
                )

                # Raw sums, kept where `make_raw_sums_hold` holds; the block shares one verdict.
                raw = T.alloc_local([sums], accum_dtype)
                for j in T.unroll(sums):
                    raw[j] = T.cast(0, accum_dtype)
                for k in T.unroll(steps):
                    head = (k * threads + tx) * num_per_thread
                    if exact or head < L:
                        for i in T.unroll(num_per_thread):
                            raw[(k * num_per_thread + i) % chains] += T.cast(
                                held[k * num_per_thread + i], accum_dtype
                            )
                            raw[chains + (k * num_per_thread + i) % chains] += T.cast(
                                held[k * num_per_thread + i], accum_dtype
                            ) * T.cast(held[k * num_per_thread + i], accum_dtype)
                stats[0] = fold_chains(raw, 0, chains)
                stats[1] = fold_chains(raw, chains, chains)
                warp_reduce(stats, operator.add, 2)
                if tx % lanes == 0:
                    slots[3, tx // lanes] = stats[0]
                    slots[4, tx // lanes] = stats[1]
                T.sync_threads()
                if n_warps > lanes_merge:
                    lane = tx % (1 << warp_depth)
                    for j in T.unroll(2):
                        stats[j] = T.if_then_else(
                            lane < n_warps, slots[3 + j, T.min(lane, n_warps - 1)], 0.0
                        )
                    warp_reduce(stats, operator.add, 2, lanes=1 << warp_depth)
                else:
                    stats[0] = raw_sums(slots, 3)
                    stats[1] = raw_sums(slots, 4)
                outs = (mean_out, rstd_out, running_mean, running_var)
                # (mean, variance, centre, the mean's low part, the shifted rule's variance in its
                # unit).
                result = T.alloc_local([5], accum_dtype)
                result[0] = stats[0] * (1.0 / L)
                result[1] = stats[1] * (1.0 / L) - result[0] * result[0]
                result[3] = result[0]
                raw_holds = T.alloc_local([1], "int32")
                # A NaN fails every comparison, so a sum past fp32's range takes the shifted rule.
                raw_holds[0] = T.if_then_else(
                    make_raw_sums_hold(dtype, raw_adds)(stats[1] * (1.0 / L), result[1]), 1, 0
                )
                if raw_holds[0] == 1:
                    finish(params, result, held, y, bc, tx, None, outs, None)
                else:
                    # Groups of at most `group` elements less their first: Samuelson's inequality
                    # keeps a group's mean square less its squared mean within its count in units
                    # of rounding. The differences are in a power-of-two unit the mean square picks.
                    unit = T.alloc_local([2], accum_dtype)
                    unit_of(result[1] + result[0] * result[0], unit)
                    # Raw sums past fp32's range: the largest magnitude picks the unit.
                    if _past_range(result[1] + result[0] * result[0]):
                        far = T.alloc_local([1], accum_dtype)
                        far[0] = T.cast(0, accum_dtype)
                        for k in T.unroll(held_n):
                            far[0] = T.max(far[0], T.abs(T.cast(held[k], accum_dtype)))
                        warp_reduce(far, T.max)
                        if tx % lanes == 0:
                            slots[0, tx // lanes] = far[0]
                        T.sync_threads()
                        for w in T.unroll(n_warps):
                            far[0] = T.max(far[0], slots[0, w])
                        T.sync_threads()
                        unit_of_spread(far[0], unit)
                    for g in T.unroll(groups):
                        group_ref[g] = T.cast(held[g * group_steps * num_per_thread], accum_dtype)
                    for j in T.unroll(sums * groups):
                        part[j] = T.cast(0, accum_dtype)
                    for k in T.unroll(steps):
                        head = (k * threads + tx) * num_per_thread
                        if exact or head < L:
                            for i in T.unroll(num_per_thread):
                                part[
                                    k // group_steps * sums + (k * num_per_thread + i) % chains
                                ] += (
                                    T.cast(held[k * num_per_thread + i], accum_dtype) * unit[0]
                                    - group_ref[k // group_steps] * unit[0]
                                )
                                part[
                                    k // group_steps * sums
                                    + chains
                                    + (k * num_per_thread + i) % chains
                                ] += (
                                    T.cast(held[k * num_per_thread + i], accum_dtype) * unit[0]
                                    - group_ref[k // group_steps] * unit[0]
                                ) * (
                                    T.cast(held[k * num_per_thread + i], accum_dtype) * unit[0]
                                    - group_ref[k // group_steps] * unit[0]
                                )
                    group_total = T.alloc_local([3], accum_dtype)
                    group_total[2] = group_ref[0]
                    group_total[0] = fold_chains(part, 0, chains)
                    group_total[1] = fold_chains(part, chains, chains) - (
                        group_total[0]
                        * (group_total[0] * (inverse if groups == 1 else group_inverse(0)))
                    )
                    for g in T.unroll(1, groups):
                        merge_group(group_total, part, group_ref, g, unit)
                    # Exact mean pairs: two pairs' difference is as small as the means' spread.
                    mean_pair = T.alloc_local([2], accum_dtype)
                    split_sum(group_total[2], group_total[0] * inverse * unit[1], mean_pair)
                    reference_hi = T.shfl_sync(mean_pair[0], 0)
                    reference_lo = T.shfl_sync(mean_pair[1], 0)
                    # Shares rather than counts: a count times a squared spread can pass fp32's
                    # range; lane 0's mean as reference bounds the cancellation as within a thread.
                    offset = T.if_then_else(
                        count > 0,
                        (mean_pair[0] * unit[0] - reference_hi * unit[0])
                        + (mean_pair[1] - reference_lo) * unit[0],
                        0.0,
                    )
                    share = T.cast(count, accum_dtype) * warp_inverse(tx // lanes)
                    stats[0] = share * offset
                    stats[1] = share * (group_total[1] * inverse) + share * offset * offset
                    warp_reduce(stats, operator.add, 2)
                    if tx % lanes == 0:
                        w = tx // lanes
                        slots[0, w] = reference_hi
                        slots[1, w] = reference_lo + stats[0] * unit[1]
                        slots[2, w] = stats[1] - stats[0] * stats[0]
                    T.sync_threads()
                    if n_warps > lanes_merge:
                        lane = tx % (1 << warp_depth)
                        lane_count = T.cast(held_by(lane * lanes, lanes), accum_dtype)
                        # A warp holding nothing has no mean: it adds nothing.
                        spread = T.if_then_else(
                            T.And(lane < n_warps, lane_count > 0),
                            (slots[0, T.min(lane, n_warps - 1)] * unit[0] - slots[0, 0] * unit[0])
                            + (slots[1, T.min(lane, n_warps - 1)] - slots[1, 0]) * unit[0],
                            0.0,
                        )
                        stats[0] = lane_count * (1.0 / L) * spread
                        stats[1] = (
                            lane_count
                            * (1.0 / L)
                            * T.if_then_else(
                                lane < n_warps, slots[2, T.min(lane, n_warps - 1)], 0.0
                            )
                            + lane_count * (1.0 / L) * spread * spread
                        )
                        warp_reduce(stats, operator.add, 2, lanes=1 << warp_depth)
                    else:
                        stats[0] = warp_terms(slots, unit)[0]
                        stats[1] = warp_terms(slots, unit)[1]
                    result[4] = stats[1] - stats[0] * stats[0]
                    centre = T.alloc_local([2], accum_dtype)
                    split_sum(slots[0, 0], slots[1, 0] + stats[0] * unit[1], centre)
                    result[0] = centre[0] + centre[1]
                    result[2] = centre[0]
                    result[3] = centre[1]

                    finish(params, result, held, y, bc, tx, result[2], outs, unit)

        return _bn_fwd_train_wide

    return _bn_fwd_train_wide_func


class BatchNormFwdTrainWideKernel(_BatchNormFwdTrain):
    """Training forward with one channel per block, held in the block's registers.

    Serves a channel one block holds and one thread does not.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: Input/output data type.
        eps: Numerical stability constant.
        momentum: Running-stat update momentum.
        launch: ``(threads, num_per_thread)`` of the block.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    # The most elements a thread sums less one reference before merging the group: Samuelson's
    # inequality bounds the group's cancellation by its count in units of rounding.
    GROUP_ELEMENTS = 32
    _holders = ("block",)

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._train_entry(call, cls._trimmed_launch(call))

    @classmethod
    def _trimmed_launch(cls, call: BatchNormCall) -> tuple[int, int]:
        """The ``(threads, num_per_thread)`` of the block: the fewest whole warps holding the
        channel at one group of `GROUP_ELEMENTS` a thread, and at least `_HOLDING_BLOCK_THREADS`
        threads on each SM the grid fills."""
        _, num_per_thread = cls._block_launch(call)
        vectors = call.n * call.spatial // num_per_thread
        lanes = WARP_LANES
        per_sm = -(-call.c // call.sm_count)
        grouped = -(-vectors // max(1, cls.GROUP_ELEMENTS // num_per_thread))
        threads = min(max(grouped, cls._HOLDING_BLOCK_THREADS // per_sm), cls._BLOCK_MAX_THREADS)
        steps = -(-vectors // threads)
        return -(-vectors // (steps * lanes)) * lanes, num_per_thread

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype,
        eps: float,
        momentum: float,
        launch: tuple[int, int],
        presence: tuple[bool, bool, bool] = (True, True, True),
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self.dtype = dtype
        self.launch = launch
        self.kernel = _batch_norm_fwd_train_wide_kernel(
            N, C, S, self.dtype_str, eps, momentum, *presence
        )

    def _compile(self, cfg: dict):
        """The program, launched as ``self.launch`` says."""
        return self.kernel(*self.launch)
