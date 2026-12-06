"""Batch Normalization training forward kernels.

Every kernel takes the ``(N, C, S)`` view of the ``(N, C, *spatial)`` input, with S the
product of the spatial axes. C is the channel count and L = N * S the reduction length of
one channel, whose element *l* sits at ``[l // S, c, l % S]``.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import Entry
from tileops._kernels.norm._config import (
    FP32_RANGE_BOUND,
    FP32_RANGE_BOUND_BITS,
    VARIANCE_FLOOR,
    fold_chains,
)
from tileops._kernels.norm.batch_norm import (
    _BatchNormKernel,
    _TiledPath,
)
from tileops._kernels.norm.call_spec import (
    BatchNormCall,
    BatchNormTrainFwdInterface,
)

__all__ = [
    "BatchNormFwdTrainKernel",
    "BatchNormFwdTrainWholeKernel",
]


def _param(tensor, index, present: bool, absent: float):
    """``tensor[index]``, or the constant *absent* where the caller passed no tensor."""
    return tensor[index] if present else T.float32(absent)


def _fill_absent(x: torch.Tensor, channels: int, *tensors: torch.Tensor | None) -> tuple:
    """*tensors*, each absent one replaced by an unwritten ``(channels,)`` float32 tensor.

    A program built without a tensor never reads or writes it, so the stand-in costs an
    allocation and no kernel launch.
    """
    stand_in = None
    out = []
    for tensor in tensors:
        if tensor is None:
            if stand_in is None:
                stand_in = torch.empty(channels, dtype=torch.float32, device=x.device)
            tensor = stand_in
        out.append(tensor)
    return tuple(out)


@T.macro
def read_channel_lead(x, c, lead):
    """``lead[0]``: channel *c*'s first element in fp32."""
    lead[0] = T.cast(x[0, c, 0], "float32")


@T.macro
def unit_of(msq, unit):
    """``unit[0:2]``: an exact power of two ``u`` with ``msq * u^2`` in ``[1, 8)``, and ``1 / u``;
    a mean square past fp32's range picks no unit (see `unit_of_spread`)."""
    half = T.max(
        T.min(T.shift_right(T.shift_right(T.reinterpret(msq, "int32"), 23) - 127, 1), 63), -64
    )
    unit[0] = T.reinterpret(T.shift_left(127 - half, 23), "float32")
    unit[1] = T.reinterpret(T.shift_left(127 + half, 23), "float32")


@T.macro
def unit_of_spread(spread, unit):
    """``unit[0:2]``: an exact power of two ``u`` with ``spread * u`` in ``[1, 2)``, clamped to
    ``2^-126 .. 2^126``, and ``1 / u``."""
    e = T.max(T.min(T.shift_right(T.reinterpret(spread, "int32"), 23) - 127, 126), -126)
    unit[0] = T.reinterpret(T.shift_left(127 - e, 23), "float32")
    unit[1] = T.reinterpret(T.shift_left(127 + e, 23), "float32")


def rstd_in_unit(var_u, unit, eps: float):
    """``1 / sqrt(var + eps)`` for *var_u*, a variance in units of ``unit[0]^2``: taken in that
    unit where the sum there is a normal number, else in plain units."""
    shifted = var_u + T.float32(eps) * unit[0] * unit[0]
    return T.if_then_else(
        T.And(shifted >= 2.0**-126, shifted <= FP32_RANGE_BOUND),
        T.rsqrt(shifted) * unit[0],
        T.rsqrt(var_u * unit[1] * unit[1] + T.float32(eps)),
    )


def _past_range(value):
    """Whether *value* is past `FP32_RANGE_BOUND` in magnitude or NaN, read from its bits: the
    compiler may negate a comparison into its converse, which a NaN fails."""
    return T.bitwise_and(T.reinterpret(value, "int32"), 0x7FFFFFFF) > FP32_RANGE_BOUND_BITS


@T.macro
def split_sum(a, b, pair):
    """``pair[0] + pair[1] == a + b`` exactly (TwoSum), so ``x - pair[0]`` centres an element to
    one rounding of ``(x - a) - b``."""
    pair[0] = a + b
    pair[1] = (a - (pair[0] - (pair[0] - a))) + (b - (pair[0] - a))


@target_cache(maxsize=32)
def _batch_norm_fwd_train_kernel(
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
    """Return the JIT-compiled training-forward kernel factory, one channel a block.

    Per channel, with ``K`` its first element: ``mean = K + sum(x - K) / L``; ``var`` from each
    slot's square sum around its own mean; ``rstd = 1 / sqrt(var + eps)``;
    ``y = weight * (x - mean) * rstd + bias``; running statistics updated with *momentum*.
    Element *l* of channel *c* is ``x[l // S, c, l % S]``. Where ``block_l >= L`` the channel
    stays in shared memory for the second pass; else it is read twice. A *block_l* that does not
    divide L masks the last tile; threads divide block_l.
    """
    accum_dtype = "float32"
    L = N * S

    @tilelang.jit(out_idx=[-1], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _bn_fwd_train_func(block_l: int, threads: int) -> Callable:
        # A divisible length keeps the unguarded body: a predicated load costs a read.
        ragged = L % block_l != 0
        tiles = -(-L // block_l)

        def element(x, x_shared, bc, j, l):
            """Element *l* of channel *bc*, from shared memory where one tile holds the channel."""
            return x_shared[j] if block_l >= L else x[l // S, bc, l % S]

        @T.prim_func
        def _bn_fwd_train(
            x: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], accum_dtype),
            bias: T.Tensor([C], accum_dtype),
            running_mean: T.Tensor([C], accum_dtype),
            running_var: T.Tensor([C], accum_dtype),
            mean_out: T.Tensor([C], accum_dtype),
            rstd_out: T.Tensor([C], accum_dtype),
            y: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(C, threads=threads) as (bc):
                x_shared = T.alloc_shared([block_l], dtype)
                lead = T.alloc_local([1], accum_dtype)
                read_channel_lead(x, bc, lead)

                # Each slot's Welford statistics over the tiles, less a reference that moves to its
                # running mean after every tile; a ragged last tile's masked slots see one tile
                # fewer.
                slot_lead = T.alloc_fragment([1, block_l], accum_dtype)
                slot_sum = T.alloc_fragment([1, block_l], accum_dtype)
                slot_m2 = T.alloc_fragment([1, block_l], accum_dtype)
                T.clear(slot_sum)
                T.clear(slot_m2)

                if block_l >= L:
                    # One tile: a pipelined loop has nothing to overlap.
                    if ragged:
                        for _i, j in T.Parallel(1, block_l):
                            x_shared[j] = T.if_then_else(
                                j < L, x[j // S, bc, j % S], T.cast(0, dtype)
                            )
                    else:
                        for _i, j in T.Parallel(1, block_l):
                            x_shared[j] = x[j // S, bc, j % S]
                    for _i, j in T.Parallel(1, block_l):
                        slot_lead[_i, j] = T.cast(x_shared[j], accum_dtype)
                else:
                    for _i, j in T.Parallel(1, block_l):
                        slot_lead[_i, j] = T.cast(x[j // S, bc, j % S], accum_dtype)
                    # T.copy inside T.Pipelined races with the async copy.
                    for l_tile in T.Pipelined(tiles - 1, num_stages=0):
                        seen = T.cast(l_tile + 1, accum_dtype)
                        inverse_seen = 1.0 / seen
                        grown = seen / (seen + 1.0)
                        inverse_grown = 1.0 / (seen + 1.0)
                        for _i, j in T.Parallel(1, block_l):
                            l = (l_tile + 1) * block_l + j
                            if (not ragged) or l < L:
                                d = T.cast(x[l // S, bc, l % S], accum_dtype) - slot_lead[_i, j]
                                delta = d - slot_sum[_i, j] * inverse_seen
                                slot_m2[_i, j] += grown * delta * delta
                                summed = slot_sum[_i, j] + d
                                moved = slot_lead[_i, j] + summed * inverse_grown
                                slot_sum[_i, j] = summed - (seen + 1.0) * (moved - slot_lead[_i, j])
                                slot_lead[_i, j] = moved

                # Chan's merge of the slots, less a reference near the channel's mean.
                last_full = L - (tiles - 1) * block_l
                merged = T.alloc_fragment([1, block_l], accum_dtype)
                total = T.alloc_fragment([1], accum_dtype)
                for _i, j in T.Parallel(1, block_l):
                    seen = T.if_then_else(j < last_full, float(tiles), float(tiles - 1))
                    merged[_i, j] = slot_sum[_i, j] + seen * (slot_lead[_i, j] - lead[0])
                T.reduce_sum(merged, total, dim=1)
                reference = lead[0] + total[0] * (1.0 / L)
                for _i, j in T.Parallel(1, block_l):
                    seen = T.if_then_else(j < last_full, float(tiles), float(tiles - 1))
                    slot_sum[_i, j] = slot_sum[_i, j] + seen * (slot_lead[_i, j] - reference)
                T.reduce_sum(slot_sum, total, dim=1)
                mean_val = total[0] * (1.0 / L)
                for _i, j in T.Parallel(1, block_l):
                    seen = T.if_then_else(j < last_full, float(tiles), float(tiles - 1))
                    merged[_i, j] = slot_m2[_i, j] + T.if_then_else(
                        seen > 0,
                        (slot_sum[_i, j] / seen - mean_val) * (slot_sum[_i, j] - seen * mean_val),
                        0.0,
                    )
                T.reduce_sum(merged, total, dim=1)
                # (reference, mean less it).
                mean = T.alloc_local([2], accum_dtype)
                mean[0] = reference
                mean[1] = mean_val
                # (variance in a power-of-two unit, rstd, the unit's reciprocal).
                stat = T.alloc_local([3], accum_dtype)
                stat[0] = total[0] * (1.0 / L)
                stat[1] = T.rsqrt(stat[0] + T.cast(eps, accum_dtype))
                stat[2] = T.cast(1.0, accum_dtype)
                unit = T.alloc_local([2], accum_dtype)
                # A mean past fp32's range: read the channel again for its largest magnitude, whose
                # unit the sum is taken in.
                if T.Or(_past_range(mean[0]), _past_range(mean[1])):
                    T.clear(slot_sum)
                    for l_tile in T.serial(1 if block_l >= L else tiles):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if (not ragged) or l < L:
                                slot_sum[_i, j] = T.max(
                                    slot_sum[_i, j],
                                    T.abs(T.cast(element(x, x_shared, bc, j, l), accum_dtype)),
                                )
                    T.reduce_max(slot_sum, total, dim=1)
                    unit_of_spread(total[0], unit)
                    T.clear(slot_sum)
                    for l_tile in T.serial(1 if block_l >= L else tiles):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if (not ragged) or l < L:
                                slot_sum[_i, j] += (
                                    T.cast(element(x, x_shared, bc, j, l), accum_dtype) * unit[0]
                                )
                    T.reduce_sum(slot_sum, total, dim=1)
                    mean[0] = total[0] * (1.0 / L) * unit[1]
                    mean[1] = T.cast(0, accum_dtype)
                    stat[0] = T.cast(0, accum_dtype)
                # A variance among the subnormals or past fp32's range: read the channel again for
                # its mean distance from the mean, whose unit the sums and rsqrt are taken in.
                if T.Or(stat[0] < VARIANCE_FLOOR, _past_range(stat[0])):
                    T.clear(slot_sum)
                    for l_tile in T.serial(1 if block_l >= L else tiles):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if (not ragged) or l < L:
                                slot_sum[_i, j] += T.abs(
                                    (T.cast(element(x, x_shared, bc, j, l), accum_dtype) - mean[0])
                                    - mean[1]
                                )
                    T.reduce_sum(slot_sum, total, dim=1)
                    unit_of_spread(total[0] * (1.0 / L), unit)
                    T.clear(slot_sum)
                    T.clear(slot_m2)
                    for l_tile in T.serial(1 if block_l >= L else tiles):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if (not ragged) or l < L:
                                d = (
                                    (T.cast(element(x, x_shared, bc, j, l), accum_dtype) - mean[0])
                                    - mean[1]
                                ) * unit[0]
                                slot_sum[_i, j] += d
                                slot_m2[_i, j] += d * d
                    T.reduce_sum(slot_sum, total, dim=1)
                    shift = total[0] * (1.0 / L)
                    T.reduce_sum(slot_m2, total, dim=1)
                    stat[0] = total[0] * (1.0 / L) - shift * shift
                    stat[1] = rstd_in_unit(stat[0], unit, eps)
                    stat[2] = unit[1]
                rstd_val = stat[1]

                mean_out[bc] = mean[0] + mean[1]
                rstd_out[bc] = rstd_val

                # Update running statistics, where the caller passed them.
                if has_stats:
                    # running_var takes the unbiased variance, as PyTorch does, in the unit
                    # until the momentum has weighted it: an update in range stays in range.
                    mom = T.cast(momentum, accum_dtype)
                    unbiased_var = (
                        stat[0]
                        * T.cast(L, accum_dtype)
                        / (T.cast(L, accum_dtype) - T.cast(1.0, accum_dtype))
                    )
                    # One writer per block: this running-stat RMW races if every thread runs it.
                    if T.get_thread_binding() == 0:
                        running_mean[bc] = (T.cast(1.0, accum_dtype) - mom) * running_mean[
                            bc
                        ] + mom * (mean[0] + mean[1])
                        running_var[bc] = (T.cast(1.0, accum_dtype) - mom) * running_var[
                            bc
                        ] + mom * unbiased_var * stat[2] * stat[2]

                # The output centres on the mean's exact pair; the low part joins the shift.
                centre = T.alloc_local([2], accum_dtype)
                split_sum(mean[0], mean[1], centre)
                scale_val = _param(weight, bc, has_weight, 1.0) * rstd_val
                shift_val = _param(bias, bc, has_bias, 0.0) - centre[1] * scale_val

                # Pass 2 – normalize.
                if block_l >= L:
                    # x_shared still holds the channel: no second global read.
                    for _i, j in T.Parallel(1, block_l):
                        if (not ragged) or j < L:
                            xval = T.cast(x_shared[j], accum_dtype)
                            y[j // S, bc, j % S] = T.cast(
                                (xval - centre[0]) * scale_val + shift_val, dtype
                            )
                else:
                    # T.copy inside T.Pipelined races with the async copy.
                    for l_tile in T.Pipelined(tiles, num_stages=0):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if (not ragged) or l < L:
                                xval = T.cast(x[l // S, bc, l % S], accum_dtype)
                                y[l // S, bc, l % S] = T.cast(
                                    (xval - centre[0]) * scale_val + shift_val, dtype
                                )

        return _bn_fwd_train

    return _bn_fwd_train_func


@target_cache(maxsize=32)
def _batch_norm_fwd_train_whole_kernel(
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
    """Return the JIT-compiled training-forward factory for one channel a thread, held in its
    registers: neighbouring channels in neighbouring threads share cache lines where *S* is
    short, and no cross-thread reduction is needed.
    """
    accum_dtype = "float32"
    L = N * S

    @tilelang.jit(out_idx=[-1], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _bn_fwd_train_whole_func(threads: int) -> Callable:
        blocks = (C + threads - 1) // threads

        @T.prim_func
        def _bn_fwd_train_whole(
            x: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], accum_dtype),
            bias: T.Tensor([C], accum_dtype),
            running_mean: T.Tensor([C], accum_dtype),
            running_var: T.Tensor([C], accum_dtype),
            mean_out: T.Tensor([C], accum_dtype),
            rstd_out: T.Tensor([C], accum_dtype),
            y: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(blocks, threads=threads) as bx:
                c = bx * threads + T.get_thread_binding()
                # Read the channel's four parameters before the sums so their
                # latency overlaps the element loads.
                params = T.alloc_local([4], accum_dtype)
                if c < C:
                    params[0] = _param(weight, c, has_weight, 1.0)
                    params[1] = _param(bias, c, has_bias, 0.0)
                    if has_stats:
                        params[2] = running_mean[c]
                        params[3] = running_var[c]
                lead = T.alloc_local([1], accum_dtype)
                held = T.alloc_local([L], accum_dtype)
                part = T.alloc_local([8], accum_dtype)
                if c < C:
                    read_channel_lead(x, c, lead)
                    # Corrected two-pass, four chains a sum.
                    for j in T.unroll(8):
                        part[j] = T.cast(0, accum_dtype)
                    for l in T.unroll(L):
                        held[l] = T.cast(x[l // S, c, l % S], accum_dtype)
                        part[l % 4] += held[l] - lead[0]
                    centre = T.alloc_local([2], accum_dtype)
                    unit = T.alloc_local([2], accum_dtype)
                    centre[0] = lead[0] + (fold_chains(part)) * (1.0 / L)
                    # A mean past fp32's range: formed again in the unit the largest magnitude
                    # picks.
                    if _past_range(centre[0]):
                        unit[0] = T.cast(0, accum_dtype)
                        for l in T.unroll(L):
                            unit[0] = T.max(unit[0], T.abs(held[l]))
                        unit_of_spread(unit[0], unit)
                        for j in T.unroll(4):
                            part[j] = T.cast(0, accum_dtype)
                        for l in T.unroll(L):
                            part[l % 4] += held[l] * unit[0]
                        centre[0] = (fold_chains(part)) * (1.0 / L) * unit[1]
                    for j in T.unroll(4):
                        part[j] = T.cast(0, accum_dtype)
                    for l in T.unroll(L):
                        held[l] = held[l] - centre[0]
                        part[4 + l % 4] += held[l]
                        part[l % 4] += held[l] * held[l]
                    centre[1] = (fold_chains(part, 4)) * (1.0 / L)
                    # (variance in a power-of-two unit, rstd, the unit's reciprocal).
                    stat = T.alloc_local([3], accum_dtype)
                    stat[0] = (fold_chains(part)) * (1.0 / L) - centre[1] * centre[1]
                    stat[1] = T.rsqrt(stat[0] + T.cast(eps, accum_dtype))
                    stat[2] = T.cast(1.0, accum_dtype)
                    # A variance among the subnormals or past fp32's range: taken again in the unit
                    # the mean distance from the mean picks.
                    if T.Or(stat[0] < VARIANCE_FLOOR, _past_range(stat[0])):
                        for j in T.unroll(4):
                            part[j] = T.cast(0, accum_dtype)
                        for l in T.unroll(L):
                            part[l % 4] += T.abs(held[l])
                        unit_of_spread((fold_chains(part)) * (1.0 / L), unit)
                        for j in T.unroll(8):
                            part[j] = T.cast(0, accum_dtype)
                        for l in T.unroll(L):
                            part[4 + l % 4] += held[l] * unit[0]
                            part[l % 4] += (held[l] * unit[0]) * (held[l] * unit[0])
                        shift = (fold_chains(part, 4)) * (1.0 / L)
                        stat[0] = (fold_chains(part)) * (1.0 / L) - shift * shift
                        stat[1] = rstd_in_unit(stat[0], unit, eps)
                        stat[2] = unit[1]
                        centre[1] = shift * unit[1]
                    rstd_val = stat[1]
                    mean_out[c] = centre[0] + centre[1]
                    rstd_out[c] = rstd_val
                    # The affine and the normalisation fold into one multiply-add.
                    scale_val = params[0] * rstd_val
                    shift_val = params[1] - centre[1] * scale_val

                    mom = T.cast(momentum, accum_dtype)
                    one = T.cast(1.0, accum_dtype)
                    if has_stats:
                        running_mean[c] = (one - mom) * params[2] + mom * (centre[0] + centre[1])
                        # running_var takes the unbiased variance, as PyTorch does. By a
                        # constant factor: around a divide's slow path the compiler reads
                        # running_var after the sums, its latency then on every thread's path.
                        running_var[c] = (one - mom) * params[3] + mom * (
                            stat[0] * (L / (L - 1.0))
                        ) * stat[2] * stat[2]

                    for l in T.unroll(L):
                        y[l // S, c, l % S] = T.cast(held[l] * scale_val + shift_val, dtype)

        return _bn_fwd_train_whole

    return _bn_fwd_train_whole_func


class _BatchNormFwdTrain(_BatchNormKernel, BatchNormTrainFwdInterface):
    """Training forward: the call and the launch every candidate shares. ``_compile`` returns
    what runs on ``(x, weight, bias, running_mean, running_var, mean_out, rstd_out)``."""

    _held_tensors = 1

    @classmethod
    def _train_entry(cls, call: BatchNormCall, *extra) -> Entry:
        """The entry building ``cls`` for *call*, with *extra* after the momentum."""
        presence = (call.has_weight, call.has_bias, call.has_running_stats)
        args = (call.n, call.c, call.spatial, call.dtype, call.eps, call.momentum, *extra)
        return cls._entry(call, *args, presence=presence)

    def forward(
        self,
        x: torch.Tensor,
        running_mean: torch.Tensor | None,
        running_var: torch.Tensor | None,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
    ):
        """Normalize a contiguous ``(N, C, *spatial)`` input by its batch statistics.

        Returns:
            ``(y, mean, rstd)``: the output shaped like *x* and the per-channel batch
            mean and reciprocal std the backward pass reads.
        """
        self._require_devices(
            x=x, weight=weight, bias=bias, running_mean=running_mean, running_var=running_var
        )
        running_mean, running_var, weight, bias = _fill_absent(
            x, self.C, running_mean, running_var, weight, bias
        )
        mean_out = torch.empty(self.C, device=x.device, dtype=torch.float32)
        rstd_out = torch.empty_like(mean_out)
        y = self.program(self._compile)(
            x.view(x.shape[0], self.C, -1),
            weight,
            bias,
            running_mean,
            running_var,
            mean_out,
            rstd_out,
        )
        return y.view(x.shape), mean_out, rstd_out


class BatchNormFwdTrainWholeKernel(_BatchNormFwdTrain):
    """Training forward with one channel per thread, held in its registers.

    Serves a channel one thread holds. It stays apart from the Wide program: channels map
    to threads with no cross-thread reduction, where Wide maps a channel to a block.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: Input/output data type.
        eps: Numerical stability constant.
        momentum: Running-stat update momentum.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    _holders = ("thread",)

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._train_entry(call)

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype = torch.float16,
        eps: float = 1e-5,
        momentum: float = 0.1,
        presence: tuple[bool, bool, bool] = (True, True, True),
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self.dtype = dtype
        self.kernel = _batch_norm_fwd_train_whole_kernel(
            N, C, S, self.dtype_str, eps, momentum, *presence
        )

    def _compile(self, cfg: dict):
        """The program, 256 threads a block: wider than the channels it covers when there are
        few, so the block still has enough warps to cover load latency."""
        return self.kernel(256)


class BatchNormFwdTrainKernel(_TiledPath, _BatchNormFwdTrain):
    """Training forward with one channel per block, streamed through shared memory.

    The general implementation: it serves every shape the specialised ones do not.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: Input/output data type.
        eps: Numerical stability constant.
        momentum: Running-stat update momentum.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    general: bool = True

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._train_entry(call)

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype = torch.float16,
        eps: float = 1e-5,
        momentum: float = 0.1,
        presence: tuple[bool, bool, bool] = (True, True, True),
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self.L = N * S
        self.dtype = dtype
        self.kernel = _batch_norm_fwd_train_kernel(
            N, C, S, self.dtype_str, eps, momentum, *presence
        )
        self.init_config()
