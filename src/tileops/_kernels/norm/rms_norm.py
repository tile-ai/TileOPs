"""RMSNorm kernels: ``y = x * rsqrt(mean(x^2) + eps) * weight``, or ``* (1 + weight)`` formed in
f32 where zero-centered (served by ``RMSNormKernel`` and ``RMSNormPairedKernel``).

``RMSNormKernel`` runs one of three bodies, chosen by ``_row_body`` from the row's width and
dtype: warp-lane groups for rows of 256 to 2048 elements, a row held in a block's registers
past 4096, and otherwise a register fragment whose padding columns load zero and are never
stored. Tuning sizes the chosen body and never switches bodies. ``RMSNormTwoPassKernel``
reads rows of two or more whole thread chunks twice; ``RMSNormPairedKernel`` holds a row at
two 16-byte vectors a thread.
"""

import functools
import math
import operator

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import (
    SM_RESIDENT_BLOCKS,
    STATIC_SHARED_BYTES,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
)
from tileops._kernels.kernel_base import Entry, Kernel, dynamic_extent_supply
from tileops._kernels.norm._config import rms_scale, select_row_config, select_row_configs
from tileops._kernels.norm.call_spec import (
    LayerNormCall,
    RMSNormCall,
    RMSNormFwdInterface,
    whole_row_refusal,
    whole_row_scale_refusal,
)
from tileops._kernels.streaming_load import load16, load16_evict_first, load16_evict_last
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops._kernels.warp_reduce import warp_reduce

__all__ = [
    "RMSNormKernel",
    "RMSNormPairedKernel",
    "RMSNormTwoPassKernel",
    "load_warp_rows",
    "normalize_warp_rows",
    "paired_width",
    "scaled_element",
    "store_warp_rows",
    "warp_row_shape",
    "widened_square",
]

# The most 16-byte vectors a lane of a warp row holds before its lane group stops adding rows.
# `warp_row_shape` packs rows by it and `RMSNormPairedKernel.refusal` reads it, so the rows the
# paired kernel leaves to the warp row are the ones a lane group holds within it.
_WARP_ROW_VECTORS = 4


def _widen(buf, pair: int, half: int, dtype: str):
    """Element ``2 * pair + half`` of the local *buf* as f32; a bf16 widens from its 4-byte pair."""
    if dtype != "bfloat16":
        return T.cast(buf[pair * 2 + half], "float32")
    word = T.reinterpret(buf[T.Ramp(pair * 2, 1, 2)], "uint32")
    bits = word & T.uint32(0xFFFF0000) if half else word << T.uint32(16)
    return T.call_extern(  # lint: extern-target allow: T.reinterpret reorders the scaling pass
        "float32", "__uint_as_float", bits
    )


def widened_square(buf, pair: int, half: int, dtype: str):
    """The f32 square of element ``2 * pair + half`` of the local *buf*."""
    value = _widen(buf, pair, half, dtype)
    return value * value


def scaled_element(
    held,
    pair: int,
    half: int,
    rrms,
    scale,
    scale_pair: int,
    dtype: str,
    has_weight: bool,
    zero_centered: bool = False,
):
    """Element ``2 * pair + half`` of *held* times *rrms*, times the matching element of *scale*
    where *has_weight*, or one plus it where *zero_centered*, rounded once to *dtype*."""
    value = _widen(held, pair, half, dtype) * rrms
    if has_weight:
        value = value * rms_scale(_widen(scale, scale_pair, half, dtype), zero_centered)
    return T.cast(value, dtype)


def _two_pass_shape(n: int, elem_bytes: int, threads_per_sm: int) -> tuple:
    """``(threads, vectors a thread reads at a time, blocks an SM, paired)`` of a two-pass row
    of *n*.

    ``paired`` marks a row of two 16-byte vectors a thread of a 512-thread block; it takes
    every block the SM's threads admit, whose rows stay in L1 until the second read.
    """
    threads = 512
    if n * elem_bytes <= 2 * threads * VECTOR_ACCESS_BYTES:
        return threads, 1, threads_per_sm // threads, True
    return (threads, 1, 3, False) if n <= 16384 else (1024, 2, 2, False)


def warp_row_shape(n: int, elem_bytes: int) -> tuple:
    """``(lanes, vectors a lane holds of a row, rows a lane group holds)`` of a warp row of *n*.

    A lane takes a 16-byte vector of the row up to a warp a row, then more vectors. A lane
    group takes as many rows as fit ``_WARP_ROW_VECTORS`` vectors a lane, its loads in
    flight, and at least one.
    """
    vectors = n * elem_bytes // VECTOR_ACCESS_BYTES
    per_lane = max(1, vectors // WARP_LANES)
    return vectors // per_lane, per_lane, max(1, _WARP_ROW_VECTORS // per_lane)


def paired_width(n: int, elem_bytes: int) -> int | None:
    """The block width giving each thread two 16-byte vectors of a row of *n*, where that
    width is 64, 128 or 256 threads, else ``None``.

    Two vectors keep a thread's registers low; below 64 threads the SM's resident-block cap
    stops short of its threads.
    """
    threads = n * elem_bytes // (2 * VECTOR_ACCESS_BYTES)
    whole = threads * 2 * VECTOR_ACCESS_BYTES == n * elem_bytes
    return threads if whole and threads in (64, 128, 256) else None


def _held_widths(n: int, elem_bytes: int) -> tuple:
    """Block widths that hold a row of *n* in whole 16-byte vectors, within the element cap."""
    vec = VECTOR_ACCESS_BYTES // elem_bytes
    return tuple(
        threads
        for threads in (128, 256)
        # Past 64 elements a thread the registers cap the resident warps.
        if n % (threads * vec) == 0 and n // threads <= 64
    )


def _row_body(n: int, n_padded: int, elem_bytes: int) -> str:
    """The ``RMSNormKernel`` body serving rows of *n* elements: ``"warp_rows"``,
    ``"held_row"`` or ``"fragment"``.

    A function of the row alone, never of the launch config, so tuning cannot switch bodies.
    """
    vec = VECTOR_ACCESS_BYTES // elem_bytes
    if n_padded != n or n % vec:
        return "fragment"
    lanes, per_lane, _ = warp_row_shape(n, elem_bytes)
    if 256 <= n <= 2048 and lanes * per_lane * vec == n and lanes & (lanes - 1) == 0:
        return "warp_rows"
    if n > 4096 and _held_widths(n, elem_bytes):
        return "held_row"
    return "fragment"


# The elements an int32 program serves; ``row_blocks`` caps its grid at the same bound.
INT32_ELEMENTS = 2**30


def row_index(m: int, n: int) -> str:
    """The offset type of a program for *m* rows of *n* elements: int32 up to
    ``INT32_ELEMENTS``, the rest of the int32 range covering a block's rows past the last."""
    return "int32" if m * n <= INT32_ELEMENTS else "int64"


def row_blocks(M, index: str, n: int, rows: int = 1):
    """The blocks of *rows* rows that cover ``M`` rows of *n* elements.

    An int32 program caps them at the blocks of ``INT32_ELEMENTS // n`` rows, which no call
    it serves exceeds.
    """
    blocks = T.ceildiv(M, rows)
    if index == "int64":
        return blocks
    # FIXME(staged-rollout): an int32 program bounds its grid to keep its offsets in int32.
    #
    # Broken invariant: the grid is the row blocks, with no bound of its own.
    # Why: TileLang widens an offset of a row index it cannot bound to 64 bits.
    # Cleanup: drop the cap once TileLang keeps such offsets in the type of the row count.
    return T.min(blocks, T.ceildiv(INT32_ELEMENTS // n, rows))


def _scaled(rows, rrms, weight, i, j, dtype, has_weight, zero_centered):
    """Element ``(i, j)`` of the fragment *rows* times ``rrms[i]`` and, where *has_weight*,
    ``weight[j]`` or one plus it where *zero_centered*, rounded once to *dtype*."""
    value = T.cast(rows[i, j], "float32") * rrms[i]
    if has_weight:
        value = value * rms_scale(T.cast(weight[j], "float32"), zero_centered)
    return T.cast(value, dtype)


def _held_row(N, eps, dtype, has_weight, threads, vec, index, blocks=1, *, zero_centered=False):
    """One row a block, each thread holding ``N / threads`` elements in registers.

    Thread ``t`` holds vectors ``k * threads + t``. The sum of
    squares folds across a warp with shuffles, then across warps through shared memory.
    ``blocks`` is the blocks an SM the launch bound asks the compiler to fit; ``index`` is
    the offset type :func:`row_index` gives.
    """
    steps = N // (threads * vec)
    held_n = steps * vec
    num_warps = threads // WARP_LANES
    M = T.dynamic("m", index)

    @T.prim_func
    def main(
        x: T.Tensor((M, N), dtype),
        weight: T.Tensor((N if has_weight else 1,), dtype),
        y: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(row_blocks(M, index, N), threads=threads) as row:
            if blocks > 1:
                T.annotate_min_blocks_per_sm(blocks)
            tx = T.get_thread_binding()
            held = T.alloc_local((held_n,), dtype)
            scale = T.alloc_local((held_n,), dtype)
            out = T.alloc_local((held_n,), dtype)
            part = T.alloc_local((1,), "float32")
            warp_sum = T.alloc_shared((num_warps,), "float32")

            for k in T.unroll(steps):
                load16(held, k * vec, x, (row, (k * threads + tx) * vec))
            part[0] = T.cast(0.0, "float32")
            for p in T.unroll(held_n // 2):
                part[0] += widened_square(held, p, 0, dtype)
                part[0] += widened_square(held, p, 1, dtype)
            warp_reduce(part, operator.add, high_first=True)
            if tx % WARP_LANES == 0:
                warp_sum[tx // WARP_LANES] = part[0]
            if has_weight:
                for k in T.unroll(steps):
                    for c in T.vectorized(vec):
                        scale[k * vec + c] = weight[(k * threads + tx) * vec + c]
            T.sync_threads()
            part[0] = warp_sum[0]
            for w in T.unroll(1, num_warps):
                part[0] += warp_sum[w]
            # N, not a padded width: every column of the row is held.
            part[0] = T.rsqrt(part[0] / float(N) + eps)
            for p in T.unroll(held_n // 2):
                out[p * 2] = scaled_element(
                    held, p, 0, part[0], scale, p, dtype, has_weight, zero_centered
                )
                out[p * 2 + 1] = scaled_element(
                    held, p, 1, part[0], scale, p, dtype, has_weight, zero_centered
                )
            for k in T.unroll(steps):
                for c in T.vectorized(vec):
                    y[row, (k * threads + tx) * vec + c] = out[k * vec + c]

    return main


def _two_pass_row(
    N, eps, dtype, has_weight, threads, vec, chunk, blocks, tree, weight_first, index
):
    """One row a block, read twice: evict-last to sum its squares, then evict-first to scale it,
    the second read finding the row in L2. ``blocks`` is the blocks an SM the launch bound asks
    the compiler to fit.

    Where ``tree``, each warp folds the warp sums by shuffles, which take fewer registers than
    the walk; callers ask for it only where ``blocks`` already fill the SM's threads. Where
    ``weight_first``, a thread loads its weight vectors beside its first read and holds them
    through the barrier.
    """
    steps = N // (threads * vec)
    num_warps = threads // WARP_LANES
    width = chunk * vec
    M = T.dynamic("m", index)
    # The held weight is indexed by the step, so its loops unroll to keep it in registers.
    walk = T.unroll if weight_first else T.serial

    @T.prim_func
    def main(
        x: T.Tensor((M, N), dtype),
        weight: T.Tensor((N if has_weight else 1,), dtype),
        y: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(row_blocks(M, index, N), threads=threads) as row:
            # ``blocks`` blocks an SM where the SM's threads hold them (ptxas ignores a bound
            # past them): without it the compiler spends the registers they would leave free.
            T.annotate_min_blocks_per_sm(blocks)
            tx = T.get_thread_binding()
            held = T.alloc_local((width,), dtype)
            scale = T.alloc_local((steps * vec if weight_first else width,), dtype)
            out = T.alloc_local((width,), dtype)
            part = T.alloc_local((1,), "float32")
            warp_sum = T.alloc_shared((num_warps,), "float32")

            part[0] = T.cast(0.0, "float32")
            for s in walk(steps // chunk):
                for k in T.unroll(chunk):
                    load16_evict_last(
                        held, k * vec, x, (row, ((s * chunk + k) * threads + tx) * vec)
                    )
                if weight_first and has_weight:
                    for k in T.unroll(chunk):
                        at = ((s * chunk + k) * threads + tx) * vec
                        for c in T.vectorized(vec):
                            scale[(s * chunk + k) * vec + c] = weight[at + c]
                for p in T.unroll(width // 2):
                    part[0] += widened_square(held, p, 0, dtype)
                    part[0] += widened_square(held, p, 1, dtype)
            warp_reduce(part, operator.add, high_first=True)
            if tx % WARP_LANES == 0:
                warp_sum[tx // WARP_LANES] = part[0]
            T.sync_threads()
            if tree:
                # Lane l holds warp l's sum; the warps are a power of two of at most 32.
                part[0] = warp_sum[tx % num_warps]
                warp_reduce(part, operator.add, lanes=num_warps, high_first=True)
            else:
                part[0] = warp_sum[0]
                for w in T.unroll(1, num_warps):
                    part[0] += warp_sum[w]
            part[0] = T.rsqrt(part[0] / float(N) + eps)
            for s in walk(steps // chunk):
                for k in T.unroll(chunk):
                    at = ((s * chunk + k) * threads + tx) * vec
                    load16_evict_first(held, k * vec, x, (row, at))
                    if has_weight and not weight_first:
                        for c in T.vectorized(vec):
                            scale[k * vec + c] = weight[at + c]
                for p in T.unroll(width // 2):
                    w = s * width // 2 + p if weight_first else p
                    out[p * 2] = scaled_element(held, p, 0, part[0], scale, w, dtype, has_weight)
                    out[p * 2 + 1] = scaled_element(
                        held, p, 1, part[0], scale, w, dtype, has_weight
                    )
                for k in T.unroll(chunk):
                    for c in T.vectorized(vec):
                        y[row, ((s * chunk + k) * threads + tx) * vec + c] = out[k * vec + c]

    return main


@T.macro
def load_warp_rows(held, scale, x, weight, first, step, total, lane, shape, vec, has_weight):
    """Read a lane's vectors of rows ``first``, ``first + step``, ... of *x*, as many as *shape*,
    :func:`warp_row_shape`'s, holds, to *held*, and those of *weight* to *scale*. A row past the
    last of *total* reads the last; a *total* of ``None`` states that every row is inside."""
    lanes, per_lane, rows = shape
    for r in T.unroll(rows):
        row = first + r * step if total is None else T.min(first + r * step, total - 1)
        for k in T.unroll(per_lane):
            load16(held, (r * per_lane + k) * vec, x, (row, (k * lanes + lane) * vec))
    if has_weight:
        for k in T.unroll(per_lane):
            load16(scale, k * vec, weight, (k * lanes + lane) * vec)


@T.macro
def normalize_warp_rows(
    held, scale, out, part, shape, vec, n, eps, dtype, has_weight, zero_centered=False
):
    """RMS-normalize the rows of *n* that *held* holds to *out*, each value rounded to *dtype*,
    *part* taking their sums of squares."""
    lanes, per_lane, rows = shape
    pairs = per_lane * vec // 2
    for r in T.unroll(rows):
        part[r] = T.cast(0.0, "float32")
        for p in T.unroll(pairs):
            part[r] += widened_square(held, r * pairs + p, 0, dtype)
            part[r] += widened_square(held, r * pairs + p, 1, dtype)
    # The rows' shuffles interleave, so one row's latency hides behind the next's.
    warp_reduce(part, operator.add, rows, lanes=lanes)
    for r in T.unroll(rows):
        part[r] = T.rsqrt(part[r] / float(n) + eps)
        for p in T.unroll(pairs):
            q = r * pairs + p
            out[q * 2] = scaled_element(
                held, q, 0, part[r], scale, p, dtype, has_weight, zero_centered
            )
            out[q * 2 + 1] = scaled_element(
                held, q, 1, part[r], scale, p, dtype, has_weight, zero_centered
            )


@T.macro
def store_warp_rows(y, out, first, step, total, lane, shape, vec):
    """Write the rows :func:`load_warp_rows` read from *out* to *y*, none past the last."""
    lanes, per_lane, rows = shape
    for r in T.unroll(rows):
        if total is None or first + r * step < total:
            for k in T.unroll(per_lane):
                for c in T.vectorized(vec):
                    y[first + r * step, (k * lanes + lane) * vec + c] = out[
                        (r * per_lane + k) * vec + c
                    ]


def warp_block_rows(lanes: int, warps: int, rows: int) -> int:
    """The rows a warp-row block of *warps* warps takes: ``rows`` a group of *lanes* lanes."""
    return WARP_LANES // lanes * warps * rows


def _warp_rows(
    N, eps, dtype, has_weight, lanes, per_lane, warps, rows, zero_centered, index, whole
):
    """Rows of ``lanes * per_lane`` vectors, ``lanes`` adjacent lanes of a warp a row, ``rows``
    rows a lane group; ``whole`` states that the blocks hold whole rows only.

    ``block_m`` does not apply: a block of ``warps`` warps takes as many rows as its lanes
    hold.

    A lane holds vectors ``k * lanes + lane`` of each of its rows, which lie a block's lane
    groups apart, and the group's lanes fold each row's sum of squares by shuffles: no shared
    memory, no barrier. A lane past the last row reads the last row and stores nothing.
    """
    shape = lanes, per_lane, rows
    vec = N // (lanes * per_lane)
    held_n = per_lane * vec
    groups = WARP_LANES // lanes * warps
    M = T.dynamic("m", index)

    @T.prim_func
    def main(
        x: T.Tensor((M, N), dtype),
        weight: T.Tensor((N if has_weight else 1,), dtype),
        y: T.Tensor((M, N), dtype),
    ):
        block = warp_block_rows(lanes, warps, rows)
        with T.Kernel(row_blocks(M, index, N, block), threads=warps * WARP_LANES) as bx:
            tx = T.get_thread_binding()
            lane = tx % lanes
            first = bx * block + tx // lanes
            held = T.alloc_local((rows * held_n,), dtype)
            scale = T.alloc_local((held_n,), dtype)
            out = T.alloc_local((rows * held_n,), dtype)
            part = T.alloc_local((rows,), "float32")
            total = None if whole else M
            load_warp_rows(
                held, scale, x, weight, first, groups, total, lane, shape, vec, has_weight
            )
            normalize_warp_rows(
                held, scale, out, part, shape, vec, N, eps, dtype, has_weight, zero_centered
            )
            store_warp_rows(y, out, first, groups, total, lane, shape, vec)

    return main


def partial_fits(N, N_padded, elem_bytes, block_m, threads, smem_budget) -> bool:
    """Whether a fragment block of *block_m* rows at *threads* threads can take a partial per
    thread, apart from oversubscription."""
    return (
        N_padded == N
        # A thread count that does not divide the row truncates the walk.
        and N_padded % threads == 0
        and N_padded // threads >= 32
        # The staged rows share the block's shared memory with the reduction's scratch, one
        # fp32 a thread.
        and block_m * N_padded * elem_bytes + threads * 4 <= smem_budget
    )


@target_cache(maxsize=32)
def _rms_norm_kernel(
    N, N_padded, eps, dtype, has_weight, index, block_m_cap, whole, smem_budget, zero_centered
):
    """The factory of ``RMSNormKernel``'s programs with *index* offsets; ``block_m_cap`` is the
    largest ``block_m`` whose blocks outnumber the SMs, ``whole`` states that warp-row blocks
    hold whole rows only."""
    col_guard = N_padded != N
    elem_bytes = getattr(torch, dtype).itemsize

    vec = VECTOR_ACCESS_BYTES // elem_bytes
    body = _row_body(N, N_padded, elem_bytes)
    # Whole warp-row blocks stay inside, which the pass cannot prove: it would guard each row.
    unchecked = {tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: whole}

    @tilelang.jit(out_idx=[2], pass_configs=unchecked)
    def _func(block_m, threads):
        if body == "held_row":
            widths = _held_widths(N, elem_bytes)
            if block_m != 1 or threads not in widths:
                raise ValueError(f"a held row of {N} takes one row a block at {widths} threads")
            return _held_row(
                N, eps, dtype, has_weight, threads, vec, index, zero_centered=zero_centered
            )
        if body == "warp_rows":
            # block_m does not apply: a block takes as many rows as its lanes hold.
            lanes, per_lane, rows = warp_row_shape(N, elem_bytes)
            return _warp_rows(
                N,
                eps,
                dtype,
                has_weight,
                lanes,
                per_lane,
                threads // WARP_LANES,
                rows,
                zero_centered,
                index,
                whole,
            )

        # A partial per thread trades the fp32 fragment's N/threads registers,
        # which cap the resident warps, for a serial walk of shared memory. Only
        # blocks that oversubscribe the device pay back the walk, and only once a
        # thread owns 32 elements.
        # A block of several rows may run past the last.
        row_guard = block_m > 1
        M = T.dynamic("m", index)
        per_thread_partial = block_m <= block_m_cap and partial_fits(
            N, N_padded, elem_bytes, block_m, threads, smem_budget
        )

        @T.prim_func
        def main(
            x: T.Tensor((M, N), dtype),
            weight: T.Tensor((N if has_weight else 1,), dtype),
            y: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(row_blocks(M, index, N, block_m), threads=threads) as pid_m:
                x_local = T.alloc_fragment((block_m, N_padded), dtype)
                reduce_width = threads if per_thread_partial else N_padded
                xsq_f32 = T.alloc_fragment((block_m, reduce_width), "float32")
                sumsq = T.alloc_fragment((block_m,), "float32")
                rrms = T.alloc_fragment((block_m,), "float32")

                if per_thread_partial:
                    shared_buf = T.alloc_shared((block_m, N_padded), dtype)
                    T.copy(x[pid_m * block_m, 0], shared_buf)
                    T.clear(xsq_f32)
                    for i, j in T.Parallel(block_m, threads):
                        for k in T.serial(N_padded // threads):
                            v = T.cast(shared_buf[i, k * threads + j], "float32")
                            xsq_f32[i, j] += v * v

                    T.reduce_sum(xsq_f32, sumsq, dim=1)

                    # N, not N_padded: the pad contributes zero to the sum.
                    for i in T.Parallel(block_m):
                        rrms[i] = T.rsqrt(sumsq[i] / float(N) + eps)

                    T.copy(shared_buf, x_local)
                else:
                    for i, j in T.Parallel(block_m, N_padded):
                        if row_guard and col_guard:
                            x_local[i, j] = T.if_then_else(
                                (pid_m * block_m + i < M) & (j < N),
                                x[pid_m * block_m + i, j],
                                T.cast(0.0, dtype),
                            )
                        elif row_guard:
                            x_local[i, j] = T.if_then_else(
                                pid_m * block_m + i < M,
                                x[pid_m * block_m + i, j],
                                T.cast(0.0, dtype),
                            )
                        elif col_guard:
                            x_local[i, j] = T.if_then_else(
                                j < N, x[pid_m * block_m + i, j], T.cast(0.0, dtype)
                            )
                        else:
                            x_local[i, j] = x[pid_m * block_m + i, j]

                    for i, j in T.Parallel(block_m, N_padded):
                        xsq_f32[i, j] = T.cast(x_local[i, j], "float32") * T.cast(
                            x_local[i, j], "float32"
                        )

                    T.reduce_sum(xsq_f32, sumsq, dim=1)

                    # N, not N_padded: the pad contributes zero to the sum.
                    for i in T.Parallel(block_m):
                        rrms[i] = T.rsqrt(sumsq[i] / float(N) + eps)

                # y = x * rrms * weight, written from the fragment holding the row.
                if row_guard:
                    # Every row is scaled in place before the guarded stores, so the weight
                    # loads ahead of the guard.
                    for i, j in T.Parallel(block_m, N_padded):
                        if (not col_guard) or j < N:
                            x_local[i, j] = _scaled(
                                x_local, rrms, weight, i, j, dtype, has_weight, zero_centered
                            )
                    for i, j in T.Parallel(block_m, N_padded):
                        # Nested: `and` between a Python bool and a TIR comparison is not TIR.
                        if pid_m * block_m + i < M:  # noqa: SIM102
                            if (not col_guard) or j < N:
                                y[pid_m * block_m + i, j] = x_local[i, j]
                else:
                    for i, j in T.Parallel(block_m, N_padded):
                        if (not col_guard) or j < N:
                            y[pid_m * block_m + i, j] = _scaled(
                                x_local, rrms, weight, i, j, dtype, has_weight, zero_centered
                            )

        return main

    return _func


class _RMSNormRowsKernel(Kernel, RMSNormFwdInterface):
    """An RMS normalization kernel built per hidden size and dtype, with or without a weight;
    its programs take the row count at launch.

    A subclass names its builder ``_builder(N, eps, dtype, has_weight, index)``, whose program
    takes the launch config as keyword arguments; a builder that also takes a device fact
    overrides ``_compile`` to pass it. A subclass that sets ``serves_zero_centered`` builds a
    body scaling by ``1 + weight`` and overrides ``_compile`` to pass ``zero_centered``. A
    subclass whose program depends on the row count overrides ``m_facts``.
    """

    supported_archs: list[int] = [80, 86, 89, 90]
    preferred_over = frozenset({"rms_norm"})
    # Whether the builder scales by ``1 + weight`` where the call is zero-centered; a body
    # that scales by the weight itself refuses such a call.
    serves_zero_centered = False
    # Whether a program is compiled per device the input is on, its index a launch fact.
    _per_device = False

    @classmethod
    def refusal(cls, call: RMSNormCall) -> str | None:
        rule = whole_row_refusal if cls.serves_zero_centered else whole_row_scale_refusal
        return rule(call) or super().refusal(call)

    @classmethod
    def entry_for(cls, call: RMSNormCall) -> Entry:
        identity = (call.n, call.eps, call.dtype, call.zero_centered)
        return identity, lambda: cls(call.n, call.eps, call.dtype, zero_centered=call.zero_centered)

    def __init__(self, N: int, eps: float, dtype: torch.dtype, *, zero_centered: bool = False):
        """Build for a hidden size and dtype, scaling by ``1 + weight`` where *zero_centered*;
        the row count is a launch argument."""
        super().__init__()
        self.N = N
        self.eps = eps
        self.dtype = dtype
        self.zero_centered = zero_centered
        self.init_config()

    @property
    def autotune_configs(self) -> list[dict]:
        return [self.default_config]

    @property
    def autotune_supply_prog(self):
        # Two rows an SM put blocks on every SM, as a filled launch does, on a small input.
        return dynamic_extent_supply(2 * self.build_target.sm_count)

    def m_facts(self, cfg: dict, m: int) -> tuple:
        """What the program for *m* rows under *cfg* takes from *m*: the offset type by
        default."""
        return (row_index(m, self.N),)

    def forward(self, x: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        """Normalize ``x`` over its trailing ``N`` elements.

        Raises:
            ValueError: Either input is not on a device this kernel's ``devices`` names.
        """
        self._require_devices(x=x, weight=weight)
        rows = x.reshape(-1, self.N)
        has_weight = weight is not None
        # The prim_func keeps its weight parameter without one; it reads nothing from it.
        weight = weight.reshape(self.N) if has_weight else rows.new_empty(1)
        facts = (*self.m_facts(self.config, rows.shape[0]), has_weight)
        if self._per_device:
            # The device the input is on, not whichever is current.
            facts = (*facts, x.device.index)
        return self.program(self._compile, *facts)(rows, weight).reshape(x.shape)

    def _compile(self, cfg: dict, index: str, has_weight: bool):
        """The program with *index* offsets, with or without a weight."""
        self.kernel = kernel = self._builder(self.N, self.eps, self.dtype_str, has_weight, index)
        return kernel(**cfg)


class RMSNormKernel(_RMSNormRowsKernel):
    """RMSNorm kernel.

    The row's width and dtype select one of the module's
    bodies (``_row_body``); rows of at most ``_SHARED_ROW_MAX`` elements share a block.
    """

    preferred_over = frozenset()
    serves_zero_centered = True
    _per_device = True

    # Rows at most this wide share a block of the default 128 threads: one of them gives
    # each thread less than one 16-byte access of a 16-bit dtype.
    _SHARED_ROW_MAX = 512

    def __init__(self, N: int, eps: float, dtype: torch.dtype, *, zero_centered: bool = False):
        # A row sharing a block is held at a power of two, so whole rows tile the fragment.
        self.N_padded = (
            1 << (N - 1).bit_length() if N <= self._SHARED_ROW_MAX else align_up(N, ALIGNMENT)
        )
        super().__init__(N, eps, dtype, zero_centered=zero_centered)

    @functools.cached_property
    def _body(self) -> str:
        return _row_body(self.N, self.N_padded, self.dtype.itemsize)

    @property
    def default_config(self) -> dict:
        config = select_row_config()
        if self._body == "held_row":
            config["threads"] = _held_widths(self.N, self.dtype.itemsize)[0]
        elif self._body == "warp_rows":
            # The fewest threads a block whose resident-block cap still fills the SM's threads;
            # block_m does not apply.
            target = self.build_target
            config["threads"] = target.threads_per_sm // SM_RESIDENT_BLOCKS[target.arch]
        elif self.N_padded <= self._SHARED_ROW_MAX:
            # 2048 elements a block: two 16-byte accesses a thread.
            config["block_m"] = 2048 // self.N_padded
        elif self.N_padded * self.dtype.itemsize > STATIC_SHARED_BYTES:
            config["threads"] = 256
        return config

    @property
    def autotune_configs(self) -> list[dict]:
        """Configs of the body ``_row_body`` chose; the default alone for rows of at most
        ``_SHARED_ROW_MAX`` elements, which L2-warm tuning misranks."""
        if self._body == "held_row":
            return [
                {"block_m": 1, "threads": threads}
                for threads in _held_widths(self.N, self.dtype.itemsize)
            ]
        if self.N_padded <= self._SHARED_ROW_MAX:
            return [self.default_config]
        if self._body == "warp_rows":
            # The block widths the fragment configs offer a row this wide, one row a block.
            configs = select_row_configs(self.N_padded, self.dtype, every_width_past_budget=True)
            return [{"block_m": 1, "threads": t} for t in sorted({c["threads"] for c in configs})]
        if self.default_config["block_m"] > 1:
            return [self.default_config]
        # Past the shared budget the best width still varies with the row.
        return select_row_configs(self.N_padded, self.dtype, every_width_past_budget=True)

    def _warp_block_rows(self, threads: int) -> int:
        """The rows a warp-row block of *threads* threads takes."""
        lanes, _, rows = warp_row_shape(self.N, self.dtype.itemsize)
        return warp_block_rows(lanes, threads // WARP_LANES, rows)

    @property
    def _tuning_rows(self) -> int:
        """Two rows an SM, which put blocks on every SM as a filled launch does, rounded up to
        whole warp-row blocks under every config so no candidate times a partial block."""
        rows = 2 * self.build_target.sm_count
        if self._body == "warp_rows":
            configs = self.tuning_candidates(self.autotune_configs)
            blocks = (self._warp_block_rows(c["threads"]) for c in configs)
            rows = align_up(rows, math.lcm(*blocks))
        return rows

    @property
    def autotune_supply_prog(self):
        return dynamic_extent_supply(self._tuning_rows)

    def m_facts(self, cfg: dict, m: int) -> tuple:
        """``(index, block_m, oversubscribed, whole)`` for *m* rows: the offset type; of the
        fragment body the rows a block and whether its blocks outnumber the SMs; of the
        warp-row body whether its blocks hold whole rows only."""
        index = row_index(m, self.N)
        block_m = cfg["block_m"]
        if self._body == "warp_rows":
            return index, block_m, False, m % self._warp_block_rows(cfg["threads"]) == 0
        if self._body != "fragment":
            return index, block_m, False, False
        if self.N_padded <= self._SHARED_ROW_MAX:
            block_m = min(block_m, 1 << (m - 1).bit_length())
        # Oversubscription decides only whether the block takes a partial per thread.
        fits = partial_fits(
            self.N,
            self.N_padded,
            self.dtype.itemsize,
            block_m,
            cfg["threads"],
            self.build_target.smem_budget,
        )
        return index, block_m, fits and m > block_m * self.build_target.sm_count, False

    def _compile(
        self,
        cfg: dict,
        index: str,
        block_m: int,
        oversubscribed: bool,
        whole: bool,
        has_weight: bool,
        device_index: int,
    ):
        """The program with *index* offsets and *block_m* rows a block, with or without a
        weight, on device *device_index*."""

        def factory(block_m_cap: int):
            return _rms_norm_kernel(
                self.N,
                self.N_padded,
                self.eps,
                self.dtype_str,
                has_weight,
                index,
                block_m_cap,
                whole,
                self.build_target.smem_budget,
                self.zero_centered,
            )

        self.kernel = kernel = factory(block_m if oversubscribed else 0)
        if self._tune_target is None:
            # Each candidate's blocks outnumber the SMs at the tuning rows up to this block_m.
            cap = (self._tuning_rows - 1) // self.build_target.sm_count
            self._tune_target = (factory(cap), cfg)
        return kernel(block_m, cfg["threads"])


@target_cache(maxsize=32)
def _rms_norm_paired_kernel(
    N, eps, dtype, has_weight, threads_per_sm, resident_ctas, zero_centered, index
):
    elem_bytes = getattr(torch, dtype).itemsize
    threads = paired_width(N, elem_bytes)
    # Where the resident-block cap, not the SM's threads, bounds the blocks, the block asks
    # for the cap: unbounded, ptxas takes more registers than the cap's blocks leave a thread
    # and the SM holds fewer of the short rows.
    blocks = resident_ctas if threads_per_sm // threads >= resident_ctas else 1

    @tilelang.jit(out_idx=[2])
    def build():
        return _held_row(
            N,
            eps,
            dtype,
            has_weight,
            threads,
            VECTOR_ACCESS_BYTES // elem_bytes,
            index,
            blocks,
            zero_centered=zero_centered,
        )

    return build


class RMSNormPairedKernel(_RMSNormRowsKernel):
    """RMS normalization holding a row in registers at two 16-byte vectors a thread, scaling by
    the weight or, zero-centered, by one plus it, in a block of 64, 128 or 256 threads.

    It serves two launches: at most one row an SM of rows wider than a warp holds at
    ``_WARP_ROW_VECTORS`` vectors a lane, zero-centered or not; and at least ``_MIN_WAVES``
    resident waves of a call that is not zero-centered.
    """

    _builder = staticmethod(_rms_norm_paired_kernel)
    serves_zero_centered = True
    _MIN_WAVES = 6

    @classmethod
    def refusal(cls, call: RMSNormCall) -> str | None:
        threads = paired_width(call.n, call.dtype.itemsize)
        if threads is None:
            return f"a row of {call.n} is not two vectors a thread of 64 to 256 threads"
        per_sm = min(call.threads_per_sm // threads, SM_RESIDENT_BLOCKS[call.arch])
        wave = per_sm * call.sm_count
        warp_held = call.n * call.dtype.itemsize <= (
            _WARP_ROW_VECTORS * WARP_LANES * VECTOR_ACCESS_BYTES
        )
        one_row_an_sm = call.rows <= call.sm_count and not warp_held
        many_waves = call.rows >= cls._MIN_WAVES * wave and not call.zero_centered
        if not (one_row_an_sm or many_waves):
            return (
                f"{call.rows} rows of {call.n} are neither at most one an SM of rows wider than a "
                f"warp holds, nor {cls._MIN_WAVES} waves of {wave} of a call that is not "
                f"zero-centered"
            )
        return super().refusal(call)

    def _compile(self, cfg: dict, index: str, has_weight: bool):
        """The program with *index* offsets, with or without a weight, sized to the build
        target's SM."""
        target = self.build_target
        self.kernel = kernel = self._builder(
            self.N,
            self.eps,
            self.dtype_str,
            has_weight,
            target.threads_per_sm,
            SM_RESIDENT_BLOCKS[target.arch],
            self.zero_centered,
            index,
        )
        return kernel(**cfg)


@target_cache(maxsize=32)
def _rms_norm_two_pass_kernel(N, eps, dtype, has_weight, threads_per_sm, index):
    elem_bytes = getattr(torch, dtype).itemsize
    vec = VECTOR_ACCESS_BYTES // elem_bytes
    shape_threads, chunk, blocks, paired = _two_pass_shape(N, elem_bytes, threads_per_sm)

    @tilelang.jit(out_idx=[2], compile_flags=csrc_include("streaming_load.h"))
    def _func(threads):
        if threads != shape_threads:
            raise ValueError(f"a row of {N} read twice takes {shape_threads} threads")
        tree = threads * blocks == threads_per_sm
        # Two weight vectors fit the registers a thread keeps with every block the SM's
        # threads admit resident.
        return _two_pass_row(
            N, eps, dtype, has_weight, threads, vec, chunk, blocks, tree, paired, index
        )

    return _func


class RMSNormTwoPassKernel(_RMSNormRowsKernel):
    """Root Mean Square (RMS) normalization reading each row twice: once to sum its squares,
    once to scale it.

    One row a block; the second read finds the row in L1 or L2. Rows of two or more whole
    thread chunks, except two launches ``RMSNormKernel`` holds in registers: rows of two
    vectors a thread in fewer than ``_MIN_WAVES`` waves, and at most four rows an SM of rows
    up to 16384.
    """

    _builder = staticmethod(_rms_norm_two_pass_kernel)
    # Below this many waves, rows of two vectors a thread are faster held in registers.
    _MIN_WAVES = 16

    @classmethod
    def refusal(cls, call: LayerNormCall) -> str | None:
        vec = VECTOR_ACCESS_BYTES // call.dtype.itemsize
        shape = _two_pass_shape(call.n, call.dtype.itemsize, call.threads_per_sm)
        threads, chunk, blocks, paired = shape
        width = threads * chunk * vec
        if call.n % width or call.n < 2 * width:
            return f"a row of {call.n} elements is not two or more {threads}-thread chunks"
        wave = blocks * call.sm_count
        if paired and call.rows < cls._MIN_WAVES * wave:
            return f"{call.rows} rows are fewer than {cls._MIN_WAVES} waves of {wave}"
        # The second read adds latency that four or fewer rows an SM cannot hide.
        if call.n <= 16384 and call.rows <= 4 * call.sm_count:
            return f"{call.rows} rows of {call.n} elements are held in registers"
        return super().refusal(call)

    @property
    def default_config(self) -> dict:
        shape = _two_pass_shape(self.N, self.dtype.itemsize, self.build_target.threads_per_sm)
        return {"threads": shape[0]}

    def _compile(self, cfg: dict, index: str, has_weight: bool):
        """The program with *index* offsets, with or without a weight, sized to the build
        target's SM."""
        threads_per_sm = self.build_target.threads_per_sm
        self.kernel = kernel = self._builder(
            self.N, self.eps, self.dtype_str, has_weight, threads_per_sm, index
        )
        return kernel(**cfg)
