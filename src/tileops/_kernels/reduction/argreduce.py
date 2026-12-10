"""Streaming argmax and argmin kernels.

Values and indices are reduced together so first-index and NaN semantics are
preserved without materializing an input tile. Launch geometry adapts to the
row length; input layout remains the responsibility of the reduction Op layer.
"""

from collections.abc import Callable
from typing import NamedTuple

import tilelang
import tilelang.language as T
import torch
import tvm.tirx as tirx

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import (
    MAX_BLOCK_THREADS,
    MAX_CLUSTER_BLOCKS,
    SM_RESIDENT_BLOCKS,
    STATIC_SHARED_BYTES,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
    WARP_SHUFFLE_STAGES,
)
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops._kernels.reduction._primitives import (
    FRAGMENT_ELEMS_PER_THREAD,
    restore_reduced,
    rows_for_axes,
)
from tileops._kernels.reduction.call_spec import ArgreduceCall, ArgreduceFwdInterface
from tileops._kernels.streaming_load import load16
from tileops._kernels.tiling import align_up, ceil_div

__all__ = [
    "ArgreduceClusterKernel",
    "ArgreduceKernel",
    "ArgreduceSplitKernel",
    "ArgreduceStridedKernel",
]

# Shortest row a whole block takes; shorter rows take a warp's lanes.
_BLOCK_ROW = 4096


def _power_of_two_at_least(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


def _block_width(n: int) -> int:
    """Threads of a block that takes a row of *n*: the register budget's width, at least 256."""
    return min(1024, max(256, _power_of_two_at_least(ceil_div(n, FRAGMENT_ELEMS_PER_THREAD))))


def _holds_whole_vectors(n: int, threads: int, vec: int) -> bool:
    """Whether *threads* hold a row of *n* within the register budget as whole vectors of
    *vec* elements, the same count per thread."""
    return threads * FRAGMENT_ELEMS_PER_THREAD >= n and n % (threads * vec) == 0


def _cluster_span(n: int, cluster: int, vec: int) -> int:
    """Columns of a row of *n* each of *cluster* CTAs takes: whole vectors of *vec* elements,
    so every span starts on a 16-byte boundary."""
    return align_up(ceil_div(n, cluster), vec)


def _scans_pairs(dtype: str, m: int, inner_stride: int) -> bool:
    """Whether the strided program reads a 16-bit float's adjacent outputs as aligned words:
    even output counts and strides keep each pair's word on a 4-byte boundary."""
    return dtype in ("float16", "bfloat16") and m % 2 == 0 and inner_stride % 2 == 0


def _lanes_per_row(n: int) -> int:
    return min(_power_of_two_at_least(n), WARP_LANES)


def _ordering_key(op_kind: str):
    """Build the macro turning one element into the int32 key the reduction ranks by, so PyTorch's
    order (NaN over every number, two NaNs equal, ties to the lower index) is one integer compare.

    The key is the magnitude bits, negated in two's complement when the sign bit is set, which
    sends both zeros to 0; argmin negates the value first. NaN is answered outright, as a
    negative NaN's key does not outrank. Callers bind the key to a local: a macro argument is
    substituted at every mention.
    """
    negate = op_kind == "argmin"

    @T.macro
    def key_of(value):
        cast = T.cast(value, "float32")
        oriented = -cast if negate else cast
        bits = T.reinterpret(oriented, "int32")
        sign = bits >> 31
        # Everything but the sign bit.
        magnitude = T.bitwise_and(bits, T.int32(0x7FFFFFFF))
        ordered = T.bitwise_xor(magnitude, sign) - sign
        # A NaN of either sign takes int32's largest, so no number outranks it and two NaNs tie.
        # Tested on the bits: the simplifier folds a float `v != v` to False.
        return T.if_then_else(magnitude > T.int32(0x7F800000), T.int32(0x7FFFFFFF), ordered)

    return key_of


# Below every float's key, so it loses to any candidate: -inf keys to -0x7F800000.
_IDENTITY_KEY = T.int32(-(2**31))


class _PairOps(NamedTuple):
    set_identity: object
    init_accumulators: object
    update: object
    advance: object
    merge_accumulators: object
    warp_reduce: object


def _make_pair_ops(n: int):
    """Create argreduce-local pair operations shared by all launch paths."""

    @T.macro
    def set_identity(keys, indices, slot):
        keys[slot] = _IDENTITY_KEY
        indices[slot] = T.int32(n)

    @T.macro
    def init_accumulators(keys, indices, num_accumulators):
        for accumulator in T.serial(num_accumulators):
            set_identity(keys, indices, accumulator)

    @T.macro
    def update(keys, indices, slot, candidate_key, candidate_index):
        """Merge a candidate into a slot: higher key wins, an equal key breaks low."""
        if candidate_key > keys[slot] or (
            candidate_key == keys[slot] and candidate_index < indices[slot]
        ):
            keys[slot] = candidate_key
            indices[slot] = T.cast(candidate_index, "int32")

    @T.macro
    def advance(keys, indices, slot, candidate_key, candidate_index):
        """Merge a candidate reached after everything in the slot: one key comparison.

        A streaming loop hands a slot ascending indices, so an equal key cannot win.
        """
        if candidate_key > keys[slot]:
            keys[slot] = candidate_key
            indices[slot] = T.cast(candidate_index, "int32")

    @T.macro
    def merge_accumulators(keys, indices, best_key, best_index, num_accumulators):
        best_key[0] = keys[0]
        best_index[0] = indices[0]
        for accumulator in T.serial(1, num_accumulators):
            update(best_key, best_index, 0, keys[accumulator], indices[accumulator])

    @T.macro
    def warp_reduce(best_key, best_index, stages, width):
        for stage in T.serial(stages):
            mask = T.int32(width // 2) >> stage
            update(
                best_key,
                best_index,
                0,
                T.shfl_xor(best_key[0], mask, width=width),
                T.shfl_xor(best_index[0], mask, width=width),
            )

    return _PairOps(
        set_identity=set_identity,
        init_accumulators=init_accumulators,
        update=update,
        advance=advance,
        merge_accumulators=merge_accumulators,
        warp_reduce=warp_reduce,
    )


def _make_block_reduce(
    ops: _PairOps,
    num_warps: int,
    num_accumulators: int,
):
    """Create the register-to-block pair reduction used by CTA kernels."""

    @T.macro
    def block_reduce(
        keys,
        indices,
        best_key,
        best_index,
        warp_keys,
        warp_indices,
        tx,
    ):
        lane = tx % WARP_LANES
        warp = tx // WARP_LANES

        ops.merge_accumulators(keys, indices, best_key, best_index, num_accumulators)
        ops.warp_reduce(best_key, best_index, WARP_SHUFFLE_STAGES, WARP_LANES)

        if lane == 0:
            warp_keys[warp] = best_key[0]
            warp_indices[warp] = best_index[0]
        T.sync_threads()

        ops.set_identity(best_key, best_index, 0)
        if lane < num_warps:
            best_key[0] = warp_keys[lane]
            best_index[0] = warp_indices[lane]

        if warp == 0:
            ops.warp_reduce(best_key, best_index, WARP_SHUFFLE_STAGES, WARP_LANES)

    return block_reduce


@target_cache(maxsize=64)
def _argreduce_warp_kernel(M: int, N: int, op_kind: str, dtype: str, num_accumulators: int):
    """Build the subgroup-per-row kernel used for ordinary row lengths."""
    lanes = _lanes_per_row(N)
    items_per_iteration = lanes * num_accumulators
    iterations = (N + items_per_iteration - 1) // items_per_iteration
    log_lanes = lanes.bit_length() - 1

    @tilelang.jit(out_idx=[1])
    def _func(block_m: int, threads: int):
        ops = _make_pair_ops(N)
        key_of = _ordering_key(op_kind)

        @T.prim_func
        def main(
            x: T.Tensor[(M, N), dtype],
            out: T.Tensor[(M,), "int64"],  # noqa: F821
        ):
            with T.Kernel(T.ceildiv(M, block_m), threads=threads) as pid:
                tx = T.get_thread_binding()
                row = pid * block_m + tx // lanes
                lane = tx % lanes

                keys = T.alloc_local((num_accumulators,), "int32")
                indices = T.alloc_local((num_accumulators,), "int32")
                candidate = T.alloc_local((1,), "int32")
                best_key = T.alloc_local((1,), "int32")
                best_index = T.alloc_local((1,), "int32")
                ops.init_accumulators(keys, indices, num_accumulators)

                for iteration in T.serial(iterations):
                    for accumulator in T.serial(num_accumulators):
                        index = iteration * items_per_iteration + accumulator * lanes + lane
                        if row < M and index < N:
                            candidate[0] = key_of(x[row, index])
                            ops.advance(keys, indices, accumulator, candidate[0], index)

                ops.merge_accumulators(keys, indices, best_key, best_index, num_accumulators)
                ops.warp_reduce(best_key, best_index, log_lanes, lanes)

                if row < M and lane == 0:
                    out[row] = T.cast(best_index[0], "int64")

        return main

    return _func


@target_cache(maxsize=64)
def _argreduce_output_kernel(
    M: int,
    N: int,
    inner_stride: int,
    op_kind: str,
    dtype: str,
):
    """Build the output-parallel kernel for a contiguous non-last-axis reduction: a thread takes
    outputs (every ``threads``-th of a block's ``block_m``) and walks the strided axis, so
    adjacent threads read adjacent addresses with no transpose. Where the span is one contiguous
    run of each axis position, it is staged in shared memory first in 16-byte vectors.
    """
    elem_bytes = getattr(torch, dtype).itemsize
    vec = VECTOR_ACCESS_BYTES // elem_bytes

    @tilelang.jit(out_idx=[1])
    def _func(block_m: int, threads: int):
        # Got here, not closed over: a builder closes over scalars only.
        extremum2 = tirx.op.Op.get("tl.min2_nan" if op_kind == "argmin" else "tl.max2_nan")
        ops = _make_pair_ops(N)
        key_of = _ordering_key(op_kind)
        per_thread = max(1, block_m // threads)
        span = per_thread * threads
        # Staging needs one contiguous run, no masked tail, and a tile within budget.
        stage = (
            span == block_m
            and M % span == 0
            and inner_stride % span == 0
            and N * span * elem_bytes <= STATIC_SHARED_BYTES
        )
        row_vectors = span // vec
        # A 16-bit float thread takes adjacent output pairs, one word an axis position, and folds
        # them with the packed NaN-propagating min/max: no key, as no other thread merges its
        # pairs. Even rows and strides keep each word aligned.
        pairs = _scans_pairs(dtype, M, inner_stride) and per_thread % 2 == 0

        @T.prim_func
        def main(
            x: T.Tensor[(M * N,), dtype],
            out: T.Tensor[(M,), "int64"],  # noqa: F821
        ):
            with T.Kernel(T.ceildiv(M, span), threads=threads) as pid:
                tx = T.get_thread_binding()
                if pairs:
                    words = T.alloc_local((2 * N,), dtype)
                    extremum = T.alloc_local((2,), dtype)
                    first = T.alloc_local((2,), "int32")
                    result = T.alloc_local((2,), "int64")
                    for q in T.unroll(per_thread // 2):
                        row = pid * span + (q * threads + tx) * 2
                        if row < M:
                            base = (row // inner_stride) * N * inner_stride + row % inner_stride
                            for index in T.unroll(N):
                                for lane in T.vectorized(2):
                                    words[index * 2 + lane] = x[base + index * inner_stride + lane]
                            extremum[T.Ramp(0, 1, 2)] = words[T.Ramp(0, 1, 2)]
                            for index in T.unroll(1, N):
                                extremum[T.Ramp(0, 1, 2)] = tirx.call_intrin(
                                    f"{dtype}x2",
                                    extremum2,
                                    extremum[T.Ramp(0, 1, 2)],
                                    words[T.Ramp(index * 2, 1, 2)],
                                )
                            # Each lane's first position equal to its extremum, or its first NaN.
                            for lane in T.unroll(2):
                                first[lane] = N
                                nan_winner = T.isnan(T.cast(extremum[lane], "float32"))
                                for j in T.unroll(N):
                                    index = N - 1 - j
                                    value = words[index * 2 + lane]
                                    # A NaN extremum equals nothing, so only the NaN test
                                    # matches it. Integer ops keep this branch-free:
                                    # ``T.Or``/``T.And`` lower to ``||``/``&&``, which ptxas
                                    # keeps as branches.
                                    match = T.bitwise_or(
                                        T.cast(value == extremum[lane], "int32"),
                                        T.bitwise_and(
                                            T.cast(nan_winner, "int32"),
                                            T.cast(T.isnan(T.cast(value, "float32")), "int32"),
                                        ),
                                    )
                                    first[lane] = T.if_then_else(match != 0, index, first[lane])
                                result[lane] = T.cast(first[lane], "int64")
                            for lane in T.vectorized(2):
                                out[row + lane] = result[lane]
                    return
                tile = T.alloc_shared((N, span if stage else 1), dtype)
                keys = T.alloc_local((per_thread,), "int32")
                indices = T.alloc_local((per_thread,), "int32")
                candidate = T.alloc_local((1,), "int32")

                if stage:
                    outer = (pid * span) // inner_stride
                    inner = (pid * span) % inner_stride
                    for step in T.unroll(T.ceildiv(N * row_vectors, threads)):
                        v = step * threads + tx
                        if v < N * row_vectors:
                            index = v // row_vectors
                            column = v % row_vectors * vec
                            load16(
                                tile,
                                (index, column),
                                x,
                                outer * N * inner_stride + index * inner_stride + inner + column,
                            )
                    T.sync_threads()

                for slot in T.serial(per_thread):
                    ops.set_identity(keys, indices, slot)

                for index in T.serial(N):
                    for slot in T.serial(per_thread):
                        column = slot * threads + tx
                        if stage:
                            candidate[0] = key_of(tile[index, column])
                            ops.advance(keys, indices, slot, candidate[0], index)
                        else:
                            row = pid * span + column
                            if row < M:
                                offset = (
                                    (row // inner_stride) * N * inner_stride
                                    + index * inner_stride
                                    + row % inner_stride
                                )
                                candidate[0] = key_of(x[offset])
                                ops.advance(keys, indices, slot, candidate[0], index)

                for slot in T.serial(per_thread):
                    row = pid * span + slot * threads + tx
                    if row < M:
                        out[row] = T.cast(indices[slot], "int64")

        return main

    return _func


@target_cache(maxsize=64)
def _argreduce_cta_kernel(
    M: int, N: int, op_kind: str, dtype: str, num_accumulators: int, cluster: int
):
    """Build the block-per-row kernel for long rows, each row split across the ``cluster``
    CTAs of a thread-block cluster (1: one CTA a row)."""
    vec = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
    span = _cluster_span(N, cluster, vec)
    half = dtype in ("float16", "bfloat16")

    @tilelang.jit(out_idx=[1])
    def _func(threads: int):
        # NaN-propagating min/max of a 16-bit float pair (``__hmin2_nan``) and of two scalars;
        # got here, not closed over: a builder closes over scalars only.
        extremum2 = tirx.op.Op.get("tl.min2_nan" if op_kind == "argmin" else "tl.max2_nan")
        extremum1 = tirx.op.Op.get("tl.min_nan" if op_kind == "argmin" else "tl.max_nan")
        num_warps = threads // WARP_LANES
        iterations = (span + threads * num_accumulators - 1) // (threads * num_accumulators)
        held = threads * FRAGMENT_ELEMS_PER_THREAD >= span
        chunks = ceil_div(span, threads * vec)
        if cluster == 1:
            vector_run = _holds_whole_vectors(N, threads, vec)
        else:
            vector_run = held and N % vec == 0
        # Vectors past the span or the row: a partial last chunk, or a span the row ends in.
        ragged = span % (threads * vec) != 0 or span * cluster != N
        pairs = num_warps + (cluster if cluster > 1 else 0)
        # A whole run of 16-bit floats is folded with the packed NaN-propagating min/max and
        # only its winner keyed: the fold finds the extremum, the first lane equal to it (the
        # first NaN when it is NaN) its index, so the order is the key's.
        scan = vector_run and not ragged and half
        run_len = chunks * vec
        # Two folds halve the dependency chain of the packed min/max.
        folds = min(2, run_len // 2)
        ops = _make_pair_ops(N)
        key_of = _ordering_key(op_kind)
        block_reduce = _make_block_reduce(ops, num_warps, num_accumulators)

        @T.prim_func
        def main(
            x: T.Tensor[(M, N), dtype],
            out: T.Tensor[(M,), "int64"],  # noqa: F821
        ):
            with T.Kernel(M * cluster, threads=threads, cluster_dims=cluster) as cta:
                tx = T.get_thread_binding()
                row = cta // cluster
                rank = cta % cluster
                start = rank * span
                # One buffer for the warp pairs and the cluster's pairs: a peer writes its pair
                # while rank 0 still reduces its warps, so no slot may share their storage.
                warp_keys = T.alloc_shared((pairs,), "int32")
                warp_indices = T.alloc_shared((pairs,), "int32")
                run = T.alloc_local((chunks * vec if vector_run else 1,), dtype)
                live = T.alloc_local((chunks if vector_run and ragged else 1,), "bool")
                # ``num_accumulators`` slots either way, so both paths share the block reduction below.
                keys = T.alloc_local((num_accumulators,), "int32")
                indices = T.alloc_local((num_accumulators,), "int32")
                candidate = T.alloc_local((1,), "int32")
                best_key = T.alloc_local((1,), "int32")
                best_index = T.alloc_local((1,), "int32")
                if scan:
                    extremum = T.alloc_local((2 * folds,), dtype)
                    winner = T.alloc_local((1,), dtype)
                    first = T.alloc_local((1,), "int32")
                ops.init_accumulators(keys, indices, num_accumulators)
                if cluster > 1:
                    # Peers write into rank 0 once it runs; their wait overlaps the scan.
                    T.cluster_arrive_relaxed()

                if vector_run:
                    # Every load is issued before the first is consumed; a consume guarded
                    # by the load's branch would hold each load back to its own use.
                    for c in T.unroll(chunks):
                        offset = (c * threads + tx) * vec
                        if ragged:
                            live[c] = offset < span and start + offset < N
                            if live[c]:
                                load16(run, c * vec, x, (row, start + offset))
                        else:
                            load16(run, c * vec, x, (row, start + offset))
                    if scan:
                        pair = f"{dtype}x2"
                        for f in T.unroll(folds):
                            extremum[T.Ramp(2 * f, 1, 2)] = run[T.Ramp(2 * f, 1, 2)]
                        for p in T.unroll(folds, run_len // 2):
                            f = p % folds
                            extremum[T.Ramp(2 * f, 1, 2)] = tirx.call_intrin(
                                pair,
                                extremum2,
                                extremum[T.Ramp(2 * f, 1, 2)],
                                run[T.Ramp(2 * p, 1, 2)],
                            )
                        for f in T.unroll(1, folds):
                            extremum[T.Ramp(0, 1, 2)] = tirx.call_intrin(
                                pair,
                                extremum2,
                                extremum[T.Ramp(0, 1, 2)],
                                extremum[T.Ramp(2 * f, 1, 2)],
                            )
                        winner[0] = tirx.call_intrin(dtype, extremum1, extremum[0], extremum[1])
                        # The first lane equal to the winner, or the first NaN where it is NaN;
                        # ``==`` in the 16-bit type pairs into HSETP2 and holds for -0 == +0.
                        nan_winner = T.isnan(T.cast(winner[0], "float32"))
                        first[0] = run_len
                        for j in T.unroll(run_len):
                            i = run_len - 1 - j
                            match = T.if_then_else(
                                nan_winner, T.isnan(T.cast(run[i], "float32")), run[i] == winner[0]
                            )
                            first[0] = T.if_then_else(match, i, first[0])
                        keys[0] = key_of(winner[0])
                        indices[0] = (
                            start + ((first[0] // vec) * threads + tx) * vec + first[0] % vec
                        )
                    else:
                        # A thread's columns ascend through its run.
                        for c in T.unroll(chunks):
                            for v in T.unroll(vec):
                                offset = (c * threads + tx) * vec
                                candidate[0] = key_of(run[c * vec + v])
                                if ragged:
                                    # Branch-free; a dead lane's unloaded key is discarded here.
                                    candidate[0] = T.if_then_else(
                                        live[c], candidate[0], _IDENTITY_KEY
                                    )
                                ops.advance(keys, indices, 0, candidate[0], start + offset + v)
                else:
                    for iteration in T.serial(iterations):
                        for accumulator in T.serial(num_accumulators):
                            offset = (
                                iteration * threads * num_accumulators + accumulator * threads + tx
                            )
                            if start + offset < N and (cluster == 1 or offset < span):
                                candidate[0] = key_of(x[row, start + offset])
                                ops.advance(
                                    keys, indices, accumulator, candidate[0], start + offset
                                )

                block_reduce(
                    keys,
                    indices,
                    best_key,
                    best_index,
                    warp_keys,
                    warp_indices,
                    tx,
                )
                if cluster == 1:
                    if tx == 0:
                        out[row] = T.cast(best_index[0], "int64")
                else:
                    slot = num_warps + rank
                    T.cluster_wait()
                    if tx == 0:
                        warp_keys[slot] = best_key[0]
                        warp_indices[slot] = best_index[0]
                        if rank != 0:
                            T.copy_cluster(
                                warp_keys[slot : slot + 1], warp_keys[slot : slot + 1], dst_block=0
                            )
                            T.copy_cluster(
                                warp_indices[slot : slot + 1],
                                warp_indices[slot : slot + 1],
                                dst_block=0,
                            )
                    T.cluster_sync()
                    # Warp 0 of rank 0 merges whole: a shuffle needs every lane of the warp.
                    if rank == 0 and tx < WARP_LANES:
                        ops.set_identity(best_key, best_index, 0)
                        if tx < cluster:
                            best_key[0] = warp_keys[num_warps + tx]
                            best_index[0] = warp_indices[num_warps + tx]
                        ops.warp_reduce(best_key, best_index, cluster.bit_length() - 1, cluster)
                        if tx == 0:
                            out[row] = T.cast(best_index[0], "int64")

        return main

    return _func


@target_cache(maxsize=32)
def _argreduce_multicta_partial_kernel(
    M: int,
    N: int,
    op_kind: str,
    dtype: str,
    num_accumulators: int,
):
    """Build the partial stage for rows split across multiple blocks.

    ``ctas_per_row`` is a tuning parameter: the trade between the block's serial
    scan and a wider final pass moves with the shape. The tuner measures this
    stage alone; the final pass grows slowly with the split, so its ranking can
    differ from the pair's at the margin.
    """

    @tilelang.jit(out_idx=[1, 2])
    def _func(threads: int, ctas_per_row: int):
        chunk_size = (N + ctas_per_row - 1) // ctas_per_row
        num_partials = M * ctas_per_row
        num_warps = threads // WARP_LANES
        iterations = (chunk_size + threads * num_accumulators - 1) // (threads * num_accumulators)
        ops = _make_pair_ops(N)
        key_of = _ordering_key(op_kind)
        block_reduce = _make_block_reduce(ops, num_warps, num_accumulators)

        @T.prim_func
        def main(
            x: T.Tensor[(M, N), dtype],
            partial_keys: T.Tensor[(num_partials,), "int32"],  # noqa: F821
            partial_indices: T.Tensor[(num_partials,), "int32"],  # noqa: F821
        ):
            with T.Kernel(num_partials, threads=threads) as partial:
                tx = T.get_thread_binding()
                row = partial // ctas_per_row
                split = partial % ctas_per_row
                chunk_start = split * chunk_size
                chunk_end = T.min(chunk_start + chunk_size, N)

                warp_keys = T.alloc_shared((num_warps,), "int32")
                warp_indices = T.alloc_shared((num_warps,), "int32")
                keys = T.alloc_local((num_accumulators,), "int32")
                indices = T.alloc_local((num_accumulators,), "int32")
                candidate = T.alloc_local((1,), "int32")
                best_key = T.alloc_local((1,), "int32")
                best_index = T.alloc_local((1,), "int32")
                ops.init_accumulators(keys, indices, num_accumulators)

                for iteration in T.serial(iterations):
                    for accumulator in T.serial(num_accumulators):
                        index = (
                            chunk_start
                            + iteration * threads * num_accumulators
                            + accumulator * threads
                            + tx
                        )
                        if index < chunk_end:
                            candidate[0] = key_of(x[row, index])
                            ops.advance(keys, indices, accumulator, candidate[0], index)

                block_reduce(
                    keys,
                    indices,
                    best_key,
                    best_index,
                    warp_keys,
                    warp_indices,
                    tx,
                )
                if tx == 0:
                    partial_keys[partial] = best_key[0]
                    partial_indices[partial] = best_index[0]

        return main

    return _func


@target_cache(maxsize=32)
def _argreduce_multicta_final_kernel(
    M: int,
    N: int,
    ctas_per_row: int,
):
    """Build the final reduction over per-row block partials."""
    num_partials = M * ctas_per_row
    rows_per_block = 8
    threads = rows_per_block * WARP_LANES

    # A lane walks its share of the row's partials, so the split is free to be
    # wider than a warp; reading one partial per lane would drop the rest.
    partials_per_lane = ceil_div(ctas_per_row, WARP_LANES)

    @tilelang.jit(out_idx=[2])
    def _func():
        ops = _make_pair_ops(N)

        @T.prim_func
        def main(
            partial_keys: T.Tensor[(num_partials,), "int32"],  # noqa: F821
            partial_indices: T.Tensor[(num_partials,), "int32"],  # noqa: F821
            out: T.Tensor[(M,), "int64"],  # noqa: F821
        ):
            with T.Kernel(T.ceildiv(M, rows_per_block), threads=threads) as pid:
                tx = T.get_thread_binding()
                row = pid * rows_per_block + tx // WARP_LANES
                lane = tx % WARP_LANES
                best_key = T.alloc_local((1,), "int32")
                best_index = T.alloc_local((1,), "int32")
                ops.set_identity(best_key, best_index, 0)

                for step in T.serial(partials_per_lane):
                    partial = step * WARP_LANES + lane
                    if row < M and partial < ctas_per_row:
                        ops.update(
                            best_key,
                            best_index,
                            0,
                            partial_keys[row * ctas_per_row + partial],
                            partial_indices[row * ctas_per_row + partial],
                        )

                ops.warp_reduce(best_key, best_index, WARP_SHUFFLE_STAGES, WARP_LANES)
                if row < M and lane == 0:
                    out[row] = T.cast(best_index[0], "int64")

        return main

    return _func


class _ArgreduceKernelBase(Kernel, ArgreduceFwdInterface):
    """What the three argmax/argmin programs share: the call they are built from and the
    shape of their result.

    Args:
        call: The call this implementation serves.
    """

    supported_archs: list[int] = [80, 86, 89, 90, 100]
    # Independent (key, index) slots a thread folds into; each program's per-thread
    # stride and its merge of the slots assume it.
    _NUM_ACCUMULATORS = 4

    def __init__(self, call: ArgreduceCall):
        super().__init__(device_index=call.device_index)
        self.call = call
        self.M = call.m
        self.N = call.n
        self.op_kind = call.op_kind
        self.dtype = call.dtype
        self.reduce_axes = call.axes
        self.keepdim = call.keepdim
        self.kernel = self._program(call)
        self.init_config()

    def _program(self, call: ArgreduceCall) -> object:
        """The jit factory this implementation launches."""
        raise NotImplementedError

    def _candidates(self) -> list[dict]:
        raise NotImplementedError

    @property
    def autotune_configs(self) -> list[dict]:
        # Tuning may not come back worse than not tuning, so the default is
        # always among the candidates.
        default = self.default_config
        ranked = self._candidates()
        if default not in ranked:
            ranked.append(default)
        return ranked

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the index of the extremum along *reduce_axes* of *x*.

        Args:
            x: The tensor the op declares, contiguous, on a CUDA device.

        Returns:
            Int64 indices into the reduced axis.

        Raises:
            ValueError: *x* is not on a CUDA device.
        """
        self._require_devices(x=x)
        in_shape = tuple(x.shape)
        y = self._argreduce_rows(rows_for_axes(x, self.reduce_axes))
        return restore_reduced(y, in_shape, self.reduce_axes, self.keepdim)

    def _argreduce_rows(self, x: torch.Tensor) -> torch.Tensor:
        """Run the program over an already-laid-out buffer."""
        raise NotImplementedError


class ArgreduceKernel(_ArgreduceKernelBase):
    """Streaming argmax/argmin of contiguous rows, each held by one warp or one block.

    A row of 4096 or more takes a whole block; a shorter one takes a warp's lanes,
    ``block_m`` rows a block. Rows are the reduced axes moved last.
    """

    general = True

    def _program(self, call: ArgreduceCall) -> object:
        self._cta = call.n >= _BLOCK_ROW
        self._sm_count = call.sm_count
        self._arch = call.arch
        self._threads_per_sm = call.threads_per_sm
        self._regs_per_sm = call.regs_per_sm
        if self._cta:
            return _argreduce_cta_kernel(
                call.m, call.n, call.op_kind, self.dtype_str, self._NUM_ACCUMULATORS, 1
            )
        return _argreduce_warp_kernel(
            call.m, call.n, call.op_kind, self.dtype_str, self._NUM_ACCUMULATORS
        )

    @property
    def default_config(self) -> dict:
        if self._cta:
            # Default to the register budget's width, at least 256 threads. Use eight 16-byte vectors
            # per thread only when that makes the launch resident in one wave, which the
            # default does not, and at least doubles the resident rows.
            wide = _block_width(self.N)
            row_bytes = self.N * self.dtype.itemsize
            narrow = _power_of_two_at_least(ceil_div(row_bytes, 8 * VECTOR_ACCESS_BYTES))
            held, narrow_holds = self._rows_a_wave(wide), self._rows_a_wave(narrow)
            if narrow < wide and held < self.M <= narrow_holds and narrow_holds >= 2 * held:
                return {"threads": narrow}
            return {"threads": wide}
        lanes = _lanes_per_row(self.N)
        target_threads = 256 if self.M >= 8 else max(32, self.M * lanes)
        block_m = max(1, target_threads // lanes)
        return {"block_m": block_m, "threads": block_m * lanes}

    def _rows_a_wave(self, threads: int) -> int:
        """Rows resident at once at *threads* threads a row.

        Registers per thread: four per held 16-byte vector, two per (key, index) slot and
        four for addressing, allocated in units of eight; each of the SM's four schedulers
        holds the warps a quarter of the register file fits.
        """
        vectors = ceil_div(self.N * self.dtype.itemsize, threads * VECTOR_ACCESS_BYTES)
        registers = align_up(4 * vectors + 2 * self._NUM_ACCUMULATORS + 4, 8)
        warps = 4 * (self._regs_per_sm // 4 // (registers * WARP_LANES))
        ctas = min(
            SM_RESIDENT_BLOCKS[self._arch],
            self._threads_per_sm // threads,
            warps // (threads // WARP_LANES),
        )
        return ctas * self._sm_count

    def _candidates(self) -> list[dict]:
        if self._cta:
            return [{"threads": t} for t in (64, 128, 256, 512, 1024)]
        lanes = _lanes_per_row(self.N)
        candidates = []
        for target_threads in (64, 128, 256, 512):
            block_m = max(1, target_threads // lanes)
            candidates.append({"block_m": block_m, "threads": block_m * lanes})
        return candidates

    def _argreduce_rows(self, x: torch.Tensor) -> torch.Tensor:
        return self.program(self._compile)(x)


class ArgreduceClusterKernel(_ArgreduceKernelBase):
    """Argmax/argmin of a few block-per-row rows, each split across the CTAs of one
    thread-block cluster of the architecture's largest size and merged in rank 0's shared
    memory, in one launch.

    It serves rows one block cannot hold as whole vectors and each CTA's span can, while every
    row's cluster gets SMs of its own (``spread_clusters``): past that, clusters share SMs and
    the scan slows.
    """

    supported_archs: list[int] = sorted(MAX_CLUSTER_BLOCKS)
    preferred_over = frozenset({"argreduce_split"})

    @classmethod
    def refusal(cls, call: ArgreduceCall) -> "str | None":
        vec = VECTOR_ACCESS_BYTES // call.dtype.itemsize
        cluster = MAX_CLUSTER_BLOCKS[call.arch]
        longest = MAX_BLOCK_THREADS * FRAGMENT_ELEMS_PER_THREAD
        if (
            call.n < _BLOCK_ROW
            or _cluster_span(call.n, cluster, vec) > longest
            or _holds_whole_vectors(call.n, _block_width(call.n), vec)
        ):
            return (
                f"splits rows of at least {_BLOCK_ROW} that one block cannot hold as whole "
                f"vectors and whose {cluster} spans hold at most {longest} each, got {call.n}"
            )
        # Read last: the other conditions refuse most calls without querying the driver.
        if call.m > call.spread_clusters:
            return (
                f"gives each of at most {call.spread_clusters} rows a cluster on SMs of its own, "
                f"got {call.m}"
            )
        return super().refusal(call)

    def _program(self, call: ArgreduceCall) -> object:
        cluster = MAX_CLUSTER_BLOCKS[call.arch]
        self._span = _cluster_span(call.n, cluster, VECTOR_ACCESS_BYTES // call.dtype.itemsize)
        return _argreduce_cta_kernel(
            call.m, call.n, call.op_kind, self.dtype_str, self._NUM_ACCUMULATORS, cluster
        )

    @property
    def default_config(self) -> dict:
        return {"threads": _block_width(self._span)}

    def _candidates(self) -> list[dict]:
        return [{"threads": t} for t in (64, 128, 256, 512, 1024)]

    def _argreduce_rows(self, x: torch.Tensor) -> torch.Tensor:
        return self.program(self._compile)(x)


class ArgreduceSplitKernel(_ArgreduceKernelBase):
    """Argmax/argmin of a few long rows, each split across blocks and merged in a second launch.

    Splitting trades one block's serial scan for a second pass over the partials. It wins
    while the row is long enough for the scan to dominate that pass and the rows alone
    leave the device underused. The region declines a win on some mid-sized shapes rather
    than take a loss on short ones. The blocks per row are tuned.
    """

    @classmethod
    def refusal(cls, call: ArgreduceCall) -> "str | None":
        # A row shorter than 32768 is a handful of passes, so splitting cannot save more
        # than the second pass costs; past 512 rows the blocks already queue, and
        # splitting only adds the final pass.
        if call.n < 32768 or call.m >= 512:
            return f"splits rows of at least 32768 in fewer than 512 rows, got {call.m} x {call.n}"
        return super().refusal(call)

    def _program(self, call: ArgreduceCall) -> object:
        return _argreduce_multicta_partial_kernel(
            call.m, call.n, call.op_kind, self.dtype_str, self._NUM_ACCUMULATORS
        )

    @property
    def default_config(self) -> dict:
        # Only a default: the best split moves with the shape by more than an order of
        # magnitude.
        split = min(16, self._max_split())
        return {"threads": 256, "ctas_per_row": split}

    def _candidates(self) -> list[dict]:
        ceiling = self._max_split()
        splits = sorted({c for c in (4, 8, 16, 32, 64) if c <= ceiling} or {1})
        return [{"threads": t, "ctas_per_row": c} for t in (128, 256, 512) for c in splits]

    def _max_split(self) -> int:
        """The most blocks a row may split into: a chunk shorter than 512 cannot
        amortize its share of the final pass."""
        return max(1, self.N // 512)

    def _argreduce_rows(self, x: torch.Tensor) -> torch.Tensor:
        return self.program(self._launcher)(x)

    def _launcher(self, cfg: dict) -> Callable:
        """The per-block partials *cfg* splits each row into, then their merge."""
        ctas_per_row = cfg.get("ctas_per_row", 1)
        partial = CompiledProgram(self.kernel(cfg["threads"], ctas_per_row))
        final = CompiledProgram(_argreduce_multicta_final_kernel(self.M, self.N, ctas_per_row)())

        def launch(x: torch.Tensor) -> torch.Tensor:
            return final(*partial(x))

        return launch


class ArgreduceStridedKernel(_ArgreduceKernelBase):
    """Argmax/argmin along a short strided axis, read in place without a transpose.

    A thread takes an output element and walks the axis, which reads the original buffer
    coalesced. That pays only while the walk is short.
    """

    @classmethod
    def refusal(cls, call: ArgreduceCall) -> "str | None":
        # A thread walks the whole axis, which pays only while the walk is short; it loses
        # from 32 positions up.
        if call.inner_stride <= 1 or call.n > 16:
            return "serves a strided axis of at most 16 positions"
        return super().refusal(call)

    def _program(self, call: ArgreduceCall) -> object:
        return _argreduce_output_kernel(
            call.m, call.n, call.inner_stride, call.op_kind, self.dtype_str
        )

    @property
    def default_config(self) -> dict:
        # A thread that scans output pairs keeps 16 bytes in flight at each axis position:
        # one word a pair, each pair's load coalesced across the warp, as many pairs as a
        # 16-byte vector holds. The width, 128 threads, is measured, not derived: on the 3d
        # benchmark rows at 16 bytes a position, 128 threads beat 256. block_m follows.
        if _scans_pairs(self.dtype_str, self.M, self.call.inner_stride):
            narrow = 128
            per_thread = VECTOR_ACCESS_BYTES // self.dtype.itemsize
            return {"block_m": narrow * per_thread, "threads": narrow}
        # Otherwise, two outputs a thread over 256 threads beat four over 128 while every
        # block is resident at once and the axis has four positions or more, or once each
        # output's walk reads 24 bytes or more.
        block_m, wide = 512, 256
        target = self.build_target
        resident = target.sm_count * (target.threads_per_sm // wide)
        one_wave = ceil_div(self.M, block_m) <= resident
        long_walk = self.N * self.dtype.itemsize >= 24
        threads = wide if (one_wave and self.N >= 4) or long_walk else 128
        return {"block_m": block_m, "threads": threads}

    def _candidates(self) -> list[dict]:
        return [
            {"block_m": threads * per_thread, "threads": threads}
            for threads in (128, 256, 512)
            for per_thread in (1, 2, 4)
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Walk the strided axis of *x* in its own layout; see the base ``forward``."""
        self._require_devices(x=x)
        y = self.program(self._compile)(x.reshape(-1))
        return restore_reduced(y, tuple(x.shape), self.reduce_axes, self.keepdim)
