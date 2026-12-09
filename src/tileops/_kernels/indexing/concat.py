"""Concatenation along one axis: every input copied into its columns of the output rows."""

import math
from typing import ClassVar

import tilelang
import tilelang.language as T
import torch
from tvm import DataType

from tileops._csrc import csrc_include
from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS, VECTOR_ACCESS_BYTES
from tileops._kernels.indexing.call_spec import ConcatCall, ConcatFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.streaming_load import load16_evict_last, load16_evict_last_if

__all__ = ["ConcatKernel"]

# The inputs one launch copies: `_concat_kernel` declares that many tensor slots, x0 to x3,
# and `ConcatKernel.forward` groups the inputs by it.
_SLOTS = 4
# The threads of a CTA: small CTAs spread a decode row's few hundred vectors over the SMs, and
# 128 divides every architecture's per-SM thread limit.
_THREADS = 128
# The float32 elements of one 16-byte vector: an output vector of the widening program, and the
# width of the output view `ConcatKernel.forward` passes it.
_LANES = VECTOR_ACCESS_BYTES // 4
# The 16-bit elements a thread of the widening program reads at once, one 16-byte vector, which
# widen into two output vectors; `ConcatKernel.forward` takes the program for rows of whole groups.
_GROUP = VECTOR_ACCESS_BYTES // 2
# The widening program's shared stage places output vectors in pairs, one pair a group.
assert _GROUP == 2 * _LANES
# Groups a thread of the widening program reads, one CTA width apart, before its first
# conversion, so the second group's row lookup overlaps the first read.
_WIDEN_PER_THREAD = 2


@target_cache(maxsize=64)
def _concat_kernel(vec, dtypes, out_dtype, per_thread, widths=None, index="int64"):
    """One launch: up to ``_SLOTS`` inputs copied into the output viewed as ``[rows, total, vec]``.

    Input ``k``, viewed as ``[rows, cols_k, vec]``, lands at the vectors from ``base`` plus the
    widths of the inputs before it. Each thread copies ``per_thread[k]`` of its vectors, one
    CTA width apart. Rows are dynamic. Without *widths*, the widths and ``base`` are dynamic
    arguments; with *widths* = ``(cols, total, base)`` they are compiled in, and every CTA runs
    every input's copy predicated on the column tile being that input's. That program takes the
    output and inputs flat, with the row count as an argument, and computes each element offset
    in *index*.
    """
    n = len(dtypes)
    assert n <= _SLOTS, f"a launch copies at most {_SLOTS} inputs, got {n}"
    rows = T.dynamic("rows", "int64")
    if widths is None:
        total = T.dynamic("total", "int64")
        cols = [T.dynamic(f"cols{k}", "int64") for k in range(n)]
        fixed_base = 0
    else:
        cols, total, fixed_base = list(widths[0]), widths[1], widths[2]
    # Input k owns the column tiles from first[k] to first[k + 1], so a CTA's input is a
    # compare of its tile index, the same for every thread of the CTA.
    first, offset = [0], [0]
    for k in range(n):
        first.append(first[k] + T.ceildiv(cols[k], _THREADS * per_thread[k]))
        offset.append(offset[k] + cols[k])
    # An input whose vector is a whole 16-byte access reads it with an L2 hint.
    whole = [vec * DataType(d).bits == VECTOR_ACCESS_BYTES * 8 for d in dtypes]
    # TileLang lowers a vector assignment from a local array to 4-byte stores; its st.global
    # intrinsic of the vector's width writes the vector in one instruction.
    store_bits = vec * DataType(out_dtype).bits
    store, word = {
        32: (T.stg32, "uint32"),
        64: (T.stg64, "uint32x2"),
        128: (T.stg128, "uint32x4"),
    }.get(store_bits, (None, None))

    def slot(k):
        return T.Tensor((rows, cols[k], vec), dtypes[k]) if k < n else None

    @T.macro
    def copy(out, x, k, t, r, base):
        if t >= first[k] and t < first[k + 1]:
            held = T.alloc_local((per_thread[k], vec), dtypes[k])
            conv = T.alloc_local((vec,), out_dtype)
            lane = (t - first[k]) * _THREADS * per_thread[k] + T.get_thread_binding()
            # Every read of the thread issues before its first write.
            for u in T.unroll(per_thread[k]):
                c = lane + u * _THREADS
                if c < cols[k]:
                    if whole[k]:
                        # Evict-last: the read lines stay in L2 while the output's lines go first.
                        load16_evict_last(held, (u, 0), x, (r, c, 0))
                    else:
                        for v in T.vectorized(vec):
                            held[u, v] = x[r, c, v]
            for u in T.unroll(per_thread[k]):
                c = lane + u * _THREADS
                if c < cols[k]:
                    for v in T.vectorized(vec):
                        conv[v] = T.cast(held[u, v], out_dtype)
                    if store is None:
                        for v in T.vectorized(vec):
                            out[r, base + offset[k] + c, v] = conv[v]
                    else:
                        value = conv[0] if vec == 1 else conv[0:vec]
                        store(out[r, base + offset[k] + c, 0:vec], T.reinterpret(value, word))

    read_bits = [vec * DataType(d).bits for d in dtypes]
    loads = {32: T.ldg32, 64: T.ldg64}

    def flat_slot(k):
        return T.Tensor((T.dynamic(f"length{k}", index),), dtypes[k]) if k < n else None

    @T.macro
    def read_predicated(held, x, k, t, r):
        lane = (t - first[k]) * _THREADS * per_thread[k] + T.get_thread_binding()
        # FIXME(staged-rollout): an int32 program's element offsets pass through locals.
        #
        # Broken invariant: an access indexes its buffer with the offset expression.
        # Why: TileLang widens an index expression on a dynamic row to 64 bits; a value read
        #      from a local keeps the local's type.
        # Cleanup: index directly once TileLang keeps an int32 index expression in int32.
        at = T.alloc_local((per_thread[k],), index)
        for u in T.unroll(per_thread[k]):
            c = lane + u * _THREADS
            at[u] = (T.cast(r, index) * cols[k] + T.cast(c, index)) * vec
            mine = t >= first[k] and t < first[k + 1] and c < cols[k]
            if whole[k]:
                # Evict-last: the read lines stay in L2 while the output's lines go first.
                load16_evict_last_if(held, (u, 0), x, (at[u],), mine)
            elif read_bits[k] in loads:
                # TileLang reads `x[at[u] + v]` one element at a time: it cannot tell that an
                # offset held in a local is a multiple of the vector.
                raw = loads[read_bits[k]](x[at[u] : at[u] + vec], mine)
                held[u, 0:vec] = T.reinterpret(raw, f"{dtypes[k]}x{vec}")
            elif mine:
                for v in T.vectorized(vec):
                    held[u, v] = x[at[u] + v]

    @T.macro
    def write_predicated(out, held, k, t, r):
        conv = T.alloc_local((vec,), out_dtype)
        # Offsets in locals, as in `read_predicated`.
        at = T.alloc_local((per_thread[k],), index)
        lane = (t - first[k]) * _THREADS * per_thread[k] + T.get_thread_binding()
        for u in T.unroll(per_thread[k]):
            c = lane + u * _THREADS
            at[u] = (T.cast(r, index) * total + T.cast(c + fixed_base + offset[k], index)) * vec
            mine = t >= first[k] and t < first[k + 1] and c < cols[k]
            for v in T.vectorized(vec):
                conv[v] = T.cast(held[u, v], out_dtype)
            if store is None:
                if mine:
                    for v in T.vectorized(vec):
                        out[at[u] + v] = conv[v]
            else:
                value = conv[0] if vec == 1 else conv[0:vec]
                store(out[at[u] : at[u] + vec], T.reinterpret(value, word), mine)

    @T.prim_func
    def concat(
        out: T.Tensor((rows, total, vec), out_dtype),  # type: ignore
        base: T.int64,  # type: ignore
        x0: slot(0),  # type: ignore
        x1: slot(1) = None,  # type: ignore
        x2: slot(2) = None,  # type: ignore
        x3: slot(3) = None,  # type: ignore
    ):
        # Column tiles vary fastest, so consecutive CTAs walk an output row in order.
        with T.Kernel(first[n], rows, threads=_THREADS) as (bx, r):
            t = T.cast(bx, "int64")
            copy(out, x0, 0, t, r, base)
            if n > 1:
                copy(out, x1, 1, t, r, base)
            if n > 2:
                copy(out, x2, 2, t, r, base)
            if n > 3:
                copy(out, x3, 3, t, r, base)

    @T.prim_func
    def concat_fixed(
        out: T.Tensor((T.dynamic("length", index),), out_dtype),  # type: ignore
        count: T.int32,  # type: ignore
        x0: flat_slot(0),  # type: ignore
        x1: flat_slot(1) = None,  # type: ignore
        x2: flat_slot(2) = None,  # type: ignore
        x3: flat_slot(3) = None,  # type: ignore
    ):
        with T.Kernel(first[n], count, threads=_THREADS) as (t, r):
            # Every input's reads issue before the first write, as in `copy`.
            held = [T.alloc_local((per_thread[k], vec), dtypes[k]) for k in range(n)]
            read_predicated(held[0], x0, 0, t, r)
            if n > 1:
                read_predicated(held[1], x1, 1, t, r)
            if n > 2:
                read_predicated(held[2], x2, 2, t, r)
            if n > 3:
                read_predicated(held[3], x3, 3, t, r)
            write_predicated(out, held[0], 0, t, r)
            if n > 1:
                write_predicated(out, held[1], 1, t, r)
            if n > 2:
                write_predicated(out, held[2], 2, t, r)
            if n > 3:
                write_predicated(out, held[3], 3, t, r)

    return tilelang.compile(
        concat if widths is None else concat_fixed,
        out_idx=[],
        compile_flags=csrc_include("streaming_load.h"),
        # Every access is inside its tensor by the `c < cols[k]` guard; the checks TileLang
        # would add for the dynamic `base` repeat it on each store.
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
    )


def _row_divisor(total: int) -> tuple[int, int]:
    """The ``(mul, shr)`` that divide a position by *total* in 32 bits.

    The row of a position below 2**31 is (position * mul) >> (32 + shr); ``mul`` is 0 for rows
    of one position.
    """
    if total == 1:
        return 0, 0
    shift = (total - 1).bit_length()
    return -(-(1 << (31 + shift)) // total), shift - 1


def _row_of(position, mul, shr):
    """The row of an int32 *position* in a program, from the ``(mul, shr)`` of `_row_divisor`."""
    high = T.call_pure_extern("uint32", "__umulhi", T.cast(position, "uint32"), mul)
    return T.if_then_else(mul == 0, position, T.cast(T.shift_right(high, shr), "int32"))


@target_cache(maxsize=64)
def _concat_flat_kernel(vec, dtype, n, per_thread, resident, widths=None):
    """One launch of ``n`` same-dtype inputs over the flat output, viewed as ``rows * total``
    16-byte vectors cut into runs of ``_THREADS * per_thread``, one a CTA, so a warp's stores
    fill whole lines. A vector's row is its position times ``mul``, high word, shifted by
    ``shr`` (the position itself where ``mul`` is 0); its input is a compare of its column.

    Without *resident*, each input's load of a vector issues into its own registers. With it,
    for one or two inputs, a vector is one load from the address its column compare picks, and
    nvcc holds the program to *resident* CTAs an SM.

    With *widths* = ``(cols, total)``, those are compiled in: the program takes no ``mul``,
    ``shr`` or widths, and a vector's row is its position divided by the constant ``total``.
    Rows stay dynamic.
    """
    rows = T.dynamic("rows", "int32")
    if widths is None:
        total = T.dynamic("total", "int32")
        cols = [T.dynamic(f"cols{k}", "int32") for k in range(n)]
    else:
        cols, total = list(widths[0]), widths[1]
    offset = [0]
    for k in range(n):
        offset.append(offset[k] + cols[k])

    def slot(k):
        return T.Tensor((rows, cols[k], vec), dtype) if k < n else None

    def inside(k, col):
        return col < offset[k + 1] if k == 0 else T.And(col >= offset[k], col < offset[k + 1])

    @T.macro
    def load(x, k, held, u, row, col):
        if inside(k, col):
            # Evict-last, as the per-row program reads a whole vector.
            load16_evict_last(held, (u, 0), x, (row, col - offset[k], 0))

    @T.macro
    def pick(k, held, value, u, col):
        if inside(k, col):
            for v in T.vectorized(vec):
                value[v] = held[u, v]

    @T.macro
    def copy(out, x0, x1, x2, x3, bx, mul, shr):
        row = T.alloc_local((per_thread,), "int32")
        col = T.alloc_local((per_thread,), "int32")
        for u in T.unroll(per_thread):
            g = (bx * per_thread + u) * _THREADS + T.get_thread_binding()
            row[u] = _row_of(g, mul, shr) if widths is None else g // total
            col[u] = g - row[u] * total
        # Every read of the thread issues before its first write.
        if resident is not None:
            # The address pick below reads input 1 for every column past input 0.
            assert n <= 2, f"the held program copies one or two inputs, got {n}"
            T.annotate_min_blocks_per_sm(resident)
            held = T.alloc_local((per_thread, vec), dtype)
            for u in T.unroll(per_thread):
                if row[u] < rows:
                    T.call_extern(
                        "handle",
                        "tileops::load16_evict_last",
                        T.address_of(held[u, 0]),
                        T.address_of(x0[row[u], col[u], 0])
                        if n == 1
                        else T.if_then_else(
                            col[u] < offset[1],
                            T.address_of(x0[row[u], col[u], 0]),
                            T.address_of(x1[row[u], col[u] - offset[1], 0]),
                        ),
                    )
            for u in T.unroll(per_thread):
                if row[u] < rows:
                    T.stg128(out[row[u], col[u], 0:vec], T.reinterpret(held[u, 0:vec], "uint32x4"))
        else:
            # One register array an input: the loads of a vector's inputs, of which one
            # reads, write different registers and issue together.
            held0 = T.alloc_local((per_thread, vec), dtype)
            held1 = T.alloc_local((per_thread, vec), dtype)
            held2 = T.alloc_local((per_thread, vec), dtype)
            held3 = T.alloc_local((per_thread, vec), dtype)
            value = T.alloc_local((vec,), dtype)
            for u in T.unroll(per_thread):
                if row[u] < rows:
                    load(x0, 0, held0, u, row[u], col[u])
                    if n > 1:
                        load(x1, 1, held1, u, row[u], col[u])
                    if n > 2:
                        load(x2, 2, held2, u, row[u], col[u])
                    if n > 3:
                        load(x3, 3, held3, u, row[u], col[u])
            for u in T.unroll(per_thread):
                if row[u] < rows:
                    pick(0, held0, value, u, col[u])
                    if n > 1:
                        pick(1, held1, value, u, col[u])
                    if n > 2:
                        pick(2, held2, value, u, col[u])
                    if n > 3:
                        pick(3, held3, value, u, col[u])
                    T.stg128(out[row[u], col[u], 0:vec], T.reinterpret(value[0:vec], "uint32x4"))

    @T.prim_func
    def concat(
        out: T.Tensor((rows, total, vec), dtype),  # type: ignore
        mul: T.uint32,  # type: ignore
        shr: T.uint32,  # type: ignore
        x0: slot(0),  # type: ignore
        x1: slot(1) = None,  # type: ignore
        x2: slot(2) = None,  # type: ignore
        x3: slot(3) = None,  # type: ignore
    ):
        with T.Kernel(T.ceildiv(rows * total, _THREADS * per_thread), threads=_THREADS) as bx:
            copy(out, x0, x1, x2, x3, bx, mul, shr)

    @T.prim_func
    def concat_fixed(
        out: T.Tensor((rows, total, vec), dtype),  # type: ignore
        x0: slot(0),  # type: ignore
        x1: slot(1) = None,  # type: ignore
        x2: slot(2) = None,  # type: ignore
        x3: slot(3) = None,  # type: ignore
    ):
        with T.Kernel(T.ceildiv(rows * total, _THREADS * per_thread), threads=_THREADS) as bx:
            copy(out, x0, x1, x2, x3, bx, 0, 0)

    return tilelang.compile(
        concat if widths is None else concat_fixed,
        out_idx=[],
        compile_flags=csrc_include("streaming_load.h"),
        # Every access is inside its tensor by the row and column compares.
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
    )


@target_cache(maxsize=64)
def _concat_widen_kernel(f16, evict_last):
    """One launch of ``len(f16)`` 16-bit inputs widened into a float32 output, over the flat output.

    The output, viewed as groups of ``_GROUP`` elements, is cut into runs of ``_THREADS *
    _WIDEN_PER_THREAD`` groups, one a CTA. A thread reads ``_WIDEN_PER_THREAD`` groups, one CTA
    width apart, each one 16-byte load from the input its column picks; widens them to float32
    into shared memory; and after one barrier the CTA stores its run as 16-byte vectors at
    thread stride, so a warp's stores fill lines. Inputs are flat int16 views; ``f16[k]`` says
    input ``k`` is float16, else bfloat16. A group's row is its position times ``mul``, high
    word, shifted by ``shr`` (the position itself where ``mul`` is 0).

    With *evict_last*, each read is evict-last in L2; without it, a read-only load.
    """
    n = len(f16)
    lens = [T.dynamic(f"len{k}", "int32") for k in range(n)]
    vectors = T.dynamic("vectors", "int32")
    per_thread = _WIDEN_PER_THREAD
    run = _THREADS * per_thread
    pair = _GROUP // _LANES

    def slot(k):
        return T.Tensor((lens[k],), "int16") if k < n else None

    def pick(k, values):
        out = values[n - 1]
        for j in range(n - 2, -1, -1):
            out = T.if_then_else(k == j, values[j], out)
        return out

    # The inputs that are float16, as bits; the rest are bfloat16.
    mask = sum(1 << j for j in range(n) if f16[j])

    @T.prim_func
    def concat(
        out: T.Tensor((vectors, _LANES), "float32"),  # type: ignore
        rows: T.int32,  # type: ignore
        c0: T.int32,  # type: ignore
        c1: T.int32,  # type: ignore
        c2: T.int32,  # type: ignore
        c3: T.int32,  # type: ignore
        mul: T.uint32,  # type: ignore
        shr: T.uint32,  # type: ignore
        x0: slot(0),  # type: ignore
        x1: slot(1) = None,  # type: ignore
        x2: slot(2) = None,  # type: ignore
        x3: slot(3) = None,  # type: ignore
    ):
        with T.Kernel(T.ceildiv(vectors, pair * run), threads=_THREADS) as bx:
            tid = T.get_thread_binding()
            # 8 KiB, fixed, below the 48 KiB of static shared memory every architecture allows.
            stage = T.alloc_shared((run * _GROUP,), "float32")
            raw = T.alloc_local((per_thread, _GROUP), "int16")
            vals = T.alloc_local((_LANES,), "float32")
            wide = T.alloc_local((_LANES,), "float32")
            # Per group: its row, its input, and its first element's offset in that input.
            at = T.alloc_local((per_thread, 3), "int32")
            cols = (c0, c1, c2, c3)[:n]
            offset = [0, c0, c0 + c1, c0 + c1 + c2, c0 + c1 + c2 + c3][: n + 1]
            xs = (x0, x1, x2, x3)
            # Every read of the thread issues before its first conversion.
            for p in T.unroll(per_thread):
                g = (bx * per_thread + p) * _THREADS + tid
                at[p, 0] = _row_of(g, mul, shr)
                col = g - at[p, 0] * offset[n]
                at[p, 1] = (
                    sum(T.if_then_else(col >= offset[j], 1, 0) for j in range(1, n)) if n > 1 else 0
                )
                at[p, 2] = (at[p, 0] * pick(at[p, 1], cols) + col - pick(at[p, 1], offset)) * _GROUP
                if at[p, 0] < rows:
                    T.call_extern(
                        "handle",
                        "tileops::load16_evict_last" if evict_last else "tileops::load16_nc",
                        T.address_of(raw[p, 0]),
                        pick(at[p, 1], [T.address_of(xs[j][at[p, 2]]) for j in range(n)]),
                    )
            for p in T.unroll(per_thread):
                if at[p, 0] < rows:
                    for h in T.unroll(pair):
                        # Each element widens on its own; the half group then goes to the stage
                        # as one vector.
                        for v in T.unroll(_LANES):
                            half = T.cast(raw[p, h * _LANES + v], "uint16")
                            bf = T.reinterpret(
                                T.shift_left(T.cast(half, "uint32"), T.uint32(16)), "float32"
                            )
                            hf = T.cast(T.reinterpret(half, "float16"), "float32")
                            wide[v] = (
                                (hf if mask else bf)
                                if mask in (0, (1 << n) - 1)
                                else T.if_then_else(
                                    T.bitwise_and(T.shift_right(mask, at[p, 1]), 1) == 1, hf, bf
                                )
                            )
                        for v in T.vectorized(_LANES):
                            # Swizzled slots, so a quarter warp's 8 lanes hit 8 bank groups here
                            # and in the reads below.
                            stage[
                                p * _THREADS * _GROUP
                                + T.bitwise_xor(
                                    pair * tid + h, T.bitwise_and(T.shift_right(tid, 2), 1)
                                )
                                * _LANES
                                + v
                            ] = wide[v]
            T.sync_threads()
            for u in T.unroll(pair * per_thread):
                o = bx * (pair * run) + u * _THREADS + tid
                if o < vectors:
                    for v in T.vectorized(_LANES):
                        vals[v] = stage[
                            T.bitwise_xor(
                                u * _THREADS + tid, T.bitwise_and(T.shift_right(tid, 3), 1)
                            )
                            * _LANES
                            + v
                        ]
                    T.stg128(out[o, 0:_LANES], T.reinterpret(vals[0:_LANES], "uint32x4"))

    return tilelang.compile(
        concat,
        out_idx=[],
        compile_flags=csrc_include("streaming_load.h"),
        pass_configs={
            # Every access is inside its tensor by the row and vector compares.
            tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
            # The stage's one barrier is written in the body, outside every branch.
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
    )


class ConcatKernel(Kernel, ConcatFwdInterface):
    """Each input copied into its columns of the output rows, converted on the way.

    Viewed as ``[rows, total]``, the output takes input ``j`` at the columns after the
    previous inputs'. A vector is the most elements, up to 16 bytes of the widest dtype, that
    divide every input's row width. Three programs, chosen in `forward`:

    - `_concat_widen_kernel`: 16-bit inputs widened into float32, past one resident wave.
    - `_concat_flat_kernel`: unconverted 16-byte vectors into rows that end inside a line,
      past one resident wave.
    - `_concat_kernel`: otherwise; a CTA copies one column tile of one input row, ``_SLOTS``
      inputs a launch.
    """

    # Vectors a thread of the flat program copies by default, one CTA width apart, so the
    # second row lookup overlaps the first read.
    _FLAT_PER_THREAD: ClassVar[int] = 2

    @classmethod
    def entry_for(cls, call: ConcatCall) -> Entry:
        widest = max(d.itemsize for d in (*call.dtypes, call.out_dtype))
        vec = math.gcd(*call.widths, VECTOR_ACCESS_BYTES // widest)
        args = (call.dim, vec, call.dtypes, call.out_dtype)
        index = call.device_index
        return (*args, index), lambda: cls(*args, device_index=index)

    def __init__(
        self,
        dim: int,
        vec: int,
        dtypes: tuple[torch.dtype, ...],
        out_dtype: torch.dtype,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.dim, self.vec, self.dtypes, self.dtype = dim, vec, dtypes, out_dtype
        self.init_config()

    def _compile(
        self,
        cfg: dict,
        dtypes: tuple[str, ...],
        per_thread: tuple[int, ...],
        widths: tuple[tuple[int, ...], int, int] | None = None,
        index: str = "int64",
    ):
        """The program of a launch whose inputs have *dtypes* and *per_thread* vectors; with
        *widths* = ``(cols, total, base)``, those are compiled in, and element offsets are
        computed in *index*."""
        return _concat_kernel(self.vec, dtypes, self.dtype_str, per_thread, widths, index)

    def _compile_widen(self, cfg: dict, f16: tuple[bool, ...], evict_last: bool):
        """The program of one launch of 16-bit inputs widened into float32.

        Input ``k`` is float16 where ``f16[k]`` is true, else bfloat16; with *evict_last*, each
        read is evict-last in L2.
        """
        return _concat_widen_kernel(f16, evict_last)

    def _compile_flat(
        self,
        cfg: dict,
        inputs: int,
        per_thread: int,
        resident: int | None,
        widths: tuple[tuple[int, ...], int] | None = None,
    ):
        """The program of one launch of *inputs* inputs over the flat output; with *widths* =
        ``(cols, total)``, those are compiled in."""
        return _concat_flat_kernel(self.vec, self.dtype_str, inputs, per_thread, resident, widths)

    def forward(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        shape = list(tensors[0].shape)
        shape[self.dim] = sum(t.shape[self.dim] for t in tensors)
        out = torch.empty(shape, dtype=self.dtype, device=tensors[0].device)
        rows = math.prod(shape[: self.dim])
        # A 1-D concat joins token counts, so only a later dimension compiles widths in.
        last_dim = len(shape) > 1 and self.dim % len(shape) == len(shape) - 1
        widths = [math.prod(t.shape[self.dim :]) // self.vec for t in tensors]
        flat = out.view(rows, sum(widths), self.vec)
        views = [t.view(rows, w, self.vec) for t, w in zip(tensors, widths, strict=True)]
        # An input of width 0 holds no element, so no launch carries it and no grid is empty.
        present = [j for j, w in enumerate(widths) if w]
        groups = [present[first : first + _SLOTS] for first in range(0, len(present), _SLOTS)]
        target = self.build_target
        # The CTAs the device's thread limit keeps on one SM, and on all of them at once.
        resident_ctas = target.threads_per_sm // _THREADS
        wave = target.sm_count * resident_ctas
        # The vectors of each input that hold 16 bytes.
        most = [VECTOR_ACCESS_BYTES // (self.vec * d.itemsize) for d in self.dtypes]
        total = sum(widths)
        # The widening program: 16-bit inputs into float32 in one launch past one resident
        # wave, whose bytes pass L2 or whose rows are all narrower than a CTA (per-row tiles
        # would leave most threads idle), in whole groups, indexed in int32.
        elems = [widths[j] * self.vec for j in range(len(tensors))]
        groups_total = sum(elems) // _GROUP
        run = _THREADS * _WIDEN_PER_THREAD
        # Per-row tiles of one vector a thread fill more CTAs than one resident wave holds.
        past_wave = rows * sum(-(-widths[j] // _THREADS) for j in present) > wave
        # The call's inputs and output do not fit in L2 together.
        past_l2 = sum(t.nbytes for t in (*tensors, out)) > target.l2_bytes
        if (
            self.dtype == torch.float32
            and all(d.itemsize == 2 for d in self.dtypes)
            and len(groups) == 1
            and past_wave
            and (past_l2 or all(widths[j] < _THREADS for j in present))
            and all(e % _GROUP == 0 for e in elems)
            # The output vectors, two a group, rounded up to a whole CTA run, stay below 2**31.
            and 2 * (rows * groups_total + run) <= 2**31
            and all(t.numel() <= 2**31 - _GROUP for t in tensors)
        ):
            cols = [elems[j] // _GROUP for j in present]
            f16 = tuple(self.dtypes[j] == torch.float16 for j in present)
            # Past L2, evict-last reads ask L2 to evict the output's lines before the inputs';
            # a call that fits in L2 keeps the read-only load.
            self.program(self._compile_widen, f16, past_l2)(
                out.view(-1, _LANES),
                rows,
                *cols,
                *[0] * (_SLOTS - len(cols)),
                *_row_divisor(groups_total),
                *(tensors[j].view(torch.int16).view(-1) for j in present),
            )
            return out
        # Rows that end inside a 128-byte L2 line make per-row tiles store lines in part; past
        # one wave, CTAs over the flat output store whole lines for a row lookup a vector.
        line_bytes = 128
        if (
            total * self.vec * self.dtype.itemsize % line_bytes
            and len(groups) == 1
            and self.vec * self.dtype.itemsize == VECTOR_ACCESS_BYTES
            and all(d == self.dtype for d in self.dtypes)
            # The positions, rounded up to a whole CTA run, stay below 2**31.
            and rows * total + _THREADS * self._FLAT_PER_THREAD <= 2**31
            and past_wave
        ):
            per_thread, resident = self._FLAT_PER_THREAD, None
            # Twice the vectors a thread where that brings the launch within one resident wave;
            # ptxas holds that without spills for at most two inputs.
            runs = [-(-rows * total // (_THREADS * p)) for p in (per_thread, 2 * per_thread)]
            if len(present) <= 2 and runs[0] > wave >= runs[1]:
                per_thread, resident = 2 * per_thread, resident_ctas
            if last_dim:
                # Along the last dimension the widths are fixed by the model's layers: compiled
                # in, a vector's row and input take constant divides and compares.
                fixed = (tuple(widths[j] for j in present), total)
                self.program(self._compile_flat, len(present), per_thread, resident, fixed)(
                    flat, *(views[j] for j in present)
                )
            else:
                self.program(self._compile_flat, len(present), per_thread, resident)(
                    flat, *_row_divisor(total), *(views[j] for j in present)
                )
            return out
        # A launch covers at most MAX_GRID_YZ_BLOCKS rows, the grid's y extent.
        for first in range(0, rows, MAX_GRID_YZ_BLOCKS):
            last = min(first + MAX_GRID_YZ_BLOCKS, rows)
            for group in groups:
                kinds = tuple(self.dtype_to_str(self.dtypes[j]) for j in group)

                def ctas(per: list[int], group=group, rows: int = last - first) -> int:
                    return sum(
                        rows * -(-widths[j] // (_THREADS * p))
                        for j, p in zip(group, per, strict=True)
                    )

                def slots(per: list[int], group=group) -> int:
                    # The CTAs an SM holds at once: the thread limit's count, or fewer where a
                    # thread's data alone takes its share of the register file at that count,
                    # since ptxas then allocates at least one step of registers more. An
                    # estimate calibrated with `crowded`, not the compiled program's registers:
                    # it counts the largest input's data, while the compiled-width program,
                    # which reads every input before its first write, holds all of them.
                    held = max(
                        p * self.vec * self.dtypes[j].itemsize // 4
                        for j, p in zip(group, per, strict=True)
                    )
                    # The registers a thread gets at the thread limit's count of CTAs.
                    share = target.regs_per_sm // target.threads_per_sm
                    if held < share:
                        return resident_ctas
                    # ptxas allocates registers in steps of 8 a thread, 256 a warp.
                    return target.regs_per_sm // ((share + 8) * _THREADS)

                def busiest(per: list[int], group=group, rows: int = last - first) -> float:
                    # Seconds of the SM that receives the most: its bytes read and written at
                    # its share of HBM, or its bytes read at the rate its reads in flight
                    # sustain (Little's law), whichever is longer, plus the starts of its CTAs.
                    sizes = []  # (bytes read, bytes read and written) of each CTA of a row
                    for j, p in zip(group, per, strict=True):
                        read = self.vec * self.dtypes[j].itemsize
                        moved = read + self.vec * self.dtype.itemsize
                        full, tail = divmod(widths[j], _THREADS * p)
                        sizes += [(_THREADS * p * read, _THREADS * p * moved)] * full
                        sizes += [(tail * read, tail * moved)] * (tail > 0)
                    count, big = rows * len(sizes), max(sizes, key=lambda size: size[1])
                    on_sm = -(-count // target.sm_count)
                    held = slots(per)
                    if count <= target.sm_count * held:
                        # Held at once: an SM may receive only the largest CTAs.
                        read, moved = on_sm * big[0], on_sm * big[1]
                    else:
                        # Finished slots take further CTAs: an even share and one CTA more.
                        read = rows * sum(size[0] for size in sizes) / target.sm_count + big[0]
                        moved = rows * sum(size[1] for size in sizes) / target.sm_count + big[1]
                    reads = (
                        min(held, on_sm)
                        * _THREADS
                        * max(
                            p * self.vec * self.dtypes[j].itemsize
                            for j, p in zip(group, per, strict=True)
                        )
                    )
                    seconds = max(
                        moved * target.sm_count / target.hbm_rate,
                        read * target.hbm_latency / reads,
                    )
                    return seconds + on_sm * target.cta_interval

                def crowded(per: list[int]) -> bool:
                    # Held at once past 7/8 of every SM's thread slots. The share is calibrated
                    # with `slots()` against off-benchmark calls, not a hardware limit.
                    count = ctas(per)
                    return count <= target.sm_count * slots(per) and count > 7 / 8 * wave

                # A device whose profile holds these facts chooses by the busiest SM.
                facts = (target.threads_per_sm, target.hbm_rate, target.hbm_latency)
                modeled = all(facts) and bool(target.cta_interval)
                # The counts c1's doublings pass: double every input's vectors a thread while
                # the launch has more CTAs than SMs and doubling removes CTAs, up to 16 bytes
                # past the CTAs the thread limit admits on the device at once. A modeled device
                # doubles up to eight vectors where the launch at eight is within that count.
                per = [1] * len(group)
                passed = [per]
                reach = modeled and ctas([8] * len(group)) <= wave
                while (now := ctas(per)) > target.sm_count:
                    grown = [
                        min(2 * p, most[j] if now > wave and not reach else 8)
                        for j, p in zip(group, per, strict=True)
                    ]
                    if ctas(grown) >= now:
                        break
                    per = grown
                    passed.append(per)
                # Of those, the count whose busiest SM finishes first; the most vectors on a tie.
                # A device without these facts keeps the last count passed.
                if modeled:
                    kept = [p for p in passed if not crowded(p)] or passed
                    per = min(reversed(kept), key=busiest)
                per_thread = tuple(per)
                base = sum(widths[: group[0]])
                if last_dim:
                    # Along the last dimension the widths are fixed by the model's layers:
                    # compiled in, they leave the CTA's input to a compare of its tile.
                    fixed = (tuple(widths[j] for j in group), total, base)
                    # Element offsets in int32 while the launch's output holds fewer elements.
                    index = "int32" if flat[first:last].numel() < 2**31 else "int64"
                    self.program(self._compile, kinds, per_thread, fixed, index)(
                        flat[first:last].view(-1),
                        last - first,
                        *(views[j][first:last].view(-1) for j in group),
                    )
                else:
                    # Along an earlier dimension the widths hold the token count: runtime sizes,
                    # so serving builds no program a step.
                    self.program(self._compile, kinds, per_thread)(
                        flat[first:last], base, *(views[j][first:last] for j in group)
                    )
        return out
