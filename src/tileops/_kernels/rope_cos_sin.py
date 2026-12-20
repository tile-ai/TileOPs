"""Rotary position embedding by the caller's tables: ``y = x * cos + rotate(x) * sin``.

``RoPECosSinKernel`` reads one table row a sequence position; either pairing, dense or packed
tokens, at any strides, in place or not.
"""

import dataclasses
import math
from abc import abstractmethod

import tilelang
import tilelang.language as T
import torch
from tvm import DataType

from tileops._csrc import csrc_include
from tileops._kernels.build_target import target_cache
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.constants import (
    MAX_GRID_YZ_BLOCKS,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
)
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.rope_positions import _rotate_pair
from tileops._kernels.streaming_load import load16_evict_last

__all__ = [
    "RoPECosSinCall",
    "RoPECosSinFwdInterface",
    "RoPECosSinKernel",
]


@dataclasses.dataclass(frozen=True)
class RoPECosSinCall(CallSpec):
    """One rotation of ``x`` by caller-given per-row ``cos`` and ``sin`` tables.

    The token count, the batch and the strides of ``x`` are not facts of the call: a kernel
    serves any. ``seqlens_dtype`` is None for dense ``x``; ``offset_dtype`` is None where
    ``seqlen_offsets`` is an int.
    """

    heads: int = 0
    head_dim: int = 0
    rotary_half: int = 0
    interleaved: bool = False
    inplace: bool = False
    dtype: torch.dtype | None = None
    cos_dtype: torch.dtype | None = None
    sin_dtype: torch.dtype | None = None
    seqlens_dtype: torch.dtype | None = None
    offset_dtype: torch.dtype | None = None


class RoPECosSinFwdInterface(KernelInterface):
    """The rotation of each token's heads by the table row its sequence position names.

    Pair ``k`` of a head's first ``2 * call.rotary_half`` columns is ``(x[k], x[k + Rh])``
    (NeoX) or ``(x[2k], x[2k + 1])`` (interleaved) and becomes ``(a * c - b * s,
    b * c + a * s)`` with ``c, s = cos[row, k], sin[row, k]``.
    """

    request = RoPECosSinCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        seqlen_offsets: int | torch.Tensor,
    ) -> torch.Tensor:
        """Rotate the leading ``2 * call.rotary_half`` columns of each head of ``x``.

        Token ``s`` of sequence ``b`` reads row ``s + seqlen_offsets[b]`` of the tables, an
        int offset serving every sequence; a row outside ``[0, P)`` is clamped to the
        tables rather than read out of bounds.

        Args:
            x: ``[B, S, call.heads, call.head_dim]`` dense, or ``[Tt, call.heads,
                call.head_dim]`` packed, in ``call.dtype`` on ``call.device``, at any
                strides. Written in place where ``call.inplace``.
            cos: ``[P, call.rotary_half]`` in ``call.cos_dtype``, contiguous.
            sin: ``[P, call.rotary_half]`` in ``call.sin_dtype``, contiguous.
            cu_seqlens: ``[B + 1]`` sequence starts in ``call.seqlens_dtype``, contiguous,
                for packed ``x``; None for dense.
            seqlen_offsets: An int, or ``[B]`` in ``call.offset_dtype``, contiguous.

        Returns:
            ``x`` itself where ``call.inplace``, its untouched columns as they were; else a
            new contiguous tensor shaped and typed as ``x``.
        """


def _vectors(columns, stride, vec: int):
    """The vectors *columns* columns at *stride* span; a vector of several has unit strides."""
    return columns // vec if vec > 1 else columns * stride


@target_cache(maxsize=32)
def _rope_cos_sin_kernel(
    heads: int,
    head_dim: int,
    rotary_half: int,
    interleaved: bool,
    inplace: bool,
    dtype: str,
    cos_dtype: str,
    sin_dtype: str,
    seqlens_dtype: str | None,
    offset_dtype: str | None,
    vec: int,
    unit_columns: bool,
    contiguous: bool,
    in_table: bool,
    index: str,
    tiled: bool,
) -> object:
    """The rotation of ``x`` into ``y``, both flat views of ``vec``-element vectors addressed at
    runtime strides.

    Element ``(b, i, h, c)`` of ``x`` sits at ``(b * qb + i * qs + h * qh) * vec + c * qc``
    (``i`` the sequence position dense, the token packed), ``y``'s likewise with ``p*``. Every
    stride but the column's is passed divided by ``vec``, in vectors. Where ``unit_columns`` the
    column strides are 1, otherwise ``vec`` is 1; where ``contiguous`` the strides follow from
    ``heads``, ``head_dim`` and the token count; where ``in_table`` every row the call names lies
    in the tables, which no clamp then checks. Offsets, sizes and strides are *index* integers.
    In place, ``y`` is ``x`` and the copied columns are not touched. Where ``tiled`` (dense, one
    head a thread, whole tokens' units a block), a block takes one head of consecutive tokens,
    heads fastest across blocks.

    A unit is ``vec`` columns of the rotary low half and the ``vec`` facing them in the high half
    (NeoX, or the adjacent pairs inside each vector, interleaved), or one ``vec``-column vector
    past the rotary columns, copied. A thread takes one unit position of ``per_thread`` heads of
    one token; packed tokens find their table row by a search over ``cu_seqlens``, one warp's
    together where its units are one token's, all rotate and the offsets are a tensor, else one
    thread's alone.
    """
    rotary = 2 * rotary_half
    rot_units = rotary_half // vec
    # One column a vector holds no pair: the unit is then one adjacent pair.
    adjacent = interleaved and vec == 1
    head_units = rot_units + (0 if inplace else (head_dim - rotary) // vec)

    # TileLang proves no flat-index access in bounds, and its inserted check would split every
    # vector; `item < units` guards each thread of a grid that exceeds the units.
    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
        compile_flags=csrc_include("streaming_load.h"),
    )
    def kernel(threads, per_thread):
        cos_lanes = VECTOR_ACCESS_BYTES * 8 // DataType(cos_dtype).bits
        sin_lanes = VECTOR_ACCESS_BYTES * 8 // DataType(sin_dtype).bits
        retained = (
            tiled
            and vec % cos_lanes == 0
            and vec % sin_lanes == 0
            and not (interleaved and not adjacent)
        )
        rows = T.dynamic("rows", index)
        span = T.dynamic("span", index)
        out_span = T.dynamic("out_span", index)
        size = T.int32 if index == "int32" else T.int64
        table_shape = (rows, rotary_half)
        # Thread g of a token takes heads g, g + groups, ...: one warp access covers
        # neighbouring heads.
        groups = -(-heads // per_thread)
        token_items = groups * head_units
        # A warp searches its token's sequence together where its units are one token's, each
        # needs the table row (no copied unit waits on the search), and the call has a tensor of
        # offsets, whose dependent load the search takes off every thread's chain.
        warp_search = (
            seqlens_dtype is not None
            and offset_dtype is not None
            and threads % WARP_LANES == 0
            and token_items % WARP_LANES == 0
            and head_units == rot_units
        )
        # The binary search's steps one level of WARP_LANES probes does.
        level_steps = WARP_LANES.bit_length() - 1

        @T.macro
        def search_level(cu_seqlens, offsets, found, sought, lane, token):
            """Narrow the token's candidate sequences [found[0], found[0] + found[1])
            WARP_LANES-fold: each lane probes one of WARP_LANES evenly spaced starts and loads
            its offset, and the lanes at or before the token count the sequences to skip."""
            step = (found[1] + WARP_LANES - 1) // WARP_LANES
            probe = T.min(found[0] + lane * step, cu_seqlens.shape[0] - 2)
            probe_start = T.Cast("int64", cu_seqlens[probe])
            probe_offset = T.Cast("int64", offsets[probe])
            before = T.ballot_sync(probe_start <= token)
            skip = T.max(T.Cast("int32", T.popcount(before)), 1) - 1
            sought[0] = T.shfl_sync(probe_start, skip)
            sought[1] = T.shfl_sync(probe_offset, skip)
            found[0] = found[0] + skip * step
            found[1] = T.min(step, found[1] - skip * step)

        # TileLang orders scalar parameters by name: z_extent, which no thread reads before its x
        # loads, sorts after the scalars that are, which then load as one aligned pair.
        @T.macro
        def rotate(x, y, cos_table, sin_table, cu_seqlens, offsets, offset, tokens, z_extent, q):
            # Packed, one grid row; dense, a grid row a sequence.
            tile = threads // head_units
            with T.Kernel(
                heads * T.Cast("int32", T.ceildiv(tokens, tile))
                if tiled
                else T.Cast("int32", T.ceildiv(tokens * token_items, threads)),
                1 if seqlens_dtype is not None else T.Cast("int32", z_extent),
                threads=threads,
            ) as (bx, by):
                # Dense, tokens is S and z_extent B: grid row by is sequence b, so no thread divides
                # by a runtime extent. Packed, tokens is Tt and z_extent the steps of the search for
                # a token's sequence. cu_seqlens and offsets are read only where the call has them.
                if contiguous:
                    head = head_dim // vec
                    q = (tokens * heads * head, heads * head, head, 1) * 2
                qb, qs, qh, qc, pb, ps, ph, pc = q
                if unit_columns:
                    qc = 1
                    pc = 1
                found = T.alloc_local([2], "int64")
                if warp_search:
                    # The token's sequence start and offset, from the lane that probed them.
                    sought = T.alloc_local([2], "int64")
                v = T.alloc_local([2 * vec * per_thread], dtype)
                cs = T.alloc_local([vec], cos_dtype)
                sn = T.alloc_local([vec], sin_dtype)
                # FIXME(staged-rollout): an int32 program's vector offsets pass through locals.
                #
                # Broken invariant: an access indexes its buffer with the offset expression.
                # Why: TileLang widens an index expression on a dynamic size to 64 bits, which
                #      an int32 program then computes in 64-bit arithmetic; a value read from a
                #      local keeps the local's type.
                # Cleanup: index directly once TileLang keeps an int32 index expression in int32.
                # An int64 program indexes with the expressions themselves.
                off = T.alloc_local([3], index) if index == "int32" else {}
                units = tokens * token_items
                item = T.Cast(index, bx) * threads + T.get_thread_binding()
                # Whole blocks of a token's units make the grid exact. Otherwise a one-head thread
                # past the units loads the last unit and stores nothing, so its loads wait on no
                # check; programs of several heads a thread keep the check ahead of the loads.
                exact = per_thread == 1 and token_items % threads == 0
                clamped = per_thread == 1 and not exact and not tiled
                if tiled:
                    # A thread past the sequence loads and stores nothing.
                    token = T.Cast(index, bx // heads) * tile + T.get_thread_binding() // head_units
                    group = bx % heads
                    slot = T.get_thread_binding() % head_units
                else:
                    at = T.min(item, units - 1) if clamped else item
                    token = at // token_items
                    group = T.Cast("int32", at % token_items) // head_units
                    slot = T.Cast("int32", at % token_items) % head_units
                if token < tokens if tiled else (exact or clamped or item < units):
                    # Packed x has no sequence stride, so its address needs no search.
                    if seqlens_dtype is not None:
                        x_token = token * qs
                        y_token = token * ps
                    else:
                        x_token = T.Cast(index, by) * qb + token * qs
                        y_token = T.Cast(index, by) * pb + token * ps
                    if slot < rot_units:
                        low = slot * (2 if adjacent else vec)
                        high = low + (1 if adjacent else rotary_half)
                        # Every head's x first: its loads wait on no table row, so they are
                        # in flight while the row is found and its slots are read.
                        for k in T.unroll(per_thread):
                            if k * groups + group < heads:
                                off[0] = (
                                    x_token + (k * groups + group) * qh + _vectors(low, qc, vec)
                                )
                                for j in T.vectorized(vec):
                                    v[2 * k * vec + j] = x[off[0], j]
                                for j in T.vectorized(vec):
                                    v[(2 * k + 1) * vec + j] = x[
                                        off[0] + _vectors(high - low, qc, vec), j
                                    ]
                        if warp_search:
                            # The last sequence starting at or before the token wins, as below.
                            # A lane past the candidates probes a later sequence, which starts
                            # past the token, or the last sequence; it counts only where the
                            # last sequence is the answer, which its probe then holds for every
                            # later level.
                            lane = T.get_thread_binding() % WARP_LANES
                            found[0] = 0
                            found[1] = cu_seqlens.shape[0] - 1
                            # The first level stands outside the loop, so a search of one level
                            # (at most WARP_LANES sequences) runs no loop.
                            search_level(cu_seqlens, offsets, found, sought, lane, token)
                            for _ in T.serial((T.Cast("int32", z_extent) - 1) // level_steps):
                                search_level(cu_seqlens, offsets, found, sought, lane, token)
                            s = token - sought[0]
                        elif seqlens_dtype is not None:
                            # The last sequence starting at or before the token: an empty
                            # sequence's start equals the next one's, which wins.
                            found[0] = 0
                            found[1] = cu_seqlens.shape[0] - 2
                            for _ in T.serial(z_extent):
                                if found[0] < found[1]:
                                    mid = found[0] + (found[1] - found[0] + 1) // 2
                                    if cu_seqlens[mid] <= token:
                                        found[0] = mid
                                    else:
                                        found[1] = mid - 1
                            b = found[0]
                            s = token - T.Cast("int64", cu_seqlens[b])
                        else:
                            b = by
                            s = token
                        if offset_dtype == "int64" and index == "int32" and seqlens_dtype is None:
                            # Held within [-tokens, rows - 1], an offset reaches the same rows
                            # and its sum with a position stays in int32.
                            seen = s + T.Cast(
                                "int32",
                                T.max(
                                    T.min(offsets[b], T.Cast("int64", rows) - 1),
                                    -T.Cast("int64", tokens),
                                ),
                            )
                        elif offset_dtype == "int64":
                            # An offset past the table first drops to its last row, so the sum
                            # cannot wrap.
                            seen = s + T.min(
                                sought[1] if warp_search else offsets[b], T.Cast("int64", rows) - 1
                            )
                        elif offset_dtype is not None and index == "int32" and not warp_search:
                            # An offset past the table first drops to its last row, so the int32
                            # sum cannot wrap.
                            seen = s + T.min(offsets[b], rows - 1)
                        elif offset_dtype is not None:
                            seen = s + T.Cast("int64", sought[1] if warp_search else offsets[b])
                        else:
                            seen = s + offset
                        if not in_table:
                            seen = T.max(0, T.min(seen, T.Cast(seen.dtype, rows) - 1))
                        off[2] = T.Cast(index, seen)
                        row = off[2]
                        if interleaved and not adjacent:
                            # Pairs slot * vec / 2 on, then rotary_half / 2 past them.
                            for half in T.unroll(2):
                                for j in T.vectorized(vec // 2):
                                    cs[half * (vec // 2) + j] = cos_table[
                                        row, (half * rotary_half + slot * vec) // 2 + j
                                    ]
                                for j in T.vectorized(vec // 2):
                                    sn[half * (vec // 2) + j] = sin_table[
                                        row, (half * rotary_half + slot * vec) // 2 + j
                                    ]
                        elif retained:
                            # Every head and sequence reads the row again: evict-last keeps it in L2.
                            for part in T.unroll(vec // cos_lanes):
                                load16_evict_last(
                                    cs,
                                    part * cos_lanes,
                                    cos_table,
                                    (row, slot * vec + part * cos_lanes),
                                )
                            for part in T.unroll(vec // sin_lanes):
                                load16_evict_last(
                                    sn,
                                    part * sin_lanes,
                                    sin_table,
                                    (row, slot * vec + part * sin_lanes),
                                )
                        else:
                            for j in T.vectorized(vec):
                                cs[j] = cos_table[row, slot * vec + j]
                            for j in T.vectorized(vec):
                                sn[j] = sin_table[row, slot * vec + j]
                        for k in T.unroll(per_thread):
                            if k * groups + group < heads:
                                off[1] = (
                                    y_token + (k * groups + group) * ph + _vectors(low, pc, vec)
                                )
                                for p in T.unroll(vec):
                                    a = 2 * k * vec + (2 * p if interleaved else p)
                                    e = a + (1 if interleaved else vec)
                                    c = T.Cast("float32", cs[p])
                                    sv = T.Cast("float32", sn[p])
                                    _rotate_pair(v, a, v, e, c, sv)
                                if not clamped or item < units:
                                    for j in T.vectorized(vec):
                                        y[off[1], j] = v[2 * k * vec + j]
                                    for j in T.vectorized(vec):
                                        y[off[1] + _vectors(high - low, pc, vec), j] = v[
                                            (2 * k + 1) * vec + j
                                        ]
                    elif not inplace:
                        kept = rotary + (slot - rot_units) * vec
                        for k in T.unroll(per_thread):
                            if k * groups + group < heads:
                                off[0] = (
                                    x_token + (k * groups + group) * qh + _vectors(kept, qc, vec)
                                )
                                off[1] = (
                                    y_token + (k * groups + group) * ph + _vectors(kept, pc, vec)
                                )
                                for j in T.vectorized(vec):
                                    v[j] = x[off[0], j]
                                if not clamped or item < units:
                                    for j in T.vectorized(vec):
                                        y[off[1], j] = v[j]

        # One entry point per form of cu_seqlens and seqlen_offsets. In place, the rotation writes
        # through x, so x is not read as read-only data (ld.global.nc) while it is written.
        if seqlens_dtype is not None and offset_dtype is not None:

            @T.prim_func
            def main(
                x: T.Tensor((span, vec), dtype),
                cos_table: T.Tensor(table_shape, cos_dtype),
                sin_table: T.Tensor(table_shape, sin_dtype),
                cu_seqlens: T.Tensor((T.dynamic("bounds", index),), seqlens_dtype),
                offsets: T.Tensor((T.dynamic("batch", index),), offset_dtype),
                y: T.Tensor((out_span, vec), dtype),
                tokens: size,
                z_extent: size,
                qb: size,
                qs: size,
                qh: size,
                qc: size,
                pb: size,
                ps: size,
                ph: size,
                pc: size,
            ):
                q = (qb, qs, qh, qc, pb, ps, ph, pc)
                rotate(
                    x,
                    x if inplace else y,
                    cos_table,
                    sin_table,
                    cu_seqlens,
                    offsets,
                    0,
                    tokens,
                    z_extent,
                    q,
                )

        elif seqlens_dtype is not None:

            @T.prim_func
            def main(
                x: T.Tensor((span, vec), dtype),
                cos_table: T.Tensor(table_shape, cos_dtype),
                sin_table: T.Tensor(table_shape, sin_dtype),
                cu_seqlens: T.Tensor((T.dynamic("bounds", index),), seqlens_dtype),
                y: T.Tensor((out_span, vec), dtype),
                offset: size,
                tokens: size,
                z_extent: size,
                qb: size,
                qs: size,
                qh: size,
                qc: size,
                pb: size,
                ps: size,
                ph: size,
                pc: size,
            ):
                q = (qb, qs, qh, qc, pb, ps, ph, pc)
                rotate(
                    x,
                    x if inplace else y,
                    cos_table,
                    sin_table,
                    cu_seqlens,
                    x,
                    offset,
                    tokens,
                    z_extent,
                    q,
                )

        elif offset_dtype is not None:

            @T.prim_func
            def main(
                x: T.Tensor((span, vec), dtype),
                cos_table: T.Tensor(table_shape, cos_dtype),
                sin_table: T.Tensor(table_shape, sin_dtype),
                offsets: T.Tensor((T.dynamic("batch", index),), offset_dtype),
                y: T.Tensor((out_span, vec), dtype),
                tokens: size,
                z_extent: size,
                qb: size,
                qs: size,
                qh: size,
                qc: size,
                pb: size,
                ps: size,
                ph: size,
                pc: size,
            ):
                q = (qb, qs, qh, qc, pb, ps, ph, pc)
                rotate(
                    x, x if inplace else y, cos_table, sin_table, x, offsets, 0, tokens, z_extent, q
                )

        else:

            @T.prim_func
            def main(
                x: T.Tensor((span, vec), dtype),
                cos_table: T.Tensor(table_shape, cos_dtype),
                sin_table: T.Tensor(table_shape, sin_dtype),
                y: T.Tensor((out_span, vec), dtype),
                offset: size,
                tokens: size,
                z_extent: size,
                qb: size,
                qs: size,
                qh: size,
                qc: size,
                pb: size,
                ps: size,
                ph: size,
                pc: size,
            ):
                q = (qb, qs, qh, qc, pb, ps, ph, pc)
                rotate(
                    x, x if inplace else y, cos_table, sin_table, x, x, offset, tokens, z_extent, q
                )

        return main

    return kernel


def _flat(t: torch.Tensor) -> torch.Tensor:
    """A one-dimensional view of *t*'s storage from its first element to its last."""
    span = sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True)) + 1
    return t.as_strided((span,), (1,))


class RoPECosSinKernel(Kernel, RoPECosSinFwdInterface):
    """The rotation by caller-given tables, either pairing, dense or packed, at any strides.

    Each thread moves whole vectors: the widest power of two up to 16 bytes dividing ``Rh``,
    the head size and every stride of ``x`` and the output but the column's, or one column
    where a column stride is not 1.
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    def __init__(self, call: RoPECosSinCall) -> None:
        super().__init__(device_index=call.device_index)
        self.call = call
        self.dtype = call.dtype
        self.init_config()

    @property
    def default_config(self) -> dict:
        # Two heads a thread, each sharing the thread's cos and sin loads.
        return {"threads": 128, "heads": 2}

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        seqlen_offsets: int | torch.Tensor,
    ) -> torch.Tensor:
        call = self.call
        y = x if call.inplace else torch.empty(x.shape, dtype=x.dtype, device=x.device)
        packed = cu_seqlens is not None
        # Dense x is (b, s, h, c); packed x is (t, h, c), addressed as b = 0, i = t.
        x_strides = (0, *x.stride()) if packed else x.stride()
        y_strides = (0, *y.stride()) if packed else y.stride()
        unit_columns = x_strides[3] == 1 and y_strides[3] == 1
        lanes = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        vec = 1
        if unit_columns:
            vec = math.gcd(lanes, call.rotary_half, call.head_dim, *x_strides[:3], *y_strides[:3])
        copied = 0 if call.inplace else call.head_dim - 2 * call.rotary_half
        head_units = call.rotary_half // vec + copied // vec
        tokens = x.shape[0] if packed else x.shape[0] * x.shape[1]
        # One head a thread where the units fill at most half the resident threads, or where
        # every unit moves two full-width vectors and the units outnumber the resident threads:
        # a second head then only lengthens each thread's wait on its loads.
        units = tokens * call.heads * head_units
        full = vec == lanes and copied == 0
        target = self.build_target
        resident = target.sm_count * target.threads_per_sm
        wide = 2 * units <= resident or (full and units > resident)
        # Strides known at compile time shorten a one-head thread's address arithmetic.
        contiguous = wide and x.is_contiguous()
        # One head of consecutive tokens a block makes a warp's access one run of whole 128-byte
        # lines; it needs halves and heads of whole lines and a block of whole tokens' units.
        threads = self.config["threads"]
        line = 128
        tiled = (
            contiguous
            and not packed
            and call.heads > 1
            and call.rotary_half * x.element_size() % line == 0
            and call.head_dim * x.element_size() % line == 0
            and threads % head_units == 0
            and x.shape[1] >= threads // head_units
        )
        # A dense call whose int offset puts rows 0 .. S - 1 + offset inside the tables needs no
        # clamp. Dropping it, and int32 offsets below, pay within one wave, where one thread's
        # chain is the kernel, and in a tiled program, where they cost a resident block a SM.
        in_table = (
            (units <= resident or tiled)
            and not packed
            and not isinstance(seqlen_offsets, torch.Tensor)
            and seqlen_offsets >= 0
            and x.shape[1] + seqlen_offsets <= cos.shape[0]
        )
        # A program whose strides are compiled in computes element offsets in int32 while every
        # view and table holds fewer than 2**31 elements and the grid's threads, the units
        # rounded up to a whole block, number fewer too. A dense row, a position plus an offset
        # held below the table's length, then stays below 2**31 as well; packed rows sum in int64.
        sizes = (_flat(x).numel(), _flat(y).numel(), cos.numel(), sin.numel())
        narrow = (
            (units <= resident or tiled)
            and contiguous
            and max(*sizes, units + self.config["threads"]) < 2**31
            and (packed or x.shape[1] + cos.shape[0] <= 2**31)
        )
        index = "int32" if narrow else "int64"
        program = self.program(
            self._compile, vec, unit_columns, wide, contiguous, in_table, index, tiled
        )
        launch_tokens = x.shape[0] if packed else x.shape[1]
        # The offsets are a tensor argument, or an int scalar after the tensors.
        offsets_tensor = isinstance(seqlen_offsets, torch.Tensor)
        if not offsets_tensor:
            # Clamped on the host, an int offset reaches the same rows and its sum with a
            # position cannot wrap in the kernel.
            seqlen_offsets = max(-launch_tokens, min(seqlen_offsets, cos.shape[0] - 1))
        strides = [stride // vec for stride in x_strides[:3]] + [x_strides[3]]
        strides += [stride // vec for stride in y_strides[:3]] + [y_strides[3]]
        if packed:
            # The steps of a binary search over the sequences.
            steps = (cu_seqlens.shape[0] - 2).bit_length()
            launches = [(x, y, seqlen_offsets, [x.shape[0], steps])]
        else:
            # A dense launch runs one grid row a sequence; more sequences launch in parts.
            rows = MAX_GRID_YZ_BLOCKS
            launches = [
                (
                    x[b : b + rows],
                    y[b : b + rows],
                    seqlen_offsets[b : b + rows] if offsets_tensor else seqlen_offsets,
                    [x.shape[1], min(rows, x.shape[0] - b)],
                )
                for b in range(0, x.shape[0], rows)
            ]
        for x_part, y_part, offsets, sizes in launches:
            tensors = [_flat(x_part).view(-1, vec), cos, sin]
            if packed:
                tensors.append(cu_seqlens)
            if offsets_tensor:
                tensors.append(offsets)
            tensors.append(_flat(y_part).view(-1, vec))
            scalars = [] if offsets_tensor else [offsets]
            program(*tensors, *scalars, *sizes, *strides)
        return y

    def _compile(
        self,
        cfg: dict,
        vec: int,
        unit_columns: bool,
        wide: bool,
        contiguous: bool,
        in_table: bool,
        index: str,
        tiled: bool,
    ):
        """The program ``forward`` launches for *vec*-wide vectors, compiled from *cfg*;
        *wide* gives each thread one head, *contiguous* derives its strides from the call,
        *in_table* drops the clamp of the table row, *index* types its element offsets and *tiled*
        gives a block one head of consecutive tokens."""
        call = self.call
        kernel = _rope_cos_sin_kernel(
            call.heads,
            call.head_dim,
            call.rotary_half,
            call.interleaved,
            call.inplace,
            self.dtype_str,
            self.dtype_to_str(call.cos_dtype),
            self.dtype_to_str(call.sin_dtype),
            None if call.seqlens_dtype is None else self.dtype_to_str(call.seqlens_dtype),
            None if call.offset_dtype is None else self.dtype_to_str(call.offset_dtype),
            vec,
            unit_columns,
            contiguous,
            in_table,
            index,
            tiled,
        )
        return kernel(cfg["threads"], 1 if wide else cfg["heads"])
