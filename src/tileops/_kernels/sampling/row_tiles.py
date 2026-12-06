"""What the sampling kernels that walk a row a tile at a time share.

The two masks that settle a row's maximum before masking it share their launch plan, their
read of a row, their masked write and their kernel base; the two draws share the barrier that meets a split
row's totals and the search that picks the entry a draw lands on. ``vector_width`` sits
here beside the macros that read it rather than on the call record, which holds no TileLang.
"""

from types import SimpleNamespace
from typing import ClassVar

import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.streaming_load import load16, load16_evict_first
from tileops._kernels.tiling import int32_index_refusal
from tileops._kernels.warp_reduce import warp_reduce
from tileops._utils import WARP_LANES, WARP_SHUFFLE_STAGES

__all__ = [
    "INF_BITS",
    "QUIET_NAN",
    "RowMaskKernel",
    "descent_plan",
    "descent_split",
    "gather_part_totals",
    "load_vector",
    "locate",
    "mask_plan",
    "mask_tiles",
    "offset_refusal",
    "row_split",
    "vector_width",
]

# A float32's magnitude bits, the largest of them that is not a NaN, and a NaN.
MAGNITUDE_BITS: int = 0x7FFFFFFF
INF_BITS: int = 0x7F800000
QUIET_NAN: int = 0x7FC00000


def vector_width(vocab: int, itemsize: int) -> int:
    """Elements of a 16-byte vector, or 1 where a row's bytes are not a whole number of them.

    Every row starts on a vector only when the row's bytes are; a row that does not is read
    and written element by element.
    """
    return VECTOR_ACCESS_BYTES // itemsize if vocab * itemsize % VECTOR_ACCESS_BYTES == 0 else 1


def row_split(row_tiles: int, batch: int, sm_count: int) -> int:
    """Blocks to put on one row of ``row_tiles`` tiles, for a batch of ``batch`` rows.

    A row is split only while the batch leaves blocks idle, and never past its own tiles:
    the grid barrier a split takes needs the whole grid resident, which this keeps it.
    """
    return max(1, min(row_tiles, sm_count // max(batch, 1)))


def descent_split(vocab: int, vec: int, threads: int, batch: int, sm_count: int) -> tuple[int, int]:
    """How many blocks of ``threads`` share a draw's row, and a block's ``seg`` entries.

    A block's chunk folds into one ``seg`` entry per (slot, warp).
    """
    row_tiles = max(1, -(-(vocab // vec) // threads))
    parts = row_split(row_tiles, batch, sm_count)
    return parts, -(-row_tiles // parts) * (threads // WARP_LANES)


def descent_plan(vocab: int, vec: int, threads: int, parts: int) -> tuple[int, ...]:
    """A draw's walk of a row split over ``parts`` blocks of ``threads``.

    Returns ``(full, chunk, warps, leaves, leaf_span, part_span)``: the row's vectors, a
    block's slots of them, its warps, its ``seg`` entries, and how many entries and how many of
    the row's blocks one lane of a descent walks.
    """
    full = vocab // vec
    row_tiles = -(-full // threads)
    chunk = -(-row_tiles // parts)
    warps = threads // WARP_LANES
    leaves = chunk * warps
    return full, chunk, warps, leaves, -(-leaves // WARP_LANES), -(-parts // WARP_LANES)


@T.macro
def load_vector(dst, slot, src, at, vec: int, evict_first: bool):
    """Read one ``vec``-element vector of *src* at *at* into slot *slot* of *dst*."""
    if vec == 1:
        dst[slot, 0] = src[at]
    elif evict_first:
        load16_evict_first(dst, (slot, 0), src, at)
    else:
        load16(dst, (slot, 0), src, at)


@T.macro
def fold_extremes(top, seen, src, slot, vec: int):
    """Fold one slot into the running value maximum and magnitude maximum.

    The magnitude maximum rides alongside because ``max`` drops a NaN where ``torch.amax``
    propagates it, and a magnitude above an infinity's is one.
    """
    for c in T.unroll(vec):
        value = T.cast(src[slot, c], "float32")
        top[0] = T.max(top[0], value)
        seen[0] = T.max(seen[0], T.reinterpret(value, "uint32") & T.uint32(MAGNITUDE_BITS))


@T.macro
def store_masked(dst, src, slot, cut, at, vec: int, dtype: str):
    """Write one slot to *dst* at *at*, every value below *cut* replaced by ``-inf``."""
    for c in T.unroll(vec):
        value = T.cast(src[slot, c], "float32")
        src[slot, c] = T.if_then_else(
            value < cut, T.cast(-T.infinity("float32"), dtype), src[slot, c]
        )
    if vec == 1:
        dst[at] = src[slot, 0]
    else:
        for c in T.vectorized(vec):
            dst[at + c] = src[slot, c]


@T.macro
def block_extremes(top, seen, warp_top, warp_seen, warps: int):
    """Leave the block's maxima in ``top[0]`` and ``seen[0]`` of every thread."""
    tx = T.get_thread_binding()
    warp_reduce((top, seen), T.max, high_first=True, serial=True)
    if tx % WARP_LANES == 0:
        warp_top[tx // WARP_LANES] = top[0]
        warp_seen[tx // WARP_LANES] = seen[0]
    T.sync_threads()
    top[0] = warp_top[0]
    seen[0] = warp_seen[0]
    for w in T.serial(1, warps):
        top[0] = T.max(top[0], warp_top[w])
        seen[0] = T.max(seen[0], warp_seen[w])


@T.macro
def lane_sums(src, n, span, lane, acc):
    """Leave in ``lane[l]`` the float64 sum of ``src[l * span : (l + 1) * span)`` clipped to
    ``n``, one lane of warp 0 each, then meet the block."""
    tx = T.get_thread_binding()
    if tx < WARP_LANES:
        acc[0] = T.cast(0, "float64")
        for i in T.serial(span):
            if tx * span + i < n:
                acc[0] = acc[0] + src[tx * span + i]
        lane[tx] = acc[0]
    T.sync_threads()


@T.macro
def gather_part_totals(
    seg, lane, partial, chunks, acc, bx, line, leaves: int, leaf_span: int, parts: int, threads: int
):
    """Publish the block's ``seg`` total to ``partial`` and read its row's ``parts`` totals
    into ``chunks``, across one grid barrier.

    Warp 0 sums the total exactly as a draw's descent sums the same entries, a lane's
    ``leaf_span`` of them each, so the prefix a block takes from the barrier and the prefix
    it then descends agree entry for entry.
    """
    tx = T.get_thread_binding()
    lane_sums(seg, leaves, leaf_span, lane, acc)
    if tx == 0:
        acc[0] = T.cast(0, "float64")
        for l in T.serial(WARP_LANES):
            acc[0] = acc[0] + lane[l]
        partial[bx] = acc[0]
    T.sync_grid()
    for i in T.serial(-(-parts // threads)):
        if i * threads + tx < parts:
            chunks[i * threads + tx] = partial[line * parts + i * threads + tx]
    T.sync_threads()


@T.macro
def pick_entry(idx, pick, n):
    """Leave in ``pick[0]`` of lane 0 the entry a draw lands on, from warp 0's candidates.

    Each lane holds in ``idx[0]`` its first entry past the draw point, or *n*, and in
    ``idx[1]`` its last entry carrying weight, or -1. The pick is the warp's first entry past
    the point, else its last carrying weight, else 0.
    """
    for stage in T.unroll(WARP_SHUFFLE_STAGES):
        reach = T.int32(WARP_LANES // 2) >> stage
        idx[0] = T.min(idx[0], T.shfl_xor(idx[0], reach, width=WARP_LANES))
        idx[1] = T.max(idx[1], T.shfl_xor(idx[1], reach, width=WARP_LANES))
    if T.get_thread_binding() == 0:
        pick[0] = T.if_then_else(idx[0] < n, idx[0], T.max(idx[1], 0))


def _draw_point(frac, total, base, clamp: bool):
    """The draw point ``frac * total[0] + base``, clamped at zero under ``clamp``."""
    if clamp:
        return T.max(frac * total[0] + base, T.cast(0, "float64"))
    return frac * total[0] + base


@T.macro
def locate(
    src, n, span, frac, base, lane, pick, prefix, total, left, acc, idx, shift: int, clamp: bool
):
    """Leave in ``pick[0]`` the entry of ``src[0:n]`` a draw lands on and in ``left[0]`` how much
    of the draw point ``frac * total + base`` is left inside it.

    The entry is the first whose inclusive prefix passes the point, else the last carrying
    weight, so a point rounded past the total still lands on weight. ``clamp`` lets only
    positive entries pass and clamps the point at zero, for a ``base`` the level above summed
    in another order. Lane ``l`` of warp 0 owns ``src[l * span : (l + 1) * span)`` and keeps its
    exclusive prefix in ``prefix[l + shift]``; ``total`` and ``left`` may share a buffer.
    """
    tx = T.get_thread_binding()
    lane_sums(src, n, span, lane, acc)
    if tx == 0:
        acc[0] = T.cast(0, "float64")
        for l in T.serial(WARP_LANES):
            prefix[l + shift] = acc[0]
            acc[0] = acc[0] + lane[l]
        total[0] = acc[0]
    T.sync_threads()
    if tx < WARP_LANES:
        acc[0] = prefix[tx + shift]
        acc[1] = _draw_point(frac, total, base, clamp)
        idx[0] = n
        idx[1] = -1
        for i in T.serial(span):
            if tx * span + i < n:
                if clamp:
                    if src[tx * span + i] > T.cast(0, "float64"):
                        idx[1] = tx * span + i
                        if (idx[0] == n) & (acc[0] + src[tx * span + i] > acc[1]):
                            idx[0] = tx * span + i
                else:
                    if (idx[0] == n) & (acc[0] + src[tx * span + i] > acc[1]):
                        idx[0] = tx * span + i
                    if src[tx * span + i] > T.cast(0, "float64"):
                        idx[1] = tx * span + i
                acc[0] = acc[0] + src[tx * span + i]
        pick_entry(idx, pick, n)
    T.sync_threads()
    if tx == 0:
        acc[1] = _draw_point(frac, total, base, clamp)
        acc[0] = prefix[pick[0] // span + shift]
        for i in T.serial(span):
            if (pick[0] // span) * span + i < pick[0]:
                acc[0] = acc[0] + src[(pick[0] // span) * span + i]
        left[0] = acc[1] - acc[0]
    T.sync_threads()


def mask_plan(vectors: int, batch: int, sm_count: int, threads: int, min_threads: int):
    """A logit mask's threads a block, blocks a row, and tiles a block's chunk.

    A row of ``vectors`` vectors takes ``threads`` a block, halved down to ``min_threads``
    while the batch's tiles leave SMs idle, and then splits across blocks by ``row_split``.
    """
    while threads > min_threads and batch * -(-vectors // threads) < sm_count:
        threads //= 2
    row_tiles = max(1, -(-vectors // threads))
    parts = row_split(row_tiles, batch, sm_count)
    return threads, parts, -(-row_tiles // parts)


def offset_refusal(call, threads: int) -> str | None:
    """Why int32 element offsets cannot address a mask's ``threads``-thread tiles, or ``None``.

    The offsets run up to one tile past ``B * V``, and a vector is at most
    ``VECTOR_ACCESS_BYTES`` elements.
    """
    return int32_index_refusal("B * V", call.batch * call.vocab, threads * VECTOR_ACCESS_BYTES)


def mask_tiles(
    vocab: int,
    dtype: str,
    vec: int,
    threads: int,
    parts: int,
    reg_tiles: int,
    smem_tiles: int,
    pace: int,
) -> SimpleNamespace:
    """A logit mask's chunk of a row and the macros that read it and write it masked.

    One block owns one contiguous chunk of one row, ``parts`` blocks to a row. A tile of a
    chunk is one ``vec``-element vector per thread; of them the first ``reg_tiles`` stay in
    registers (``kept``) and the next ``smem_tiles`` in shared memory (``parked``), and the
    rest (``streamed``) are read again on each later walk.
    """
    # Vectors of a row; a row divides into whole ones, since ``vec`` falls back to 1.
    full = vocab // vec
    row_tiles = -(-full // threads)
    chunk = -(-row_tiles // parts)
    warps = threads // WARP_LANES
    kept = min(chunk, reg_tiles)
    parked = min(chunk - kept, smem_tiles)
    streamed = chunk - kept - parked
    parked_rounds = -(-parked // pace)
    streamed_rounds = -(-streamed // pace)

    @T.macro
    def row_extremes(
        logits,
        start,
        head,
        line,
        bx,
        in_regs,
        in_smem,
        cur,
        top,
        seen,
        warp_top,
        warp_seen,
        partial,
    ):
        """Read the chunk, holding what it keeps on chip, and leave the row's maxima in
        ``top[0]`` and ``seen[0]``. ``parts > 1`` meets a row's blocks in ``partial`` across
        one grid barrier."""
        tx = T.get_thread_binding()
        top[0] = -T.infinity("float32")
        seen[0] = T.uint32(0)
        # A tile the block holds is read evict-first, since nothing reads it from memory
        # again; a tile it will read again stays cacheable for that read.
        for j in T.unroll(kept):
            if head + j * threads < full:
                load_vector(in_regs, j, logits, start + (head + j * threads) * vec, vec, True)
        for j in T.unroll(kept):
            if head + j * threads < full:
                fold_extremes(top, seen, in_regs, j, vec)
        for r in T.serial(parked_rounds):
            for j in T.unroll(pace):
                t = kept + r * pace + j
                if t < kept + parked and head + t * threads < full:
                    load_vector(cur, j, logits, start + (head + t * threads) * vec, vec, True)
            for j in T.unroll(pace):
                t = kept + r * pace + j
                if t < kept + parked and head + t * threads < full:
                    fold_extremes(top, seen, cur, j, vec)
                    for c in T.vectorized(vec):
                        in_smem[t - kept, tx * vec + c] = cur[j, c]
        for r in T.serial(streamed_rounds):
            for j in T.unroll(pace):
                t = kept + parked + r * pace + j
                if t < chunk and head + t * threads < full:
                    load_vector(cur, j, logits, start + (head + t * threads) * vec, vec, False)
            for j in T.unroll(pace):
                t = kept + parked + r * pace + j
                if t < chunk and head + t * threads < full:
                    fold_extremes(top, seen, cur, j, vec)
        block_extremes(top, seen, warp_top, warp_seen, warps)

        if parts > 1:
            if tx == 0:
                partial[bx] = T.if_then_else(
                    seen[0] > T.uint32(INF_BITS),
                    T.reinterpret(T.uint32(QUIET_NAN), "float32"),
                    top[0],
                )
            T.sync_grid()
            # One chunk maximum per thread, then one block reduction: every thread reading
            # all of them instead serializes that many loads.
            top[0] = -T.infinity("float32")
            seen[0] = T.uint32(0)
            for c in T.serial(-(-parts // threads)):
                if c * threads + tx < parts:
                    value = partial[line * parts + c * threads + tx]
                    top[0] = T.max(top[0], value)
                    seen[0] = T.max(
                        seen[0], T.reinterpret(value, "uint32") & T.uint32(MAGNITUDE_BITS)
                    )
            block_extremes(top, seen, warp_top, warp_seen, warps)

    @T.macro
    def write_masked(masked, logits, start, head, in_regs, in_smem, cur, cut):
        """Write the chunk to ``masked``, every value below ``cut[0]`` replaced by ``-inf``."""
        tx = T.get_thread_binding()
        # The tiles read a second time go first, while L2 still holds them.
        for r in T.serial(streamed_rounds):
            for j in T.unroll(pace):
                t = kept + parked + r * pace + j
                if t < chunk and head + t * threads < full:
                    load_vector(cur, j, logits, start + (head + t * threads) * vec, vec, True)
            for j in T.unroll(pace):
                t = kept + parked + r * pace + j
                if t < chunk and head + t * threads < full:
                    store_masked(
                        masked, cur, j, cut[0], start + (head + t * threads) * vec, vec, dtype
                    )
        for t in T.serial(kept, kept + parked):
            if head + t * threads < full:
                for c in T.vectorized(vec):
                    cur[0, c] = in_smem[t - kept, tx * vec + c]
                store_masked(masked, cur, 0, cut[0], start + (head + t * threads) * vec, vec, dtype)
        for j in T.unroll(kept):
            if head + j * threads < full:
                store_masked(
                    masked, in_regs, j, cut[0], start + (head + j * threads) * vec, vec, dtype
                )

    return SimpleNamespace(
        full=full,
        chunk=chunk,
        warps=warps,
        kept=kept,
        parked=parked,
        streamed_rounds=streamed_rounds,
        row_extremes=row_extremes,
        write_masked=write_masked,
    )


class RowMaskKernel(Kernel):
    """A mask that settles a row's maximum before masking it: the offset limit of its
    ``_THREADS``-wide blocks, and its tiles held in registers and in shared memory."""

    supported_archs: list[int] = [80, 86, 89, 90]
    general: ClassVar[bool] = True

    # The widest block, before the grid-filling shrink.
    _THREADS: ClassVar[int]
    # Vector loads a thread keeps in flight.
    _PACE: ClassVar[int] = 8

    @classmethod
    def refusal(cls, call) -> str | None:
        return offset_refusal(call, cls._THREADS) or super().refusal(call)

    @property
    def default_config(self) -> dict:
        return {"reg_tiles": self._reg_tiles, "smem_tiles": self._smem_tiles, "pace": self._PACE}

    @property
    def autotune_configs(self) -> list[dict]:
        return [self.default_config]
