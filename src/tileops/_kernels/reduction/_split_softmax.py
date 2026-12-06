"""Split-row softmax statistics, shared by softmax, log_softmax, and logsumexp.

A handful of long rows cannot fill the device one block per row; the split
gives every row one block per segment. This module holds the gate, the
fp32 ``(max, sum)`` statistics pass, the fold, and the kernel bases the two
families plan their rows with; the pass that writes each op's output stays in
that op's module.
"""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.reduction._primitives import (
    AUTOTUNE_THREADS,
    DEFAULT_THREADS,
    FRAGMENT_ELEMS_PER_THREAD,
    BlockConfigPlanner,
    RowTiledAutotuneMixin,
    edge_extents,
    rows_for_axes,
)
from tileops._kernels.tiling import ALIGNMENT, align_up, ceil_div

__all__ = [
    "SPLIT_BLOCKS_PER_SM",
    "SoftmaxFamilyKernelBase",
    "SoftmaxFamilyRowKernel",
    "edge_split_partials_kernel",
    "edge_split_view",
    "make_block_split_fold",
    "softmax_split_partials_kernel",
    "split_seg_n",
]

# Blocks per SM a split aims for; under this the grid runs the device empty.
SPLIT_BLOCKS_PER_SM = 2

# Widest segment a partials block holds in its fragment. split_seg_n caps a segment
# and edge_split_view admits a row by it, so the two must agree.
_SPLIT_MAX_SEG_COLS = FRAGMENT_ELEMS_PER_THREAD * DEFAULT_THREADS


def split_seg_n(M: int, N: int, block_m: int, sm_count: int) -> int:
    """The split-row segment width, or 0 when one block per row is enough.

    Applies when the row grid of *block_m* rows a block leaves a device of *sm_count*
    SMs under-filled and a row is long enough to amortize the fold pass; the segment
    count targets ``SPLIT_BLOCKS_PER_SM`` blocks per SM and the width stays aligned and
    within the fragment cap.
    """
    # Rows shorter than this cannot amortize the fold pass: the second launch outweighs
    # the extra blocks.
    split_min_amortized_cols = 16384
    target_blocks = SPLIT_BLOCKS_PER_SM * sm_count
    if align_up(N, ALIGNMENT) < split_min_amortized_cols:
        return 0
    if ceil_div(M, block_m) >= target_blocks:
        return 0
    num_segs = max(1, ceil_div(target_blocks, M))
    seg_n = min(align_up(ceil_div(N, num_segs), ALIGNMENT), _SPLIT_MAX_SEG_COLS)
    if ceil_div(N, seg_n) < 2:
        return 0
    return seg_n


@T.macro
def _segment_stats(values, cols: int, seg_max, seg_sum, shift):
    """The ``(max, sum)`` of a ``(1, cols)`` fp32 fragment, overwriting it with its terms.

    A segment whose max is infinite sums ``exp(x)`` instead, torch.logsumexp's shift.
    """
    T.fill(seg_max, -T.infinity("float32"))
    T.reduce_max(values, seg_max, dim=1, clear=False)
    shift[0] = T.if_then_else(
        T.abs(seg_max[0]) == T.infinity("float32"), T.cast(0.0, "float32"), seg_max[0]
    )
    for _, j in T.Parallel(1, cols):
        values[0, j] = T.exp(values[0, j] - shift[0])
    T.reduce_sum(values, seg_sum, dim=1)


@target_cache(maxsize=64)
def softmax_split_partials_kernel(M: int, N: int, seg_n: int, dtype: str, threads: int):
    """Per-segment softmax statistics: fp32 ``(max, sum)`` for a later fold.

    One block owns one ``seg_n``-column segment of one row and writes the
    segment's max and its sum of ``exp(x - max)``; a masked lane contributes
    ``exp(-inf) = 0``. Through `_segment_stats`'s shift an all--inf segment sums to
    zero rather than the NaN of ``exp(-inf - -inf)``, and a segment holding +inf sums
    to +inf, or to NaN when it also holds one.
    """
    num_segs = ceil_div(N, seg_n)

    @tilelang.jit(out_idx=[1, 2])
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor[(M, N), dtype],
            seg_max: T.Tensor[(M * num_segs,), "float32"],  # noqa: F821
            seg_sum: T.Tensor[(M * num_segs,), "float32"],  # noqa: F821
        ):
            with T.Kernel(num_segs, M, threads=threads) as (pid_s, pid_m):
                x_f32 = T.alloc_fragment((1, seg_n), "float32")
                m_s = T.alloc_fragment((1,), "float32")
                s_s = T.alloc_fragment((1,), "float32")
                shift = T.alloc_local((1,), "float32")

                for _, j in T.Parallel(1, seg_n):
                    x_f32[0, j] = T.if_then_else(
                        pid_s * seg_n + j < N,
                        T.cast(x[pid_m, pid_s * seg_n + j], "float32"),
                        -T.infinity("float32"),
                    )
                _segment_stats(x_f32, seg_n, m_s, s_s, shift)

                seg_max[pid_m * num_segs + pid_s] = m_s[0]
                seg_sum[pid_m * num_segs + pid_s] = s_s[0]

        return main

    return _func


def make_block_split_fold(num_segs: int, threads: int, keep_inf: bool = False):
    """Create the macro folding one row's ``num_segs`` segment statistics, read from global at
    *base*, across a whole block: each lane folds a strided share, then two block reductions.

    The caller allocates *part_max* and *part_sum* as ``(1, threads)`` fp32 fragments and
    *row_max* and *row_sum* as ``(1,)``. Each segment's sum is rescaled by
    ``exp(seg_max - row_max)``, so a NaN reaches the row sum and an all -inf row or a row holding
    +inf sums to NaN, as torch's softmax. *keep_inf* scales the segment holding the row max by
    one instead, as torch's logsumexp: an all -inf row sums to 0 and a +inf row to +inf.
    """
    rounds = ceil_div(num_segs, threads)
    last = num_segs - 1

    @T.macro
    def fold(seg_max, seg_sum, base, part_max, part_sum, row_max, row_sum):
        for _, t in T.Parallel(1, threads):
            part_max[0, t] = -T.infinity("float32")
            for r in T.serial(rounds):
                # A lane past the last segment reads the last one; ``mine`` keeps it out.
                s = T.min(r * threads + t, last)
                mine = r * threads + t <= last
                part_max[0, t] = T.max(
                    part_max[0, t],
                    T.if_then_else(mine, seg_max[base + s], -T.infinity("float32")),
                )
        T.fill(row_max, -T.infinity("float32"))
        T.reduce_max(part_max, row_max, dim=1, clear=False)

        for _, t in T.Parallel(1, threads):
            part_sum[0, t] = 0.0
            for r in T.serial(rounds):
                s = T.min(r * threads + t, last)
                mine = r * threads + t <= last
                raw_gap = seg_max[base + s] - row_max[0]
                gap = (
                    T.if_then_else(seg_max[base + s] == row_max[0], T.cast(0.0, "float32"), raw_gap)
                    if keep_inf
                    else raw_gap
                )
                part_sum[0, t] = part_sum[0, t] + T.if_then_else(
                    mine, seg_sum[base + s] * T.exp(gap), T.cast(0.0, "float32")
                )
        T.reduce_sum(part_sum, row_sum, dim=1)

    return fold


def edge_split_view(
    shape: "tuple[int, ...]", k: int, j: int, threads: int
) -> "tuple[int, int, int] | None":
    """The ``(outer, kept, inner)`` view an edge-axis split reads, or None.

    An edge-axis reduction (a leading prefix of *k* axes plus a trailing
    suffix of *j* axes) leaves each kept row as ``outer`` contiguous runs of
    ``inner`` elements in the tensor's own layout, so the partials pass can
    read it without the permute ``rows_for_axes`` would pay. Eligible when a
    ``(1, inner)`` fragment builds (``threads`` divides ``inner``) and stays
    in registers.
    """
    outer, kept, inner = edge_extents(shape, k, j)
    if inner % threads or inner > _SPLIT_MAX_SEG_COLS:
        return None
    return (outer, kept, inner)


@target_cache(maxsize=32)
def edge_split_partials_kernel(outer: int, kept: int, inner: int, dtype: str, threads: int):
    """Per-run softmax statistics over an ``(outer, kept, inner)`` view.

    One block owns one row's run ``x[s, m, :]`` and writes its fp32
    ``(max, sum)`` pair at ``m * outer + s`` -- row-major by kept row, the
    order ``make_block_split_fold`` reads. Semantics match
    ``softmax_split_partials_kernel``, including its shift of an infinite max.
    """

    @tilelang.jit(out_idx=[1, 2])
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor[(outer, kept, inner), dtype],
            seg_max: T.Tensor[(kept * outer,), "float32"],  # noqa: F821
            seg_sum: T.Tensor[(kept * outer,), "float32"],  # noqa: F821
        ):
            with T.Kernel(outer, kept, threads=threads) as (pid_s, pid_m):
                x_f32 = T.alloc_fragment((1, inner), "float32")
                m_s = T.alloc_fragment((1,), "float32")
                s_s = T.alloc_fragment((1,), "float32")
                shift = T.alloc_local((1,), "float32")

                for _, i in T.Parallel(1, inner):
                    x_f32[0, i] = T.cast(x[pid_s, pid_m, i], "float32")
                _segment_stats(x_f32, inner, m_s, s_s, shift)

                seg_max[pid_m * outer + pid_s] = m_s[0]
                seg_sum[pid_m * outer + pid_s] = s_s[0]

        return main

    return _func


class SoftmaxFamilyKernelBase(Kernel):
    """A softmax or logsumexp kernel over the rows of ``call.axes``: the row plan its
    candidates' regions read."""

    supported_archs: list[int] = [80, 86, 89, 90]
    # Shared memory the tiled row kernel allocates besides its tiles.
    _TILED_WORKSPACE_BYTES = 0
    # Whether a one-tile row is held in a register fragment, whose size then bounds block_m.
    _fragment_bound = False

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.call = call
        self.dtype = call.dtype

    def _rows(self, x: torch.Tensor) -> torch.Tensor:
        """The rows of *x* along ``call.axes``."""
        return rows_for_axes(x, self.call.axes)

    @classmethod
    def num_buffers(cls, call) -> int:
        """Row-sized shared buffers a row block is planned with."""
        return 1

    @classmethod
    def row_planner(cls, call, smem_budget: int) -> BlockConfigPlanner:
        """The block planner for *call*'s rows within *smem_budget* bytes."""
        return BlockConfigPlanner(
            align_up(call.n, ALIGNMENT),
            call.dtype.itemsize,
            smem_budget,
            num_buffers=cls.num_buffers(call),
            workspace_bytes=cls._TILED_WORKSPACE_BYTES,
        )

    @classmethod
    def row_plan(cls, call) -> "tuple[int, int]":
        """The row kernel's untuned ``(block_m, tile_n)``; ``tile_n == 0`` is one tile."""
        return cls._plan_rows(cls.row_planner(call, call.smem_budget), cls._fragment_bound)

    @classmethod
    def split_seg_n(cls, call) -> int:
        """The segment width a split of the rows takes, or 0 when the untuned row grid fills."""
        return split_seg_n(call.m, call.n, cls.row_plan(call)[0], call.sm_count)

    @staticmethod
    @functools.lru_cache(maxsize=256)  # lint: target-cache allow: memory budget is an argument
    def _plan_rows(planner: BlockConfigPlanner, fragment_bound: bool) -> "tuple[int, int]":
        """One tile takes the largest block_m that holds the row. A *fragment_bound* one tile
        keeps the *smallest* block_m: each extra row hands every thread another
        ``N_padded / threads`` registers until the fragment spills. Tiled rows take the
        block_m with strictly the fewest tiles, since fewer tiles means fewer global passes,
        and the smallest one on a tie, for occupancy."""
        n_padded = planner.N_padded
        threads = max(AUTOTUNE_THREADS)
        best_bm = 1
        best_tile_n = planner.tile_n_for(1, threads)
        for bm in [2, 4, 8, 16]:
            if not planner.layout_ok(bm, n_padded, DEFAULT_THREADS):
                continue
            try:
                tn = planner.tile_n_for(bm, threads)
            except ValueError:
                continue
            if fragment_bound and (
                best_tile_n == 0 or tn == 0 and not planner.frag_fits(bm, n_padded, DEFAULT_THREADS)
            ):
                continue
            if (
                tn == 0
                or best_tile_n != 0
                and ceil_div(n_padded, tn) < ceil_div(n_padded, best_tile_n)
            ):
                best_bm = bm
                best_tile_n = tn
        return best_bm, best_tile_n


class SoftmaxFamilyRowKernel(RowTiledAutotuneMixin, SoftmaxFamilyKernelBase):
    """The general row kernel of a softmax family, ``block_m`` rows a block: it runs where no
    specialised one applies. A subclass builds the program for a ``tile_n``."""

    general: bool = True
    _MAX_TILE_N_CANDIDATES = 3

    def __init__(self, call):
        super().__init__(call)
        self.M = call.m
        self.N = call.n
        self.N_padded = align_up(self.N, ALIGNMENT)
        self._elem_bytes = call.dtype.itemsize
        self._smem_budget = call.smem_budget
        self._planner = self.row_planner(call, call.smem_budget)
        self._block_m, self._tile_n = self.row_plan(call)
        self.kernel = self._build_row_kernel(self._tile_n)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"block_m": self._block_m, "threads": DEFAULT_THREADS, "tile_n": self._tile_n}

    def _compile(self, cfg: dict):
        """The program *cfg* tiles."""
        return self._build_row_kernel(cfg["tile_n"])(cfg["block_m"], cfg["threads"])
