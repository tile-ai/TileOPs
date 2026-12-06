"""Helpers several GEMM kernels share: accumulator layouts, the persistent narrow-tile grid,
the split-K reduction, the program signature and host-side launch facts."""

import dataclasses
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang.cuda.intrinsics.macro.wgmma_macro_generator import (
    TensorCoreIntrinEmitter as WgmmaEmitter,
)

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    TMA_INTERLEAVE_NONE,
    TMA_L2_PROMOTION_128B,
    TMA_OOB_FILL_NONE,
    TMA_SWIZZLE_NONE,
    WARPGROUP_THREADS,
)
from tileops._kernels.tiling import grouped_tile_id

__all__ = [
    "CONSUMER_BAR_WG0",
    "CONSUMER_BAR_WG1",
    "FP8NoBiasMixin",
    "GEMMOutputMixin",
    "NarrowGrid",
    "declared_strides",
    "narrow_grid",
    "narrow_grid_tile",
    "native_acc_layout",
    "prim_main",
    "splitk_reduce_kernel",
    "store_tile",
    "tma_2d",
    "tma_misalignment",
    "wgmma_acc_layout",
    "wgmma_step",
    "ws_load_stage",
    "ws_mma_drain",
    "ws_mma_step",
]


def declared_strides(t: torch.Tensor) -> tuple:
    """The strides a program declares for *t*: none where it is contiguous, else its own."""
    return () if t.is_contiguous() else t.stride()


class FP8NoBiasMixin:
    """``forward`` of a scaled FP8 GEMM kernel without a bias epilogue; mixed into a
    :class:`~tileops._kernels.kernel_base.Kernel`."""

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None:
            raise ValueError(f"{type(self).__name__} has no bias epilogue")
        return self.program(self._compile)(a, b, scale_a, scale_b)


class GEMMOutputMixin:
    """The output dtype's TileLang name and the bias stand-in of a kernel holding
    ``out_dtype``; mixed into a :class:`~tileops._kernels.kernel_base.Kernel`."""

    out_dtype: torch.dtype

    @property
    def out_dtype_str(self) -> str:
        return self.dtype_to_str(self.out_dtype)

    def _bias_operand(self, bias: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
        """The bias, or a one-element stand-in the no-bias program never reads."""
        if bias is not None:
            return bias
        return self._workspace(
            ("unused_bias", like.device),
            lambda: torch.zeros(1, dtype=self.out_dtype, device=like.device),
        )


# One named-barrier id per consumer warpgroup of the two-consumer kernels: each group arrives
# on its own barrier (``arrive_count=128``) instead of a block-wide sync.
CONSUMER_BAR_WG0 = 8
CONSUMER_BAR_WG1 = 9


def tma_misalignment(
    m: int, n: int, k: int, dtype: torch.dtype, trans_a: bool, trans_b: bool
) -> str | None:
    """Why TMA cannot address these operands, or ``None`` when it can.

    TMA addresses each operand's innermost dimension in 16-byte units, so that extent
    must be a multiple of ``16 / itemsize`` elements: ``K`` for a non-transposed ``A``
    and a transposed ``B``, ``M`` for a transposed ``A``, ``N`` for a non-transposed
    ``B``. Checked here because TileLang's own descriptor check names nothing to change.
    """
    step = 16 // dtype.itemsize
    a_dim, a_extent = ("m", m) if trans_a else ("k", k)
    b_dim, b_extent = ("k", k) if trans_b else ("n", n)
    offenders = dict.fromkeys(
        f"{d}={v}" for d, v in ((a_dim, a_extent), (b_dim, b_extent)) if v % step
    )
    if not offenders:
        return None
    layout = f"{'T' if trans_a else 'N'}{'T' if trans_b else 'N'}"
    return (
        f"TMA addresses each operand's innermost dimension in 16-byte units, so it "
        f"must be a multiple of {step} elements for {dtype}; the {layout} layout "
        f"makes that {a_dim} for a and {b_dim} for b, and {', '.join(offenders)}"
    )


def tma_2d(
    tma_dtype,
    data,
    cols,
    rows,
    row_bytes,
    box_cols,
    box_rows,
    *,
    swizzle=TMA_SWIZZLE_NONE,
    promotion=TMA_L2_PROMOTION_128B,
):
    """A TMA descriptor of a row-major ``[rows, cols]`` tensor in ``[box_rows, box_cols]``
    boxes. TMA does not read the innermost stride, passed as 1."""
    return T.create_tma_descriptor(
        tma_dtype,
        2,
        data,
        cols,
        rows,
        1,
        row_bytes,
        box_cols,
        box_rows,
        1,
        1,
        TMA_INTERLEAVE_NONE,
        swizzle,
        promotion,
        TMA_OOB_FILL_NONE,
    )


def wgmma_acc_layout(buf, rows: int, cols: int, chunk: int, operand_dtype, accum_dtype):
    """The layout ``T.wgmma_gemm`` gives one warpgroup's ``rows x cols`` NT accumulator over K
    steps of *chunk*, *operand_dtype* operands accumulating in *accum_dtype*; the
    ``dense_wgmma_helper.h`` WGMMAs write the same registers."""
    return WgmmaEmitter(
        a_dtype=operand_dtype,
        b_dtype=operand_dtype,
        accum_dtype=accum_dtype,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=4,
        block_col_warps=1,
        warp_row_tiles=rows // 4,
        warp_col_tiles=cols,
        chunk=chunk,
    ).make_mma_store_layout(buf)


def native_acc_layout(
    buf, rows: int, cols: int, chunk: int, operand_dtype, accum_dtype, first_thread: int
):
    """:func:`wgmma_acc_layout` for the warpgroup starting at thread *first_thread*."""
    base = wgmma_acc_layout(buf, rows, cols, chunk, operand_dtype, accum_dtype)
    return T.Fragment(
        [rows, cols],
        forward_thread_fn=lambda i, j: base.map_forward_thread([i, j])[0] + first_thread,
        forward_index_fn=lambda i, j: base.map_forward_index([i, j]),
    )


def prim_main(
    name: str,
    body: Callable,
    operands: tuple,
    c: tuple,
    bias: tuple | None = None,
) -> Callable:
    """The program running ``body(*operands, bias, c)``, with ``bias`` a parameter
    between the operands and C, or ``None`` when *bias* is ``None``.

    *operands* holds one ``(shape, dtype)`` pair, the parameter ``w``, or two, ``a`` and
    ``b``; *c* and *bias* are one pair each. The program's symbol is ``{name}_bias_main``
    with a bias, else ``{name}_main``.
    """
    c_shape, c_dtype = c
    if len(operands) == 1:
        ((w_shape, w_dtype),) = operands
        if bias is None:

            @T.prim_func
            def main(
                w: T.Tensor(w_shape, w_dtype),  # type: ignore
                c: T.Tensor(c_shape, c_dtype),  # type: ignore
            ) -> None:
                body(w, None, c)

        else:
            bias_shape, bias_dtype = bias

            @T.prim_func
            def main(
                w: T.Tensor(w_shape, w_dtype),  # type: ignore
                bias: T.Tensor(bias_shape, bias_dtype),  # type: ignore
                c: T.Tensor(c_shape, c_dtype),  # type: ignore
            ) -> None:
                body(w, bias, c)

    else:
        (a_shape, a_dtype), (b_shape, b_dtype) = operands
        if bias is None:

            @T.prim_func
            def main(
                a: T.Tensor(a_shape, a_dtype),  # type: ignore
                b: T.Tensor(b_shape, b_dtype),  # type: ignore
                c: T.Tensor(c_shape, c_dtype),  # type: ignore
            ) -> None:
                body(a, b, None, c)

        else:
            bias_shape, bias_dtype = bias

            @T.prim_func
            def main(
                a: T.Tensor(a_shape, a_dtype),  # type: ignore
                b: T.Tensor(b_shape, b_dtype),  # type: ignore
                bias: T.Tensor(bias_shape, bias_dtype),  # type: ignore
                c: T.Tensor(c_shape, c_dtype),  # type: ignore
            ) -> None:
                body(a, b, bias, c)

    symbol = f"{name}_main" if bias is None else f"{name}_bias_main"
    return main.with_attr("global_symbol", symbol)


@target_cache(maxsize=32)
def splitk_reduce_kernel(
    split_k: int,
    m: int,
    n: int,
    dtype: str = "float16",
    activation: str = "none",
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Reduce the split-K fp32 workspace into the final output.

    Sums ``w[split_k, m, n]`` over the slice axis in fp32, adds ``bias[n]`` (in *dtype*)
    under *has_bias*, applies *activation* (``"silu_and_mul"`` takes columns ``[0, n/2)``
    as gate and ``[n/2, n)`` as up, giving ``[m, n/2]``), and casts to *out_dtype*, or
    *dtype* when it is ``None``.

    ``C`` is a parameter, not a JIT-allocated output, so no allocation sits between the
    mainloop and reduce launches.

    Returns:
        JIT factory taking ``(elems_per_cta)``."""
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    if activation not in ("none", "silu_and_mul"):
        raise ValueError(f"unsupported split-K epilogue: {activation}")
    gated = activation == "silu_and_mul"
    if gated and n % 2:
        raise ValueError("silu_and_mul requires an even output width")
    out_n = n // 2 if gated else n

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: gated},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _splitk_reduce_func(elems_per_cta: int = 1024) -> Callable:
        def _slice_sum(w, bias, gi, gj):
            expr = w[0, gi, gj]
            for s in range(1, split_k):
                expr = expr + w[s, gi, gj]
            if has_bias:
                expr = expr + T.cast(bias[gj], accum_dtype)
            return expr

        @T.macro
        def _splitk_reduce_body(w, bias, c):
            total = m * out_n
            with T.Kernel(T.ceildiv(total, elems_per_cta), threads=256) as bx:
                base = bx * elems_per_cta
                for t in T.Parallel(elems_per_cta):
                    idx = base + t
                    if idx < total:
                        gi = idx // out_n
                        gj = idx % out_n
                        if gated:
                            gate = _slice_sum(w, bias, gi, gj)
                            up = _slice_sum(w, bias, gi, out_n + gj)
                            c[gi, gj] = T.cast(gate * T.sigmoid(gate) * up, c_dtype)
                        else:
                            c[gi, gj] = T.cast(_slice_sum(w, bias, gi, gj), c_dtype)

        return prim_main(
            "_splitk_reduce",
            _splitk_reduce_body,
            (((split_k, m, n), accum_dtype),),
            ((m, out_n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _splitk_reduce_func


@dataclasses.dataclass(frozen=True)
class NarrowGrid:
    """Tile counts of a persistent 128-row grid whose last ``narrow_rows`` row tiles start
    with ``narrow_cols`` tiles ``narrow_n`` wide. Tile ids run the full rows, then those
    rows' wide tiles, then the narrow tiles; ``narrow_n`` 0 is the uniform grid."""

    rows: int
    cols: int
    block_n: int
    narrow_n: int
    narrow_rows: int
    narrow_cols: int
    full_rows: int
    tail_cols: int
    full_tiles: int
    wide_tiles: int
    total_tiles: int


def narrow_grid(
    m: int, n: int, block_n: int, narrow_n: int, narrow_rows: int, narrow_cols: int
) -> NarrowGrid:
    """The grid of 128 x ``block_n`` tiles over ``m x n`` with the narrow tiles given."""
    rows, cols = -(-m // 128), -(-n // block_n)
    full_rows, tail_cols = rows, 0
    if narrow_n:
        span = narrow_cols * narrow_n
        if not (
            0 < narrow_n < block_n
            and narrow_n % 8 == 0
            and 0 < narrow_rows <= rows
            and 0 < span <= n
        ):
            raise ValueError(
                f"narrow tiles ({narrow_rows} rows, {narrow_cols} x {narrow_n}) do not fit "
                f"a {m} x {n} grid of 128 x {block_n} tiles"
            )
        full_rows, tail_cols = rows - narrow_rows, -(-(n - span) // block_n)
    full_tiles = full_rows * cols
    wide_tiles = full_tiles + narrow_rows * tail_cols
    return NarrowGrid(
        rows,
        cols,
        block_n,
        narrow_n,
        narrow_rows,
        narrow_cols,
        full_rows,
        tail_cols,
        full_tiles,
        wide_tiles,
        wide_tiles + narrow_rows * narrow_cols,
    )


@T.macro
def narrow_grid_tile(flat_id, mt, nt, *, grid: NarrowGrid, group_size_m: int):
    """Write tile ``flat_id``'s row tile to ``mt[0]``. On a uniform grid ``nt[0]`` gets its
    column tile; with narrow tiles, its first column, and ``nt[1]`` 1 for a narrow tile."""
    g = grid
    if g.narrow_n == 0:
        grouped_tile_id(
            flat_id, mt, nt, group_size_m=group_size_m, num_pid_m=g.rows, num_pid_n=g.cols
        )
    else:
        # An empty segment gets no branch (its raster would divide by zero).
        if g.wide_tiles == 0:
            _segment_tile(flat_id, mt, nt, grid=g, group_size_m=group_size_m, narrow=True)
        elif flat_id < T.int32(g.wide_tiles):
            if g.full_tiles == 0:
                _segment_tile(flat_id, mt, nt, grid=g, group_size_m=group_size_m, narrow=False)
            elif g.wide_tiles == g.full_tiles or flat_id < T.int32(g.full_tiles):
                grouped_tile_id(
                    flat_id,
                    mt,
                    nt,
                    group_size_m=group_size_m,
                    num_pid_m=g.full_rows,
                    num_pid_n=g.cols,
                )
                nt[0] = nt[0] * g.block_n
                nt[1] = 0
            else:
                _segment_tile(flat_id, mt, nt, grid=g, group_size_m=group_size_m, narrow=False)
        else:
            _segment_tile(flat_id, mt, nt, grid=g, group_size_m=group_size_m, narrow=True)


@T.macro
def _segment_tile(flat_id, mt, nt, *, grid: NarrowGrid, group_size_m: int, narrow: bool):
    """Tile ``flat_id`` of the last ``narrow_rows`` row tiles: a narrow tile, or a wide one
    right of the narrow tiles."""
    g = grid
    grouped_tile_id(
        flat_id - T.int32(g.wide_tiles if narrow else g.full_tiles),
        mt,
        nt,
        group_size_m=group_size_m,
        num_pid_m=g.narrow_rows,
        num_pid_n=g.narrow_cols if narrow else g.tail_cols,
        row0=g.full_rows,
    )
    if narrow:
        nt[0] = nt[0] * g.narrow_n
        nt[1] = 1
    else:
        nt[0] = g.narrow_cols * g.narrow_n + nt[0] * g.block_n
        nt[1] = 0


@T.macro
def wgmma_step(a_ring, b_ring, slot, acc, ki, helper, trans_a, trans_b):
    """One K step of ring slot *slot* into *acc*: one ``dense_wgmma_helper.h`` *helper* call,
    or ``T.wgmma_gemm`` where *helper* is ``None``."""
    if helper:
        T.call_extern(  # lint: extern-target allow: a dense_wgmma_helper.h WGMMA, by tile width
            "handle",
            helper,
            acc.data,
            T.address_of(a_ring[slot, 0, 0]),
            T.address_of(b_ring[slot, 0, 0]),
            T.if_then_else(ki > 0, 1, 0),
        )
    else:
        T.wgmma_gemm(
            a_ring[slot, :, :],
            b_ring[slot, :, :],
            acc,
            transpose_A=trans_a,
            transpose_B=trans_b,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=(ki == 0),
        )


@T.macro
def ws_load_stage(
    a,
    b,
    a_top,
    a_bot,
    b_smem,
    ab_full,
    slot,
    kb,
    m_start,
    n_start,
    *,
    top_rows: int,
    bot_rows: int,
    half_m: int,
    block_n: int,
    block_k: int,
):
    """Load the top A box, the optional bottom A box and the B box into one ring slot; TMA
    zero-fills the tails."""
    ks = kb * block_k
    T.tma_copy(
        a[m_start : m_start + top_rows, ks : ks + block_k],
        a_top[slot, 0:top_rows, :],
        barrier=ab_full[slot],
    )
    if bot_rows > 0:
        T.tma_copy(
            a[m_start + half_m : m_start + half_m + bot_rows, ks : ks + block_k],
            a_bot[slot, 0:bot_rows, :],
            barrier=ab_full[slot],
        )
    T.tma_copy(
        b[n_start : n_start + block_n, ks : ks + block_k],
        b_smem[slot, 0:block_n, :],
        barrier=ab_full[slot],
    )


@T.macro
def ws_mma_step(
    a_smem, b_smem, ab_full, ab_empty, acc, prev, slot, phase, ki, *, native=None, native_n=0
):
    """Wait for the slot, issue the WGMMA, and release the previous slot after ``wait_wgmma(1)``."""
    T.barrier_wait(ab_full[slot], phase)
    if native_n:
        native(acc, a_smem, b_smem, slot, ki, native_n)
    else:
        wgmma_step(a_smem, b_smem, slot, acc, ki, None, False, True)
    if ki > 0:
        T.wait_wgmma(1)
        T.barrier_arrive(ab_empty[prev[0]])
    prev[0] = slot


@T.macro
def ws_mma_drain(ab_empty, acc, prev, *, num_regs: int):
    """Close a :func:`ws_mma_step` mainloop: the last WGMMA retires and releases its slot."""
    T.wait_wgmma(0)
    T.barrier_arrive(ab_empty[prev[0]])
    T.warpgroup_fence_operand(acc, num_regs=num_regs)


@T.macro
def store_tile(
    c,
    out,
    c_smem,
    m_start,
    n_start,
    rows,
    cols,
    *,
    bar: int,
    half_m: int,
    block_n: int,
    stage_store: bool,
    native: bool = False,
):
    """Store full tiles through the staging tile and one TMA box when ``stage_store``, otherwise
    element by element under guards. ``native`` marks ``out`` as carrying the annotated
    :func:`native_acc_layout`.
    """
    if stage_store and rows == T.int32(half_m) and cols == T.int32(block_n):
        T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
        if native:
            # FIXME(staged-rollout): the native-width store skips stmatrix.
            #
            # Broken invariant: T.copy of a fragment to shared memory lowers correctly
            #   inside a warp-role branch.
            # Why: TileLang's stmatrix lowering subtracts the branch's first thread from a
            #      layout already absolute in threads.
            # Cleanup: return to T.copy once TileLang offsets the thread once.
            for i, j in T.Parallel(half_m, block_n):
                c_smem[i, j] = out[i, j]
        else:
            T.copy(out, c_smem)
        T.fence_proxy_async()
        T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
        T.copy(c_smem, c[m_start, n_start])
    elif rows > T.int32(0):
        for i, j in T.Parallel(half_m, block_n):
            if i < rows and j < cols:
                c[m_start + i, n_start + j] = out[i, j]
