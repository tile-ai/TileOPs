"""Helpers several GEMM kernels share: accumulator layouts, the persistent narrow-tile grid,
the split-K reduction, the program signature and host-side launch facts."""

import dataclasses
import math
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang.cuda.intrinsics.macro.wgmma_macro_generator import (
    TensorCoreIntrinEmitter as WgmmaEmitter,
)

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops_nvidia_h200.constants import (
    TMA_INTERLEAVE_NONE,
    TMA_L2_PROMOTION_128B,
    TMA_OOB_FILL_NONE,
    TMA_SWIZZLE_NONE,
    WARPGROUP_THREADS,
)
from tileops_nvidia_h200.tiling import grouped_tile_id

__all__ = [
    "CONSUMER_BAR_WG0",
    "CONSUMER_BAR_WG1",
    "FP8NoBiasMixin",
    "GEMMOutputMixin",
    "NarrowGrid",
    "declared_strides",
    "flat_view",
    "narrow_grid",
    "narrow_grid_tile",
    "native_acc_layout",
    "prim_main",
    "splitk_reduce_kernel",
    "store_tile",
    "tma_2d",
    "tma_misalignment",
    "wgmma_acc_layout",
    "ws_load_stage",
    "ws_mma_drain",
]


def declared_strides(tensor: torch.Tensor) -> tuple:
    """The strides a program declares for *tensor*: none where it is contiguous, else its own."""
    return () if tensor.is_contiguous() else tensor.stride()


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
        f"{dim}={extent}" for dim, extent in ((a_dim, a_extent), (b_dim, b_extent)) if extent % step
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


def flat_view(buf, *index, extent=1, dtype=None):
    """An unchecked contiguous 1-D view of ``extent`` ``dtype`` elements (``buf``'s dtype by
    default) starting at ``buf[index]``. The address is unsigned 32-bit when ``buf`` has fewer
    than 2**32 elements. Callers keep the view aligned and inside ``buf``."""
    narrow = math.prod(int(dim) for dim in buf.shape) < 2**32
    elem = buf[tuple(T.Cast("uint32" if narrow else "int64", i) for i in index)]
    return T.make_tensor_from_addr(
        T.access_ptr(elem, "rw"), (extent,), dtype or buf.dtype, storage_scope=buf.scope()
    )


def wgmma_acc_layout(buf, rows: int, cols: int, chunk: int, operand_dtype, accum_dtype):
    """The layout ``T.wgmma_gemm`` gives one warpgroup's ``rows x cols`` NT accumulator over K
    steps of *chunk*, *operand_dtype* operands accumulating in *accum_dtype*; the
    ``wgmma`` steps write the same registers."""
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
                w: T.Tensor(w_shape, w_dtype),
                c: T.Tensor(c_shape, c_dtype),
            ) -> None:
                body(w, None, c)

        else:
            bias_shape, bias_dtype = bias

            @T.prim_func
            def main(
                w: T.Tensor(w_shape, w_dtype),
                bias: T.Tensor(bias_shape, bias_dtype),
                c: T.Tensor(c_shape, c_dtype),
            ) -> None:
                body(w, bias, c)

    else:
        (a_shape, a_dtype), (b_shape, b_dtype) = operands
        if bias is None:

            @T.prim_func
            def main(
                a: T.Tensor(a_shape, a_dtype),
                b: T.Tensor(b_shape, b_dtype),
                c: T.Tensor(c_shape, c_dtype),
            ) -> None:
                body(a, b, None, c)

        else:
            bias_shape, bias_dtype = bias

            @T.prim_func
            def main(
                a: T.Tensor(a_shape, a_dtype),
                b: T.Tensor(b_shape, b_dtype),
                bias: T.Tensor(bias_shape, bias_dtype),
                c: T.Tensor(c_shape, c_dtype),
            ) -> None:
                body(a, b, bias, c)

    symbol = f"{name}_main" if bias is None else f"{name}_bias_main"
    return main.with_attr("global_symbol", symbol)


def persistent_main(name: str, body: Callable, operands: tuple, c: tuple, bias: tuple | None):
    """:func:`prim_main` of a persistent grid over a runtime M: the program also takes the
    int32 ``group_size_m``, ``narrow_rows``, ``narrow_cols``, ``ctas`` and ``waves`` of a
    :class:`RuntimeGrid` and the five uint32 ``(mul, shr)`` pairs of its divisors between the
    operands (and bias) and C, and runs ``body(a, b, bias, c, *those ints, divisors)``."""
    (a_shape, a_dtype), (b_shape, b_dtype) = operands
    c_shape, c_dtype = c
    if bias is None:

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, a_dtype),
            b: T.Tensor(b_shape, b_dtype),
            group_size_m: T.int32,
            narrow_rows: T.int32,
            narrow_cols: T.int32,
            ctas: T.int32,
            waves: T.int32,
            g_mul: T.uint32,
            g_shr: T.uint32,
            last_mul: T.uint32,
            last_shr: T.uint32,
            nlast_mul: T.uint32,
            nlast_shr: T.uint32,
            tail_mul: T.uint32,
            tail_shr: T.uint32,
            ncols_mul: T.uint32,
            ncols_shr: T.uint32,
            c: T.Tensor(c_shape, c_dtype),
        ) -> None:
            body(
                a,
                b,
                None,
                c,
                group_size_m,
                narrow_rows,
                narrow_cols,
                ctas,
                waves,
                (
                    (g_mul, g_shr),
                    (last_mul, last_shr),
                    (nlast_mul, nlast_shr),
                    (tail_mul, tail_shr),
                    (ncols_mul, ncols_shr),
                ),
            )

    else:
        bias_shape, bias_dtype = bias

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, a_dtype),
            b: T.Tensor(b_shape, b_dtype),
            bias: T.Tensor(bias_shape, bias_dtype),
            group_size_m: T.int32,
            narrow_rows: T.int32,
            narrow_cols: T.int32,
            ctas: T.int32,
            waves: T.int32,
            g_mul: T.uint32,
            g_shr: T.uint32,
            last_mul: T.uint32,
            last_shr: T.uint32,
            nlast_mul: T.uint32,
            nlast_shr: T.uint32,
            tail_mul: T.uint32,
            tail_shr: T.uint32,
            ncols_mul: T.uint32,
            ncols_shr: T.uint32,
            c: T.Tensor(c_shape, c_dtype),
        ) -> None:
            body(
                a,
                b,
                bias,
                c,
                group_size_m,
                narrow_rows,
                narrow_cols,
                ctas,
                waves,
                (
                    (g_mul, g_shr),
                    (last_mul, last_shr),
                    (nlast_mul, nlast_shr),
                    (tail_mul, tail_shr),
                    (ncols_mul, ncols_shr),
                ),
            )

    symbol = f"{name}_main" if bias is None else f"{name}_bias_main"
    return main.with_attr("global_symbol", symbol)


@target_cache(maxsize=32)
def splitk_reduce_kernel(
    split_k: int,
    m: int | None,
    n: int,
    dtype: str = "float16",
    activation: str = "none",
    has_bias: bool = False,
    out_dtype: str | None = None,
    slice_rows: int = 0,
) -> Callable:
    """Reduce the split-K fp32 workspace into the final output.

    Sums ``w[split_k, m, n]`` over the slice axis in fp32, adds ``bias[n]`` (in *dtype*)
    under *has_bias*, applies *activation* (``"silu_and_mul"`` takes columns ``[0, n/2)``
    as gate and ``[n/2, n)`` as up, giving ``[m, n/2]``), and casts to *out_dtype*, or
    *dtype* when it is ``None``.

    ``C`` is a parameter, not a JIT-allocated output, so no allocation sits between the
    mainloop and reduce launches. With ``m=None``, the workspace supplies M at runtime,
    or, for a workspace of *slice_rows* rows a slice, ``C`` does.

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
        rows = T.dynamic("m") if m is None else m
        w_rows = slice_rows or rows
        # A plain dynamic reduction needs no row/column division to address a slice.
        flat = m is None and not gated and not has_bias

        def _slice_sum(w, bias, row, col):
            expr = w[0, row, col]
            for split in range(1, split_k):
                expr = expr + w[split, row, col]
            if has_bias:
                expr = expr + T.cast(bias[col], accum_dtype)
            return expr

        @T.macro
        def _splitk_reduce_body(w, bias, c):
            total = rows * out_n
            with T.Kernel(T.ceildiv(total, elems_per_cta), threads=256) as bx:
                if flat:
                    flat_w = T.reshape(w, (split_k, 1, w_rows * n))
                    flat_c = T.reshape(c, (1, rows * n))
                base = bx * elems_per_cta
                for t in T.Parallel(elems_per_cta):
                    idx = base + t
                    if idx < total:
                        row = idx // out_n
                        col = idx % out_n
                        if flat:
                            flat_c[0, idx] = T.cast(_slice_sum(flat_w, bias, 0, idx), c_dtype)
                        elif gated:
                            gate = _slice_sum(w, bias, row, col)
                            up = _slice_sum(w, bias, row, out_n + col)
                            c[row, col] = T.cast(gate * T.sigmoid(gate) * up, c_dtype)
                        else:
                            c[row, col] = T.cast(_slice_sum(w, bias, row, col), c_dtype)

        return prim_main(
            "_splitk_reduce",
            _splitk_reduce_body,
            (((split_k, w_rows, n), accum_dtype),),
            ((rows, out_n), c_dtype),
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
    if grid.narrow_n == 0:
        grouped_tile_id(
            flat_id, mt, nt, group_size_m=group_size_m, num_pid_m=grid.rows, num_pid_n=grid.cols
        )
    # An empty segment gets no branch (its raster would divide by zero).
    elif grid.wide_tiles == 0:
        _segment_tile(flat_id, mt, nt, grid=grid, group_size_m=group_size_m, narrow=True)
    elif flat_id < T.int32(grid.wide_tiles):
        if grid.full_tiles == 0:
            _segment_tile(flat_id, mt, nt, grid=grid, group_size_m=group_size_m, narrow=False)
        elif grid.wide_tiles == grid.full_tiles or flat_id < T.int32(grid.full_tiles):
            grouped_tile_id(
                flat_id,
                mt,
                nt,
                group_size_m=group_size_m,
                num_pid_m=grid.full_rows,
                num_pid_n=grid.cols,
            )
            nt[0] = nt[0] * grid.block_n
            nt[1] = 0
        else:
            _segment_tile(flat_id, mt, nt, grid=grid, group_size_m=group_size_m, narrow=False)
    else:
        _segment_tile(flat_id, mt, nt, grid=grid, group_size_m=group_size_m, narrow=True)


class RuntimeGrid:
    """:class:`NarrowGrid` over a runtime M and runtime narrow counts: the tile counts as
    expressions of ``m`` and the program's ``group_size_m``, ``narrow_rows`` and
    ``narrow_cols`` parameters. ``narrow_n`` 0 is the uniform grid. ``launch`` is
    ``sm_count`` under a nonzero ``narrow_n``, else the fewest CTAs that run the tiles in as
    many waves. The host passes the program's CTA count ``ctas``, its ``waves`` and the
    ``divisors`` of :func:`runtime_grid_tile`, so a CTA's start divides by nothing at runtime."""

    def __init__(
        self,
        m,
        n,
        block_n,
        narrow_n,
        group_size_m,
        narrow_rows,
        narrow_cols,
        sm_count,
        ctas,
        waves,
        divisors,
    ):
        self.n, self.block_n, self.narrow_n = n, block_n, narrow_n
        self.cols = -(-n // block_n)
        self.group_size_m = group_size_m
        self.rows = T.ceildiv(m, 128)
        if narrow_n:
            self.narrow_rows, self.narrow_cols = narrow_rows, narrow_cols
            self.full_rows = self.rows - narrow_rows
            self.tail_cols = T.ceildiv(n - narrow_cols * narrow_n, block_n)
            self.full_tiles = self.full_rows * self.cols
            self.wide_tiles = self.full_tiles + narrow_rows * self.tail_cols
            self.total_tiles = self.wide_tiles + narrow_rows * narrow_cols
            self.launch = sm_count
        else:
            self.total_tiles = self.rows * self.cols
            self.launch = T.ceildiv(self.total_tiles, T.ceildiv(self.total_tiles, sm_count))
        self.ctas, self.waves, self.divisors = ctas, waves, divisors

    def read_bounds(self, tiles):
        """Read the narrow grid's section bounds from *tiles*; see :func:`hold_bounds`."""
        self.total_tiles, self.full_tiles, self.wide_tiles = tiles[0], tiles[1], tiles[2]


@T.macro
def hold_bounds(grid):
    """Move a narrow grid's section bounds into a local buffer that *grid* reads from.

    TileLang's index analysis carries every branch condition it can see into each access
    below it; bounds read from a local buffer keep the runtime grid arithmetic out of that
    analysis, which otherwise multiplies the program's compile time. The uniform grid's one
    bound costs that analysis little and stays an expression."""
    if grid.narrow_n:
        tiles = T.alloc_local((3,), "int32")
        tiles[0] = grid.total_tiles
        tiles[1] = grid.full_tiles
        tiles[2] = grid.wide_tiles
        grid.read_bounds(tiles)


@T.macro
def runtime_grid_tile(flat_id, mt, nt, *, grid: RuntimeGrid):
    """:func:`narrow_grid_tile` on a :class:`RuntimeGrid`. A segment's branch runs only for
    its own tile ids. The grid's divisors divide by the group height; by the last group's
    height above and in the narrow rows; and by the tail and narrow column counts."""
    _, last_div, nlast_div, tail_div, ncols_div = grid.divisors
    if grid.narrow_n == 0:
        _section_tile(flat_id, mt, nt, grid.rows, 0, grid.cols, None, grid, last_div)
    elif flat_id < grid.full_tiles:
        _section_tile(flat_id, mt, nt, grid.full_rows, 0, grid.cols, None, grid, last_div)
        nt[0] = nt[0] * grid.block_n
        nt[1] = 0
    elif flat_id < grid.wide_tiles:
        _section_tile(
            flat_id - grid.full_tiles,
            mt,
            nt,
            grid.narrow_rows,
            grid.full_rows,
            grid.tail_cols,
            tail_div,
            grid,
            nlast_div,
        )
        nt[0] = grid.narrow_cols * grid.narrow_n + nt[0] * grid.block_n
        nt[1] = 0
    else:
        _section_tile(
            flat_id - grid.wide_tiles,
            mt,
            nt,
            grid.narrow_rows,
            grid.full_rows,
            grid.narrow_cols,
            ncols_div,
            grid,
            nlast_div,
        )
        nt[0] = nt[0] * grid.narrow_n
        nt[1] = 1


def fast_divisor(d: int) -> tuple[int, int]:
    """The ``(mul, shr)`` with which :func:`fast_div` divides by *d*: the multiplier
    ``ceil(2**(32 + shr) / d)`` less ``2**32``, with ``shr = ceil(log2(d))``."""
    shr = (d - 1).bit_length()
    return -(-(1 << (32 + shr)) // d) - (1 << 32), shr


def fast_div(x, divisor):
    """The quotient of an int32 ``x`` in ``[0, 2**31)`` by the ``(mul, shr)`` *divisor*."""
    mul, shr = divisor
    ux = T.cast(x, "uint32")
    high = T.call_pure_extern("uint32", "__umulhi", ux, mul)
    return T.cast(T.shift_right(high + ux, shr), "int32")


@T.macro
def _section_tile(flat_id, mt, nt, rows, row0, cols, cols_div, grid: RuntimeGrid, last_div):
    """:func:`grouped_tile_id` of tile *flat_id* of a section of *rows* row tiles from *row0*
    and *cols* column tiles. *cols_div* divides by a runtime *cols*, None by the constant
    ``grid.cols`` of the first section; *last_div* by the height of its last raster group."""
    g = grid.group_size_m
    g_div = grid.divisors[0]
    # Through a local buffer, as in hold_bounds.
    v = T.alloc_local((3,), "int32")
    if cols_div is None:
        v[0] = T.cast(T.cast(flat_id, "uint32") // cols, "int32")
    else:
        v[0] = fast_div(flat_id, cols_div)
    v[1] = fast_div(v[0], g_div) * g
    v[2] = flat_id - v[1] * cols
    last = v[1] + g > rows
    q = fast_div(
        v[2], tuple(T.if_then_else(last, d, e) for d, e in zip(last_div, g_div, strict=True))
    )
    mt[0] = row0 + v[1] + v[2] - q * T.if_then_else(last, rows - v[1], g)
    nt[0] = q


@T.macro
def _segment_tile(flat_id, mt, nt, *, grid: NarrowGrid, group_size_m: int, narrow: bool):
    """Tile ``flat_id`` of the last ``narrow_rows`` row tiles: a narrow tile, or a wide one
    right of the narrow tiles."""
    grouped_tile_id(
        flat_id - T.int32(grid.wide_tiles if narrow else grid.full_tiles),
        mt,
        nt,
        group_size_m=group_size_m,
        num_pid_m=grid.narrow_rows,
        num_pid_n=grid.narrow_cols if narrow else grid.tail_cols,
        row0=grid.full_rows,
    )
    if narrow:
        nt[0] = nt[0] * grid.narrow_n
        nt[1] = 1
    else:
        nt[0] = grid.narrow_cols * grid.narrow_n + nt[0] * grid.block_n
        nt[1] = 0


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
    k_start = kb * block_k
    T.tma_copy(
        a[m_start : m_start + top_rows, k_start : k_start + block_k],
        a_top[slot, 0:top_rows, :],
        barrier=ab_full[slot],
    )
    if bot_rows > 0:
        T.tma_copy(
            a[m_start + half_m : m_start + half_m + bot_rows, k_start : k_start + block_k],
            a_bot[slot, 0:bot_rows, :],
            barrier=ab_full[slot],
        )
    T.tma_copy(
        b[n_start : n_start + block_n, k_start : k_start + block_k],
        b_smem[slot, 0:block_n, :],
        barrier=ab_full[slot],
    )


@T.macro
def ws_mma_drain(ab_empty, acc, prev, *, num_regs: int):
    """Close a warp-specialized consumer's mainloop: the last WGMMA retires and releases its
    slot."""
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
