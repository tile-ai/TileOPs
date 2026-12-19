"""INT8 NT GEMM with per-token / per-channel dequantization in the epilogue, for SM89 / SM90.

``d = (a @ b^T) * scale_a * scale_b + bias``: ``a`` is ``[m, k]`` and ``b`` is ``[n, k]``,
both int8; tensor-core instructions accumulate the product in int32. ``scale_a`` is one scale for the
tensor or one per row of ``a``, ``scale_b`` one for the tensor or one per row of ``b``. The
epilogue converts the int32 sum to fp32, multiplies by the row's and the column's scale,
adds the bias in fp32 and rounds once to the output dtype.
"""

from abc import abstractmethod
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._kernels.gemm.call_spec import GEMMINT8W8A8Call, GEMMINT8W8A8FwdInterface
from tileops._kernels.gemm.common import (
    CONSUMER_BAR_WG0,
    CONSUMER_BAR_WG1,
    GEMMOutputMixin,
    narrow_grid,
    narrow_grid_tile,
    native_acc_layout,
    store_tile,
    ws_load_stage,
    ws_mma_drain,
)
from tileops._kernels.gemm.heuristics import int8_pingpong_grid, int8_w8a8_config
from tileops._kernels.gemm.wgmma import wgmma_8bit_64xn
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.tiling import align_up, grouped_tile_id

__all__ = ["GEMMINT8W8A8Kernel", "GEMMINT8W8A8PingPongKernel", "GEMMINT8W8A8SimpleKernel"]


@T.macro
def _mma_step(a_smem, b_smem, ab_full, ab_empty, acc, prev, slot, phase, ki, *, native_n: int = 0):
    """Issue the WGMMA for ``slot``, then release ``prev`` after ``wait_wgmma(1)``; a nonzero
    ``native_n`` issues ``wgmma_8bit_64xn`` at that width."""
    T.barrier_wait(ab_full[slot], phase)
    if native_n:
        wgmma_8bit_64xn(
            acc,
            T.access_ptr(a_smem[slot, 0, 0], "r"),
            T.access_ptr(b_smem[slot, 0, 0], "r"),
            native_n,
            a_smem.shape[2] // 128,
            "int8",
            T.if_then_else(ki > 0, 1, 0),
        )
    else:
        T.wgmma_gemm(
            a_smem[slot, :, :],
            b_smem[slot, :, :],
            acc,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=(ki == 0),
        )
    if ki > 0:
        T.wait_wgmma(1)
        T.barrier_arrive(ab_empty[prev[0]])
    prev[0] = slot


@target_cache(maxsize=32)
def _gemm_int8_ws_kernel(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    per_token: bool,
    per_channel: bool,
    has_bias: bool,
    *,
    sm_count: int,
) -> Callable:
    """Warp-specialized persistent INT8 GEMM over 64-row tiles: one producer, one consumer.

    Where ``a`` has fewer rows than a tile, its box loads only the rows ``a`` has; the
    shared rows it leaves unwritten feed only accumulator rows past ``m``, never stored.

    Args:
        m: Rows of ``a`` and of the output.
        n: Rows of ``b``, columns of the output.
        k: Contraction dim, a multiple of 16 (TMA's 16-byte unit).
        out_dtype: ``"bfloat16"`` or ``"float16"``; the bias carries it too.
        per_token: ``scale_a`` is ``[m, 1]``; otherwise ``[1, 1]``.
        per_channel: ``scale_b`` is ``[1, n]``; otherwise ``[1, 1]``.
        has_bias: Whether the compiled function reads a ``[n]`` bias.
        sm_count: Persistent grid width, the device SM count; part of the cache key so a
            kernel built for one GPU is never reused on another.

    Returns:
        A ``@tilelang.jit`` factory; calling it with ``(block_n, num_stages, group_size_m,
        block_k)`` returns the compiled ``prim_func``.
    """
    # WGMMA's M extent, one consumer warpgroup's rows.
    block_m = 64

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_int8_ws_func(
        block_n: int = 64,
        num_stages: int = 8,
        group_size_m: int = 8,
        block_k: int = 128,
    ) -> Callable:
        # The consumer's 64 x block_n int32 accumulator, in registers per thread.
        num_regs = (block_m * block_n) // 128
        a_rows = min(m, block_m)
        num_pid_m = -(-m // block_m)
        num_pid_n = -(-n // block_n)
        total_tiles = num_pid_m * num_pid_n
        grid = min(sm_count, total_tiles)
        max_waves = -(-total_tiles // grid)
        k_iters = -(-k // block_k)
        scale_a_shape = (m, 1) if per_token else (1, 1)
        scale_b_shape = (1, n) if per_channel else (1, 1)
        bias_shape = (n,) if has_bias else (1,)
        stage_store = m >= block_m
        store_rows = block_m if stage_store else 1
        # These widths run one WGMMA of their own width per K atom (``wgmma_8bit_64xn``).
        native_n = block_n if block_n in (96, 160) else 0

        # Explicit scale layouts are needed with the annotated accumulator: each row is shared
        # by the four lanes holding it, each column by 32 lanes, in the consumer warpgroup
        # (threads 128..255).
        row_layout = T.Fragment(
            [block_m],
            forward_thread_fn=lambda i, r: 128 + i // 16 * 32 + i % 8 * 4 + r,
            replicate=4,
            forward_index_fn=lambda i: i % 16 // 8,
        )
        col_layout = T.Fragment(
            [block_n],
            forward_thread_fn=lambda j, r: 128 + r // 8 * 32 + r % 8 * 4 + j % 8 // 2,
            replicate=32,
            forward_index_fn=lambda j: j // 8 * 2 + j % 2,
        )

        @T.prim_func
        def _gemm_int8_ws_main(
            a: T.Tensor((m, k), "int8"),  # type: ignore
            b: T.Tensor((n, k), "int8"),  # type: ignore
            scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
            scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
            bias: T.Tensor(bias_shape, out_dtype),  # type: ignore
            c: T.Tensor((m, n), out_dtype),  # type: ignore
        ) -> None:
            with T.Kernel(grid, threads=256) as (pid,):
                a_smem = T.alloc_shared((num_stages, block_m, block_k), "int8")
                b_smem = T.alloc_shared((num_stages, block_n, block_k), "int8")
                c_smem = T.alloc_shared((store_rows, block_n), out_dtype)
                acc = T.alloc_fragment((block_m, block_n), "int32")
                out = T.alloc_fragment((block_m, block_n), out_dtype)
                scale_a_frag = T.alloc_fragment((block_m,), "float32")
                scale_b_frag = T.alloc_fragment((block_n,), "float32")
                bias_frag = T.alloc_fragment((block_n,), "float32")

                layouts = {
                    a_smem: tilelang.layout.make_swizzled_layout(a_smem),
                    b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                }
                if stage_store:
                    layouts[c_smem] = tilelang.layout.make_swizzled_layout(c_smem)
                if native_n:
                    layouts[acc] = native_acc_layout(
                        acc, block_m, block_n, block_k, T.int8, T.int32, 128
                    )
                    layouts[out] = native_acc_layout(
                        out, block_m, block_n, block_k, T.int8, T.int32, 128
                    )
                    layouts[scale_a_frag] = row_layout
                    layouts[scale_b_frag] = col_layout
                    layouts[bias_frag] = col_layout
                T.annotate_layout(layouts)

                ab_full = T.alloc_barrier([128] * num_stages)
                ab_empty = T.alloc_barrier([128] * num_stages)

                producer_k_step = T.alloc_var("int32", init=0)
                consumer_k_step = T.alloc_var("int32", init=0)
                prev = T.alloc_local((1,), "int32")
                tile_m = T.alloc_local((1,), "int32")
                tile_n = T.alloc_local((1,), "int32")

                tx = T.get_thread_binding()

                if tx < 128:
                    T.dec_max_nreg(24)
                    for w in T.serial(max_waves):
                        flat_id = T.int32(grid) * w + pid
                        if flat_id < total_tiles:
                            grouped_tile_id(
                                flat_id,
                                tile_m,
                                tile_n,
                                group_size_m=group_size_m,
                                num_pid_m=num_pid_m,
                                num_pid_n=num_pid_n,
                            )
                            m_start = tile_m[0] * block_m
                            n_start = tile_n[0] * block_n
                            for ki in T.Pipelined(k_iters, num_stages=0):
                                slot = producer_k_step % num_stages
                                T.barrier_wait(
                                    ab_empty[slot], ((producer_k_step // num_stages) & 1) ^ 1
                                )
                                ws_load_stage(
                                    a,
                                    b,
                                    a_smem,
                                    a_smem,
                                    b_smem,
                                    ab_full,
                                    slot,
                                    ki,
                                    m_start,
                                    n_start,
                                    top_rows=a_rows,
                                    bot_rows=0,
                                    half_m=block_m,
                                    block_n=block_n,
                                    block_k=block_k,
                                )
                                T.barrier_arrive(ab_full[slot])
                                producer_k_step = producer_k_step + 1
                else:
                    T.inc_max_nreg(232)
                    for w in T.serial(max_waves):
                        flat_id = T.int32(grid) * w + pid
                        if flat_id < total_tiles:
                            grouped_tile_id(
                                flat_id,
                                tile_m,
                                tile_n,
                                group_size_m=group_size_m,
                                num_pid_m=num_pid_m,
                                num_pid_n=num_pid_n,
                            )
                            m_start = tile_m[0] * block_m
                            n_start = tile_n[0] * block_n
                            # The tile's scales and bias, read into registers once a tile.
                            for i in T.Parallel(block_m):
                                scale_a_frag[i] = (
                                    scale_a[T.min(m_start + i, m - 1), 0]
                                    if per_token
                                    else scale_a[0, 0]
                                )
                            for j in T.Parallel(block_n):
                                scale_b_frag[j] = (
                                    scale_b[0, T.min(n_start + j, n - 1)]
                                    if per_channel
                                    else scale_b[0, 0]
                                )
                            if has_bias:
                                for j in T.Parallel(block_n):
                                    bias_frag[j] = T.cast(
                                        bias[T.min(n_start + j, n - 1)], "float32"
                                    )
                            for ki in T.Pipelined(k_iters, num_stages=0):
                                slot = consumer_k_step % num_stages
                                _mma_step(
                                    a_smem,
                                    b_smem,
                                    ab_full,
                                    ab_empty,
                                    acc,
                                    prev,
                                    slot,
                                    (consumer_k_step // num_stages) & 1,
                                    ki,
                                    native_n=native_n,
                                )
                                consumer_k_step = consumer_k_step + 1
                            ws_mma_drain(ab_empty, acc, prev, num_regs=num_regs)
                            if has_bias:
                                for i, j in T.Parallel(block_m, block_n):
                                    out[i, j] = T.cast(
                                        T.cast(acc[i, j], "float32")
                                        * scale_a_frag[i]
                                        * scale_b_frag[j]
                                        + bias_frag[j],
                                        out_dtype,
                                    )
                            else:
                                for i, j in T.Parallel(block_m, block_n):
                                    out[i, j] = T.cast(
                                        T.cast(acc[i, j], "float32")
                                        * scale_a_frag[i]
                                        * scale_b_frag[j],
                                        out_dtype,
                                    )
                            store_tile(
                                c,
                                out,
                                c_smem,
                                m_start,
                                n_start,
                                T.min(T.int32(block_m), T.int32(m) - m_start),
                                T.min(T.int32(block_n), T.int32(n) - n_start),
                                bar=CONSUMER_BAR_WG0,
                                half_m=block_m,
                                block_n=block_n,
                                stage_store=stage_store,
                                native=bool(native_n),
                            )

        return _gemm_int8_ws_main

    return _gemm_int8_ws_func


@target_cache(maxsize=32)
def _gemm_int8_pingpong_kernel(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    per_token: bool,
    per_channel: bool,
    has_bias: bool,
    *,
    sm_count: int,
) -> Callable:
    """Persistent ping-pong INT8 GEMM: two consumer warpgroups take whole 128-row tiles in
    turn, so one consumer's epilogue runs under the other's mainloop.

    Tiles are 128 or 192 wide (:func:`int8_pingpong_grid`); the 192-wide tile and the
    narrow tiles issue one WGMMA of their own width per K atom (``wgmma_8bit_64xn``). Every
    tile leaves through the TMA store, which drops what an M / N tail puts past the output.

    Returns:
        A ``@tilelang.jit`` factory; calling it with ``(num_stages, group_size_m, block_n,
        narrow_n, narrow_rows, narrow_cols)`` returns the compiled ``prim_func``.
    """
    block_m = 128
    half_m = 64
    block_k = 128

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_int8_pingpong_func(
        num_stages: int = 4,
        group_size_m: int = 16,
        block_n: int = 128,
        narrow_n: int = 0,
        narrow_rows: int = 0,
        narrow_cols: int = 0,
    ) -> Callable:
        num_regs = (half_m * block_n) // 128
        grid = narrow_grid(m, n, block_n, narrow_n, narrow_rows, narrow_cols)
        total_tiles = grid.total_tiles
        max_waves = -(-total_tiles // sm_count)
        # Each consumer takes every other wave.
        consumer_waves = -(-max_waves // 2)
        k_iters = -(-k // block_k)
        scale_a_shape = (m, 1) if per_token else (1, 1)
        scale_b_shape = (1, n) if per_channel else (1, 1)
        bias_shape = (n,) if has_bias else (1,)
        native = block_n != 128
        # The consumer's 128 threads stage a tile's column vectors over whole passes:
        # ``T.Parallel`` over a width that is not a multiple of the thread count writes past it.
        vec_n = align_up(block_n, 128)

        @T.macro
        def half_mma(a_ring, b_ring, slot, acc, ki, width):
            if native:
                wgmma_8bit_64xn(
                    acc,
                    T.access_ptr(a_ring[slot, 0, 0], "r"),
                    T.access_ptr(b_ring[slot, 0, 0], "r"),
                    width,
                    1,
                    "int8",
                    T.if_then_else(ki > 0, 1, 0),
                )
            else:
                T.wgmma_gemm(
                    a_ring[slot, :, :],
                    b_ring[slot, :, :],
                    acc,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                    clear_accum=(ki == 0),
                )

        @T.macro
        def store_half(
            c, acc, scale_a_frag, scale_b_smem, bias_smem, c_smem, row0, n_start, bar, width
        ):
            """Dequantize one 64-row half into c_smem and store its first ``width`` columns."""
            # The previous store may still read c_smem; waiting here lets the first one
            # overlap the mainloop that ran since.
            T.tma_store_wait(0)
            T.sync_threads(barrier_id=bar, arrive_count=128)
            if has_bias:
                for i, j in T.Parallel(half_m, width):
                    c_smem[i, j] = T.cast(
                        T.cast(acc[i, j], "float32") * scale_a_frag[i] * scale_b_smem[j]
                        + bias_smem[j],
                        out_dtype,
                    )
            else:
                for i, j in T.Parallel(half_m, width):
                    c_smem[i, j] = T.cast(
                        T.cast(acc[i, j], "float32") * scale_a_frag[i] * scale_b_smem[j], out_dtype
                    )
            T.fence_proxy_async()
            T.sync_threads(barrier_id=bar, arrive_count=128)
            T.tma_copy(c_smem[:, 0:width], c[row0 : row0 + half_m, n_start : n_start + width])

        @T.macro
        def by_width(body, tile_n, *args):
            """``body(*args, width)`` at the width of the tile ``tile_n`` names; each width is a
            compile-time int of the TMA boxes and WGMMAs ``body`` issues."""
            if narrow_n:
                if tile_n[1] == 1:
                    body(*args, narrow_n)
                else:
                    body(*args, block_n)
            else:
                body(*args, block_n)

        @T.macro
        def store_tile(
            c,
            acc_top,
            acc_bot,
            scale_a_top,
            scale_a_bot,
            scale_b_smem,
            bias_smem,
            c_smem,
            m_start,
            n_start,
            bar,
            width,
        ):
            """Store both 64-row halves of a tile, ``width`` columns of each."""
            store_half(
                c,
                acc_top,
                scale_a_top,
                scale_b_smem,
                bias_smem,
                c_smem,
                m_start,
                n_start,
                bar,
                width,
            )
            store_half(
                c,
                acc_bot,
                scale_a_bot,
                scale_b_smem,
                bias_smem,
                c_smem,
                m_start + half_m,
                n_start,
                bar,
                width,
            )

        @T.macro
        def mainloop(a_top, a_bot, b_smem, ab_full, ab_empty, acc_top, acc_bot, prev, w, width):
            """A consumer's K axis of its ``w``-th tile, ``width`` columns wide."""
            for ki in T.Pipelined(k_iters, num_stages=0):
                stage = w * k_iters + ki
                slot = stage % num_stages
                T.barrier_wait(ab_full[slot], (stage // num_stages) & 1)
                half_mma(a_top, b_smem, slot, acc_top, ki, width)
                half_mma(a_bot, b_smem, slot, acc_bot, ki, width)
                if ki > 0:
                    T.wait_wgmma(2)
                    T.barrier_arrive(ab_empty[prev[0]])
                prev[0] = slot

        @T.macro
        def consumer(
            wg,
            acc_top,
            acc_bot,
            scale_a_top,
            scale_a_bot,
            scale_b_smem,
            bias_smem,
            c_smem,
            prev,
            bar,
            ring,
            io,
            pid,
            tile_m,
            tile_n,
        ):
            """Consumer ``wg``: its every other tile, with its own accumulators, scales,
            staging tile, ring position and named barrier."""
            a_top, a_bot, b_smem, ab_full, ab_empty, turn = ring
            c, scale_a, scale_b, bias = io
            for j in T.serial(consumer_waves):
                w = 2 * j + wg
                flat_id = T.int32(sm_count) * w + pid
                if flat_id < total_tiles:
                    narrow_grid_tile(flat_id, tile_m, tile_n, grid=grid, group_size_m=group_size_m)
                    m_start = tile_m[0] * block_m
                    # A narrow grid gives the tile's first column; a uniform one its index.
                    n_start = tile_n[0] if narrow_n else tile_n[0] * block_n
                    # This consumer's j-th turn on the tensor cores.
                    T.barrier_wait(turn[wg], j & 1)
                    by_width(
                        mainloop,
                        tile_n,
                        a_top,
                        a_bot,
                        b_smem,
                        ab_full,
                        ab_empty,
                        acc_top,
                        acc_bot,
                        prev,
                        w,
                    )
                    # The other consumer's next tile may start its WGMMAs; they queue behind
                    # this tile's last.
                    if flat_id + T.int32(sm_count) < total_tiles:
                        T.barrier_arrive(turn[1 - wg])
                    T.wait_wgmma(0)
                    T.barrier_arrive(ab_empty[prev[0]])
                    T.warpgroup_fence_operand(acc_top, num_regs=num_regs)
                    T.warpgroup_fence_operand(acc_bot, num_regs=num_regs)
                    for i in T.Parallel(half_m):
                        scale_a_top[i] = (
                            scale_a[T.min(m_start + i, m - 1), 0] if per_token else scale_a[0, 0]
                        )
                        scale_a_bot[i] = (
                            scale_a[T.min(m_start + half_m + i, m - 1), 0]
                            if per_token
                            else scale_a[0, 0]
                        )
                    # The tile's column scales and bias, staged in shared memory: fragments
                    # indexed by column would hold block_n / 4 registers each beside the
                    # accumulators. The last tile's dequantization is done with them once
                    # this barrier passes.
                    T.sync_threads(barrier_id=bar, arrive_count=128)
                    for col in T.Parallel(vec_n):
                        scale_b_smem[col] = (
                            scale_b[0, T.min(n_start + col, n - 1)]
                            if per_channel
                            else scale_b[0, 0]
                        )
                        if has_bias:
                            bias_smem[col] = T.cast(bias[T.min(n_start + col, n - 1)], "float32")
                    by_width(
                        store_tile,
                        tile_n,
                        c,
                        acc_top,
                        acc_bot,
                        scale_a_top,
                        scale_a_bot,
                        scale_b_smem,
                        bias_smem,
                        c_smem,
                        m_start,
                        n_start,
                        bar,
                    )
            # Drain the last store before the CTA's shared memory goes.
            T.tma_store_wait(0)

        def accumulator_layouts(acc_top, acc_bot, scale_a_top, scale_a_bot, first_thread):
            """The native-width WGMMA layouts of one consumer's accumulators and row scales.

            ``wgmma_8bit_64xn``'s accumulator is not inferred from a ``T.wgmma_gemm``.
            """
            # Each row scale is shared by the four lanes holding the row.
            row_layout = T.Fragment(
                [half_m],
                forward_thread_fn=lambda i, r: first_thread + i // 16 * 32 + i % 8 * 4 + r,
                replicate=4,
                forward_index_fn=lambda i: i % 16 // 8,
            )
            return {
                acc_top: native_acc_layout(
                    acc_top, half_m, block_n, block_k, T.int8, T.int32, first_thread
                ),
                acc_bot: native_acc_layout(
                    acc_bot, half_m, block_n, block_k, T.int8, T.int32, first_thread
                ),
                scale_a_top: row_layout,
                scale_a_bot: row_layout,
            }

        @T.prim_func
        def _gemm_int8_pingpong_main(
            a: T.Tensor((m, k), "int8"),  # type: ignore
            b: T.Tensor((n, k), "int8"),  # type: ignore
            scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
            scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
            bias: T.Tensor(bias_shape, out_dtype),  # type: ignore
            c: T.Tensor((m, n), out_dtype),  # type: ignore
        ) -> None:
            with T.Kernel(sm_count, threads=384) as (pid,):
                a_top = T.alloc_shared((num_stages, half_m, block_k), "int8")
                a_bot = T.alloc_shared((num_stages, half_m, block_k), "int8")
                b_smem = T.alloc_shared((num_stages, block_n, block_k), "int8")
                acc_top_0 = T.alloc_fragment((half_m, block_n), "int32")
                acc_bot_0 = T.alloc_fragment((half_m, block_n), "int32")
                acc_top_1 = T.alloc_fragment((half_m, block_n), "int32")
                acc_bot_1 = T.alloc_fragment((half_m, block_n), "int32")
                scale_a_top_0 = T.alloc_fragment((half_m,), "float32")
                scale_a_bot_0 = T.alloc_fragment((half_m,), "float32")
                scale_a_top_1 = T.alloc_fragment((half_m,), "float32")
                scale_a_bot_1 = T.alloc_fragment((half_m,), "float32")
                vec_shape = (vec_n,)
                scale_b_smem_0 = T.alloc_shared(vec_shape, "float32")
                scale_b_smem_1 = T.alloc_shared(vec_shape, "float32")
                bias_smem_0 = T.alloc_shared(vec_shape, "float32")
                bias_smem_1 = T.alloc_shared(vec_shape, "float32")
                c_smem_0 = T.alloc_shared((half_m, block_n), out_dtype)
                c_smem_1 = T.alloc_shared((half_m, block_n), out_dtype)
                # A narrow tile stores whole 32-column boxes, a 64-byte swizzle; otherwise
                # 64-column boxes, a 128-byte swizzle.
                c_layout = (
                    tilelang.layout.make_half_bank_swizzled_layout
                    if narrow_n
                    else tilelang.layout.make_swizzled_layout
                )
                layouts = {
                    a_top: tilelang.layout.make_swizzled_layout(a_top),
                    a_bot: tilelang.layout.make_swizzled_layout(a_bot),
                    b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                    c_smem_0: c_layout(c_smem_0),
                    c_smem_1: c_layout(c_smem_1),
                }
                if native:
                    layouts.update(
                        accumulator_layouts(acc_top_0, acc_bot_0, scale_a_top_0, scale_a_bot_0, 128)
                    )
                    layouts.update(
                        accumulator_layouts(acc_top_1, acc_bot_1, scale_a_top_1, scale_a_bot_1, 256)
                    )
                T.annotate_layout(layouts)
                ab_full = T.alloc_barrier([128] * num_stages)
                ab_empty = T.alloc_barrier([128] * num_stages)
                # One per consumer: completes a phase when the other consumer hands it the
                # tensor cores.
                turn = T.alloc_barrier([128, 128])
                producer_k_step = T.alloc_var("int32", init=0)
                prev_0 = T.alloc_local((1,), "int32")
                prev_1 = T.alloc_local((1,), "int32")
                tile_m = T.alloc_local((1,), "int32")
                # The tile's column (index or first column) and whether it is narrow.
                tile_n = T.alloc_local((2,), "int32")
                tx = T.get_thread_binding()

                if tx < 128:
                    T.dec_max_nreg(24)
                    for w in T.serial(max_waves):
                        flat_id = T.int32(sm_count) * w + pid
                        if flat_id < total_tiles:
                            narrow_grid_tile(
                                flat_id, tile_m, tile_n, grid=grid, group_size_m=group_size_m
                            )
                            m_start = tile_m[0] * block_m
                            n_start = tile_n[0] if narrow_n else tile_n[0] * block_n
                            for ki in T.Pipelined(k_iters, num_stages=0):
                                slot = producer_k_step % num_stages
                                T.barrier_wait(
                                    ab_empty[slot], ((producer_k_step // num_stages) & 1) ^ 1
                                )
                                # Each width is a compile-time int of the TMA boxes.
                                if narrow_n:
                                    if tile_n[1] == 1:
                                        ws_load_stage(
                                            a,
                                            b,
                                            a_top,
                                            a_bot,
                                            b_smem,
                                            ab_full,
                                            slot,
                                            ki,
                                            m_start,
                                            n_start,
                                            top_rows=half_m,
                                            bot_rows=half_m,
                                            half_m=half_m,
                                            block_n=narrow_n,
                                            block_k=block_k,
                                        )
                                        T.barrier_arrive(ab_full[slot])
                                    else:
                                        ws_load_stage(
                                            a,
                                            b,
                                            a_top,
                                            a_bot,
                                            b_smem,
                                            ab_full,
                                            slot,
                                            ki,
                                            m_start,
                                            n_start,
                                            top_rows=half_m,
                                            bot_rows=half_m,
                                            half_m=half_m,
                                            block_n=block_n,
                                            block_k=block_k,
                                        )
                                        T.barrier_arrive(ab_full[slot])
                                else:
                                    ws_load_stage(
                                        a,
                                        b,
                                        a_top,
                                        a_bot,
                                        b_smem,
                                        ab_full,
                                        slot,
                                        ki,
                                        m_start,
                                        n_start,
                                        top_rows=half_m,
                                        bot_rows=half_m,
                                        half_m=half_m,
                                        block_n=block_n,
                                        block_k=block_k,
                                    )
                                    T.barrier_arrive(ab_full[slot])
                                producer_k_step = producer_k_step + 1
                else:
                    ring = (a_top, a_bot, b_smem, ab_full, ab_empty, turn)
                    io = (c, scale_a, scale_b, bias)
                    if tx < 256:
                        T.inc_max_nreg(240)
                        consumer(
                            0,
                            acc_top_0,
                            acc_bot_0,
                            scale_a_top_0,
                            scale_a_bot_0,
                            scale_b_smem_0,
                            bias_smem_0,
                            c_smem_0,
                            prev_0,
                            CONSUMER_BAR_WG0,
                            ring,
                            io,
                            pid,
                            tile_m,
                            tile_n,
                        )
                    else:
                        T.inc_max_nreg(240)
                        # The first consumer's first tile goes first.
                        if pid < total_tiles:
                            T.barrier_arrive(turn[0])
                        consumer(
                            1,
                            acc_top_1,
                            acc_bot_1,
                            scale_a_top_1,
                            scale_a_bot_1,
                            scale_b_smem_1,
                            bias_smem_1,
                            c_smem_1,
                            prev_1,
                            CONSUMER_BAR_WG1,
                            ring,
                            io,
                            pid,
                            tile_m,
                            tile_n,
                        )

        return _gemm_int8_pingpong_main

    return _gemm_int8_pingpong_func


@target_cache(maxsize=32)
def _gemm_int8_simple_kernel(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    per_token: bool,
    per_channel: bool,
    has_bias: bool,
) -> Callable:
    """INT8 GEMM on a plain software pipeline of predicated copies, for shapes TMA cannot
    address.

    Returns:
        A ``@tilelang.jit`` factory; calling it with ``(block_m, block_n, block_k,
        num_stages, threads)`` returns the compiled ``prim_func``.
    """
    scale_a_shape = (m, 1) if per_token else (1, 1)
    scale_b_shape = (1, n) if per_channel else (1, 1)
    bias_shape = (n,) if has_bias else (1,)

    @tilelang.jit(out_idx=[-1], compile_flags=[*CUDA_BF16_COMPILE_FLAGS])
    def _gemm_int8_simple_func(
        block_m: int = 128,
        block_n: int = 128,
        block_k: int = 64,
        num_stages: int = 3,
        threads: int = 256,
    ) -> Callable:
        @T.prim_func
        def _gemm_int8_simple_main(
            a: T.Tensor((m, k), "int8"),  # type: ignore
            b: T.Tensor((n, k), "int8"),  # type: ignore
            scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
            scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
            bias: T.Tensor(bias_shape, out_dtype),  # type: ignore
            c: T.Tensor((m, n), out_dtype),  # type: ignore
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_smem = T.alloc_shared((block_m, block_k), "int8")
                b_smem = T.alloc_shared((block_n, block_k), "int8")
                acc = T.alloc_fragment((block_m, block_n), "int32")
                out = T.alloc_fragment((block_m, block_n), out_dtype)
                scale_a_frag = T.alloc_fragment((block_m,), "float32")
                scale_b_frag = T.alloc_fragment((block_n,), "float32")
                bias_frag = T.alloc_fragment((block_n,), "float32")
                m_start = by * block_m
                n_start = bx * block_n
                T.clear(acc)
                for ki in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):
                    T.copy(a[m_start, ki * block_k], a_smem)
                    T.copy(b[n_start, ki * block_k], b_smem)
                    T.gemm(a_smem, b_smem, acc, transpose_B=True)
                for i in T.Parallel(block_m):
                    scale_a_frag[i] = (
                        scale_a[T.min(m_start + i, m - 1), 0] if per_token else scale_a[0, 0]
                    )
                for j in T.Parallel(block_n):
                    scale_b_frag[j] = (
                        scale_b[0, T.min(n_start + j, n - 1)] if per_channel else scale_b[0, 0]
                    )
                if has_bias:
                    for j in T.Parallel(block_n):
                        bias_frag[j] = T.cast(bias[T.min(n_start + j, n - 1)], "float32")
                if has_bias:
                    for i, j in T.Parallel(block_m, block_n):
                        out[i, j] = T.cast(
                            T.cast(acc[i, j], "float32") * scale_a_frag[i] * scale_b_frag[j]
                            + bias_frag[j],
                            out_dtype,
                        )
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        out[i, j] = T.cast(
                            T.cast(acc[i, j], "float32") * scale_a_frag[i] * scale_b_frag[j],
                            out_dtype,
                        )
                T.copy(out, c[m_start, n_start])

        return _gemm_int8_simple_main

    return _gemm_int8_simple_func


class _GEMMINT8Kernel(GEMMOutputMixin, Kernel, GEMMINT8W8A8FwdInterface):
    """The facts every INT8 kernel holds, its entry and launch, and the stand-in for an
    absent bias."""

    @classmethod
    def entry_for(cls, call: GEMMINT8W8A8Call) -> Entry:
        """The entry takes every fact of the call; the device picks the config."""
        facts = (call.m, call.n, call.k, call.per_token, call.per_channel)
        facts += (call.out_dtype, call.has_bias)
        return (*facts, call.device_index), lambda: cls(call)

    def __init__(self, call: GEMMINT8W8A8Call) -> None:
        super().__init__(device_index=call.device_index)
        self.m = call.m
        self.n = call.n
        self.k = call.k
        # A one-row ``scale_a`` and a one-column ``scale_b`` are one scale either way.
        self.per_token = call.per_token and call.m > 1
        self.per_channel = call.per_channel and call.n > 1
        self.out_dtype = call.out_dtype
        self.has_bias = call.has_bias
        self.init_config()

    @abstractmethod
    def _builder(self) -> Callable:
        """The kernel's ``@tilelang.jit`` factory, which ``self.config`` parameterizes."""

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        program = self.program(self._compile)
        return program(a, b, scale_a, scale_b, self._bias_operand(bias, a))

    def _compile(self, cfg: dict) -> Callable:
        """The program ``forward`` launches, compiled from *cfg*."""
        return self._builder()(**cfg)


class _GEMMINT8TMAKernel(_GEMMINT8Kernel):
    """The alignment both TMA kernels need."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: GEMMINT8W8A8Call) -> "str | None":
        if call.k == 0 or call.k % 16:
            return (
                f"k={call.k}: TMA addresses a row of a and b in 16-byte units, so k must be a "
                f"positive multiple of 16"
            )
        if call.n % 8:
            return (
                f"n={call.n}: the output tile is stored through TMA, whose 16-byte row pitch "
                f"needs n a multiple of 8 in a 16-bit dtype"
            )
        return super().refusal(call)


class GEMMINT8W8A8Kernel(_GEMMINT8TMAKernel):
    """INT8 NT GEMM over 64-row tiles: one producer and one consumer warpgroup, persistent.

    The tile, ring depth and K step are :func:`int8_w8a8_config`'s; see
    :func:`_gemm_int8_ws_kernel`.
    """

    @property
    def default_config(self) -> dict:
        return int8_w8a8_config(self.m, self.n, self.k, self.build_target.sm_count)

    def _builder(self) -> Callable:
        return _gemm_int8_ws_kernel(
            self.m,
            self.n,
            self.k,
            self.out_dtype_str,
            self.per_token,
            self.per_channel,
            self.has_bias,
            sm_count=self.build_target.sm_count,
        )


class GEMMINT8W8A8PingPongKernel(_GEMMINT8TMAKernel):
    """INT8 NT GEMM over 128-row tiles, 128 or 192 wide (:func:`int8_pingpong_grid`), two
    consumer warpgroups in turn; see :func:`_gemm_int8_pingpong_kernel`.

    It serves ``m`` over one 128-row tile. At or below that the 128-row grid holds half
    the tiles of the 64-row kernel's and leaves SMs idle, so the 64-row kernel serves
    the call instead.
    """

    preferred_over = frozenset({"gemm_int8_w8a8"})

    # Rows of a tile; the call must have more.
    _BLOCK_M = 128

    @classmethod
    def refusal(cls, call: GEMMINT8W8A8Call) -> "str | None":
        if call.m <= cls._BLOCK_M:
            return f"m={call.m} fits one {cls._BLOCK_M}-row tile; the 64-row kernel serves it"
        return super().refusal(call)

    @property
    def default_config(self) -> dict:
        group_size_m = 16
        grid = int8_pingpong_grid(self.m, self.n, self.build_target.sm_count, group_size_m)
        block_n = grid["block_n"]
        block_k, half_m = 128, 64
        # A ring stage: both consumers' int8 A rows and the block_n B rows of one K step, and
        # its full and empty mbarriers of 8 bytes each.
        stage = (self._BLOCK_M + block_n) * block_k + 2 * 8
        # Each consumer's 16-bit output staging tile and its fp32 column scales and bias,
        # staged over whole 128-thread passes.
        vec_n = align_up(block_n, 128)
        epilogue = 2 * (half_m * block_n * 2 + 2 * vec_n * 4)
        num_stages = (BLOCK_SHARED_BYTES_OPT_IN[90] - epilogue) // stage
        return {"num_stages": num_stages, "group_size_m": group_size_m, **grid}

    def _builder(self) -> Callable:
        return _gemm_int8_pingpong_kernel(
            self.m,
            self.n,
            self.k,
            self.out_dtype_str,
            self.per_token,
            self.per_channel,
            self.has_bias,
            sm_count=self.build_target.sm_count,
        )


class GEMMINT8W8A8SimpleKernel(_GEMMINT8Kernel):
    """INT8 NT GEMM on SM89, and for shapes the SM90 TMA kernels refuse.

    Its loads are predicated copies, so ``k`` and ``n`` need no alignment.
    """

    supported_archs: list[int] = [89, 90]
    general = True

    @property
    def default_config(self) -> dict:
        return {"block_m": 128, "block_n": 128, "block_k": 64, "num_stages": 3, "threads": 256}

    def _builder(self) -> Callable:
        return _gemm_int8_simple_kernel(
            self.m,
            self.n,
            self.k,
            self.out_dtype_str,
            self.per_token,
            self.per_channel,
            self.has_bias,
        )
