"""FP8 NT GEMM for block128 scales: ``scale_a`` per 1x128, ``scale_b`` per 128x128 or 1x128.

A persistent grid of one producer and one or two consumer warp-groups: the
producer fills a shared-memory ring through TMA, each consumer runs WGMMA over 64
of the tile's rows and folds every K-step's partial in under its scales. Two
builders share that plan: ``_gemm_fp8_1d2d_kernel`` holds 64- or 128-row tiles
under 128x128 ``scale_b`` blocks, and ``_gemm_fp8_block128_wave_kernel`` holds tiles of
one or two 128-row waves whose K-step products all go through one partial
accumulator, under either ``scale_b`` grid.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm
from tilelang.cuda.intrinsics.macro.wgmma_macro_generator import (
    TensorCoreIntrinEmitter as WgmmaEmitter,
)

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.gemm import GEMMFP8Call, GEMMFP8FwdInterface
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.constants import (
    BLOCK_SHARED_BYTES_OPT_IN,
    SHARED_BUFFER_ALIGN_BYTES,
    TMA_DTYPE_BFLOAT16,
    TMA_DTYPE_FLOAT32,
    TMA_DTYPE_UINT8,
)
from tileops_nvidia_h200.gemm.common import FP8NoBiasMixin, tma_2d
from tileops_nvidia_h200.gemm.wgmma import registers, wgmma_8bit_64xn
from tileops_nvidia_h200.tiling import align_up, grouped_tile_id

__all__ = ["GEMMFP8Block128WaveFwdKernel", "GEMMFP81D2DFwdKernel"]

# Buffers of the A-scale ring, so one group is written while the other is read.
_SCALE_A_BUFFERS = 2
# One M wave of the wave program, the rows its two consumer warpgroups cover with one 64-row
# WGMMA each, which its fitted schedule counts tiles in.
_WAVE_M = 128
# The wave program's scale ring, which its shared-memory model must count the same way:
# buffers of it, so one group is written while the other is read, and fp32 per ``scale_b``
# staging row. A group reads at most eight; 32 fp32 make each buffer a multiple of 128 bytes,
# the alignment a TMA shared-memory destination needs.
_WAVE_SCALE_BUFFERS = 2
_WAVE_SCALE_B_SPAN = 32


def _wave_scale_group(n: int, k: int, scale_b_per_row: bool) -> "int | str":
    """The K blocks one scale staging of the wave program covers, or why it cannot address
    ``n`` and ``k``.

    TMA moves every operand, so a global row is a multiple of 16 bytes and a scale group a
    whole number of 16-byte ``scale_a`` boxes. A group is the most that divides
    ``ceil(k / 128)`` of eight fp32, which fill one 32-byte sector of a ``scale_a`` row, and
    four, TMA's 16-byte unit; a per-row ``scale_b`` stages ``block_n`` rows per group, so it
    takes four and leaves the shared memory to the operand ring.
    """
    scale_groups = (4,) if scale_b_per_row else (8, 4)
    k_blocks = -(-k // 128)
    if n % 8 != 0 or k % 16 != 0:
        return f"the wave kernel needs n % 8 == 0 and k % 16 == 0, got n={n}, k={k}"
    if k_blocks % min(scale_groups) != 0:
        return (
            f"the wave kernel needs ceil(k / 128) to be a multiple of {min(scale_groups)}, "
            f"got {k_blocks}"
        )
    return next(g for g in scale_groups if k_blocks % g == 0)


@T.macro
def _store_shared(final, shared_c, row, block_n: int):
    """One warpgroup's 64 x ``block_n`` f32 accumulator, rounded to bfloat16, into rows
    ``row ..`` of the row-major shared tile ``shared_c``: one stmatrix.x4 per 16 columns."""
    stmatrix = tvm.ir.Op.get("tl.ptx_stmatrix")
    pack = tvm.ir.Op.get("tl.pack_b16")
    packed = T.alloc_local((8,), "bfloat16")
    tx = T.get_thread_binding()
    lane = tx % 32
    for i in T.unroll(block_n // 16):
        for v in T.vectorized(8):
            packed[v] = T.cast(final[8 * i + v], "bfloat16")
        T.call_intrin(
            "handle",
            stmatrix,
            0,
            4,
            T.access_ptr(
                shared_c[row + tx // 32 % 4 * 16 + lane % 16, 16 * i + lane // 16 * 8],
                "w",
                extent=8,
            ),
            T.call_intrin("uint32", pack, packed[0], packed[1]),
            T.call_intrin("uint32", pack, packed[2], packed[3]),
            T.call_intrin("uint32", pack, packed[4], packed[5]),
            T.call_intrin("uint32", pack, packed[6], packed[7]),
        )


@T.macro
def _store_global(final, c, m_start, n_start, block_n: int):
    """One warpgroup's 64 x ``block_n`` f32 accumulator, cast to ``c``'s dtype, into ``c`` from
    row ``m_start`` as column pairs; rows and pairs past ``c``'s extent are not stored."""
    m, n = c.shape
    # ``c`` as 4-byte column pairs; ``n`` is even, so a pair never straddles a row.
    pairs = T.make_tensor_from_addr(c.access_ptr("w"), (m, n // 2), "uint32")
    T.assume(m_start >= 0)
    T.assume(n_start >= 0)
    tx = T.get_thread_binding()
    lane = tx % 32
    row = m_start + tx // 32 % 4 * 16 + lane // 4
    for i in T.unroll(block_n // 8):
        col = n_start + i * 8 + lane % 4 * 2
        if col + 1 < n:
            for h in T.unroll(2):
                if row + 8 * h < m:
                    pairs[row + 8 * h, col // 2] = T.reinterpret(
                        T.Cast(f"{c.dtype}x2", final[T.Ramp(4 * i + 2 * h, 1, 2)]), "uint32"
                    )


@target_cache(maxsize=32)
def _gemm_fp8_1d2d_kernel(
    m: int,
    n: int,
    k: int,
    *,
    sm_count: int,
    shared_epilogue: bool = False,
) -> Callable:
    """Build the persistent 1D2D GEMM; the returned factory takes the tile config.

    The K loop runs in groups of ``scale_a_group`` K-steps, one ``scale_a`` staging
    each; ``group_unroll`` is how many groups one unrolled iteration covers.
    ``block_m`` is 64 or 128: one consumer warpgroup per 64 rows of the tile.

    The program is built without TileLang's thread storage sync: its mbarriers and named barriers
    order every shared-memory access, so a new shared buffer that threads write needs its own
    barrier.
    """
    half_m = 64
    block_k = 128
    dtype, out_dtype, accum_dtype = "float8_e4m3fn", "bfloat16", "float"
    scale_k = (k + block_k - 1) // block_k
    # The K steps one scale_a staging covers, counted the same way by the shared-memory model:
    # all of K at 16 steps, else the most of eight (fp32 filling one 32-byte sector of a
    # scale_a row) and four (TMA's 16-byte unit) that divides scale_k.
    scale_a_group = 16 if scale_k == 16 else next(g for g in (8, 4) if scale_k % g == 0)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        # Not CUDA_COMPILE_FLAGS: its -DNDEBUG changes ptxas's register allocation and
        # schedule.
        compile_flags=[
            "-O3",
            "--use_fast_math",
            "-DENABLE_BF16",
        ],
    )
    def kernel_func(
        block_n: int = 128,
        num_stages: int = 3,
        group_size_m: int = 16,
        group_unroll: int = 1,
        block_m: int = 128,
    ) -> Callable:
        if block_m not in (half_m, 2 * half_m):
            raise ValueError(f"block_m must be {half_m} or {2 * half_m}, got {block_m}")
        if group_size_m < 1:
            raise ValueError(f"group_size_m must be positive, got {group_size_m}")
        if num_stages < 1:
            raise ValueError(f"num_stages must be positive, got {num_stages}")
        fragment_regs = (half_m * block_n) // 128
        num_pid_m = -(-m // block_m)
        num_pid_n = -(-n // block_n)
        total_tiles = num_pid_m * num_pid_n
        max_waves = -(-total_tiles // sm_count)
        # One wave stages its tile's whole B-scale row before the mainloop; several
        # waves stage it per K-step in the ring, since the tile changes per wave.
        stage_1d2d_b_per_k = max_waves > 1
        producer_threads = 32 if max_waves == 1 else 128
        num_groups = scale_k // scale_a_group
        # The producer warpgroup, then one consumer warpgroup per 64 rows.
        consumer_warpgroups = block_m // half_m
        consumer_threads = 128 * consumer_warpgroups
        threads = 128 + consumer_threads
        # One arrival per consumer warp: ``wait_wgmma`` is warp-convergent, so lane 0
        # speaks for its warp.
        consumer_warps = consumer_threads // 32

        @T.macro
        def consume(
            wg, consumer_index: T.Ref, scale_a_consumer: T.Ref, partial, final, shared, local
        ):
            """Consumer warpgroup ``wg``: WGMMA and store of the 64 rows from ``wg * half_m``.

            ``shared`` holds the CTA's shared buffers and barriers, ``local`` this thread's
            scales, tile coordinates and accumulator rows, and the output.
            """
            a_shared, b_shared, scale_a_ring, one_scale_b, shared_c = shared[:5]
            full, empty, scale_a_full, scale_a_empty = shared[5:]
            scales, tile_m, tile_n, pid, tx, acc_row0, acc_row1, c = local
            row = wg * half_m
            T.inc_max_nreg(240)
            for wave in T.serial(max_waves):
                flat_id = T.int32(sm_count) * wave + pid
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
                    if not stage_1d2d_b_per_k and scale_k < 16:
                        T.sync_threads(barrier_id=10, arrive_count=threads)
                    T.clear(final)
                    for group in T.unroll(num_groups, unroll_factor=group_unroll):
                        for col in T.unroll(scale_a_group):
                            k_block = group * scale_a_group + col
                            slot = consumer_index % num_stages
                            T.barrier_wait(full[slot], (consumer_index // num_stages) & 1)
                            buf = scale_a_consumer % _SCALE_A_BUFFERS
                            if col == 0:
                                T.barrier_wait(
                                    scale_a_full[buf],
                                    (scale_a_consumer // _SCALE_A_BUFFERS) & 1,
                                )
                            scales[0] = scale_a_ring[buf, row + acc_row0, col]
                            scales[1] = scale_a_ring[buf, row + acc_row1, col]
                            if col == scale_a_group - 1:
                                if tx % 32 == 0:
                                    T.barrier_arrive(scale_a_empty[buf])
                                scale_a_consumer = scale_a_consumer + 1
                            if stage_1d2d_b_per_k:
                                scales[2] = one_scale_b[slot, 0]
                            else:
                                scales[2] = one_scale_b[0, k_block]
                            # T.wgmma_gemm re-offsets both descriptors from the ring base, adding R2UR moves.
                            wgmma_8bit_64xn(
                                partial,
                                T.access_ptr(a_shared[slot, row, 0], "r"),
                                T.access_ptr(b_shared[slot, 0, 0], "r"),
                                block_n,
                                1,
                                "float8_e4m3fn",
                                0,
                            )
                            T.wait_wgmma(0)
                            # Nothing reads the stage past here; releasing it before
                            # the promotion overlaps the next TMA with it.
                            if tx % 32 == 0:
                                T.barrier_arrive(empty[slot])
                            # Fold the partial, in its per-thread accumulator registers, into
                            # ``final`` under the thread's two rows' A scales and the B scale.
                            scale0 = scales[0] * scales[2]
                            scale1 = scales[1] * scales[2]
                            for i in T.unroll(block_n // 8):
                                for v in T.unroll(2):
                                    final[4 * i + v] += scale0 * partial[4 * i + v]
                            for i in T.unroll(block_n // 8):
                                for v in T.unroll(2):
                                    final[4 * i + 2 + v] += scale1 * partial[4 * i + 2 + v]
                            consumer_index = consumer_index + 1
                    if shared_epilogue:
                        # Warpgroup 0 issues the TMA store of the whole tile. The previous
                        # tile's store may still read shared_c; waiting here rather than
                        # after issuing it lets the store overlap this tile's mainloop.
                        if wg == 0 and tx == 128:
                            T.tma_store_wait(0)
                        T.sync_threads(barrier_id=13, arrive_count=consumer_threads)
                        _store_shared(final, shared_c, row, block_n)
                        T.fence_proxy_async()
                        T.sync_threads(barrier_id=14, arrive_count=consumer_threads)
                        if wg == 0 and tx == 128:
                            output_desc = tma_2d(
                                TMA_DTYPE_BFLOAT16, c.data, n, m, n * 2, block_n, block_m
                            )
                            T.call_intrin(
                                "handle",
                                tvm.ir.Op.get("tl.tma_store"),
                                output_desc,
                                T.access_ptr(shared_c[0, 0], "r"),
                                n_start,
                                m_start,
                                0,
                                0,
                            )
                            T.tma_store_arrive()
                    else:
                        _store_global(final, c, m_start + row, n_start, block_n)
            # Drain the last tile's store before the CTA's shared memory goes.
            if shared_epilogue and wg == 0 and tx == 128:
                T.tma_store_wait(0)

        @T.prim_func
        def main(
            a: T.Tensor((m, k), dtype),
            b: T.Tensor((n, k), dtype),
            scale_a: T.Tensor((m, scale_k), "float32"),
            scale_b: T.Tensor(((n + 127) // 128, scale_k), "float32"),
            c: T.Tensor((m, n), out_dtype),
        ) -> None:
            with T.Kernel(sm_count, threads=threads) as (pid,):
                a_shared = T.alloc_shared((num_stages, block_m, block_k), dtype)
                b_shared = T.alloc_shared((num_stages, block_n, block_k), dtype)
                partial_0 = T.alloc_local((fragment_regs,), accum_dtype)
                partial_1 = T.alloc_local((fragment_regs,), accum_dtype)
                final_0 = T.alloc_local((fragment_regs,), accum_dtype)
                final_1 = T.alloc_local((fragment_regs,), accum_dtype)
                shared_c = None
                if shared_epilogue:
                    shared_c = T.alloc_shared((block_m, block_n), out_dtype)
                scale_a_ring = T.alloc_shared(
                    (_SCALE_A_BUFFERS, block_m, scale_a_group), accum_dtype
                )
                if stage_1d2d_b_per_k:
                    one_scale_b = T.alloc_shared((num_stages, 1), accum_dtype)
                else:
                    one_scale_b = T.alloc_shared((1, scale_k), accum_dtype)
                T.annotate_layout(
                    {
                        a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                        b_shared: tilelang.layout.make_swizzled_layout(b_shared),
                    }
                )

                full = T.alloc_barrier([1] * num_stages)
                scale_a_full = T.alloc_barrier([1] * _SCALE_A_BUFFERS)
                scale_a_empty = T.alloc_barrier([consumer_warps] * _SCALE_A_BUFFERS)
                empty = T.alloc_barrier([consumer_warps] * num_stages)
                producer_index = T.alloc_var("int32", init=0)
                consumer_index_0 = T.alloc_var("int32", init=0)
                consumer_index_1 = T.alloc_var("int32", init=0)
                scale_a_producer = T.alloc_var("int32", init=0)
                scale_a_consumer_0 = T.alloc_var("int32", init=0)
                scale_a_consumer_1 = T.alloc_var("int32", init=0)
                tile_m = T.alloc_local((1,), "int32")
                tile_n = T.alloc_local((1,), "int32")
                # A consumer thread's three scales for one K-step, read before the WGMMA
                # so the stage is released before the promotion.
                scales = T.alloc_local((3,), accum_dtype)
                tx = T.get_thread_binding()
                # Rows of this thread's WGMMA accumulator within its 64-row half:
                # lanes 4i..4i+3 of warp w hold rows w*16 + i and w*16 + i + 8.
                acc_row0 = ((tx // 32) % 4) * 16 + (tx % 32) // 4
                acc_row1 = acc_row0 + 8

                if tx < 128:
                    T.dec_max_nreg(24)
                    for wave in T.serial(max_waves):
                        flat_id = T.int32(sm_count) * wave + pid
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
                            if not stage_1d2d_b_per_k and scale_k < 16:
                                for i in T.Parallel(scale_k):
                                    scale_row = T.min(n_start // 128, (n + 127) // 128 - 1)
                                    one_scale_b[0, i] = scale_b[scale_row, i]
                                T.sync_threads(barrier_id=10, arrive_count=threads)
                            # One lane issues each TMA; on a single wave the other
                            # producer threads only poll ``empty`` and take issue slots
                            # from the consumers, so one warp (the election is a warp
                            # collective) drives the pipeline there.
                            if tx < producer_threads:
                                for group in T.unroll(num_groups, unroll_factor=group_unroll):
                                    for col in T.unroll(scale_a_group):
                                        k_block = group * scale_a_group + col
                                        slot = producer_index % num_stages
                                        T.barrier_wait(
                                            empty[slot], ((producer_index // num_stages) & 1) ^ 1
                                        )
                                        if stage_1d2d_b_per_k and tx == 0:
                                            scale_row = T.min(n_start // 128, (n + 127) // 128 - 1)
                                            one_scale_b[slot, 0] = scale_b[scale_row, k_block]
                                        T.tma_copy(
                                            a[
                                                m_start : m_start + block_m,
                                                k_block * block_k : (k_block + 1) * block_k,
                                            ],
                                            a_shared[slot, :, :],
                                            barrier=full[slot],
                                        )
                                        if col == 0:
                                            # The next group's scale_a columns in one TMA box; rows
                                            # past m and columns past scale_k are zero-filled.
                                            buf = scale_a_producer % _SCALE_A_BUFFERS
                                            T.barrier_wait(
                                                scale_a_empty[buf],
                                                ((scale_a_producer // _SCALE_A_BUFFERS) & 1) ^ 1,
                                            )
                                            T.tma_copy(
                                                scale_a[
                                                    m_start : m_start + block_m,
                                                    k_block : k_block + scale_a_group,
                                                ],
                                                scale_a_ring[buf, :, :],
                                                barrier=scale_a_full[buf],
                                            )
                                            if tx == 0:
                                                T.barrier_arrive(scale_a_full[buf])
                                            scale_a_producer = scale_a_producer + 1
                                        if scale_k >= 16 and max_waves == 1 and k_block == 0:
                                            scale_row = T.min(
                                                n_start // 128,
                                                (n + 127) // 128 - 1,
                                            )
                                            T.tma_copy(
                                                scale_b[scale_row : scale_row + 1, 0:scale_k],
                                                one_scale_b[:, :],
                                                barrier=full[slot],
                                            )
                                        T.tma_copy(
                                            b[
                                                n_start : n_start + block_n,
                                                k_block * block_k : (k_block + 1) * block_k,
                                            ],
                                            b_shared[slot, :, :],
                                            barrier=full[slot],
                                        )
                                        if tx == 0:
                                            T.barrier_arrive(full[slot])
                                        producer_index = producer_index + 1

                else:
                    shared = (a_shared, b_shared, scale_a_ring, one_scale_b, shared_c)
                    shared += (full, empty, scale_a_full, scale_a_empty)
                    local = (scales, tile_m, tile_n, pid, tx, acc_row0, acc_row1, c)
                    if tx < 256:
                        consume(
                            0,
                            consumer_index_0,
                            scale_a_consumer_0,
                            partial_0,
                            final_0,
                            shared,
                            local,
                        )
                    elif consumer_warpgroups == 2:
                        consume(
                            1,
                            consumer_index_1,
                            scale_a_consumer_1,
                            partial_1,
                            final_1,
                            shared,
                            local,
                        )

        return main

    return kernel_func


@T.macro
def _wave_tile_id(flat_id, mt, nt, *, num_pid_m, num_pid_n: int):
    """Write the (m, n) tile coordinates of a flat tile id over a grid of run-time row tiles.

    Groups of four row tiles run column by column as in ``grouped_tile_id``, so neighbours
    read the same ``b`` tile. A lone last row tile joins the group before it: in a group of
    its own, no neighbour would share its ``b`` tiles. Every divisor is a constant, since a
    division by a run-time group size delays every tile.
    """
    flat = T.alloc_var("uint32", init=flat_id)
    group = T.alloc_var("uint32", init=T.max(num_pid_m + 2, 4) // 4 - 1)
    group = T.min(flat // T.uint32(4 * num_pid_n), group)
    within = T.alloc_var("uint32", init=flat - group * T.uint32(4 * num_pid_n))
    size = T.alloc_var("uint32", init=num_pid_m - T.cast(group, "int32") * 4)
    size = T.if_then_else(size <= T.uint32(5), size, T.uint32(4))
    col = T.alloc_var("uint32", init=within >> (size >> T.uint32(1)))
    if size == T.uint32(3):
        col = within // T.uint32(3)
    elif size == T.uint32(5):
        col = within // T.uint32(5)
    mt[0] = T.cast(group * T.uint32(4) + within - col * size, "int32")
    nt[0] = T.cast(col, "int32")


@target_cache(maxsize=32)
def _gemm_fp8_block128_wave_kernel(
    m: int | None, n: int, k: int, *, sm_count: int, scale_b_per_row: bool = False
) -> Callable:
    """Persistent block-scaled FP8 GEMM whose output tile is ``waves`` x 128 rows by ``block_n``.

    Each K block's product of a 128-row wave is folded into that wave's accumulator under
    the row scale ``scale_a[row, k_block] * scale_b[n_block, k_block]``. With ``scale_b_per_row``,
    ``scale_b`` is per 1x128 block, ``[n, ceil(k / 128)]``, and each column takes its own
    entry. With ``k_split`` = 2 a tile runs on a two-CTA cluster, each CTA over half of the
    K blocks, and the halves are summed over distributed shared memory.

    K-loop helpers take the shared operands they only read as read-only ``T.access_ptr``
    ranges: TileLang's thread storage sync treats ``T.address_of`` as a write and would put
    barriers in the K loop.

    An ``m=None`` program takes any M and launches the fewest CTAs that take as many rounds
    of tiles as ``sm_count`` do. Without ``row_tiles`` its tiles run in groups of four row
    tiles, and its consumers derive their ring position from the round rather than carry it
    over the tiles: nvcc can keep a count carried over a run-time grid out of the uniform
    registers, and the K loop then finishes its indexing before it issues the WGMMA.

    Args:
        m: Rows of ``a`` and of the output, or ``None`` for any M, without ``scale_span``,
            ``k_split`` and ``column_run``.
        n: Rows of ``b``, columns of the output.
        k: Contraction dim; ``ceil(k / 128)`` is a multiple of 4.
        sm_count: Persistent grid width; the widest one under ``m=None``.
        scale_b_per_row: Whether ``scale_b`` is per 1x128 block rather than per 128x128.

    Returns:
        A ``@tilelang.jit`` factory; calling it with ``(block_n, num_stages,
        group_size_m, waves, prefetch_b, scales_under_wgmma, column_run, scale_span,
        k_split, row_tiles)`` returns the compiled ``prim_func``. A nonzero ``row_tiles``
        is the number of row tiles of every M an ``m=None`` program serves.
    """
    wave_m = _WAVE_M
    # Rows of one consumer warpgroup's WGMMA.
    half_m = 64
    block_k = 128
    # Columns of ``b`` one ``scale_b`` entry covers.
    scale_block_n = 128
    # The two consumer warpgroups, then the producer warpgroup.
    consumer_threads = 256
    producer_threads = 128
    scale_buffers = _WAVE_SCALE_BUFFERS
    # A per-row ``scale_b`` is read in the fold, after the stage that gates its refill is
    # released, so its ring keeps a third buffer: the producer reaches group g + 3 only
    # past stage (g + 3) * scale_group - num_stages, which follows group g's last fold
    # while num_stages <= 2 * scale_group.
    scale_b_buffers = 3 if scale_b_per_row else scale_buffers
    scale_b_span = _WAVE_SCALE_B_SPAN
    # Registers a producer and a consumer thread hold after the warpgroup handoff.
    producer_regs = 24
    consumer_regs = 240
    # Named barrier the consumer warpgroups meet at around the output staging tile.
    epilogue_bar = 1

    k_blocks = -(-k // block_k)
    scale_n = n if scale_b_per_row else -(-n // scale_block_n)
    divisor_group = _wave_scale_group(n, k, scale_b_per_row)
    if isinstance(divisor_group, str):
        raise ValueError(divisor_group)
    # A group spanning all of K stages the tile's ``scale_a`` rows, one contiguous run of
    # fp32, as rows of ``scale_a_span`` fp32: a box of ``block_m`` rows of ``scale_group``
    # fp32 costs TMA one request per 16-byte row, longer than the tile's A and B loads.
    scale_a_span = 128
    scale_a_box = 256

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            *csrc_include("fp8_1d2d_helper.h", "cluster_partials.h"),
        ],
    )
    def _gemm_fp8_block128_wave_func(
        block_n: int = 128,
        num_stages: int = 3,
        group_size_m: int = 8,
        waves: int = 2,
        prefetch_b: int = 0,
        scales_under_wgmma: int = 0,
        column_run: int = 1,
        scale_span: int = 0,
        k_split: int = 1,
        row_tiles: int = 0,
    ) -> Callable:
        if m is None and (scale_span or k_split != 1 or column_run != 1):
            raise ValueError("scale_span, k_split and column_run need a fixed m")
        rows = T.dynamic("m") if m is None else m
        # ``scale_span`` makes one scale group span all of K, so a tile's ``scale_a`` is one
        # contiguous run staged once a tile; otherwise a group is ``_wave_scale_group``'s.
        if scale_span and scale_b_per_row:
            raise ValueError("scale_span stages 128x128 scale_b blocks only")
        scale_group = k_blocks if scale_span else divisor_group
        if scale_group > scale_b_span:
            raise ValueError(
                f"a scale group of {scale_group} K blocks exceeds the {scale_b_span}-wide "
                "scale_b staging row"
            )
        if k_split not in (1, 2):
            raise ValueError(f"k_split must be 1 or 2, got {k_split}")
        if k_split == 2 and (waves != 1 or scale_span or scale_b_per_row):
            raise ValueError("k_split=2 needs waves=1, no scale_span and 128x128 scale_b blocks")
        if k_split == 2 and block_n != 112:
            raise ValueError(f"k_split=2 takes block_n=112 only, got {block_n}")
        if k_blocks % (k_split * scale_group):
            raise ValueError(
                f"k_split={k_split} needs whole scale groups of {scale_group} K blocks per "
                f"CTA, got {k_blocks} K blocks"
            )
        num_scale_groups = k_blocks // scale_group // k_split
        # A whole-K ``scale_a`` span takes ``k_blocks / divisor_group`` times the shared
        # memory of a divisor group's, so it keeps one buffer: the producer stages the next
        # tile's span once every consumer warp has folded this tile's last K step
        # (``empty[num_stages]``), while they write the epilogue.
        scale_a_buffers = 1 if scale_span else scale_buffers
        if scale_span and not (
            (wave_m * scale_group) % scale_a_span == 0 and (m * k_blocks) % scale_a_span == 0
        ):
            raise ValueError(
                f"scale_span needs whole {scale_a_span}-fp32 rows of scale_a per tile, got "
                f"m={m} and {k_blocks} K blocks"
            )

        if group_size_m < 1:
            raise ValueError(f"group_size_m must be positive, got {group_size_m}")
        if num_stages < 1:
            raise ValueError(f"num_stages must be positive, got {num_stages}")
        # The widths the wave kernel takes. A 64- or 128-wide tile reads one B-scale block; a
        # 192-wide tile starts at a multiple of 64 and spans two: columns below ``former`` take
        # the first, the rest the second. A 112-wide tile starts at a multiple of 16 in a
        # B-scale block and spans two when it crosses a block boundary, with the same
        # ``former`` split. A 176-wide tile starts at a multiple of 16 and spans up to three:
        # below ``former``, the next 128 columns, then the rest.
        if block_n not in (64, 112, 128, 176, 192):
            raise ValueError(f"block_n must be one of 64/112/128/176/192, got {block_n}")
        if block_n in (112, 176) and scale_b_per_row:
            raise ValueError(f"a {block_n}-wide tile folds 128x128 scale_b blocks only")
        two_scale_b_blocks = block_n == 192 and not scale_b_per_row
        split_scale_b_block = (
            block_n < scale_block_n and scale_block_n % block_n != 0 and not scale_b_per_row
        )
        three_scale_b_blocks = block_n == 176
        scale_b_rows = (
            3 if three_scale_b_blocks else 2 if two_scale_b_blocks or split_scale_b_block else 1
        )
        # Bounds the unrolled dispatch's instruction footprint.
        dispatch_unroll = 4
        # The scale ring has no barriers of its own (see the producer), which holds only
        # while a stage is released before the scale buffer it shares is refilled.
        if num_stages > scale_group + 1:
            raise ValueError(
                f"num_stages must be at most scale_group + 1 = {scale_group + 1}, got {num_stages}"
            )
        if waves not in (1, 2):
            raise ValueError(f"waves must be 1 or 2, got {waves}")
        block_m = wave_m * waves
        # Rows of ``scale_a_span`` fp32 one tile's ``scale_a`` staging takes, or 0 where a
        # group does not span all of K and each staging is a box of ``block_m`` rows.
        scale_a_rows = (
            block_m * scale_group // scale_a_span
            if m is not None
            and num_scale_groups == 1
            and k_split == 1
            and (wave_m * scale_group) % scale_a_span == 0
            and (m * k_blocks) % scale_a_span == 0
            else 0
        )
        scale_a_boxes = (
            block_m * scale_group // scale_a_box if m is None and num_scale_groups == 1 else 0
        )

        def consumer_acc_layout(buf):
            """The accumulator layout T.wgmma_gemm infers for the two consumer warpgroups."""
            base = acc_emitter.make_mma_store_layout(buf)
            return T.Fragment(
                [wave_m, block_n],
                forward_thread_fn=lambda i, j: base.map_forward_thread([i, j])[0],
                forward_index_fn=lambda i, j: base.map_forward_index([i, j]),
            )

        def consumer_row_layout():
            """One value per accumulator row, held by the four lanes of that row's quad.

            Row i lives in consumer warp i // 16; its quad is lane (i % 8) * 4..+3 and
            the value is register (i % 16) // 8, as in the accumulator layout.
            """
            return T.Fragment(
                [wave_m],
                forward_fn=lambda i, rep: (
                    (i // 16) * 32 + (i % 8) * 4 + rep,
                    (i % 16) // 8,
                ),
                replicate=4,
            )

        # The accumulator layout of a 128 x block_n WGMMA tile over two consumer
        # warpgroups (eight warps along M), as T.wgmma_gemm infers it.
        acc_emitter = WgmmaEmitter(
            a_dtype=T.float8_e4m3fn,
            b_dtype=T.float8_e4m3fn,
            accum_dtype=T.float32,
            a_transposed=False,
            b_transposed=True,
            block_row_warps=8,
            block_col_warps=1,
            warp_row_tiles=wave_m // 8,
            warp_col_tiles=block_n,
            chunk=block_k,
        )
        num_pid_m = row_tiles or T.ceildiv(rows, block_m)
        num_pid_n = -(-n // block_n)
        total_tiles = num_pid_m * num_pid_n
        grid = sm_count
        if m is None:
            grid = T.ceildiv(total_tiles, T.ceildiv(total_tiles, sm_count))
        # A K-split pair is one tile position: ``sm_count`` CTAs hold ``sm_count / 2`` of them.
        positions = grid // k_split
        if k_split == 2 and (sm_count % 2 or total_tiles > positions):
            raise ValueError(
                f"k_split=2 runs one tile a CTA pair: needs an even sm_count and at most "
                f"{positions} tiles, got sm_count={sm_count} and {total_tiles} tiles"
            )
        max_tiles = T.ceildiv(total_tiles, sm_count // k_split)
        consumer_warps = consumer_threads // 32
        # ``column_run`` consecutive CTAs take ``column_run`` consecutive column tiles of
        # one row tile, so CTAs launched side by side read the same A rows; a run is one
        # step of the group raster.
        if column_run < 1 or num_pid_n % column_run or sm_count % column_run:
            raise ValueError(
                f"column_run must divide the {num_pid_n} column tiles and sm_count "
                f"{sm_count}, got {column_run}"
            )
        run_cols = num_pid_n // column_run
        run_time_grid = m is None and not row_tiles

        @T.macro
        def decode(flat_id, tile_m, tile_n):
            if run_time_grid:
                _wave_tile_id(flat_id, tile_m, tile_n, num_pid_m=num_pid_m, num_pid_n=num_pid_n)
            elif column_run == 1:
                grouped_tile_id(
                    flat_id,
                    tile_m,
                    tile_n,
                    group_size_m=group_size_m,
                    num_pid_m=num_pid_m,
                    num_pid_n=num_pid_n,
                )
            else:
                run_id = flat_id // column_run
                runs_per_group = T.int32(group_size_m * run_cols)
                first_m = run_id // runs_per_group * T.int32(group_size_m)
                group_m = T.min(T.int32(group_size_m), T.int32(num_pid_m) - first_m)
                tile_m[0] = first_m + (run_id % runs_per_group) % group_m
                tile_n[0] = (run_id % runs_per_group) // group_m * column_run + flat_id % column_run

        @T.macro
        def wave_wgmma(partial, a_wave, b_smem, slot, consumer_wg):
            """Issue one 128-row wave's WGMMA over a K block into ``partial``."""
            # T.wgmma_gemm offsets A by threadIdx.x, so its descriptors leave uniform registers;
            # ``consumer_wg`` is broadcast from lane 0, so these stay warp-uniform.
            wgmma_8bit_64xn(
                partial,
                T.access_ptr(a_wave[slot, consumer_wg[0] * 64, 0], "r"),
                T.access_ptr(b_smem[slot, 0, 0], "r"),
                block_n,
                1,
                "float8_e4m3fn",
                0,
            )

        @T.macro
        def wave_row_scales(row_scales, former, scale_a_ring, scale_b_ring, buf, col, wave):
            """Form one wave's row scales for a K block from the staged scales.

            ``row_scales`` holds the row scale under each ``scale_b`` block the tile can
            span, then, for a 192-wide tile, the one its columns 64..127 take.
            """
            for i in T.Parallel(wave_m):
                if scale_b_per_row:
                    row_scales[0][i] = scale_a_ring[
                        0 if scale_span else buf, wave * wave_m + i, col
                    ]
                else:
                    row_scales[0][i] = (
                        scale_a_ring[0 if scale_span else buf, wave * wave_m + i, col]
                        * scale_b_ring[buf, 0, col]
                    )
                if scale_b_rows > 1:
                    row_scales[1][i] = (
                        scale_a_ring[0 if scale_span else buf, wave * wave_m + i, col]
                        * scale_b_ring[buf, 1, col]
                    )
                if scale_b_rows > 2:
                    row_scales[2][i] = (
                        scale_a_ring[0 if scale_span else buf, wave * wave_m + i, col]
                        * scale_b_ring[buf, 2, col]
                    )
                if two_scale_b_blocks:
                    # Columns 64..127 take the first B scale when the tile starts a 128 block.
                    row_scales[2][i] = T.if_then_else(
                        former[0] == scale_block_n, row_scales[0][i], row_scales[1][i]
                    )

        @T.macro
        def wave_fold(final, partial, row_scales, former, scale_b_ring, buf, col, split):
            """Fold one wave's K-block product into its accumulator under its scales.

            A per-row ``scale_b`` and a tile that can cross a B-scale block fold by the
            thread's registers: the former reads each of its column scales once; the latter
            picks each 8-column chunk's row scales once, at compile time for a 176-wide
            tile, whose ``split`` is its ``former``.
            """
            if three_scale_b_blocks or split_scale_b_block or scale_b_per_row:
                acc = registers(final, block_n // 2)
                part = registers(partial, block_n // 2)
                scale = [registers(rs, 2) for rs in row_scales]
                lane = T.get_thread_binding() % 32
                for i in T.unroll(block_n // 8):
                    # This thread's column pair of the chunk.
                    pair_col = i * 8 + lane % 4 * 2
                    if not (three_scale_b_blocks or split_scale_b_block):
                        scale_b0 = scale_b_ring[buf, pair_col, col]
                        scale_b1 = scale_b_ring[buf, pair_col + 1, col]
                        acc[4 * i] += part[4 * i] * (scale[0][0] * scale_b0)
                        acc[4 * i + 1] += part[4 * i + 1] * (scale[0][0] * scale_b1)
                        acc[4 * i + 2] += part[4 * i + 2] * (scale[0][1] * scale_b0)
                        acc[4 * i + 3] += part[4 * i + 3] * (scale[0][1] * scale_b1)
                    else:
                        if three_scale_b_blocks:
                            first, second = i * 8 < split, i * 8 < split + 128
                            row0_scale = T.Select(
                                first, scale[0][0], T.Select(second, scale[1][0], scale[2][0])
                            )
                            row1_scale = T.Select(
                                first, scale[0][1], T.Select(second, scale[1][1], scale[2][1])
                            )
                        else:
                            first = i * 8 < former[0]
                            row0_scale = T.Select(first, scale[0][0], scale[1][0])
                            row1_scale = T.Select(first, scale[0][1], scale[1][1])
                        acc[4 * i] += part[4 * i] * row0_scale
                        acc[4 * i + 1] += part[4 * i + 1] * row0_scale
                        acc[4 * i + 2] += part[4 * i + 2] * row1_scale
                        acc[4 * i + 3] += part[4 * i + 3] * row1_scale
            else:
                for i, j in T.Parallel(wave_m, block_n):
                    if two_scale_b_blocks:
                        final[i, j] += partial[i, j] * T.if_then_else(
                            j < scale_block_n // 2,
                            row_scales[0][i],
                            T.if_then_else(j < scale_block_n, row_scales[2][i], row_scales[1][i]),
                        )
                    else:
                        final[i, j] += partial[i, j] * row_scales[0][i]

        @T.macro
        def tile_mainloop(ops, split):
            """Run one tile's K loop: every wave's WGMMA and fold per K block.

            ``counters`` holds the consumer's ring position and scale-group count; a macro
            cannot rebind a variable it is handed. ``split`` is the tile's ``former`` where
            the fold fixes it at compile time, else 0.
            """
            final0, final1, partial, row_scales, former, a_wave0, a_wave1, b_smem = ops[:8]
            scale_a_ring, scale_b_ring, full, empty, consumer_wg, counters, tx = ops[8:]
            for _group in T.serial(num_scale_groups):
                for col in T.unroll(scale_group, unroll_factor=dispatch_unroll if split else None):
                    # Every consumer thread holds the same counters; the broadcast lets the
                    # compiler keep what derives from them in uniform registers.
                    slot = T.shfl_sync(T.cast(counters[0] % num_stages, "int32"), 0)
                    buf = T.shfl_sync(T.cast(counters[1] % scale_buffers, "int32"), 0)
                    buf_b = T.shfl_sync(T.cast(counters[1] % scale_b_buffers, "int32"), 0)
                    T.barrier_wait(full[slot], (counters[0] // num_stages) & 1)
                    # With ``scales_under_wgmma`` the row scales are formed while the WGMMA runs.
                    if scales_under_wgmma:
                        wave_wgmma(partial, a_wave0, b_smem, slot, consumer_wg)
                        wave_row_scales(row_scales, former, scale_a_ring, scale_b_ring, buf, col, 0)
                    else:
                        wave_row_scales(row_scales, former, scale_a_ring, scale_b_ring, buf, col, 0)
                        wave_wgmma(partial, a_wave0, b_smem, slot, consumer_wg)
                    T.wait_wgmma(0)
                    # The stage and, after its last K step, the scale group are released
                    # once the tile's last wave has read them.
                    if waves == 1 and tx % 32 == 0:
                        T.barrier_arrive(empty[slot])
                    wave_fold(final0, partial, row_scales, former, scale_b_ring, buf_b, col, split)
                    if waves == 2:
                        if scales_under_wgmma:
                            wave_wgmma(partial, a_wave1, b_smem, slot, consumer_wg)
                            wave_row_scales(
                                row_scales, former, scale_a_ring, scale_b_ring, buf, col, 1
                            )
                        else:
                            wave_row_scales(
                                row_scales, former, scale_a_ring, scale_b_ring, buf, col, 1
                            )
                            wave_wgmma(partial, a_wave1, b_smem, slot, consumer_wg)
                        T.wait_wgmma(0)
                        if tx % 32 == 0:
                            T.barrier_arrive(empty[slot])
                        wave_fold(
                            final1, partial, row_scales, former, scale_b_ring, buf_b, col, split
                        )
                    if col == scale_group - 1:
                        counters[1] = counters[1] + 1
                        if scale_span and tx % 32 == 0:
                            T.barrier_arrive(empty[num_stages])
                    counters[0] = counters[0] + 1

        @T.macro
        def tile_mainloop_from(split, ops):
            """Run the K loop copy whose fold fixes ``former`` to the tile's, from ``split`` up.

            A 176-wide tile starts at a multiple of 16 columns, so ``former`` is one of
            16, 32, ..., 128; the last copy takes 128 unchecked.
            """
            former = ops[4]
            if split == scale_block_n or former[0] == split:
                tile_mainloop(ops, split)
            else:
                tile_mainloop_from(split + 16, ops)

        @T.macro
        def pair_epilogue(final, landing, received, consumer_wg, rank, tx):
            """Sum a K-split pair's partials: each CTA keeps the 64 rows of the consumer
            warpgroup numbered by its rank and receives the peer's partial of them."""
            if consumer_wg[0] == rank:
                T.mbarrier_wait_parity(received[0], 0)
                T.call_extern(
                    "handle",
                    f"tileops::add_partials<{block_n // 2}>",
                    final.data,
                    T.address_of(landing[0, 0, 0]),
                    tx % (consumer_threads // 2),
                )
            else:
                # The peer's ``received`` barrier is initialized past this wait.
                T.cluster_wait()
                T.call_extern(
                    "handle",
                    f"tileops::send_partials<{block_n // 2}>",
                    final.data,
                    T.address_of(landing[0, 0, 0]),
                    T.address_of(received[0]),
                    1 - rank,
                    tx % (consumer_threads // 2),
                )

        @T.macro
        def load_scale_a_row(scale_a, ring, buf, full, slot, m_start, tx):
            """Stage a tile's ``scale_a`` of all K blocks into ``ring[buf]`` in an ``m=None``
            program.

            The descriptor views ``scale_a`` as one row, so no M has to fill whole rows of it:
            TMA zero-fills the last box past the end. Its boxes are the longest TMA takes.
            """
            length = rows * k_blocks
            row = tma_2d(TMA_DTYPE_FLOAT32, scale_a.data, length, 1, length * 4, scale_a_box, 1)
            if tx == consumer_threads:
                T.mbarrier_expect_tx(full[slot], block_m * scale_group * 4)
                for box in T.serial(scale_a_boxes):
                    T.tma_load(
                        row,
                        full[slot],
                        T.access_ptr(ring[buf, box, 0], "w", extent=scale_a_box),
                        m_start * k_blocks + box * scale_a_box,
                        0,
                        0,
                    )

        @T.prim_func
        def _gemm_fp8_block128_wave_main(
            a: T.Tensor((rows, k), "float8_e4m3fn"),
            b: T.Tensor((n, k), "float8_e4m3fn"),
            scale_a: T.Tensor((rows, k_blocks), "float32"),
            scale_b: T.Tensor((scale_n, k_blocks), "float32"),
            c: T.Tensor((rows, n), "bfloat16"),
        ) -> None:
            with (
                T.Kernel(grid, threads=consumer_threads + producer_threads)
                if k_split == 1
                else T.ClusterKernel(
                    sm_count, cluster_dims=k_split, threads=consumer_threads + producer_threads
                )
            ) as (pid,):
                # The tile position and, in a K-split pair, which half of the K blocks this
                # CTA multiplies; a pair is two consecutive CTAs, one cluster.
                position = pid // k_split
                rank = pid % k_split
                k_first = rank * (k_blocks // k_split)
                if scale_a_rows:
                    scale_a_flat = T.reshape(scale_a, (m * k_blocks // scale_a_span, scale_a_span))
                a_wave0 = T.alloc_shared((num_stages, wave_m, block_k), "float8_e4m3fn")
                a_wave1 = T.alloc_shared((num_stages, wave_m, block_k), "float8_e4m3fn")
                b_smem = T.alloc_shared((num_stages, block_n, block_k), "float8_e4m3fn")
                scale_a_ring = T.alloc_shared((scale_a_buffers, block_m, scale_group), "float32")
                if scale_a_rows:
                    scale_a_ring_flat = T.reshape(
                        scale_a_ring, (scale_a_buffers, scale_a_rows, scale_a_span)
                    )
                elif scale_a_boxes:
                    scale_a_ring_flat = T.reshape(
                        scale_a_ring, (scale_a_buffers, scale_a_boxes, scale_a_box)
                    )
                if scale_b_per_row:
                    scale_b_ring = T.alloc_shared(
                        (scale_b_buffers, block_n, scale_group), "float32"
                    )
                else:
                    scale_b_ring = T.alloc_shared(
                        (scale_buffers, scale_b_rows, scale_b_span), "float32"
                    )
                # One output staging tile per wave, which T.copy writes with stmatrix.
                c_smem0 = T.alloc_shared((wave_m, block_n), "bfloat16")
                c_smem1 = T.alloc_shared((wave_m, block_n), "bfloat16") if waves == 2 else None
                if k_split == 2:
                    # The peer's partial of this CTA's 64 rows; see ``send_partials``.
                    landing = T.alloc_shared((block_n // 8, consumer_threads // 2, 4), "float32")
                partial = T.alloc_fragment((wave_m, block_n), "float32")
                final0 = T.alloc_fragment((wave_m, block_n), "float32")
                final1 = T.alloc_fragment((wave_m, block_n), "float32")
                c_cast = T.alloc_fragment((wave_m, block_n), "bfloat16")
                row_scale = T.alloc_fragment((wave_m,), "float32")
                row_scale1 = T.alloc_fragment((wave_m,), "float32")
                row_scale2 = T.alloc_fragment((wave_m,), "float32")
                former = T.alloc_local((1,), "int32")
                consumer_wg = T.alloc_local((1,), "int32")
                T.annotate_layout(
                    {
                        a_wave0: tilelang.layout.make_swizzled_layout(a_wave0),
                        a_wave1: tilelang.layout.make_swizzled_layout(a_wave1),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        # A K-split CTA stores 64 of the staging tile's rows, one TMA box
                        # of whole rows, which the swizzled layout's column chunks are not.
                        c_smem0: (
                            tilelang.layout.make_swizzled_layout(c_smem0)
                            if k_split == 1
                            else tilelang.layout.make_linear_layout(c_smem0)
                        ),
                        **(
                            {c_smem1: tilelang.layout.make_swizzled_layout(c_smem1)}
                            if waves == 2
                            else {}
                        ),
                        partial: consumer_acc_layout(partial),
                        final0: consumer_acc_layout(final0),
                        final1: consumer_acc_layout(final1),
                        c_cast: consumer_acc_layout(c_cast),
                        row_scale: consumer_row_layout(),
                        row_scale1: consumer_row_layout(),
                        row_scale2: consumer_row_layout(),
                    }
                )

                # One arrival per consumer warp releases a slot: ``wait_wgmma`` is
                # warp-convergent, so lane 0 speaks for its warp.
                full = T.alloc_barrier([1] * num_stages)
                # Under ``scale_span`` one more barrier, ``empty[num_stages]``, frees the
                # ``scale_a`` span after each tile's last fold.
                empty = T.alloc_barrier([consumer_warps] * (num_stages + (1 if scale_span else 0)))
                if k_split == 2:
                    # One arrival, below; the peer's stores complete its bytes.
                    received = T.alloc_barrier([1])

                producer_index = T.alloc_var("uint32", init=0)
                scale_producer = T.alloc_var("uint32", init=0)
                # The consumer's ring position and scale-group count.
                counters = T.alloc_local((2,), "uint32")
                tile_m = T.alloc_local((1,), "int32")
                tile_n = T.alloc_local((1,), "int32")
                tx = T.get_thread_binding()
                if k_split == 2:
                    if tx == 0:
                        T.call_extern(
                            "handle",
                            f"tileops::expect_peer_partials<{block_n // 2}>",
                            T.address_of(received[0]),
                            T.address_of(landing[0, 0, 0]),
                        )
                    # The peer may store into ``landing`` once this CTA's barriers are
                    # initialized; its wait for that is the consumers' ``cluster_wait``.
                    T.cluster_arrive_relaxed()

                # Consumers are threads 0..255, the producer warpgroup 256..383, so the
                # accumulator layouts' thread numbers are the threads themselves.
                if tx >= consumer_threads:
                    T.dec_max_nreg(producer_regs)
                    if tx < consumer_threads + 32:
                        for w in T.serial(max_tiles):
                            flat_id = T.int32(positions) * w + position
                            if flat_id < total_tiles:
                                decode(flat_id, tile_m, tile_n)
                                m_start = tile_m[0] * block_m
                                n_start = tile_n[0] * block_n
                                scale_row = n_start // scale_block_n
                                for group in T.serial(num_scale_groups):
                                    for col in T.unroll(scale_group):
                                        k_block = k_first + group * scale_group + col
                                        k_offset = k_block * block_k
                                        slot = T.cast(producer_index % num_stages, "int32")
                                        T.barrier_wait(
                                            empty[slot], ((producer_index // num_stages) & 1) ^ 1
                                        )
                                        if col == 0:
                                            buf = T.cast(scale_producer % scale_buffers, "int32")
                                            # The group's scales ride the full barrier of
                                            # its first K step. Group g + 2 reuses this
                                            # buffer once stage (k_block - num_stages) is
                                            # released, at or after group g's last K step
                                            # since num_stages <= scale_group + 1. Rows
                                            # past m and columns past ceil(k/128) are
                                            # zero-filled.
                                            # Under scale_span the tile's span is
                                            # staged after the K step's A and B.
                                            if scale_a_rows and not scale_span:
                                                flat_row = m_start * k_blocks // scale_a_span
                                                T.tma_copy(
                                                    scale_a_flat[
                                                        flat_row : flat_row + scale_a_rows, :
                                                    ],
                                                    scale_a_ring_flat[buf, :, :],
                                                    barrier=full[slot],
                                                )
                                            elif scale_a_boxes:
                                                load_scale_a_row(
                                                    scale_a,
                                                    scale_a_ring_flat,
                                                    buf,
                                                    full,
                                                    slot,
                                                    m_start,
                                                    tx,
                                                )
                                            elif not scale_span:
                                                T.tma_copy(
                                                    scale_a[
                                                        m_start : m_start + block_m,
                                                        k_block : k_block + scale_group,
                                                    ],
                                                    scale_a_ring[buf, :, :],
                                                    barrier=full[slot],
                                                )
                                            if scale_b_per_row:
                                                buf_b = T.cast(
                                                    scale_producer % scale_b_buffers, "int32"
                                                )
                                                T.tma_copy(
                                                    scale_b[
                                                        n_start : n_start + block_n,
                                                        k_block : k_block + scale_group,
                                                    ],
                                                    scale_b_ring[buf_b, :, :],
                                                    barrier=full[slot],
                                                )
                                            else:
                                                T.tma_copy(
                                                    scale_b[
                                                        scale_row : scale_row + scale_b_rows,
                                                        k_block : k_block + scale_b_span,
                                                    ],
                                                    scale_b_ring[buf, :, :],
                                                    barrier=full[slot],
                                                )
                                            scale_producer = scale_producer + 1
                                        T.tma_copy(
                                            a[
                                                m_start : m_start + wave_m,
                                                k_offset : k_offset + block_k,
                                            ],
                                            a_wave0[slot, :, :],
                                            barrier=full[slot],
                                        )
                                        if waves == 2:
                                            T.tma_copy(
                                                a[
                                                    m_start + wave_m : m_start + 2 * wave_m,
                                                    k_offset : k_offset + block_k,
                                                ],
                                                a_wave1[slot, :, :],
                                                barrier=full[slot],
                                            )
                                        T.tma_copy(
                                            b[
                                                n_start : n_start + block_n,
                                                k_offset : k_offset + block_k,
                                            ],
                                            b_smem[slot, :, :],
                                            barrier=full[slot],
                                        )
                                        if prefetch_b:  # noqa: SIM102 -- a trace-time switch
                                            # Pull the next K block of B into L2 now, so its
                                            # TMA load a stage later does not wait on DRAM.
                                            if tx == consumer_threads and k_offset + block_k < k:
                                                b_prefetch = tma_2d(
                                                    TMA_DTYPE_UINT8,
                                                    b.data,
                                                    k,
                                                    n,
                                                    k,
                                                    block_k,
                                                    block_n,
                                                )
                                                T.call_extern(
                                                    "handle",
                                                    "tileops::fp8_tma_prefetch_2d",
                                                    b_prefetch,
                                                    k_offset + block_k,
                                                    n_start,
                                                )
                                        if scale_span and col == 0:
                                            # The tile's span waits for the previous tile's
                                            # last fold; its A and B are already in flight.
                                            T.barrier_wait(
                                                empty[num_stages], ((scale_producer - 1) & 1) ^ 1
                                            )
                                            flat_row = m_start * k_blocks // scale_a_span
                                            T.tma_copy(
                                                scale_a_flat[flat_row : flat_row + scale_a_rows, :],
                                                scale_a_ring_flat[0, :, :],
                                                barrier=full[slot],
                                            )
                                        if tx == consumer_threads:
                                            T.barrier_arrive(full[slot])
                                        producer_index = producer_index + 1
                else:
                    T.inc_max_nreg(consumer_regs)
                    counters[0] = 0
                    counters[1] = 0
                    # The consumer warpgroup, broadcast from lane 0 once: the compiler keeps
                    # it, and the A descriptors derived from it, in uniform registers.
                    consumer_wg[0] = T.shfl_sync(tx // 128, 0)
                    for w in T.serial(max_tiles):
                        flat_id = T.int32(positions) * w + position
                        if flat_id < total_tiles:
                            decode(flat_id, tile_m, tile_n)
                            m_start = tile_m[0] * block_m
                            n_start = tile_n[0] * block_n
                            if two_scale_b_blocks or split_scale_b_block or three_scale_b_blocks:
                                former[0] = T.min(
                                    T.int32(block_n), scale_block_n - n_start % scale_block_n
                                )
                            if run_time_grid:
                                counters[0] = w * k_blocks
                                counters[1] = w * num_scale_groups
                            T.clear(final0)
                            if waves == 2:
                                T.clear(final1)
                            row_scales = (row_scale, row_scale1, row_scale2)
                            ops = (final0, final1, partial, row_scales, former, a_wave0, a_wave1)
                            ops += (b_smem, scale_a_ring, scale_b_ring, full, empty)
                            ops += (consumer_wg, counters, tx)
                            if three_scale_b_blocks:
                                tile_mainloop_from(16, ops)
                            else:
                                tile_mainloop(ops, 0)
                            # The previous tile's TMA stores may still read the staging
                            # tiles; waiting here lets them overlap this tile's mainloop.
                            # The thread that issued them waits; the others meet it at the
                            # epilogue barrier before the first staging write.
                            if k_split == 2:
                                pair_epilogue(final0, landing, received, consumer_wg, rank, tx)
                            T.tma_store_wait(0)
                            T.sync_threads(barrier_id=epilogue_bar, arrive_count=consumer_threads)
                            T.copy(final0, c_cast)
                            T.copy(c_cast, c_smem0)
                            if waves == 2:
                                T.copy(final1, c_cast)
                                T.copy(c_cast, c_smem1)
                            T.fence_proxy_async()
                            T.sync_threads(barrier_id=epilogue_bar, arrive_count=consumer_threads)
                            if k_split == 1:
                                T.tma_copy(
                                    c_smem0,
                                    c[m_start : m_start + wave_m, n_start : n_start + block_n],
                                )
                            elif tx == 0:
                                # The kept 64 rows of the unswizzled staging tile, under the
                                # descriptor T.tma_copy builds for the whole tile but for a
                                # 64-row box. The consumers' ``tma_store_wait`` covers it.
                                c_half = tma_2d(
                                    TMA_DTYPE_BFLOAT16, c.data, n, m, n * 2, block_n, half_m
                                )
                                T.call_intrin(
                                    "handle",
                                    tvm.ir.Op.get("tl.tma_store"),
                                    c_half,
                                    T.access_ptr(c_smem0[rank * half_m, 0], "r"),
                                    n_start,
                                    m_start + rank * half_m,
                                    0,
                                    0,
                                )
                                T.tma_store_arrive()
                            if waves == 2:
                                T.tma_copy(
                                    c_smem1,
                                    c[
                                        m_start + wave_m : m_start + block_m,
                                        n_start : n_start + block_n,
                                    ],
                                )
                    # Drain the last tile's store before the CTA's shared memory goes.
                    T.tma_store_wait(0)

        return _gemm_fp8_block128_wave_main

    return _gemm_fp8_block128_wave_func


class _Block128Kernel(FP8NoBiasMixin, Kernel, GEMMFP8FwdInterface):
    """What both block128 programs share: FP8 operands, a bfloat16 output and no bias."""

    supported_archs: list[int] = [90]

    @staticmethod
    def _dtype_refusal(call: GEMMFP8Call) -> str | None:
        if call.dtype != torch.float8_e4m3fn:
            return f"requires float8_e4m3fn operands, got {call.dtype}"
        if call.out_dtype != torch.bfloat16:
            return f"writes bfloat16, not {call.out_dtype}"
        if call.has_bias:
            return "does not serve a bias"
        return None

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        out_dtype: torch.dtype,
        device_index: int | None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.out_dtype = out_dtype


class GEMMFP81D2DFwdKernel(_Block128Kernel):
    """FP8 NT GEMM for 1D2D scales, bfloat16 output, no bias.

    ``scale_a`` is ``[M, ceil(K/128)]`` and ``scale_b`` is
    ``[ceil(N/128), ceil(K/128)]``, both row-major.

    Args:
        m: Rows of ``a``; at least 128.
        n: Rows of ``b``, columns of the output.
        dtype: Operand dtype; ``torch.float8_e4m3fn``.
        out_dtype: Output dtype; ``torch.bfloat16``.
    """

    # Schedules per (m, n, k), by calibrated board (``tileops._utils.calibration_key``);
    # any other board or shape takes the analytic ``block_n`` band of ``default_config``.
    _FP8_1D2D_CONFIGS: dict[str, dict[tuple[int, int, int], dict[str, object]]] = {
        "h200": {
            (128, 2112, 7168): {
                "kernel": {"block_n": 16, "num_stages": 8, "group_size_m": 16, "group_unroll": 1},
                "shared_epilogue": True,
            },
            (128, 7168, 2048): {
                "kernel": {"block_n": 64, "num_stages": 8, "group_size_m": 16, "group_unroll": 1},
                "shared_epilogue": True,
                "sm_count": 112,
            },
            (4096, 2112, 7168): {
                "kernel": {"block_n": 128, "num_stages": 4, "group_size_m": 16, "group_unroll": 1},
                "shared_epilogue": True,
            },
            (4096, 4096, 7168): {
                "kernel": {"block_n": 128, "num_stages": 4, "group_size_m": 16, "group_unroll": 1},
                "shared_epilogue": True,
            },
            (4096, 7168, 2048): {
                "kernel": {"block_n": 128, "num_stages": 4, "group_size_m": 32, "group_unroll": 1},
                "shared_epilogue": True,
            },
            (4096, 7168, 16384): {
                "kernel": {"block_n": 128, "num_stages": 4, "group_size_m": 16, "group_unroll": 1},
                "shared_epilogue": False,
            },
            (4096, 24576, 1536): {
                "kernel": {"block_n": 128, "num_stages": 4, "group_size_m": 32, "group_unroll": 3},
                "shared_epilogue": True,
            },
        },
    }

    @staticmethod
    def _shape_refusal(m: int, n: int, k: int, *, shared_epilogue: bool) -> str | None:
        """Why this schedule cannot address these shapes, or ``None`` when it can."""
        if m < 128:
            return f"m={m} is below one 128-row tile"
        offenders = []
        if k % 16:
            offenders.append(
                f"k={k} is not a multiple of 16 (a and b are read K-major through TMA, 16 fp8"
                " per 16 bytes)"
            )
        if -(-k // 128) % 4:
            offenders.append(
                f"ceil(k / 128)={-(-k // 128)} is not a multiple of 4 (scale_a is read row-major"
                " through TMA, 4 fp32 per 16 bytes)"
            )
        if shared_epilogue and n % 8:
            offenders.append(
                f"n={n} is not a multiple of 8 (the TMA epilogue needs a 16-byte row stride in c)"
            )
        if not shared_epilogue and n % 2:
            offenders.append(
                f"n={n} is not a multiple of 2 (the epilogue writes c two BF16 columns at a time)"
            )
        return "; ".join(offenders) or None

    @classmethod
    def refusal(cls, call: GEMMFP8Call) -> str | None:
        if cls.block_scale_grid(call) != "1d2d":
            return "requires 1d2d block scales"
        reason = cls._dtype_refusal(call)
        if reason is not None:
            return reason
        tuned = cls._FP8_1D2D_CONFIGS.get(call.calibration, {}).get((call.m, call.n, call.k))
        reason = cls._shape_refusal(
            call.m,
            call.n,
            call.k,
            shared_epilogue=bool(tuned["shared_epilogue"]) if tuned is not None else False,
        )
        return reason or super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMFP8Call) -> Entry:
        index = call.device_index
        identity = (call.m, call.n, call.k, call.dtype, call.out_dtype, index)
        return identity, lambda: cls(
            call.m,
            call.n,
            call.k,
            call.dtype,
            call.out_dtype,
            device_index=index,
        )

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        out_dtype: torch.dtype,
        device_index: int | None = None,
    ) -> None:
        super().__init__(m, n, k, dtype, out_dtype, device_index)
        self.sm_count = self.build_target.sm_count
        calibration = self.build_target.calibration
        self._calibrated = self._FP8_1D2D_CONFIGS.get(calibration, {}).get((m, n, k))
        if self._calibrated is not None:
            self.sm_count = int(self._calibrated.get("sm_count", self.sm_count))
        # Off a calibrated board or shape the packed global store, which has the smaller
        # unit, addresses every shape the shared-memory store does.
        self.shared_epilogue = (
            bool(self._calibrated["shared_epilogue"]) if self._calibrated is not None else False
        )
        self.kernel = _gemm_fp8_1d2d_kernel(
            m, n, k, sm_count=self.sm_count, shared_epilogue=self.shared_epilogue
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        if self._calibrated is not None:
            return {"block_m": 128, **self._calibrated["kernel"]}
        block_m, block_n = self._analytic_tile(self.m, self.n, self.sm_count)
        return {
            "block_n": block_n,
            "num_stages": self._deepest_ring(block_m, block_n),
            "group_size_m": 16,
            "group_unroll": 1,
            "block_m": block_m,
        }

    @staticmethod
    def _analytic_tile(m: int, n: int, sm_count: int) -> tuple[int, int]:
        """``(block_m, block_n)`` of a shape no board calibrated: 64 rows when one 128-row tile
        holds ``m``, which splits it over twice the CTAs, each reading half the ``A`` rows;
        the narrowest of 16, 32 and 64 columns whose tiles number at most 1.5 per SM, else
        128. Past one 128-row tile, a tile narrower than 64 columns gives way to one of 64
        rows and twice the columns, which loads fewer rows of ``A`` and ``B`` per K step (at
        64 columns both load as many), where its tiles take no more rounds of ``sm_count``: a
        second round costs more than the rows saved."""
        block_m = 64 if m <= 128 else 128
        target_n = n * -(-m // block_m) / sm_count
        if target_n <= 24:
            block_n = 16
        elif target_n <= 48:
            block_n = 32
        elif target_n <= 96:
            block_n = 64
        else:
            block_n = 128

        def rounds(rows: int, cols: int) -> int:
            return -(-(-(-m // rows) * -(-n // cols)) // sm_count)

        if block_m == 128 and block_n < 64 and rounds(64, 2 * block_n) <= rounds(128, block_n):
            return 64, 2 * block_n
        return block_m, block_n

    def _deepest_ring(self, block_m: int, block_n: int) -> int:
        """The most K-steps in flight the shared-memory budget holds, at most one tile's K-steps.

        Beside the ring of fp8 ``A`` and ``B`` tiles live the ``scale_a`` buffers, the
        ``scale_b`` row and, on the shared epilogue, the bf16 output tile, each aligned to
        ``SHARED_BUFFER_ALIGN_BYTES``, after the mbarriers' one aligned unit.
        """
        block_k = 128
        align = SHARED_BUFFER_ALIGN_BYTES
        scale_k = -(-self.k // block_k)
        scale_a_group = 16 if scale_k == 16 else next(g for g in (8, 4) if scale_k % g == 0)
        per_stage = (block_m + block_n) * block_k
        fixed = align
        fixed += align_up(_SCALE_A_BUFFERS * block_m * scale_a_group * 4, align)
        fixed += align_up(scale_k * 4, align)
        if self.shared_epilogue:
            fixed += align_up(block_m * block_n * 2, align)
        return max(1, min(scale_k, (BLOCK_SHARED_BYTES_OPT_IN[90] - fixed) // per_stage))


class GEMMFP8Block128WaveFwdKernel(_Block128Kernel):
    """FP8 NT GEMM for block128 scales, in tiles of 128-row waves.

    ``scale_a`` is ``[M, ceil(K/128)]``; ``scale_b`` is per 128x128 block,
    ``[ceil(N/128), ceil(K/128)]``, or per 1x128 block, ``[N, ceil(K/128)]``, both
    row-major. A shape the device's board holds a schedule for runs it:
    ``_FP8_1D2D_WAVE_CONFIGS`` under 128x128 ``scale_b`` blocks,
    ``_FP8_1D1D_WAVE_CONFIGS`` under 1x128 ones. Any other shape under 128x128 blocks
    runs the schedule :meth:`_fitted_schedule` derives, where it derives one, and one entry
    serves every M of that schedule.

    Args:
        n: Rows of ``b``, columns of the output.
        dtype: Operand dtype; ``torch.float8_e4m3fn``.
        out_dtype: Output dtype; ``torch.bfloat16``.
        scale_b_per_row: Whether ``scale_b`` is per 1x128 block rather than per 128x128.
    """

    preferred_over = frozenset({"gemm_fp8_1d2d", "gemm_fp8_block_scale"})

    # Wave schedules per (m, n, k), by calibrated board, under 128x128 ``scale_b`` blocks.
    _FP8_1D2D_WAVE_CONFIGS: dict[str, dict[tuple[int, int, int], dict[str, object]]] = {
        "h200": {
            (128, 24576, 1536): {
                "kernel": {"block_n": 192, "num_stages": 4, "group_size_m": 8, "waves": 1},
                "sm_count": 128,
            },
            (128, 32768, 512): {
                "kernel": {"block_n": 128, "num_stages": 5, "group_size_m": 8, "waves": 1},
                "sm_count": 132,
            },
            (128, 7168, 16384): {
                "kernel": {
                    "block_n": 112,
                    "num_stages": 5,
                    "group_size_m": 8,
                    "waves": 1,
                    "prefetch_b": 1,
                    "scales_under_wgmma": 1,
                    "k_split": 2,
                },
                "sm_count": 128,
            },
            (4096, 576, 7168): {
                "kernel": {"block_n": 192, "num_stages": 4, "group_size_m": 8, "waves": 1},
                "sm_count": 96,
            },
            (4096, 2112, 7168): {
                "kernel": {"block_n": 176, "num_stages": 4, "group_size_m": 8, "waves": 1},
                "sm_count": 128,
            },
            (4096, 4096, 7168): {
                "kernel": {
                    "block_n": 128,
                    "num_stages": 3,
                    "group_size_m": 8,
                    "waves": 2,
                    "column_run": 4,
                },
                "sm_count": 128,
            },
            (4096, 7168, 2048): {
                "kernel": {"block_n": 128, "num_stages": 3, "group_size_m": 8, "waves": 2},
                "sm_count": 128,
            },
            (4096, 7168, 16384): {
                "kernel": {
                    "block_n": 128,
                    "num_stages": 3,
                    "group_size_m": 8,
                    "waves": 2,
                    "column_run": 4,
                },
                "sm_count": 128,
            },
            (4096, 24576, 1536): {
                "kernel": {
                    "block_n": 128,
                    "num_stages": 3,
                    "group_size_m": 8,
                    "waves": 2,
                    "prefetch_b": 1,
                    "column_run": 4,
                    "scale_span": 1,
                },
                "sm_count": 128,
            },
            (4096, 32768, 512): {
                "kernel": {
                    "block_n": 128,
                    "num_stages": 3,
                    "group_size_m": 16,
                    "waves": 2,
                    "prefetch_b": 1,
                },
                "sm_count": 132,
            },
        },
    }

    # The same, under 1x128 ``scale_b`` blocks: the scale ring then stages ``block_n`` rows of
    # ``scale_b`` per group, which leaves room for fewer stages than the 128x128 schedule.
    _FP8_1D1D_WAVE_CONFIGS: dict[str, dict[tuple[int, int, int], dict[str, object]]] = {
        "h200": {
            (128, 7168, 16384): {
                "kernel": {"block_n": 64, "num_stages": 5, "group_size_m": 8, "waves": 1},
                "sm_count": 112,
            },
            (4096, 576, 7168): {
                "kernel": {"block_n": 192, "num_stages": 4, "group_size_m": 8, "waves": 1},
                "sm_count": 96,
            },
            (4096, 2112, 7168): {
                "kernel": {"block_n": 192, "num_stages": 4, "group_size_m": 8, "waves": 1},
                "sm_count": 118,
            },
            (4096, 7168, 16384): {
                "kernel": {"block_n": 128, "num_stages": 3, "group_size_m": 8, "waves": 2},
                "sm_count": 128,
            },
        },
    }

    @classmethod
    def _schedule(
        cls, m: int, n: int, k: int, calibration: str | None, sm_count: int, per_row: bool
    ) -> "dict[str, object] | str":
        """The schedule of this shape, or why there is none.

        A shape the board calibrated takes its calibrated schedule; any other one under
        128x128 ``scale_b`` blocks takes :meth:`_fitted_schedule`'s, which has no
        ``sm_count``: its program takes M, and so its grid, at run time.
        """
        configs = cls._FP8_1D1D_WAVE_CONFIGS if per_row else cls._FP8_1D2D_WAVE_CONFIGS
        calibrated = configs.get(calibration, {}).get((m, n, k))
        if calibrated is not None:
            return calibrated
        if per_row:
            return f"has no wave config for {(m, n, k)} under 1x128 scale_b blocks on this board"
        return cls._fitted_schedule(m, n, k, sm_count)

    @staticmethod
    def _fitted_schedule(m: int, n: int, k: int, sm_count: int) -> "dict[str, object] | str":
        """The schedule of a shape no board calibrated, or why it has none.

        Of ``tiles`` (waves, width, time per output element relative to the two-wave tile),
        the one whose rounds of ``sm_count`` tiles times elements times relative time is
        least, on the deepest ring shared memory holds, prefetching B into L2 below
        ``prefetch_below`` K blocks.

        ``row_tiles`` gives a program its number of row tiles where the setup of a tile of a
        run-time grid is a large share of the call: in a grid of one round, and under
        one-wave tiles of fewer than ``prefetch_below`` K blocks, whose K loop is short. It is
        0 elsewhere, and the program serves any number of them.

        It refuses a call of at most one wave, a shape ``_wave_scale_group`` refuses,
        and a call that one round of its tiles holds where one round of the 1D2D kernel's
        tiles, which load fewer rows of A and B per K step, holds it too.
        """
        # A tile of fewer K blocks waits on its first loads for a large share of its K loop,
        # which pulling B's next K block into L2 ahead of them shortens; over a longer loop
        # the ring hides that wait and the prefetch only adds traffic.
        prefetch_below = 16
        # Each tile's time per output element relative to the two-wave tile's, over many
        # rounds: a narrower or shorter tile reloads more of A and B per output it computes.
        tiles = ((2, 128, 1.0), (1, 128, 1.06), (1, 64, 1.4))
        if m <= _WAVE_M:
            return f"m={m} fits one {_WAVE_M}-row wave; a fitted schedule serves more rows"
        scale_group = _wave_scale_group(n, k, scale_b_per_row=False)
        if isinstance(scale_group, str):
            return scale_group

        def rounds(block_m: int, block_n: int) -> int:
            return -(-(-(-m // block_m) * -(-n // block_n)) // sm_count)

        def cost(tile: tuple[int, int, float]) -> float:
            waves, block_n, relative_time = tile
            block_m = _WAVE_M * waves
            return rounds(block_m, block_n) * block_m * block_n * relative_time

        short_k = -(-k // 128) < prefetch_below
        waves, block_n, _ = min(tiles, key=cost)
        one_round = rounds(_WAVE_M * waves, block_n) == 1
        block_m_1d2d, block_n_1d2d = GEMMFP81D2DFwdKernel._analytic_tile(m, n, sm_count)
        if (
            one_round
            and rounds(block_m_1d2d, block_n_1d2d) == 1
            and block_m_1d2d + block_n_1d2d < _WAVE_M * waves + block_n
        ):
            return (
                f"m={m}, n={n}: one round of {block_m_1d2d}x{block_n_1d2d} 1D2D tiles, which "
                "load fewer rows per K step, serves it"
            )
        # The most K steps in flight the shared-memory budget holds, at most one past a scale
        # group as the program requires. Beside the ring of fp8 ``A`` waves and ``B`` tiles live
        # the ``scale_a`` buffers of ``scale_group`` K blocks, the ``scale_b`` buffers of one
        # staging row each and one bf16 output staging tile per wave, each aligned to
        # ``SHARED_BUFFER_ALIGN_BYTES``, after the mbarriers' one aligned unit.
        align = SHARED_BUFFER_ALIGN_BYTES
        block_m = _WAVE_M * waves
        fixed = align
        fixed += align_up(_WAVE_SCALE_BUFFERS * block_m * scale_group * 4, align)
        fixed += align_up(_WAVE_SCALE_BUFFERS * _WAVE_SCALE_B_SPAN * 4, align)
        fixed += waves * align_up(_WAVE_M * block_n * 2, align)
        per_stage = (block_m + block_n) * 128
        num_stages = min(scale_group + 1, (BLOCK_SHARED_BYTES_OPT_IN[90] - fixed) // per_stage)
        return {
            "kernel": {
                "block_n": block_n,
                "num_stages": num_stages,
                "group_size_m": 8,
                "waves": waves,
                "prefetch_b": int(short_k),
                "row_tiles": -(-m // block_m) if one_round or (waves == 1 and short_k) else 0,
            },
        }

    @classmethod
    def refusal(cls, call: GEMMFP8Call) -> str | None:
        if cls.block_scale_grid(call) is None:
            return "requires block128 scales"
        reason = cls._dtype_refusal(call)
        if reason is not None:
            return reason
        per_row = cls.block_scale_grid(call) == "1d1d"
        schedule = cls._schedule(call.m, call.n, call.k, call.calibration, call.sm_count, per_row)
        if isinstance(schedule, str):
            return schedule
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMFP8Call) -> Entry:
        index = call.device_index
        per_row = cls.block_scale_grid(call) == "1d1d"
        schedule = cls._schedule(call.m, call.n, call.k, call.calibration, call.sm_count, per_row)
        fixed_m = call.m if "sm_count" in schedule else None
        config = tuple(sorted(schedule["kernel"].items()))
        identity = (fixed_m, call.n, call.k, call.dtype, call.out_dtype, index, per_row, config)
        return identity, lambda: cls(
            call.m,
            call.n,
            call.k,
            call.dtype,
            call.out_dtype,
            device_index=index,
            scale_b_per_row=per_row,
        )

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        out_dtype: torch.dtype,
        device_index: int | None = None,
        scale_b_per_row: bool = False,
    ) -> None:
        super().__init__(m, n, k, dtype, out_dtype, device_index)
        target = self.build_target
        schedule = self._schedule(m, n, k, target.calibration, target.sm_count, scale_b_per_row)
        if isinstance(schedule, str):
            raise ValueError(f"{type(self).__name__} cannot serve m={m} n={n} k={k}: {schedule}")
        self._schedule_of_shape = schedule
        self.sm_count = int(schedule.get("sm_count", target.sm_count))
        fixed_m = m if "sm_count" in schedule else None
        self.kernel = _gemm_fp8_block128_wave_kernel(
            fixed_m, n, k, sm_count=self.sm_count, scale_b_per_row=scale_b_per_row
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        return dict(self._schedule_of_shape["kernel"])
