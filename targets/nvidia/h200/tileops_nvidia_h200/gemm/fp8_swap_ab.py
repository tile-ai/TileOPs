"""FP8 NT GEMM for at most sixteen rows, as the transposed product streamed in 64-row blocks.

``c^T = b @ a^T`` puts 64 rows of ``b`` on WGMMA's 64-row axis and the rows of ``a``, padded
to eight or sixteen, on its column axis, where a 64-row tile of ``a`` would be mostly padding.
K split in two runs each block's two slices on a two-CTA cluster, which sums them over
distributed shared memory; a deeper split writes float32 slices that a second kernel sums.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN, SHARED_BUFFER_ALIGN_BYTES
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel, dynamic_extent_supply
from tileops.contracts.gemm import GEMMFP8Call, GEMMFP8FwdInterface
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.gemm.common import FP8NoBiasMixin, splitk_reduce_kernel
from tileops_nvidia_h200.gemm.heuristics import (
    FP8_MIN_SLICE_K_TILES,
    STATIC_SMEM_BYTES,
    stream_width,
)
from tileops_nvidia_h200.tiling import align_up

__all__ = ["GEMMFP8SwapABKernel"]

# The stream's unit, which the builder and the config agree on: 64 rows of ``b`` (one WGMMA's
# M) over 128-wide K steps (one block128 scale step, one 128-byte swizzle atom of fp8).
_ROWS = 64
_BLOCK_K = 128


def _stream_config(
    m: int,
    n: int,
    k: int,
    sm_count: int,
    block_scaled: bool,
    hbm_rate: float,
    *,
    ring: str = "default",
) -> dict | None:
    """K split, grid and ring depth of the FP8 weight stream.

    ``None`` where the staged scales leave no room for a ring of two stages (one where a CTA
    streams a single K step).

    - ``split_k``: the most K slices, dividing the K tiles, whose units still fit one
      CTA per SM, each slice keeping ``FP8_MIN_SLICE_K_TILES``; one where the 64-row
      blocks alone fill the SMs.
    - ``ctas``: the fewest that run the units in as many rounds as ``sm_count`` CTAs.
    - ``num_stages``, by *ring*: ``"deepest"``, the deepest ring the shared memory holds, at
      most the K steps a CTA streams; ``"in_flight"``, the shallowest that keeps the DRAM
      bandwidth busy, at most the deepest, and the deepest where ``hbm_rate`` is zero (a
      device without a GPU profile); ``"default"``, the in-flight ring but for the calls the
      comments below name.

    Under a split, ``units`` is at most ``sm_count``, so each CTA streams one unit.
    """
    if ring not in ("default", "in_flight", "deepest"):
        raise ValueError(f"unknown ring {ring!r}")
    mpad = stream_width(m)[0]
    k_tiles = -(-k // _BLOCK_K)
    blocks = -(-n // _ROWS)
    split_k = max(
        s
        for s in range(1, k_tiles + 1)
        if k_tiles % s == 0
        and (s == 1 or (blocks * s <= sm_count and k_tiles // s >= FP8_MIN_SLICE_K_TILES))
    )
    units = blocks * split_k
    rounds = -(-units // sm_count)
    ctas = -(-units // rounds)
    k_iters = k_tiles // split_k
    # A ring stage holds one K step of the block's rows and of a's padded rows.
    stage = (_ROWS + mpad) * _BLOCK_K
    # Beside the ring: the static mbarriers' KiB, the output staging tile (float32 where a
    # second kernel sums the slices), a pair's landing of its peer's float32 partial and,
    # under block scales, a's scales over all of K and b's for each unit.
    fixed = STATIC_SMEM_BYTES + _ROWS * mpad * (2 if split_k <= 2 else 4)
    if split_k == 2:
        fixed += _ROWS * mpad * 4
    if block_scaled:
        # Each rounded up: TileLang aligns every other buffer, so the gap after a scale
        # buffer is shared memory too.
        fixed += sum(
            align_up(count * 4, SHARED_BUFFER_ALIGN_BYTES)
            for count in (k_tiles * mpad, rounds * k_iters)
        )
    deepest = (BLOCK_SHARED_BYTES_OPT_IN[90] - fixed) // stage
    if deepest < min(2, rounds * k_iters):
        return None
    deepest = min(deepest, rounds * k_iters)
    # The DRAM bandwidth times its loaded latency is what keeps the bandwidth busy (Little's
    # law): past it a deeper ring queues loads without adding bandwidth. The loaded latency,
    # in seconds, is calibrated on SM90, from the H200's in-flight target over its profile's
    # HBM rate.
    loaded_latency = 2.328e-6
    in_flight_bytes = int(hbm_rate * loaded_latency)
    in_flight = min(deepest, -(-in_flight_bytes // (ctas * stage))) if in_flight_bytes else deepest
    if ring == "deepest" or (ring == "default" and (split_k > 2 or not in_flight_bytes)):
        # A split past a pair adds a reduce kernel behind the stream. Calibrated on SM90, the
        # in-flight ring speeds some of those calls and slows others, so they keep the deepest.
        stages = deepest
    elif ring == "default" and block_scaled and in_flight >= 8:
        # Calibrated on SM90: a block-scaled stream runs at or near its fastest on 8 or 16
        # stages, and between them it mostly runs slower. The ring rounds to the nearer power
        # of two within the deepest ring, a tie going down.
        lower = 1 << (in_flight.bit_length() - 1)
        stages = 2 * lower if 2 * in_flight > 3 * lower and 2 * lower <= deepest else lower
    else:
        stages = in_flight
    return {"num_stages": stages, "ctas": ctas, "split_k": split_k}


@target_cache(maxsize=32)
def _gemm_fp8_stream_kernel(
    mpad: int, n: int, k: int, out_dtype: str, block_scaled: bool, split_k: int, pdl: bool = False
) -> Callable:
    """Build the transposed FP8 weight stream; the returned factory takes the ring and grid.

    The work is ``ceil(n / 64) * split_k`` units, one 64-row block of ``b`` over one K
    slice each; CTA ``p`` runs units ``p``, ``p + ctas``, ... through one ring. With
    ``split_k`` = 2 each CTA runs one unit, and CTAs ``2j`` and ``2j + 1``, one cluster, run
    block ``j``'s two slices: the second stores its float32 partial into the first's shared
    memory, which adds it to its own and writes the block's output.

    Args:
        mpad: The tile's width, 8 or 16; the program serves every M whose :func:`stream_width`
            it is. The tile's rows past M hold zeros under the last row's scales and are not
            stored.
        n: Rows of ``b``, columns of the output.
        k: Contraction dim, a multiple of 16 (TMA's 16-byte unit in fp8).
        out_dtype: ``"bfloat16"`` or ``"float16"``; with ``split_k > 2`` the program writes
            float32 partials ``[split_k, m, n]`` instead.
        block_scaled: ``scale_a`` per 1x128 block, ``[m, ceil(k / 128)]``, and ``scale_b``
            per 128x128 block, ``[ceil(n / 128), ceil(k / 128)]``; else both ``[1, 1]``.
        split_k: K slices, dividing ``ceil(k / 128)``.
        pdl: Whether every thread first lets the next kernel launch. Every thread then waits
            for the previous one under *pdl*, and in a K-split pair without it, since its
            cluster launches as a dependent launch either way; ``b`` is read after the wait
            too, since prefetching it before slowed decode seams.

    Returns:
        A ``@tilelang.jit`` factory taking ``(num_stages, ctas)``.
    """
    rows, block_k = _ROWS, _BLOCK_K
    k_steps = -(-k // block_k)
    k_iters = k_steps // split_k
    nblk = -(-n // rows)
    units = nblk * split_k
    pair = split_k == 2
    c_dtype = out_dtype if split_k <= 2 else "float32"
    # The output tile stores through TMA, which needs 16-byte output rows.
    tma_epilogue = split_k <= 2 and (n * 2) % 16 == 0
    # A thread's registers of the 64 x mpad WGMMA accumulator.
    regs = mpad // 2

    @tilelang.jit(
        out_idx=[-1],
        # The producer and consumer warpgroups are written by hand below.
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "-DENABLE_FP8",
            *csrc_include("cluster_partials.h"),
        ],
    )
    def _gemm_fp8_stream_func(num_stages: int, ctas: int) -> Callable:
        m = T.dynamic("m")
        per_cta = -(-units // ctas)
        if pair and ctas != units:
            raise ValueError(f"a K-split pair runs one unit a CTA: needs ctas={units}, got {ctas}")
        # Built here, not closed over: a jit builder closes over scalars only.
        scale_a_shape = (m, k_steps) if block_scaled else (1, 1)
        scale_b_shape = (-(-n // 128), k_steps) if block_scaled else (1, 1)
        c_shape = (m, n) if split_k <= 2 else (split_k, m, n)

        def unit_block(unit):
            """The 64-row block of ``b`` that ``unit`` streams; a pair's two are adjacent."""
            return unit // 2 if pair else unit % nblk

        def unit_slice(unit):
            """The K slice that ``unit`` streams."""
            return unit % 2 if pair else unit // nblk

        @T.macro
        def pair_sum(acc, landing, received, rank, tx):
            """Sum a K-split pair's slices into the first CTA's ``acc``: the second stores its
            partial into the first's ``landing``, which adds it once it has landed."""
            if rank == 1:
                T.cluster_wait()
                T.call_extern(
                    "handle",
                    f"tileops::send_partials<{regs}>",
                    acc.data,
                    T.address_of(landing[0, 0, 0]),
                    T.address_of(received[0]),
                    0,
                    tx,
                )
            else:
                T.mbarrier_wait_parity(received[0], 0)
                T.call_extern(
                    "handle",
                    f"tileops::add_partials<{regs}>",
                    acc.data,
                    T.address_of(landing[0, 0, 0]),
                    tx,
                )

        @T.prim_func
        def _gemm_fp8_stream_main(
            a: T.Tensor((m, k), "float8_e4m3fn"),
            b: T.Tensor((n, k), "float8_e4m3fn"),
            scale_a: T.Tensor(scale_a_shape, "float32"),
            scale_b: T.Tensor(scale_b_shape, "float32"),
            c: T.Tensor(c_shape, c_dtype),
        ) -> None:
            # One consumer warpgroup (threads 0..127) and one producer warpgroup.
            with (
                T.ClusterKernel(ctas, cluster_dims=2, threads=256)
                if pair
                else T.Kernel(ctas, threads=256)
            ) as bx:
                b_smem = T.alloc_shared((num_stages, rows, block_k), "float8_e4m3fn")
                a_smem = T.alloc_shared((num_stages, mpad, block_k), "float8_e4m3fn")
                c_smem = T.alloc_shared((mpad, rows), c_dtype)
                if block_scaled:
                    # The scales this CTA reads, staged once: a's per K step and column of the
                    # tile, b's per unit and K step.
                    sa_smem = T.alloc_shared((k_steps, mpad), "float")
                    sb_smem = T.alloc_shared((per_cta, k_iters), "float")
                T.annotate_layout(
                    {
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        a_smem: tilelang.layout.make_swizzled_layout(a_smem),
                    }
                )
                acc = T.alloc_local((regs,), "float")
                part = T.alloc_local((regs,), "float")
                step_scale = T.alloc_local((regs,), "float")
                tensor_scale = T.alloc_local((1,), "float")
                ab_full = T.alloc_barrier([128] * num_stages)
                ab_empty = T.alloc_barrier([128] * num_stages)
                if pair:
                    landing = T.alloc_shared((regs // 4, 128, 4), "float32")
                    received = T.alloc_barrier([1])
                # The ring step a unit starts at, held in a register: written as
                # ``s * k_iters + ki``, the unit loop is scheduled slower.
                unit_step = T.alloc_local((1,), "int32")
                tx = T.get_thread_binding()
                if pdl:
                    T.pdl_trigger()
                if pdl or pair:
                    T.pdl_sync()
                if pair:
                    if tx == 0:
                        T.call_extern(
                            "handle",
                            f"tileops::expect_peer_partials<{regs}>",
                            T.address_of(received[0]),
                            T.address_of(landing[0, 0, 0]),
                        )
                    T.cluster_arrive_relaxed()

                # The consumer warpgroup holds threads 0..127: the WGMMA accumulator's register
                # order names the lane and warp of an absolute thread.
                if tx < 128:
                    # The consumer holds the sums, partials and step scales; the producer
                    # only issues TMA, so the register file goes to the consumer.
                    T.inc_max_nreg(240)
                    T.assume(m > 0)
                    T.assume(m <= mpad)
                    lane = tx % 32
                    # The tile row of this thread's register 0, and its column; register r
                    # holds row ``row0 + r % 4 // 2 * 8`` and column ``r // 4 * 8 + col0 + r % 2``.
                    row0 = tx // 32 * 16 + lane // 4
                    col0 = lane % 4 * 2
                    if not block_scaled:
                        # Read before the stream, so no load latency follows the last step.
                        tensor_scale[0] = scale_a[0, 0] * scale_b[0, 0]
                    else:
                        for i in T.serial(T.ceildiv(k_steps * mpad, 128)):
                            idx = i * 128 + tx
                            if idx < k_steps * mpad:
                                step = idx % k_steps
                                row = T.min(idx // k_steps, m - 1)
                                sa_smem[step, idx // k_steps] = scale_a[row, step]
                        for i in T.serial(T.ceildiv(per_cta * k_iters, 128)):
                            idx = i * 128 + tx
                            unit = bx + idx // k_iters * ctas
                            if idx < per_cta * k_iters and unit < units:
                                sb_smem[idx // k_iters, idx % k_iters] = scale_b[
                                    unit_block(unit) * rows // 128,
                                    unit_slice(unit) * k_iters + idx % k_iters,
                                ]
                        # A named barrier over the consumer warpgroup alone, clear of the ids
                        # TileLang reserves for whole-block and its own partial syncs.
                        T.sync_threads(barrier_id=4, arrive_count=128)
                    for s in T.serial(per_cta):
                        unit = bx + s * ctas
                        n_start = unit_block(unit) * rows
                        # A CTA past the last unit runs an empty one; its slice stays in range.
                        k_base = T.min(unit_slice(unit), split_k - 1) * k_iters
                        unit_step[0] = s * k_iters
                        for r in T.unroll(regs):
                            acc[r] = 0.0
                        for ki in T.serial(k_iters):
                            step = unit_step[0] + ki
                            slot = step % num_stages
                            T.barrier_wait(ab_full[slot], (step % (2 * num_stages)) // num_stages)
                            # The step's four k32 WGMMAs into a fresh partial, left in flight:
                            # a fence before the wait makes ptxas serialize them (C7514).
                            with T.sblock("wgmma"):
                                T.reads()
                                T.writes()
                                # Descriptors rebuilt per step, not carried across steps.
                                T.sblock_attr({"lexical_alloc_scope": 1})
                                desc_b = T.alloc_wgmma_desc()
                                desc_a = T.alloc_wgmma_desc()
                                T.initialize_wgmma_descriptor(
                                    desc_b, T.access_ptr(b_smem[slot, 0, 0], "r"), 1, 1, 64
                                )
                                T.initialize_wgmma_descriptor(
                                    desc_a, T.access_ptr(a_smem[slot, 0, 0], "r"), 1, 1, 64
                                )
                                T.warpgroup_fence_operand(part, num_regs=regs)
                                T.warpgroup_arrive()
                                for kk in T.unroll(block_k // 32):
                                    T.ptx_wgmma_ss(
                                        "float32",
                                        f"m64n{mpad}k32",
                                        True,
                                        True,
                                        "e4m3",
                                        "e4m3",
                                        "fp32",
                                        desc_b.data,
                                        kk * 2,
                                        desc_a.data,
                                        kk * 2,
                                        part.data,
                                        0,
                                        T.Select(kk > 0, 1, 0),
                                        1,
                                        1,
                                    )
                                T.warpgroup_commit_batch()
                            if block_scaled:
                                # Read the step's scales while its WGMMAs run.
                                for r in T.unroll(regs):
                                    step_scale[r] = (
                                        sa_smem[k_base + ki, r // 4 * 8 + col0 + r % 2]
                                        * sb_smem[s, ki]
                                    )
                            # The step's partial joins the float32 sum once its WGMMAs retire:
                            # an FP8 WGMMA accumulates below float32 precision, so no sum runs
                            # past one K step in it.
                            T.wait_wgmma(0)
                            T.warpgroup_fence_operand(part, num_regs=regs)
                            T.barrier_arrive(ab_empty[slot])
                            for r in T.unroll(regs):
                                if block_scaled:
                                    acc[r] += part[r] * step_scale[r]
                                else:
                                    acc[r] += part[r]
                        if not block_scaled:
                            for r in T.unroll(regs):
                                # Per-tensor scales multiply each finished sum, a slice's included.
                                acc[r] = acc[r] * tensor_scale[0]
                        if pair:
                            pair_sum(acc, landing, received, bx % 2, tx)
                        if not pair or bx % 2 == 0:
                            for r in T.unroll(regs):
                                c_smem[r // 4 * 8 + col0 + r % 2, row0 + r % 4 // 2 * 8] = T.cast(
                                    acc[r], c_dtype
                                )
                            if tma_epilogue:
                                T.fence_proxy_async()
                                T.sync_threads(barrier_id=4, arrive_count=128)
                                if unit < units:
                                    T.copy(c_smem, c[0, n_start])
                            else:
                                T.sync_threads(barrier_id=4, arrive_count=128)
                                for i in T.serial(T.ceildiv(mpad * rows, 128)):
                                    idx = i * 128 + tx
                                    mi = idx // rows
                                    j = idx % rows
                                    if unit < units and mi < m and n_start + j < n:
                                        if split_k <= 2:
                                            c[mi, n_start + j] = c_smem[mi, j]
                                        else:
                                            c[unit_slice(unit), mi, n_start + j] = c_smem[mi, j]
                            # The next unit's tile reuses c_smem.
                            T.sync_threads(barrier_id=4, arrive_count=128)
                else:
                    # The fewest registers setmaxnreg allows: the producer holds counters only.
                    T.dec_max_nreg(24)
                    for s in T.serial(per_cta):
                        unit = bx + s * ctas
                        n_start = unit_block(unit) * rows
                        k_base = unit_slice(unit) * k_iters
                        unit_step[0] = s * k_iters
                        for ki in T.serial(k_iters):
                            step = unit_step[0] + ki
                            slot = step % num_stages
                            k_start = (k_base + ki) * block_k
                            T.barrier_wait(
                                ab_empty[slot], ((step % (2 * num_stages)) // num_stages) ^ 1
                            )
                            if unit < units:
                                # Each unit reads its rows of b once.
                                T.tma_copy(
                                    b[n_start : n_start + rows, k_start : k_start + block_k],
                                    b_smem[slot, :, :],
                                    barrier=ab_full[slot],
                                    eviction_policy="evict_first",
                                )
                                T.tma_copy(
                                    a[0:mpad, k_start : k_start + block_k],
                                    a_smem[slot, :, :],
                                    barrier=ab_full[slot],
                                )
                            T.barrier_arrive(ab_full[slot])

        return _gemm_fp8_stream_main

    return _gemm_fp8_stream_func


@target_cache(maxsize=8)
@tilelang.jit(out_idx=[4])
def _short_block_scaled_gemm(n, out_dtype):
    """Overlap four K panels with one consumer warpgroup per output tile."""
    columns, threads = 64, 128

    @T.prim_func
    def kernel(
        a: T.Tensor((8, 512), "float8_e4m3fn"),
        b: T.Tensor((n, 512), "float8_e4m3fn"),
        a_scale: T.Tensor((8, 4), "float32"),
        b_scale: T.Tensor((n // 128, 4), "float32"),
        output: T.Tensor((8, n), out_dtype),
    ):
        with T.Kernel(n // columns, threads=threads) as bx:
            a0 = T.alloc_shared((8, 128), "float8_e4m3fn")
            b0 = T.alloc_shared((columns, 128), "float8_e4m3fn")
            a1 = T.alloc_shared((8, 128), "float8_e4m3fn")
            b1 = T.alloc_shared((columns, 128), "float8_e4m3fn")
            a2 = T.alloc_shared((8, 128), "float8_e4m3fn")
            b2 = T.alloc_shared((columns, 128), "float8_e4m3fn")
            a3 = T.alloc_shared((8, 128), "float8_e4m3fn")
            b3 = T.alloc_shared((columns, 128), "float8_e4m3fn")
            dot0 = T.alloc_fragment((columns, 8), "float32")
            dot1 = T.alloc_fragment((columns, 8), "float32")
            dot2 = T.alloc_fragment((columns, 8), "float32")
            dot3 = T.alloc_fragment((columns, 8), "float32")
            T.async_copy(a[0:8, 0:128], a0)
            T.async_copy(b[bx * columns, 0], b0)
            T.async_copy(a[0:8, 128:256], a1)
            T.async_copy(b[bx * columns, 128], b1)
            T.async_copy(a[0:8, 256:384], a2)
            T.async_copy(b[bx * columns, 256], b2)
            T.async_copy(a[0:8, 384:512], a3)
            T.async_copy(b[bx * columns, 384], b3)
            T.ptx_wait_group(6)
            T.sync_threads()
            T.wgmma_gemm(b0, a0, dot0, transpose_B=True, clear_accum=True)
            T.ptx_wait_group(4)
            T.sync_threads()
            T.wgmma_gemm(b1, a1, dot1, transpose_B=True, clear_accum=True)
            T.ptx_wait_group(2)
            T.sync_threads()
            T.wgmma_gemm(b2, a2, dot2, transpose_B=True, clear_accum=True)
            T.ptx_wait_group(0)
            T.sync_threads()
            T.wgmma_gemm(b3, a3, dot3, transpose_B=True, clear_accum=True)
            T.wait_wgmma(0)
            # The 128-row scale block of this tile's 64 weight rows.
            block = bx * columns // 128
            for col, row in T.Parallel(columns, 8):
                output[row, bx * columns + col] = (
                    dot0[col, row] * (a_scale[row, 0] * b_scale[block, 0])
                    + dot1[col, row] * (a_scale[row, 1] * b_scale[block, 1])
                    + dot2[col, row] * (a_scale[row, 2] * b_scale[block, 2])
                    + dot3[col, row] * (a_scale[row, 3] * b_scale[block, 3])
                )

    return kernel


class GEMMFP8SwapABKernel(FP8NoBiasMixin, Kernel, GEMMFP8FwdInterface):
    """FP8 NT GEMM for ``m <= 16``, per-tensor or 1D2D scales, computed as ``(b @ a^T)^T``.

    Args:
        m: Rows of the first call's ``a``, at most sixteen; the entry serves every M of the
            same :func:`stream_width`, but for the short-panel program's one shape.
        n: Rows of ``b``, columns of the output.
        k: Contraction dim.
        dtype: Operand dtype; ``torch.float8_e4m3fn``.
        out_dtype: ``torch.bfloat16`` or ``torch.float16``.
        device_index: The device the kernel is built for.
        block_scaled: Whether the scales form the 1D2D block128 grid rather than two scalars.
        pdl: Whether the stream lets the next kernel launch early and waits for the one
            before it. A K-split pair waits, and TileLang launches its cluster as a
            dependent launch, at either value; a split-K reduce launch and the short-panel
            program never do either.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"gemm_fp8_tensor_scale"})

    @classmethod
    def refusal(cls, call: GEMMFP8Call) -> str | None:
        per_tensor = call.scale_a_shape == (1, 1) and call.scale_b_shape == (1, 1)
        if not per_tensor and cls.block_scale_grid(call) != "1d2d":
            return "requires one scale per tensor, or 1x128 scales of a with 128x128 of b"
        # Two WGMMA N steps of 8: the widest a's rows run as the transposed tile's columns.
        max_m = 16
        if call.m > max_m:
            return f"m={call.m} exceeds the {max_m} rows one transposed tile holds"
        if call.dtype != torch.float8_e4m3fn:
            return f"requires float8_e4m3fn operands, got {call.dtype}"
        if call.out_dtype not in (torch.bfloat16, torch.float16):
            return f"writes bfloat16 or float16, not {call.out_dtype}"
        if call.has_bias:
            return "does not serve a bias"
        if call.k == 0 or call.k % 16:
            return f"k={call.k} is not a positive multiple of 16 (TMA's 16-byte unit in fp8)"
        # Whether a ring fits doesn't depend on its depth, so no bandwidth is needed here.
        if _stream_config(call.m, call.n, call.k, call.sm_count, not per_tensor, 0.0) is None:
            return (
                f"the scales staged for k={call.k} over n={call.n} leave shared memory no room "
                "for the TMA ring"
            )
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMFP8Call) -> Entry:
        index = call.device_index
        # Two (1, 1) scales are one scale per tensor under either grid.
        block_scaled = (call.scale_a_shape, call.scale_b_shape) != ((1, 1), (1, 1))
        short = cls._short_panels(call.m, call.n, call.k, call.out_dtype, block_scaled)
        identity = (
            stream_width(call.m)[0],
            short,
            call.n,
            call.k,
            call.dtype,
            call.out_dtype,
            block_scaled,
            index,
            call.pdl,
        )
        return identity, lambda: cls(
            call.m,
            call.n,
            call.k,
            call.dtype,
            call.out_dtype,
            block_scaled=block_scaled,
            device_index=index,
            pdl=call.pdl,
        )

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        out_dtype: torch.dtype,
        device_index: int | None = None,
        *,
        block_scaled: bool,
        pdl: bool = False,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m = m
        self.mpad = stream_width(m)[0]
        self.n = n
        self.k = k
        self.dtype = dtype
        self.out_dtype = out_dtype
        self.block_scaled = block_scaled
        self.pdl = pdl
        self.sm_count = self.build_target.sm_count
        self.hbm_rate = self.build_target.hbm_rate
        self.init_config()

    @property
    def default_config(self) -> dict:
        return _stream_config(
            self.m, self.n, self.k, self.sm_count, self.block_scaled, self.hbm_rate
        )

    @property
    def autotune_configs(self) -> list[dict]:
        """The default, in-flight and deepest rings; without a GPU profile, where all three
        are the deepest, also 8 and 16 stages where the deepest ring holds them."""
        configs = [
            _stream_config(
                self.m, self.n, self.k, self.sm_count, self.block_scaled, self.hbm_rate, ring=ring
            )
            for ring in ("default", "in_flight", "deepest")
        ]
        rings = {config["num_stages"] for config in configs}
        if not self.hbm_rate:
            # The depths a block-scaled stream runs at or near its fastest on, calibrated on
            # SM90, which the default ring rounds to.
            deepest = configs[2]["num_stages"]
            rings |= {stages for stages in (8, 16) if stages <= deepest}
        rings = sorted(rings)
        return [{"num_stages": stages, "ctas": configs[0]["ctas"]} for stages in rings]

    def _tuned_config(self, tuned: dict) -> dict:
        # Tuning sweeps the mainloop's ring; the K split stays the default's.
        return {**self.default_config, **tuned}

    @staticmethod
    def _short_panels(m: int, n: int, k: int, out_dtype: torch.dtype, block_scaled: bool) -> bool:
        """Whether the short-panel program, built for this one shape, serves the call."""
        return block_scaled and out_dtype == torch.bfloat16 and (m, n, k) == (8, 4096, 512)

    def _uses_short_panels(self) -> bool:
        return self._short_panels(self.m, self.n, self.k, self.out_dtype, self.block_scaled)

    @property
    def autotune_supply_prog(self) -> Callable:
        """Supply a full tile of rows, so tuning measures the same call whichever M came first."""
        return dynamic_extent_supply(self.mpad)

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        # The short program has a fixed consumer warpgroup and no streaming ring.
        if not self._uses_short_panels():
            super().autotune(warmup=warmup, rep=rep)

    def _compile(self, cfg: dict) -> Callable:
        """The stream program, with its split-K reduce where ``cfg`` splits K past a pair. A
        reduce CTA takes 256 elements, one for each of its threads: at most sixteen rows are few
        elements, so spreading them over more CTAs is faster than giving a thread several."""
        if self._uses_short_panels():
            return _short_block_scaled_gemm(self.n, self.dtype_to_str(self.out_dtype))
        split_k = cfg["split_k"]
        out_dtype = self.dtype_to_str(self.out_dtype)
        kernel = _gemm_fp8_stream_kernel(
            self.mpad, self.n, self.k, out_dtype, self.block_scaled, split_k, self.pdl
        )
        mainloop = kernel(cfg["num_stages"], cfg["ctas"])
        # Set after the build succeeds, so tuning never reads one that failed.
        self.kernel = kernel
        if self._tune_target is None:
            self._tune_target = (kernel, cfg)
        if split_k <= 2:
            return mainloop
        mainloop = CompiledProgram(mainloop)
        reduce = splitk_reduce_kernel(split_k, None, self.n, out_dtype)(elems_per_cta=256)
        reduce = CompiledProgram(reduce)
        n, dtype = self.n, self.out_dtype

        def split(a, b, scale_a, scale_b):
            # Allocated before the mainloop, so no allocation sits between the two launches.
            c = torch.empty((a.shape[0], n), dtype=dtype, device=a.device)
            slices = mainloop(a, b, scale_a, scale_b)
            reduce(slices, c)
            return c

        return split
