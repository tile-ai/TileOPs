"""Block-scaled FP8 grouped GEMM on SM90, with TMA loads and WGMMA accumulation.

Supports masked slabs and contiguous expert rows. A scales cover 1x128 blocks;
B scales cover 128x128 blocks. Accumulation is float32 and output is bfloat16.
"""

import dataclasses
import itertools
import math
from collections.abc import Callable, Mapping
from typing import ClassVar

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm
from tilelang.transform import PassConfigKey

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    QUANT_SCALE_BLOCK,
    TMA_DTYPE_BFLOAT16,
    TMA_DTYPE_UINT8,
    TMA_L2_PROMOTION_128B,
    TMA_L2_PROMOTION_256B,
    TMA_SWIZZLE_64B,
    TMA_SWIZZLE_128B,
    TMA_SWIZZLE_NONE,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.elementwise.activations import silu_and_mul
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import (
    MGroupedGateUpFP8Call,
    MGroupedGateUpFP8FwdInterface,
    MGroupedGEMMFP8Call,
    MGroupedGEMMFP8FwdInterface,
)
from tileops._kernels.moe.grouped_tasks import (
    CURSOR,
    GroupedGEMMConfigMixin,
    task_walk,
    warp_uniform,
)
from tileops._kernels.quantization.fp8_quant import fp8_group_recip, fp8_group_scale

__all__ = [
    "MoEGroupedGEMMFP8Kernel",
    "MoEGroupedGateUpFP8Kernel",
    "fp8_tuning_operands",
    "promote_fp8",
    "stage_bf16",
]


def _b_scale_sub_blocks(block_n: int) -> int:
    """Number of column sub-blocks aligned to the 128-column scale grid."""
    return block_n // math.gcd(QUANT_SCALE_BLOCK, block_n)


@T.macro
def promote_fp8(partial, final, scale_row0, scale_row1, scale_b, block_n: int, offset: int = 0):
    """``final += partial * scale_a * scale_b`` over a warp-group's 64 x ``block_n`` accumulator,
    the two scales multiplied first, as DeepGEMM's promotion does, so the two agree bit for bit.

    ``scale_row0`` and ``scale_row1`` are the A scales of the thread's two rows. The columns run
    in ``len(scale_b)`` sub-blocks of equal width, each under one ``scale_b`` value. ``final``'s
    registers start at ``offset``.
    """
    fragments = block_n // 8 // len(scale_b)
    for j, scale in enumerate(scale_b):
        scale0 = scale_row0 * scale
        scale1 = scale_row1 * scale
        for f in T.unroll(fragments):
            fragment = j * fragments + f
            for v in T.unroll(2):
                final[offset + 4 * fragment + v] += scale0 * partial[4 * fragment + v]
                final[offset + 4 * fragment + 2 + v] += scale1 * partial[4 * fragment + 2 + v]


@T.macro
def stage_bf16(acc, shared_c, m_offset, block_m: int, block_n: int):
    """A warp-group's 64 x ``block_n`` fp32 accumulator in bfloat16 into rows ``m_offset ..``
    of ``shared_c``, the staging tile a TMA store reads: boxes of ``block_m`` rows of W columns,
    W = 64 under the 128B swizzle when ``block_n * 2`` is a multiple of 128, else 32 under the
    64B swizzle; one stmatrix.x2 per 8 columns."""
    swizzle_bytes = 128 if block_n * 2 % 128 == 0 else 64
    box_chunks = swizzle_bytes // 16
    pack = tvm.ir.Op.get("tl.pack_b16")
    packed = T.alloc_local((4,), "bfloat16")
    # Read through a shuffle so the addresses derived from it are formed at each task's staging.
    tx = T.shfl_sync(T.get_thread_binding(), T.get_thread_binding() % 32)
    row = m_offset + tx // 32 % 4 * 16 + tx % 16
    for i in T.unroll(block_n // 8):
        for v in T.vectorized(4):
            packed[v] = T.cast(acc[4 * i + v], "bfloat16")
        # 16-byte chunk i of the row, at chunk c of byte line l of its box stored at
        # c ^ (l % box_chunks).
        box_byte = row * swizzle_bytes + i % box_chunks * 16
        line = box_byte // 128
        T.call_extern(  # lint: extern-target allow: tl.ptx_stmatrix adds a barrier per store
            "handle",
            "tl::ptx_stmatrix_x2",
            T.handle_add_byte_offset(
                shared_c.data,
                i // box_chunks * block_m * swizzle_bytes
                + line * 128
                + (box_byte % 128 // 16 ^ line % box_chunks) * 16,
            ),
            T.call_intrin("uint32", pack, packed[0], packed[1]),
            T.call_intrin("uint32", pack, packed[2], packed[3]),
        )


@T.macro
def stage_swiglu_fp8(
    final, shared_q, q_scale, m_start, valid_rows, group, limit: float, eps: float
):
    """A warp-group's 64 x 128 gate and up accumulators of one quantization group, each rounded
    to bfloat16, through the clamped SwiGLU, rounded to bfloat16 again, as SiLUAndMulFwdOp
    gives them, then quantized as FP8QuantPerTokenGroupFwdOp quantizes a 128-column group.

    ``final`` holds the gate half's 64 registers, then the up half's, each laid out as a 64 x
    128 WGMMA accumulator; the gate half is overwritten. The codes go to ``shared_q``, row
    ``r``'s 16-byte chunk ``c`` at chunk ``c ^ (r % 8)``, the 128B swizzle the TMA store reads;
    each row's scale goes to ``q_scale[m_start + row, group]`` for the rows below
    ``valid_rows``. A row's 128 columns lie in the four lanes of a quad.
    """
    half = QUANT_SCALE_BLOCK // 2
    amax = T.alloc_local((2,), "float32")
    recip = T.alloc_local((2,), "float32")
    for r in T.unroll(2):
        amax[r] = T.float32(0)
    # Two adjacent columns of one row a step: TileLang lowers each vectorized cast to one
    # cvt.rn.bf16x2.f32, so a pair's gate, up and result take one conversion each.
    gate2 = T.alloc_local((2,), "bfloat16")
    up2 = T.alloc_local((2,), "bfloat16")
    act = T.alloc_local((2,), "float32")
    act2 = T.alloc_local((2,), "bfloat16")
    for p in T.unroll(half // 2):
        for v in T.vectorized(2):
            gate2[v] = T.cast(final[2 * p + v], "bfloat16")
        for v in T.vectorized(2):
            up2[v] = T.cast(final[half + 2 * p + v], "bfloat16")
        for v in T.unroll(2):
            act[v] = silu_and_mul(gate2[v], up2[v], "bfloat16", limit)
        for v in T.vectorized(2):
            act2[v] = T.cast(act[v], "bfloat16")
        for v in T.unroll(2):
            final[2 * p + v] = T.cast(act2[v], "float32")
            # Register i holds row i % 4 // 2.
            amax[(2 * p + v) % 4 // 2] = T.max(amax[(2 * p + v) % 4 // 2], T.abs(final[2 * p + v]))
    for r in T.unroll(2):
        amax[r] = T.max(amax[r], T.shfl_xor(amax[r], 1))
        amax[r] = T.max(amax[r], T.shfl_xor(amax[r], 2))
        amax[r] = T.max(amax[r], eps)
        recip[r] = fp8_group_recip(amax[r])
    # Read through a shuffle so the addresses derived from it are formed at each task's
    # staging, not held across the K loop.
    tx = T.shfl_sync(T.get_thread_binding(), T.get_thread_binding() % 32)
    lane = tx % 4
    for r in T.unroll(2):
        row = tx // 32 * 16 + tx % 32 // 4 + r * 8
        if T.And(lane == 0, row < valid_rows):
            q_scale[m_start + row, group] = fp8_group_scale(amax[r])
        for f in T.unroll(QUANT_SCALE_BLOCK // 8):
            # Columns 8f + 2 lane, 16-byte chunk f // 2, swizzled by the row's line.
            byte = row * QUANT_SCALE_BLOCK + (f // 2 ^ row % 8) * 16 + f % 2 * 8 + lane * 2
            for v in T.vectorized(2):
                shared_q[byte + v] = T.cast(final[4 * f + 2 * r + v] * recip[r], "float8_e4m3fn")


def fp8_tuning_operands(call: MGroupedGEMMFP8Call, scale_k: int, rows: tuple, device) -> list:
    """Random ``a``, ``a_scale``, ``b`` and ``b_scale`` of *call* for rows of shape ``rows``,
    to tune on."""
    fp8 = torch.float8_e4m3fn
    return [
        torch.randn(*rows, call.k, device=device).to(fp8),
        torch.rand(*rows, scale_k, device=device) + 0.5,
        torch.randn(call.num_groups, call.n, call.k, device=device).to(fp8),
        torch.rand(call.num_groups, call.n // QUANT_SCALE_BLOCK, scale_k, device=device) + 0.5,
    ]


def _fp8_operand_refusal(kernel_class, call: MGroupedGEMMFP8Call) -> str | None:
    """Why *kernel_class*, ``MoEGroupedGEMMFP8Kernel`` or ``MoEGroupedGateUpFP8Kernel``,
    cannot read *call*'s operands, or ``None``: the FP8 dtype, the aligned runs' tiling and
    the ``a_scale`` and ``b_scale`` grids. Each kernel's ``refusal`` runs it after its own
    extent checks, then ends with ``super().refusal(call)``."""
    if call.ab_dtype is not torch.float8_e4m3fn:
        return f"serves float8_e4m3fn operands, got {call.ab_dtype}"
    reason = kernel_class._alignment_refusal(call)
    if reason is not None:
        return reason
    scale_k = call.k // QUANT_SCALE_BLOCK
    rows = (call.m,) if call.kind == "contiguous" else (call.num_groups, call.max_m)
    a_scale = (*rows, scale_k)
    b_scale = (call.num_groups, call.n // QUANT_SCALE_BLOCK, scale_k)
    if tuple(call.a_scale_shape) != a_scale or tuple(call.b_scale_shape) != b_scale:
        return (
            f"reads a_scale {a_scale} and b_scale {b_scale}, got "
            f"{tuple(call.a_scale_shape)} and {tuple(call.b_scale_shape)}"
        )
    return None


# K steps whose A scales one TMA box carries: 16 bytes of a scale row, TMA's narrowest box.
_A_SCALE_GROUP = 4


def _a_scale_buffers(num_stages: int) -> int:
    """The A-scale box buffers a ring of ``num_stages`` stages needs.

    A box is read into registers before its first step's stage is released, and the producer
    runs at most ``num_stages`` K steps ahead.
    """
    return -(-num_stages // _A_SCALE_GROUP)


def _tma_a_scales(
    block_m: int, num_stages: int, stage_scales: int, scale_k: int, gate_up: bool = False
) -> bool:
    """Whether the A scales of unstaged steps arrive in boxes TMA loads.

    Only 128-row tiles take boxes: without them, their math warp-groups load scales from global
    memory before every promotion. TMA needs a scale row of whole 16-byte boxes. Box buffers are
    numbered per task, so the ring must be static, which the gate/up projection's is not.
    """
    return (
        not stage_scales
        and not gate_up
        and block_m == 128
        and scale_k % _A_SCALE_GROUP == 0
        and scale_k % num_stages == 0
    )


def _smem_bytes(
    block_m: int,
    block_n: int,
    num_stages: int,
    stage_scales: int,
    scale_k: int,
    gate_up: bool = False,
) -> int:
    """Bytes for the A/B ring, output tile, scales and barriers: a BF16 tile, or under
    ``gate_up`` the FP8 codes of one 128-column group, whose B tile is a gate and an up half,
    each under one B scale."""
    ring = num_stages * (block_m + block_n) * QUANT_SCALE_BLOCK
    sub_blocks = 2 if gate_up else _b_scale_sub_blocks(block_n)
    scales = sub_blocks + (block_m if stage_scales else 0)
    boxes = 0
    if _tma_a_scales(block_m, num_stages, stage_scales, scale_k, gate_up):
        boxes = _a_scale_buffers(num_stages) * block_m * _A_SCALE_GROUP * 4
    out_tile = block_m * QUANT_SCALE_BLOCK if gate_up else block_m * block_n * 2
    return ring + out_tile + num_stages * (4 * scales + 16) + boxes


@target_cache(maxsize=32)
def _moe_grouped_gemm_fp8_kernel(
    num_groups: int,
    n: int,
    k: int,
    max_m: int | None,
    sm_count: int,
    smem_limit: int,
    packing: str | None,
    metadata_kind: str | None,
    alignment: int,
    gate_up: tuple[float, float] | None = None,
) -> Callable:
    """Build a persistent FP8 grouped GEMM for the given layout.

    Tight per-row ids must be sorted. Aligned tiles require ``block_m`` to divide
    the alignment; id ``num_groups`` denotes trailing padding. Tight tail stores
    must preserve the next expert's rows. N tails and all output stores are bounded.

    ``gate_up``, a SwiGLU clamp limit and a quantization floor, builds the gate/up projection
    of contiguous rows instead: B's ``n`` rows are the gate rows then the up rows, a task's
    ``block_n`` B rows are the 128 gate rows and the 128 up rows of one 128-column group of
    the ``n / 2`` outputs, and the tile is stored as that group's FP8 codes and scales
    (``stage_swiglu_fp8``).
    """
    cur_g = CURSOR.g
    accum_dtype = "float"
    ab_dtype = "float8_e4m3fn"
    cd_dtype = "bfloat16"
    block_k = QUANT_SCALE_BLOCK
    scale_k = k // block_k
    contiguous = packing is not None
    tight = packing == "tight"
    fused = gate_up is not None
    # The outputs' columns: n, or under gate_up the n / 2 SwiGLU columns.
    out_n = n // 2 if fused else n
    headers = ["moe_grouped_gemm_fp8_helper.h"]
    # Bound on both paths: the autotuner serializes the kernel closure's cells.
    limit, quant_eps = gate_up if fused else (0.0, 0.0)
    if fused:
        assert contiguous, "the gate/up projection serves contiguous rows"
        headers.append("approx_math.h")

    # Bounds are checked only where written here: each global load is in bounds by a clamped
    # index or by the walk's task bound. TileLang's own check guards each clamped A-scale load
    # with m >= 1, which nvcc keeps on every K step.
    @tilelang.jit(
        pass_configs={
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "--use_fast_math",
            *csrc_include(*headers),
        ],
    )
    def _moe_grouped_gemm_fp8_func(
        block_m: int, block_n: int, num_stages: int, num_sms: int, stage_scales: int
    ) -> Callable:
        kernel_class = MoEGroupedGateUpFP8Kernel if fused else MoEGroupedGEMMFP8Kernel
        kernel_class._checked_config(
            (block_m, block_n, num_stages, num_sms, stage_scales),
            sm_count=sm_count,
            smem_limit=smem_limit,
            alignment=alignment if contiguous and not tight else 0,
            scale_k=scale_k,
        )
        # A gate/up task's columns are one quantization group of the outputs.
        tasks = task_walk(
            num_groups=num_groups,
            block_m=block_m,
            block_n=QUANT_SCALE_BLOCK if fused else block_n,
            n=out_n,
            num_sms=num_sms,
            max_m=max_m,
            packing=packing,
            metadata_kind=metadata_kind,
            alignment=alignment,
        )
        m, rows_shape, max_waves = tasks.m, tasks.rows_shape, tasks.max_waves
        row_tiles_descriptor, rows_index = tasks.row_tiles_descriptor, tasks.rows_index
        walk, tile_of, recover = tasks.walk, tasks.tile_of, tasks.recover
        # A tile's columns run in sub-blocks of sub_block_n, each inside one b scale row: under
        # gate_up the gate half and the up half.
        sub_blocks = 2 if fused else _b_scale_sub_blocks(block_n)
        sub_block_n = block_n // sub_blocks
        last_scale_b_row = n // QUANT_SCALE_BLOCK - 1
        # The columns of one WGMMA chain: a gate/up tile runs one a half, each through the one
        # partial accumulator, as 64 registers more of each would not fit beside the 128 of
        # both halves' accumulators.
        wgmma_n = sub_block_n if fused else block_n
        # The previous task's TMA store must have read shared_c before the next is staged.
        multi_wave = contiguous or max_waves > 1
        # A masked grid of every SM, the default where no smaller grid divides the slab tiles
        # at as few waves (``_balanced_sms``), balances the tasks the counts give at run time.
        balances = not contiguous and num_sms == sm_count
        math_threads = block_m // WGMMA_ROWS * WARPGROUP_THREADS
        math_warps = math_threads // 32
        fragment_regs = WGMMA_ROWS * wgmma_n // WARPGROUP_THREADS
        # Named barriers of the math threads: shared_c free to restage, and shared_c staged.
        reuse_barrier, staged_barrier = 13, 14
        tma_scales = _tma_a_scales(block_m, num_stages, stage_scales, scale_k, fused)
        a_scale_buffers = _a_scale_buffers(num_stages)
        boxes_per_task = scale_k // _A_SCALE_GROUP
        # Static rings have compile-time slots; other rings retain position across tasks.
        # Under gate_up the ring is indexed: the WGMMA descriptors of a constant-slot ring's
        # unrolled steps, two chains a step, outgrow the registers the accumulators leave.
        static_ring = scale_k % num_stages == 0 and not fused
        rings_per_task = scale_k // num_stages
        k_unroll = num_stages if static_ring else 1
        if tma_scales:
            # Unrolling whole boxes keeps each step's box column a compile-time constant.
            k_unroll = math.lcm(num_stages, _A_SCALE_GROUP)
        # The staged tile is boxes of 64 bfloat16 columns under a 128B swizzle, or 32 under
        # a 64B one when the row is no multiple of 128 bytes, one TMA store each.
        epilogue_swizzle_bytes = 128 if block_n * 2 % 128 == 0 else 64
        epilogue_swizzle = {64: TMA_SWIZZLE_64B, 128: TMA_SWIZZLE_128B}[epilogue_swizzle_bytes]
        epilogue_block_n = epilogue_swizzle_bytes // 2
        epilogue_store_count = block_n // epilogue_block_n
        # The staged tile's columns, its element type and bytes, and its TMA element type.
        out_tile_n, out_dtype, out_bytes, out_tma_dtype = block_n, cd_dtype, 2, TMA_DTYPE_BFLOAT16
        # A B tile's boxes, of b_box_rows rows each: the walk's block_n, the B descriptor's box.
        b_boxes, b_box_rows = 1, block_n
        if fused:
            # One box of the group's 128 code bytes a row, under the 128B swizzle.
            epilogue_block_n, epilogue_store_count = QUANT_SCALE_BLOCK, 1
            epilogue_swizzle = TMA_SWIZZLE_128B
            out_tile_n, out_dtype, out_bytes, out_tma_dtype = (
                QUANT_SCALE_BLOCK,
                ab_dtype,
                1,
                TMA_DTYPE_UINT8,
            )
            # One box a half of the tile: its gate rows, then its up rows.
            b_boxes, b_box_rows = sub_blocks, sub_block_n

        def b_scale_row(n_start, j):
            """The B scale row of column sub-block ``j`` of the tile at ``n_start``."""
            if fused:
                return (j * out_n + n_start) // QUANT_SCALE_BLOCK
            return T.min((n_start + j * sub_block_n) // QUANT_SCALE_BLOCK, last_scale_b_row)

        def a_scale_box(kk, ring_index):
            """The box buffer of K step ``kk``'s A scales.

            ``ring_index`` counts the tasks run, so a task's first box follows the previous
            task's last.
            """
            return (ring_index * boxes_per_task + kk // _A_SCALE_GROUP) % a_scale_buffers

        def ring_position(kk, ring_index):
            """Ring slot and barrier phase shared by producers and consumers."""
            if static_ring:
                return kk % num_stages, (ring_index * rings_per_task + kk // num_stages) & 1
            return ring_index % num_stages, (ring_index // num_stages) & 1

        @T.macro
        def body(A, A_scale, B, B_scale, layout, C, Q_scale):
            """The kernel, ``C`` the bfloat16 output, or under gate_up the codes and ``Q_scale``
            their scales."""
            with T.Kernel(num_sms, threads=math_threads + WARPGROUP_THREADS) as (pid,):
                a_shared = T.alloc_shared((num_stages, block_m, block_k), ab_dtype)
                b_shared = T.alloc_shared((num_stages, block_n, block_k), ab_dtype)
                # scope="shared": a shared.dyn store here makes TileLang fence it against the TMA
                # writes with a barrier one warp cannot complete.
                b_scale_shared = T.alloc_shared(
                    (num_stages, sub_blocks), accum_dtype, scope="shared"
                )
                if stage_scales:
                    a_scale_shared = T.alloc_shared(
                        (num_stages, block_m), accum_dtype, scope="shared"
                    )
                shared_c = T.alloc_shared((block_m * out_tile_n,), out_dtype)
                if tma_scales:
                    # Per box, _A_SCALE_GROUP K steps' A scales of each of the tile's rows.
                    a_scale_boxes = T.alloc_shared(
                        (a_scale_buffers, block_m, _A_SCALE_GROUP), accum_dtype
                    )
                    # The two accumulator rows' scales of a box, read at its first step.
                    box_scales = T.alloc_local((2 * _A_SCALE_GROUP,), accum_dtype)
                partial = T.alloc_local((fragment_regs,), accum_dtype)
                # Under gate_up, the gate half's registers, then the up half's.
                final = T.alloc_local((WGMMA_ROWS * block_n // WARPGROUP_THREADS,), accum_dtype)
                # This step's A scales (two rows), the next step's, and this step's B scales,
                # one per column sub-block.
                scales = T.alloc_local((4 + sub_blocks,), accum_dtype)
                T.annotate_layout(
                    {
                        a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                        b_shared: tilelang.layout.make_swizzled_layout(b_shared),
                    }
                )
                # Staged, a stage is full once its TMA bytes land and each producer lane's
                # cp.async copies of its scales do; otherwise once lane 0 has stored the B scales.
                full = T.alloc_barrier([32 if stage_scales else 1] * num_stages)
                empty = T.alloc_barrier([math_warps] * num_stages)
                # Each role's count of the tasks (static ring) or K steps (index ring) it has run.
                # Not the wave index: a skipped task advances no barrier.
                ring_index = T.alloc_var("int32", init=0)
                cursor = T.alloc_local((tasks.cursor_len,), "int32")
                tile = T.alloc_local((2,), "int32")
                for i in T.unroll(tasks.cursor_len):
                    cursor[i] = 0
                tx = T.get_thread_binding()
                if balances:
                    # The fewest CTAs that run the counts' tasks in as few waves as every SM
                    # does take them; the others, spread over the grid, take none.
                    grid = T.alloc_var("int32", init=num_sms)
                    # Each lane of a warp sums every 32nd slab's tiles.
                    tiles = T.alloc_var("int32", init=0)
                    for i in T.unroll(tilelang.cdiv(num_groups, 32)):
                        if i * 32 + tx % 32 < num_groups:
                            tiles = tiles + tasks.slab_tiles(layout[i * 32 + tx % 32])
                    running = T.warp_reduce_sum(tiles) * tilelang.cdiv(n, block_n)
                    if running > 0:
                        grid = T.ceildiv(running, T.ceildiv(running, num_sms))
                    idle = num_sms - grid
                    before = pid * idle // num_sms
                    worker = pid - before
                    if (pid + 1) * idle // num_sms > before:
                        cursor[cur_g] = num_groups
                else:
                    grid, worker = num_sms, T.meta_var(pid)
                if recover:
                    # Each expert's end: the first row whose id is past it, ids not decreasing.
                    ends = T.alloc_shared((num_groups,), "int32", scope="shared")
                    tasks.recover_ends(layout, ends, tx, math_threads + WARPGROUP_THREADS)
                # [m, N] or [E, max_m, N], so the store of a run's or slab's last rows is
                # clipped at its end.
                output_desc = row_tiles_descriptor(
                    out_tma_dtype,
                    C,
                    out_n,
                    out_n * out_bytes,
                    epilogue_block_n,
                    epilogue_swizzle,
                    TMA_L2_PROMOTION_128B,
                )
                # Explicit descriptors enable 256-byte L2 promotion.
                a_load_desc = row_tiles_descriptor(
                    TMA_DTYPE_UINT8, A, k, k, block_k, TMA_SWIZZLE_128B, TMA_L2_PROMOTION_256B
                )
                b_load_desc = tasks.expert_rows_descriptor(
                    TMA_DTYPE_UINT8,
                    B,
                    k,
                    k,
                    block_k,
                    TMA_SWIZZLE_128B,
                    TMA_L2_PROMOTION_256B,
                    rows=n,
                )

                if tma_scales:
                    # The scale rows as bytes, a box being 16 bytes of each of block_m rows.
                    a_scale_desc = row_tiles_descriptor(
                        TMA_DTYPE_UINT8,
                        A_scale,
                        scale_k * 4,
                        scale_k * 4,
                        _A_SCALE_GROUP * 4,
                        TMA_SWIZZLE_NONE,
                        TMA_L2_PROMOTION_128B,
                    )

                if tx >= math_threads:
                    T.dec_max_nreg(40)
                    producer_tx = tx - math_threads
                    producer_warp = warp_uniform(producer_tx // 32)
                    for wave in T.serial(max_waves):
                        task_id = grid * wave + worker
                        # Skipped tasks must advance neither role's barriers.
                        walk(ends if recover else layout, task_id, cursor)
                        # A guard read from a buffer is split by TileLang into one branch per
                        # statement of the task; a bound scalar keeps the task one branch.
                        produces = T.And(cursor[cur_g] < num_groups, producer_warp == 0)
                        if produces:
                            tile_of(task_id, cursor, tile)
                            g = T.meta_var(tasks.expert(cursor))
                            m_start = T.meta_var(tasks.first_row(cursor, tile))
                            n_start = T.meta_var(tasks.first_col(tile))
                            for kk in T.unroll(scale_k, unroll_factor=k_unroll):
                                slot, phase = ring_position(kk, ring_index)
                                T.barrier_wait(empty[slot], phase ^ 1)
                                if T.shuffle_elect(32):
                                    T.mbarrier_expect_tx(full[slot], block_m * block_k)
                                    T.tma_load(
                                        a_load_desc,
                                        full[slot],
                                        T.address_of(a_shared[slot, 0, 0]),
                                        kk * block_k,
                                        *tasks.row_coords(g, m_start),
                                        0,
                                    )
                                    if tma_scales and kk % _A_SCALE_GROUP == 0:
                                        # A box lands with its first step's stage.
                                        T.mbarrier_expect_tx(
                                            full[slot], block_m * _A_SCALE_GROUP * 4
                                        )
                                        box_address = T.address_of(
                                            a_scale_boxes[a_scale_box(kk, ring_index), 0, 0]
                                        )
                                        T.tma_load(
                                            a_scale_desc,
                                            full[slot],
                                            box_address,
                                            kk * 4,
                                            *tasks.row_coords(g, m_start),
                                            0,
                                        )
                                    T.mbarrier_expect_tx(full[slot], block_n * block_k)
                                    for j in T.unroll(b_boxes):
                                        T.tma_load(
                                            b_load_desc,
                                            full[slot],
                                            T.address_of(b_shared[slot, j * b_box_rows, 0]),
                                            kk * block_k,
                                            j * out_n + n_start,
                                            g,
                                            0,
                                        )
                                if stage_scales:
                                    # The full barrier requires both TMA completion and all 32 lanes' scale copies.
                                    for r in T.unroll(block_m // 32):
                                        row = r * 32 + producer_tx
                                        a_row = T.meta_var(tasks.clamp_row(m_start + row))
                                        T.ptx_cp_async(
                                            T.access_ptr(a_scale_shared[slot, row], "w", 1),
                                            T.access_ptr(
                                                A_scale[*rows_index(g, a_row), kk], "r", 1
                                            ),
                                            1,
                                        )
                                    if producer_tx < sub_blocks:
                                        b_row = T.meta_var(b_scale_row(n_start, producer_tx))
                                        T.ptx_cp_async(
                                            T.access_ptr(b_scale_shared[slot, producer_tx], "w", 1),
                                            T.access_ptr(B_scale[g, b_row, kk], "r", 1),
                                            1,
                                        )
                                    T.cp_async_barrier_noinc(full[slot])
                                else:
                                    # The full-barrier release covers the B-scale stores.
                                    if producer_tx == 0:
                                        for j in T.unroll(sub_blocks):
                                            b_scale_shared[slot, j] = B_scale[
                                                g, b_scale_row(n_start, j), kk
                                            ]
                                        T.barrier_arrive(full[slot])
                                if not static_ring:
                                    ring_index = ring_index + 1
                            if static_ring:
                                ring_index = ring_index + 1
                else:
                    T.inc_max_nreg(232)
                    math_wg_idx = warp_uniform(tx // WARPGROUP_THREADS)
                    math_wg_offset = math_wg_idx * WGMMA_ROWS
                    # The rings' first stages as WGMMA descriptor words, uniform across the warp;
                    # a stage is an offset added to each.
                    a_descriptor_low_word = T.call_extern(
                        "uint32",
                        "tileops::moe_fp8_wgmma_descriptor_low_word",
                        T.address_of(a_shared[0, math_wg_offset, 0]),
                    )
                    b_descriptor_low_word = T.call_extern(
                        "uint32",
                        "tileops::moe_fp8_wgmma_descriptor_low_word",
                        T.address_of(b_shared[0, 0, 0]),
                    )
                    # Lanes 4i..4i+3 of warp w hold accumulator rows w*16 + i and w*16 + i + 8.
                    # Read off ``tx``, which TileLang can bound, so the loads carry no guard.
                    acc_row0 = (tx // 32) * 16 + (tx % 32) // 4
                    for wave in T.serial(max_waves):
                        task_id = grid * wave + worker
                        walk(ends if recover else layout, task_id, cursor)
                        runs = cursor[cur_g] < num_groups
                        if runs:
                            tile_of(task_id, cursor, tile)
                            g = T.meta_var(tasks.expert(cursor))
                            m_start = T.meta_var(tasks.first_row(cursor, tile))
                            # The A-scale row indices of the thread's two accumulator rows.
                            row0 = T.meta_var(rows_index(g, tasks.clamp_row(m_start + acc_row0)))
                            row1 = T.meta_var(
                                rows_index(g, tasks.clamp_row(m_start + acc_row0 + 8))
                            )
                            T.clear(final)
                            if not stage_scales and not tma_scales:
                                scales[0] = A_scale[*row0, 0]
                                scales[1] = A_scale[*row1, 0]
                            for kk in T.unroll(scale_k, unroll_factor=k_unroll):
                                slot, phase = ring_position(kk, ring_index)
                                if not stage_scales and not tma_scales:
                                    next_kk = T.min(kk + 1, scale_k - 1)
                                    scales[2] = A_scale[*row0, next_kk]
                                    scales[3] = A_scale[*row1, next_kk]
                                T.barrier_wait(full[slot], phase)
                                if stage_scales:
                                    scales[0] = a_scale_shared[slot, acc_row0]
                                    scales[1] = a_scale_shared[slot, acc_row0 + 8]
                                elif tma_scales:
                                    column = kk % _A_SCALE_GROUP
                                    if column == 0:
                                        box_index = a_scale_box(kk, ring_index)
                                        for c in T.vectorized(_A_SCALE_GROUP):
                                            box_scales[c] = a_scale_boxes[box_index, acc_row0, c]
                                        for c in T.vectorized(_A_SCALE_GROUP):
                                            box_scales[_A_SCALE_GROUP + c] = a_scale_boxes[
                                                box_index, acc_row0 + 8, c
                                            ]
                                    scales[0] = box_scales[column]
                                    scales[1] = box_scales[_A_SCALE_GROUP + column]
                                for j in T.unroll(sub_blocks):
                                    scales[4 + j] = b_scale_shared[slot, j]
                                # In chains of wgmma_n columns through the one partial
                                # accumulator: under gate_up the gate half, then the up half.
                                chains = block_n // wgmma_n
                                chain_sub_blocks = wgmma_n // sub_block_n
                                for c in range(chains):
                                    T.call_extern(
                                        "handle",
                                        f"tileops::moe_fp8_wgmma_k128_step<{wgmma_n}>",
                                        partial.data,
                                        a_descriptor_low_word
                                        + T.uint32(slot * block_m * (block_k // 16)),
                                        b_descriptor_low_word
                                        + T.uint32(
                                            (slot * block_n + c * wgmma_n) * (block_k // 16)
                                        ),
                                    )
                                    T.wait_wgmma(0)
                                    if c == chains - 1 and tx % 32 == 0:
                                        T.barrier_arrive(empty[slot])
                                    promote_fp8(
                                        partial,
                                        final,
                                        scales[0],
                                        scales[1],
                                        [
                                            scales[4 + c * chain_sub_blocks + j]
                                            for j in range(chain_sub_blocks)
                                        ],
                                        wgmma_n,
                                        offset=c * fragment_regs,
                                    )
                                if not stage_scales and not tma_scales:
                                    scales[0] = scales[2]
                                    scales[1] = scales[3]
                                if not static_ring:
                                    ring_index = ring_index + 1
                            if static_ring:
                                ring_index = ring_index + 1
                            # Do not overwrite shared_c until its preceding TMA store has finished reading.
                            if multi_wave:
                                if tx < epilogue_store_count:
                                    T.tma_store_wait(0)
                                T.sync_threads(barrier_id=reuse_barrier, arrive_count=math_threads)
                            if fused:
                                stage_swiglu_fp8(
                                    final,
                                    shared_c,
                                    Q_scale,
                                    m_start,
                                    tasks.tile_rows(cursor, tile),
                                    tasks.first_col(tile) // QUANT_SCALE_BLOCK,
                                    limit,
                                    quant_eps,
                                )
                            else:
                                stage_bf16(final, shared_c, math_wg_offset, block_m, block_n)
                            T.fence_proxy_async()
                            T.sync_threads(barrier_id=staged_barrier, arrive_count=math_threads)
                            tasks.store_tile(
                                output_desc,
                                shared_c,
                                C,
                                cursor,
                                tile,
                                epilogue_block_n,
                                epilogue_store_count,
                                tx,
                                math_threads,
                                elem_bytes=out_bytes,
                            )
                    if tx < epilogue_store_count:
                        T.tma_store_wait(0)

        layout_shape = (m,) if metadata_kind == "per_row" else (num_groups,)
        if fused:

            @T.prim_func
            def _moe_grouped_gate_up_fp8_main(
                A: T.Tensor((*rows_shape, k), ab_dtype),
                A_scale: T.Tensor((*rows_shape, scale_k), "float32"),
                B: T.Tensor((num_groups, n, k), ab_dtype),
                B_scale: T.Tensor((num_groups, last_scale_b_row + 1, scale_k), "float32"),
                layout: T.Tensor(layout_shape, "int32"),
                Q: T.Tensor((*rows_shape, out_n), ab_dtype),
                Q_scale: T.Tensor((*rows_shape, out_n // QUANT_SCALE_BLOCK), "float32"),
            ) -> None:
                body(A, A_scale, B, B_scale, layout, Q, Q_scale)

            return _moe_grouped_gate_up_fp8_main

        @T.prim_func
        def _moe_grouped_gemm_fp8_main(
            A: T.Tensor((*rows_shape, k), ab_dtype),
            A_scale: T.Tensor((*rows_shape, scale_k), "float32"),
            B: T.Tensor((num_groups, n, k), ab_dtype),
            B_scale: T.Tensor((num_groups, last_scale_b_row + 1, scale_k), "float32"),
            layout: T.Tensor(layout_shape, "int32"),
            C: T.Tensor((*rows_shape, n), cd_dtype),
        ) -> None:
            body(A, A_scale, B, B_scale, layout, C, None)

        return _moe_grouped_gemm_fp8_main

    return _moe_grouped_gemm_fp8_func


class MoEGroupedGEMMFP8Kernel(GroupedGEMMConfigMixin, Kernel, MGroupedGEMMFP8FwdInterface):
    """Block-scaled FP8 grouped GEMM over masked expert slabs or contiguous expert rows, on SM90
    TMA and WGMMA.

    Rows of a slab past its valid count, inside a tile that holds a valid one, are computed and
    stored like the others; rows past ``max_m`` are not written. A count is clamped to
    ``[0, max_m]``. Contiguous rows past an aligned expert's end are its padding and are stored
    like the others; a tight expert's are the next expert's and are not stored. Under aligned
    packing ``block_m`` divides the alignment.

    A config is ``{block_m, block_n, num_stages, num_sms, stage_scales}``; ``stage_scales`` is 1
    where the producer copies each stage's scales into the ring and 0 where it does not. Every
    config, calibrated, default, autotuned or the caller's, passes ``config_refusal``.
    """

    supported_archs: list[int] = [90]

    _CONFIG_KEYS: ClassVar[tuple[str, ...]] = (
        "block_m",
        "block_n",
        "num_stages",
        "num_sms",
        "stage_scales",
    )
    # Tile heights: one or two 64-row math warp-groups.
    _BLOCK_M: ClassVar[tuple[int, ...]] = (64, 128)
    # Tile widths the kernel builds; 160 and 192, which 128 does not divide, span
    # two ``b`` scale rows, so their columns run in 32- and 64-wide sub-blocks.
    _BLOCK_N: ClassVar[tuple[int, ...]] = (64, 128, 160, 192)
    # Ring depths. A depth that divides the K steps runs the constant-slot ring.
    _NUM_STAGES: ClassVar[range] = range(3, 9)
    # Values of ``stage_scales`` the kernel builds.
    _STAGE_SCALES: ClassVar[tuple[int, ...]] = (0, 1)
    # Kept free below the device's opt-in shared-memory limit for allocator padding
    # ``_smem_bytes`` does not model; no legal config's footprint lies in it.
    _SMEM_HEADROOM: ClassVar[int] = 1024
    # Whether the kernel is the gate/up projection, whose epilogue ``config_refusal`` sizes
    # shared memory for; ``MoEGroupedGateUpFP8Kernel`` sets it.
    _GATE_UP: ClassVar[bool] = False
    # The tile width of the default config.
    _DEFAULT_BLOCK_N: ClassVar[int] = 128
    # Calibrated values of _CALIBRATED_KEYS keyed by (E, N, K, max_m); contiguous layouts use
    # max_m=None. Each takes the default rule's grid, ``_balanced_sms``.
    _CALIBRATED_KEYS: ClassVar[tuple[str, ...]] = (
        "block_m",
        "block_n",
        "num_stages",
        "stage_scales",
    )
    _CONFIGS: ClassVar[dict[str, dict[tuple[int, int, int, int | None], tuple[int, ...]]]] = {
        "h200": {
            (8, 4096, 7168, 128): (64, 128, 7, 1),
            (8, 7168, 2048, 128): (128, 160, 4, 1),
            (32, 4096, 7168, 64): (64, 192, 4, 0),
            (32, 7168, 2048, 64): (64, 160, 4, 1),
            (32, 7168, 2048, 256): (64, 160, 4, 1),
            (16, 3072, 4096, 64): (64, 192, 4, 1),
            (16, 3072, 4096, 256): (64, 192, 4, 1),
            (48, 4096, 7168, 64): (64, 192, 4, 0),
            (48, 7168, 2048, 64): (64, 160, 4, 1),
            (48, 4096, 7168, 256): (64, 192, 4, 0),
            (48, 7168, 2048, 256): (64, 192, 4, 0),
            (16, 1536, 2048, None): (128, 192, 4, 0),
            (32, 4096, 7168, None): (128, 128, 4, 0),
            (32, 7168, 2048, None): (128, 160, 4, 0),
            (288, 4096, 4096, None): (128, 192, 4, 0),
            (288, 4096, 2048, None): (128, 192, 4, 0),
        },
    }
    # Contiguous calls of at most this many rows an expert, on average, build an entry of their
    # own, calibrated in _FEW_ROWS_CONFIGS: most experts' runs then fit one 64-row tile, which
    # a 128-row tile would hold with at least as much padding as rows.
    _FEW_ROWS_PER_EXPERT: ClassVar[int] = 64
    # Calibrated values of _CALIBRATED_KEYS for those calls, keyed by (E, N, K); a shape
    # without one takes its _CONFIGS calibration.
    _FEW_ROWS_CONFIGS: ClassVar[dict[str, dict[tuple[int, int, int], tuple[int, ...]]]] = {
        "h200": {
            (288, 4096, 4096): (64, 192, 4, 0),
            (288, 4096, 2048): (64, 160, 6, 0),
        },
    }

    @classmethod
    def config_refusal(
        cls,
        config: Mapping[str, object],
        *,
        sm_count: int,
        smem_limit: int,
        scale_k: int,
        alignment: int = 0,
    ) -> str | None:
        """Why the builder cannot instantiate *config*, or ``None`` when it can.

        Args:
            config: A candidate config.
            sm_count: The device's SM count, which bounds ``num_sms``: the grid is persistent.
            smem_limit: The shared memory one block may take on the device.
            scale_k: The call's 128-wide K steps, which decide whether A-scale boxes take
                shared memory.
            alignment: An aligned layout's alignment, which ``block_m`` divides; 0 for any
                other layout.

        Returns:
            The first violated constraint, or ``None``.
        """
        reason = cls._common_refusal(config, sm_count=sm_count, alignment=alignment)
        if reason is not None:
            return reason
        block_m, block_n, stages, _, stage_scales = (config[key] for key in cls._CONFIG_KEYS)
        if stage_scales not in cls._STAGE_SCALES:
            allowed = " or ".join(map(str, cls._STAGE_SCALES))
            return f"stage_scales must be {allowed}, got {stage_scales}"
        smem = _smem_bytes(block_m, block_n, stages, stage_scales, scale_k, gate_up=cls._GATE_UP)
        return cls._smem_refusal(smem, smem_limit)

    @classmethod
    def few_rows(cls, call: MGroupedGEMMFP8Call) -> bool:
        """Whether *call* holds contiguous rows of at most ``_FEW_ROWS_PER_EXPERT`` an expert
        on average."""
        return call.kind == "contiguous" and call.m <= cls._FEW_ROWS_PER_EXPERT * call.num_groups

    @classmethod
    def entry_for(cls, call: MGroupedGEMMFP8Call) -> Entry:
        """One entry for the calls of every row count on one side of ``few_rows``, built from
        the first: the program takes the rows as a dynamic extent, and the first call's count
        sizes the tuning rows."""
        return (dataclasses.replace(call, m=0), cls.few_rows(call)), lambda: cls(call)

    @classmethod
    def refusal(cls, call: MGroupedGEMMFP8Call) -> str | None:
        """The extents, then the operands (``_fp8_operand_refusal``) the kernel instantiates."""
        if call.k % QUANT_SCALE_BLOCK or call.n % QUANT_SCALE_BLOCK:
            return f"needs K and N multiples of {QUANT_SCALE_BLOCK}, got K = {call.k}, N = {call.n}"
        return _fp8_operand_refusal(cls, call) or super().refusal(call)

    def __init__(self, call: MGroupedGEMMFP8Call) -> None:
        super().__init__(device_index=call.device_index)
        self._configure(call, (call.num_groups, call.n, call.k, call.max_m))

    def _configure(
        self,
        call: MGroupedGEMMFP8Call,
        calibration_key: tuple,
        gate_up: tuple[float, float] | None = None,
    ) -> None:
        """Set the call's device and layout facts, take the calibration of *calibration_key*
        (``_FEW_ROWS_CONFIGS``' of ``(E, N, K)`` first for a ``few_rows`` call) on the
        ``_balanced_sms`` grid unless ``config_refusal`` refuses it, build the kernel, with the
        SwiGLU and quantization epilogue of *gate_up*, and configure it.
        ``MoEGroupedGateUpFP8Kernel`` shares it."""
        self.call = call
        self.scale_k = call.k // QUANT_SCALE_BLOCK
        self.sm_count = self.build_target.sm_count
        self.smem_limit = self.build_target.smem_budget - self._SMEM_HEADROOM
        # Tight per-row metadata keeps every expert's recovered end in shared memory.
        if call.packing == "tight" and call.metadata_kind == "per_row":
            self.smem_limit -= 4 * call.num_groups
        self.alignment = call.alignment if call.packing == "aligned" else 0
        calibration = self.build_target.calibration
        calibrated = None
        if self.few_rows(call):
            calibrated = self._FEW_ROWS_CONFIGS.get(calibration, {}).get(
                (call.num_groups, call.n, call.k)
            )
        if calibrated is None:
            calibrated = self._CONFIGS.get(calibration, {}).get(calibration_key)
        if calibrated is not None:
            calibrated = dict(zip(self._CALIBRATED_KEYS, calibrated, strict=True))
            calibrated["num_sms"] = self._balanced_sms(calibrated["block_m"], calibrated["block_n"])
        # Calibrated configurations must satisfy this layout's resource and alignment limits.
        refused = calibrated is not None and self.config_refusal(
            calibrated,
            sm_count=self.sm_count,
            smem_limit=self.smem_limit,
            scale_k=self.scale_k,
            alignment=self.alignment,
        )
        self._calibrated = None if refused else calibrated
        self.kernel = _moe_grouped_gemm_fp8_kernel(
            call.num_groups,
            call.n,
            call.k,
            call.max_m,
            self.sm_count,
            self.smem_limit,
            call.packing,
            call.metadata_kind,
            call.alignment,
            gate_up,
        )
        self.init_config()

    def _balanced_sms(self, block_m: int, block_n: int) -> int:
        """The persistent grid: for masked slabs, the fewest SMs that run every slab tile in as
        few waves as every SM does, when they take one tile each in every wave; otherwise, and
        for contiguous layouts, every SM. The smaller grid is taken only when it divides the
        slab tiles exactly; every SM adds weight-load bandwidth.
        """
        grid = super()._balanced_sms(block_m, block_n)
        if self.call.kind == "contiguous" or self._slab_tiles(block_m, block_n) % grid == 0:
            return grid
        return self.sm_count

    def _footprint(self, block_m: int, block_n: int, stage_scales: int) -> Callable[[int], int]:
        """The shared memory of a ``block_m`` by ``block_n`` tile, by ring depth."""
        return lambda stages: _smem_bytes(
            block_m, block_n, stages, stage_scales, self.scale_k, gate_up=self._GATE_UP
        )

    @property
    def default_config(self) -> dict:
        if self._calibrated is not None:
            return dict(self._calibrated)
        # A slab of up to 128 rows fits one M tile, so each weight tile is read once. A wider
        # slab takes several M tiles at either height; with the valid counts unknown, 64-row
        # tiles waste less on a sparse slab. Contiguous rows take the taller tile where the
        # alignment allows it.
        if self.call.kind == "contiguous":
            block_m = 64 if self.alignment % 128 else 128
        else:
            block_m = 128 if 64 < self.call.max_m <= 128 else 64
        block_n = self._DEFAULT_BLOCK_N
        return {
            "block_m": block_m,
            "block_n": block_n,
            "num_stages": max(self._stages_for(self._footprint(block_m, block_n, 0))),
            "num_sms": self._balanced_sms(block_m, block_n),
            "stage_scales": 0,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        # A tile wider than N computes only columns it does not store.
        widths = [n for n in self._BLOCK_N if n <= self.call.n]
        heights = [m for m in self._BLOCK_M if self.alignment % m == 0]

        # Every SM, and the fewest SMs that keep the slab tiles' wave count, which the default
        # rule passes over when they do not divide the tiles exactly. Named, not super(), as
        # MoEGroupedGateUpFP8Kernel shares this.
        def fewest(block_m: int, block_n: int) -> int:
            return GroupedGEMMConfigMixin._balanced_sms(self, block_m, block_n)

        # Under gate_up every fitting ring depth: its ring is indexed at every depth and gains
        # nothing from one dividing the K steps.
        stages = self._fitting_stages if self._GATE_UP else self._stages_for
        configs = [
            {"block_m": m, "block_n": n, "num_stages": s, "num_sms": sms, "stage_scales": staged}
            for m, n, staged in itertools.product(heights, widths, self._STAGE_SCALES)
            for s in stages(self._footprint(m, n, staged))
            for sms in sorted({fewest(m, n), self.sm_count})
        ]
        return self._legal(configs)

    def _tuning_operands(self, rows: tuple, device) -> list:
        return fp8_tuning_operands(self.call, self.scale_k, rows, device)


class MoEGroupedGateUpFP8Kernel(GroupedGEMMConfigMixin, Kernel, MGroupedGateUpFP8FwdInterface):
    """``MoEGroupedGEMMFP8Kernel``'s gate/up projection of contiguous expert rows, its SwiGLU
    and FP8 quantization in the epilogue, on SM90 TMA and WGMMA.

    A task is ``block_m`` rows by one 128-column group of the outputs: its B tile is the
    group's 128 gate rows and 128 up rows (``block_n`` is 256), contracted in one 128-column
    WGMMA chain each, so that the gate and the up value of an output lie in one thread and a
    row's group in the four lanes of a quad. The accumulators round to bfloat16 as
    ``MoEGroupedGEMMFP8Kernel`` stores them and the codes equal SiLUAndMulFwdOp's then
    FP8QuantPerTokenGroupFwdOp's on them bit for bit. A tight run's rows past its end are the
    next run's and are not stored; an aligned run's padding rows are stored like the others.

    A config is ``MoEGroupedGEMMFP8Kernel``'s with ``stage_scales`` 0.
    """

    supported_archs: list[int] = [90]

    _CONFIG_KEYS: ClassVar[tuple[str, ...]] = MoEGroupedGEMMFP8Kernel._CONFIG_KEYS
    _BLOCK_M: ClassVar[tuple[int, ...]] = MoEGroupedGEMMFP8Kernel._BLOCK_M
    # A group's gate and up halves.
    _BLOCK_N: ClassVar[tuple[int, ...]] = (2 * QUANT_SCALE_BLOCK,)
    _NUM_STAGES: ClassVar[range] = MoEGroupedGEMMFP8Kernel._NUM_STAGES
    # Unstaged scales only: staging them is slower for this kernel.
    _STAGE_SCALES: ClassVar[tuple[int, ...]] = (0,)
    _SMEM_HEADROOM: ClassVar[int] = MoEGroupedGEMMFP8Kernel._SMEM_HEADROOM
    _GATE_UP: ClassVar[bool] = True
    _DEFAULT_BLOCK_N: ClassVar[int] = 2 * QUANT_SCALE_BLOCK
    _CALIBRATED_KEYS: ClassVar[tuple[str, ...]] = MoEGroupedGEMMFP8Kernel._CALIBRATED_KEYS
    # Calibrated values of _CALIBRATED_KEYS keyed by (E, N, K), N the gate and up rows; each
    # takes every SM.
    _CONFIGS: ClassVar[dict[str, dict[tuple[int, int, int], tuple[int, ...]]]] = {
        "h200": {
            (288, 4096, 4096): (128, 256, 4, 0),
        },
    }
    # Calls of at most this many rows an expert, on average, take _FEW_ROWS_CONFIGS: most
    # experts' runs then fit one 64-row tile.
    _FEW_ROWS_PER_EXPERT: ClassVar[int] = MoEGroupedGEMMFP8Kernel._FEW_ROWS_PER_EXPERT
    _FEW_ROWS_CONFIGS: ClassVar[dict[str, dict[tuple[int, int, int], tuple[int, ...]]]] = {
        "h200": {
            (288, 4096, 4096): (64, 256, 4, 0),
        },
    }

    # MoEGroupedGEMMFP8Kernel's, which sizes this kernel's epilogue by _GATE_UP.
    config_refusal = classmethod(MoEGroupedGEMMFP8Kernel.config_refusal.__func__)

    # MoEGroupedGEMMFP8Kernel's contiguous-call rule and cache key.
    few_rows = classmethod(MoEGroupedGEMMFP8Kernel.few_rows.__func__)
    entry_for = classmethod(MoEGroupedGEMMFP8Kernel.entry_for.__func__)

    @classmethod
    def refusal(cls, call: MGroupedGateUpFP8Call) -> str | None:
        """Contiguous rows, whole scale blocks, an output of whole groups and the epilogue's
        parameters, then the operands (``_fp8_operand_refusal``)."""
        if call.kind != "contiguous":
            return f"serves contiguous rows, got {call.kind}"
        if call.k % QUANT_SCALE_BLOCK or call.n % (2 * QUANT_SCALE_BLOCK):
            return (
                f"needs K a multiple of {QUANT_SCALE_BLOCK} and N of {2 * QUANT_SCALE_BLOCK}, "
                f"got K = {call.k}, N = {call.n}"
            )
        if not call.swiglu_limit >= 0 or not call.quant_eps > 0:
            return (
                f"needs swiglu_limit >= 0 and quant_eps > 0, got {call.swiglu_limit} and "
                f"{call.quant_eps}"
            )
        return _fp8_operand_refusal(cls, call) or super().refusal(call)

    def __init__(self, call: MGroupedGateUpFP8Call) -> None:
        super().__init__(device_index=call.device_index)
        self._configure(
            call, (call.num_groups, call.n, call.k), (call.swiglu_limit, call.quant_eps)
        )

    # MoEGroupedGEMMFP8Kernel's: its footprint sizes the epilogue by _GATE_UP, its
    # contiguous-row configs take the one width of _BLOCK_N and every SM, and its tuning
    # times every ring depth that fits under _GATE_UP.
    _configure = MoEGroupedGEMMFP8Kernel._configure
    _footprint = MoEGroupedGEMMFP8Kernel._footprint
    default_config = MoEGroupedGEMMFP8Kernel.default_config
    autotune_configs = MoEGroupedGEMMFP8Kernel.autotune_configs
    _tuning_operands = MoEGroupedGEMMFP8Kernel._tuning_operands

    def _outputs(self, rows: tuple, device) -> tuple[torch.Tensor, torch.Tensor]:
        """The codes and scales of rows of shape *rows*."""
        ffn = self.call.n // 2
        return (
            torch.empty(*rows, ffn, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(*rows, ffn // QUANT_SCALE_BLOCK, dtype=torch.float32, device=device),
        )

    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        codes, scales = self._outputs(a.shape[:-1], a.device)
        if codes.numel():
            self.program(self._compile)(a, a_scale, b, b_scale, layout_metadata, codes, scales)
        return codes, scales
