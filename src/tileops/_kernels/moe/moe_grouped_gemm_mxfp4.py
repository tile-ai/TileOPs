"""MXFP4 grouped GEMM on SM90: packed e2m1 weights times FP8 rows on an fp8 WGMMA.

Supports masked slabs and contiguous expert rows. A scales cover 1x128 blocks of ``a``, B
scales 1x32 blocks of ``b``, both e8m0 or both float32. Accumulation is float32; output is
bfloat16.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import ClassVar

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    QUANT_SCALE_BLOCK,
    SETMAXNREG_GRANULARITY,
    SHARED_BUFFER_ALIGN_BYTES,
    SM90_REGISTERS,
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
from tileops._kernels.gemm.wgmma import registers
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import (
    MGroupedGEMMMXFP4Call,
    MGroupedGEMMMXFP4FwdInterface,
)
from tileops._kernels.moe.grouped_tasks import (
    CURSOR,
    GroupedGEMMConfigMixin,
    table_task_walk,
    walk_refusal,
    walk_smem_bytes,
    warp_uniform,
)

__all__ = ["MoEGroupedGEMMMXFP4Kernel", "MoEGroupedGEMMMXFP4SharedDecodeKernel"]

# K values one ``b`` scale covers. Shared: the decode kernel's module reads it.
B_SCALE_BLOCK = 32
# Sub-blocks of one 128-wide K step, each under its own ``b`` scale. Shared: the decode
# kernel's module reads it.
SUB_BLOCKS = QUANT_SCALE_BLOCK // B_SCALE_BLOCK
# Columns of one output staging box: 128 bytes of bfloat16, the TMA store's 128B swizzle.
# Shared: both kernels here stage and store their output in boxes this wide.
_STORE_BOX_COLS = 64
# Registers a math thread holds for a split step's accumulator sets and the task accumulators
# of its warp-group's further 64-row blocks; the kernel builder sizes the sets by it and the
# prefill plan runs two blocks a warp-group only where they fit. 64 leaves the math threads'
# 232 registers room for the fragments and the decode beside the WGMMAs.
_ACCUMULATOR_REGS = 64


def _math_warps(block_n: int) -> int:
    """Math warps of a tile: a 64-row warp-group of four warps per 64 weight rows."""
    return block_n // WGMMA_ROWS * 4


def _table_box(scale_k: int) -> int:
    """Bytes of each code-table row one TMA box carries: 128 or 64, whichever divides the row of
    ``4 * scale_k`` bytes; 0 when neither does and the table comes by one bulk copy."""
    row_bytes = 4 * scale_k
    return 128 if row_bytes % 128 == 0 else 64 if row_bytes % 64 == 0 else 0


def _smem_bytes(
    block_m: int, block_n: int, num_stages: int, scale_bytes: int, scale_k: int, tables: bool
) -> int:
    """Bytes of the fp8 row and packed-weight ring; with ``tables``, two tasks' e8m0 code tables
    (1024 bytes of alignment) and, when they come by TMA, token code tables, else the weight
    scales a stage; two steps' token scales, the bfloat16 output tile, and the ring's and code
    tables' barriers."""
    ring = num_stages * (block_m * QUANT_SCALE_BLOCK + block_n * QUANT_SCALE_BLOCK // 2)
    if tables:
        token_codes = 2 * block_m * scale_k if _table_box(scale_k) else 0
        tables_bytes = 2 * block_n * scale_k * 4 + SHARED_BUFFER_ALIGN_BYTES + token_codes
    else:
        tables_bytes = num_stages * block_n * SUB_BLOCKS * scale_bytes
    # Each math warp's token scales of two steps, as floats.
    token_slices = _math_warps(block_n) * 2 * block_m * 4
    barriers = (2 * num_stages + 4) * 8
    return ring + tables_bytes + token_slices + block_m * block_n * 2 + barriers


def _uses_tables(
    block_m: int, block_n: int, num_stages: int, scale_bytes: int, scale_k: int, smem_limit: int
) -> bool:
    """Whether a config reads its e8m0 scales from per-task code tables, which grow with K:
    only where they fit beside the ring, with room kept for the two token code tables when the
    table comes by one bulk copy. Otherwise the scales come a stage at a time."""
    bulk_room = 0 if _table_box(scale_k) else 2 * block_m * scale_k
    return (
        scale_bytes == 1
        and _smem_bytes(block_m, block_n, num_stages, 1, scale_k, True) + bulk_room <= smem_limit
    )


def _config_smem(
    block_m: int, block_n: int, num_stages: int, scale_bytes: int, scale_k: int, smem_limit: int
) -> int:
    """Shared memory of a config, with or without the tables as ``_uses_tables`` picks."""
    tables = _uses_tables(block_m, block_n, num_stages, scale_bytes, scale_k, smem_limit)
    return _smem_bytes(block_m, block_n, num_stages, scale_bytes, scale_k, tables)


def _token_run(block_m: int) -> int:
    """Floats a lane-quad position's run of a token-table row takes (token 8 i + 2 q + e at
    ``q * run + 2 i + e``):
    ``block_m / 4`` scales and four of padding, so the four runs a warp's 16-byte loads read
    start in distinct banks."""
    return block_m // 4 + 4


def _prefill_smem_bytes(block_m: int, block_n: int, num_stages: int, scale_k: int) -> int:
    """Bytes of a prefill config: the ring, two tasks' weight-code tables (1024 bytes of
    alignment), token-code tables, float token tables and fold flags, the bfloat16 output tile and
    the barriers."""
    ring = num_stages * (block_m * QUANT_SCALE_BLOCK + block_n * QUANT_SCALE_BLOCK // 2)
    codes = 2 * block_n * scale_k * 4 + SHARED_BUFFER_ALIGN_BYTES + 2 * block_m * scale_k
    token_tables = 2 * scale_k * 4 * _token_run(block_m) * 4 + 2 * 4
    barriers = (2 * num_stages + 6) * 8
    return ring + codes + token_tables + block_m * block_n * 2 + barriers


def _prefill_widths(block_m: int) -> tuple[int, ...]:
    """The WGMMA widths of the prefill program's tasks on ``block_m``-row tiles: whole quarters
    of the tile, or of 16 tokens, the promotion's unit, on 32-row tiles. Each width is its own
    K loop; more than four overflow the registers the WGMMAs keep in flight."""
    step = max(16, block_m // 4)
    return tuple(range(step, block_m + 1, step))


def _prefill_blocks(block_n: int) -> int:
    """64-row weight blocks each of the prefill program's two math warp-groups runs one after
    another on a ``block_n``-row weight tile."""
    return block_n // (2 * WGMMA_ROWS)


def e8m0_value(code):
    """The float a ``uint32`` e8m0 code stands for: 2 ** (code - 127), 2 ** -127 at code 0 and
    NaN at 255, as torch's float8_e8m0fnu reads them."""
    bits = T.Select(
        code == 0,
        T.uint32(0x00400000),
        T.Select(code == 255, T.uint32(0x7FC00000), code << 23),
    )
    return T.reinterpret(bits, "float32")


def code_fast(code):
    """Whether ``uint32`` e8m0 code ``code`` lies in [64, 190], 2 ** -63 .. 2 ** 63: scales
    whose every pairwise product is a finite, normal float32."""
    return T.And(code >= 64, code <= 190)


def code_byte(word, i: int):
    """Byte ``i`` of ``uint32`` word ``word``: the e8m0 code of sub-block ``i`` of a K step."""
    return (word >> 8 * i) & T.uint32(0xFF)


def magnitudes(code, ref):
    """The two words of e4m3 bytes an e2m1 code's low three bits select from under ``prmt``:
    the magnitudes {0, .5, 1, 1.5} and {2, 3, 4, 6}, every nonzero byte's exponent moved by
    ``code - ref`` binades, which scales it by 2 ** (code - ref) exactly while that lies in
    [-5, 6] (6 * 2 ** 6 = 384 lies below e4m3's largest finite value)."""
    lo_step = T.uint32(0x08080800)
    hi_step = T.uint32(0x08080808)
    return (
        T.uint32(0x3C383000) - ref * lo_step + code * lo_step,
        T.uint32(0x4C484440) - ref * hi_step + code * hi_step,
    )


def prmt(a, b, selector):
    """``prmt.b32``: the bytes of {``b``, ``a``} the selector's four nibbles pick, a nibble with
    bit 3 set filling its byte with the picked byte's top bit."""
    return T.call_extern("uint32", "tileops::prmt", a, b, selector)


def scaled_exact(value, row, token):
    """``value * row * token`` with the scales' product never formed on its own: their
    mantissas multiply (into [1, 4)) and their exponents add, so nothing overflows or flushes
    before the result does. The split is bit operations, which --use_fast_math does not flush
    (an e8m0 scale of code 0 is 2 ** -127)."""
    mantissas = []
    exponent = 0
    for x in (row, token):
        bits = T.reinterpret(x, "uint32")
        biased = (bits >> 23) & T.uint32(0xFF)
        fraction = bits & T.uint32(0x7FFFFF)
        # A subnormal's fraction shifted up to the implicit bit's place.
        shift = T.clz(T.reinterpret(fraction, "int32")) - 8
        special = T.Or(biased == 0xFF, (bits & T.uint32(0x7FFFFFFF)) == 0)
        sign_one = (bits & T.uint32(0x80000000)) | T.uint32(0x3F800000)
        mantissas.append(
            T.Select(
                special,
                x,
                T.reinterpret(
                    T.Select(
                        biased == 0,
                        sign_one | ((fraction << T.cast(shift, "uint32")) & T.uint32(0x7FFFFF)),
                        sign_one | fraction,
                    ),
                    "float32",
                ),
            )
        )
        exponent = exponent + T.Select(
            special,
            0,
            T.Select(biased == 0, -126 - shift, T.cast(biased, "int32") - 127),
        )
    return T.ldexp(value * (mantissas[0] * mantissas[1]), exponent)


def table_index(row, kk, steps: int, box_bytes: int, rows: int):
    """The word of K step ``kk`` (four e8m0 codes) of row ``row`` in a task's code table: rows
    of ``steps`` words back to back when ``box_bytes`` is 0, else as a TMA copy of boxes of
    ``box_bytes`` (64 or 128) bytes of each of ``rows`` rows lays them out, 16-byte chunk c of a
    row at byte offset o stored at chunk c ^ ((o >> 7) & (box_bytes / 16 - 1))."""
    if not box_bytes:
        return row * steps + kk
    chunks = box_bytes // 16
    chunk = kk // 4
    swizzled = (chunk ^ (row * box_bytes >> 7)) & (chunks - 1)
    return (chunk // chunks * rows * box_bytes + row * box_bytes + swizzled * 16) // 4 + kk % 4


@T.macro
def scan_word(word, scan):
    """Folds ``word``, four e8m0 codes (a K step of a row), into ``scan``: the largest span of a
    step, the largest code and the smallest."""
    top = T.max(
        T.max(code_byte(word, 0), code_byte(word, 1)), T.max(code_byte(word, 2), code_byte(word, 3))
    )
    low = T.min(
        T.min(code_byte(word, 0), code_byte(word, 1)), T.min(code_byte(word, 2), code_byte(word, 3))
    )
    scan[0] = T.max(scan[0], top - low)
    scan[1] = T.max(scan[1], top)
    scan[2] = T.min(scan[2], low)


@T.macro
def warp_arrive(barriers, index):
    """One arrival of the calling warp on ``barriers[index]`` once every lane is here; the warp
    sync keeps each lane's earlier shared stores before it."""
    T.sync_warp()
    if T.get_thread_binding() % 32 == 0:
        T.barrier_arrive(barriers[index])


@T.macro
def weight_fragments(packed, slot, row0, frags, folds):
    """The e4m3 register A fragments of a 64-row warp-group's weights for one 128-wide K step.

    The thread's rows are g = ``row0`` + 16 (warp % 4) + lane / 4 and g + 8 of stage ``slot``
    of ``packed``, rows of 64 bytes as a 64B-swizzled TMA copy lays them out (16-byte chunk c of
    row r at chunk c ^ (r / 2 % 4)); byte j of a row holds k = 2j in its low nibble and 2j + 1.
    K32 sub-block i goes to ``frags[4 i .. 4 i + 3]`` as an fp8 WGMMA A operand holds it: (g,
    k 4q .. 4q + 3), (g + 8, same), (g, k 4q + 16 .. 4q + 19), (g + 8, same), q = lane % 4.
    ``folds(r, i)`` gives the magnitude words (``magnitudes``) sub-block i of row g + 8 r
    decodes under."""
    halves = T.make_tensor_from_addr(
        T.access_ptr(packed[slot, 0, 0], "r"),
        (packed.shape[1] * packed.shape[2] // 2,),
        "uint16",
        storage_scope="shared.dyn",
    )
    tx = T.get_thread_binding()
    lane = tx % 32
    thread_row = row0 + tx // 32 % 4 * 16 + lane // 4
    for i in T.unroll(SUB_BLOCKS):
        for r in T.unroll(2):
            # Rows thread_row and thread_row + 8 share their chunk swizzle; bytes 2q, 2q + 1 of
            # each 8-byte half.
            at = (thread_row + 8 * r) * 32 + ((i ^ thread_row // 2) & 3) * 8 + lane % 4
            low_word, high_word = folds(r, i)
            # Four e2m1 codes (k order, sign in bit 3) of each half as e4m3 bytes in k order:
            # magnitudes from the byte row {high_word, low_word}, signs from the codes. A
            # sign-filled byte is 0xff where a code is negative and 0x80 elsewhere; bit 6 tells
            # them apart. A Python loop over the halves: each is a fixed offset.
            for h in (0, 1):
                frags[4 * i + 2 * h + r] = prmt(
                    low_word, high_word, T.cast(halves[at + 4 * h], "uint32") & T.uint32(0x7777)
                ) | (
                    (
                        prmt(
                            T.uint32(0x80808080),
                            T.uint32(0x80808080),
                            T.cast(halves[at + 4 * h], "uint32"),
                        )
                        << 1
                    )
                    & T.uint32(0x80808080)
                )


@T.macro
def wgmma_rs(acc, frags, stage, n: int, first: int, count: int, sets: int):
    """K32 sub-blocks ``[first, first + count)`` of a warp-group's 64 x ``n`` x 128 fp8 product:
    the weights from ``frags`` (four registers a sub-block), the tokens from the 128B-swizzled
    K-major tile of 128-byte rows at ``stage``. Sub-block i adds to accumulator set ``i % sets``
    of ``acc`` (``n / 2`` floats a set), each set overwritten at its first sub-block."""
    set_regs = n // 2
    with T.sblock("mxfp4_wgmma_rs"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        descriptor = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(descriptor, stage, 1, 1, 64)
        for s in T.unroll(sets):
            T.warpgroup_fence_operand(acc, s * set_regs, set_regs)
        T.warpgroup_fence_operand(frags, 4 * first, 4 * count)
        T.warpgroup_arrive()
        for j in T.unroll(count):
            T.ptx_wgmma_rs(
                "float32",
                f"m64n{n}k32",
                True,
                "float8_e4m3fn",
                "float8_e4m3fn",
                "float32",
                frags.data,
                4 * (first + j),
                descriptor.data,
                (first + j) * 2,
                acc.data,
                (first + j) % sets * set_regs,
                T.Select(j >= sets, 1, 0),
                1,
                1,
            )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(frags, 4 * first, 4 * count)
        for s in T.unroll(sets):
            T.warpgroup_fence_operand(acc, s * set_regs, set_regs)


def _code_tables_copy(tasks, *, block_m: int, block_n: int, scale_k: int, table_box: int):
    """The macro that copies a task's weight-code and token-code tables by TMA, for a kernel
    whose task walk is ``tasks`` over ``block_m x block_n`` tiles and ``scale_k`` K steps, each
    code-table row in boxes of ``table_box`` bytes."""
    table_row_bytes = scale_k * 4

    @T.macro
    def copy_code_tables(
        table_desc, token_desc, codes, token_codes, full, empty, index, cursor, tile
    ):
        """Copy the weight and token codes of the task at ``cursor`` and ``tile`` into tables
        ``index % 2`` once their consumers have released them."""
        buf = index % 2
        T.barrier_wait(empty[buf], (index // 2 & 1) ^ 1)
        if T.shuffle_elect(32):
            # Whole boxes land, rows past N (or past the tokens) zero-filled.
            T.mbarrier_arrive_expect_tx(full[buf], block_n * table_row_bytes + block_m * scale_k)
            T.tma_load(
                token_desc,
                full[buf],
                T.address_of(token_codes[buf, 0]),
                0,
                *tasks.row_coords(tasks.expert(cursor), tasks.first_row(cursor, tile)),
                0,
            )
            for box in T.unroll(table_row_bytes // table_box):
                T.tma_load(
                    table_desc,
                    full[buf],
                    T.address_of(codes[buf, box * block_n * table_box // 4]),
                    box * table_box,
                    tasks.first_col(tile),
                    tasks.expert(cursor),
                    0,
                )

    return copy_code_tables


def _tile_descriptors(tasks, A, B, C, n: int, k: int, b_swizzle: int):
    """TMA descriptors of the bfloat16 output tiles (``[m, N]`` or ``[E, max_m, N]``, so the
    store of a run's or slab's last rows is clipped at its end), the fp8 row tiles and the
    packed weight tiles, whose rows of 64 bytes take ``b_swizzle``."""
    output_desc = tasks.row_tiles_descriptor(
        TMA_DTYPE_BFLOAT16, C, n, n * 2, _STORE_BOX_COLS, TMA_SWIZZLE_128B, TMA_L2_PROMOTION_128B
    )
    a_load_desc = tasks.row_tiles_descriptor(
        TMA_DTYPE_UINT8, A, k, k, QUANT_SCALE_BLOCK, TMA_SWIZZLE_128B, TMA_L2_PROMOTION_256B
    )
    b_load_desc = tasks.expert_rows_descriptor(
        TMA_DTYPE_UINT8, B, k // 2, k // 2, QUANT_SCALE_BLOCK // 2, b_swizzle, TMA_L2_PROMOTION_256B
    )
    return output_desc, a_load_desc, b_load_desc


def _code_descriptors(tasks, A_scale, B_scale, scale_k: int, table_box: int):
    """TMA descriptors of a task's token-code rows and of its weight-code table rows in boxes
    of ``table_box`` bytes."""
    token_desc = tasks.row_tiles_descriptor(
        TMA_DTYPE_UINT8, A_scale, scale_k, scale_k, scale_k, TMA_SWIZZLE_NONE, TMA_L2_PROMOTION_128B
    )
    table_desc = tasks.expert_rows_descriptor(
        TMA_DTYPE_UINT8,
        B_scale,
        scale_k * 4,
        scale_k * 4,
        table_box,
        TMA_SWIZZLE_128B if table_box == 128 else TMA_SWIZZLE_64B,
        TMA_L2_PROMOTION_128B,
    )
    return token_desc, table_desc


@target_cache(maxsize=32)
def _moe_grouped_gemm_mxfp4_kernel(
    num_groups: int,
    n: int,
    k: int,
    max_m: int | None,
    e8m0: bool,
    sm_count: int,
    smem_limit: int,
    packing: str | None = None,
    metadata_kind: str | None = None,
    alignment: int = 1,
    prefill: bool = False,
) -> Callable:
    """Build a persistent MXFP4 grouped GEMM for the given layout and scale dtype.

    Tight per-row ids must be sorted. Aligned tiles require ``block_m`` to divide the
    alignment; id ``num_groups`` denotes trailing padding. Tight tail stores must preserve the
    next expert's rows. N tails and all output stores are bounded.

    ``prefill`` builds the program of tight rows under e8m0 scales whose code tables come by
    TMA (``MoEGroupedGEMMMXFP4Kernel.prefill_tile``). Producer warps 1 and 2 fill each task's
    token table and store their vote on its codes.
    """
    cur_g = CURSOR.g
    accum_dtype = "float"
    a_dtype = "float8_e4m3fn"
    cd_dtype = "bfloat16"
    scale_dtype = "uint8" if e8m0 else "float32"
    scale_bytes = 1 if e8m0 else 4
    block_k = QUANT_SCALE_BLOCK
    packed_k = block_k // 2
    scale_k = k // block_k
    contiguous = packing is not None
    tight = packing == "tight"

    # Bounds are checked only where written here. Token scales: clamped rows, or on whole masked
    # slabs (max_m % block_m == 0) first_row's clamped tile. B scales and their bulk copy: clamped
    # indices. The walk's layout and ends loads: their loop's or branch's condition, or the search
    # interval. A tight short tile's output: ``store_tile``'s row and column checks.
    # The kernel orders its shared memory itself, through its mbarriers and named barriers.
    # Why: TileLang 0.1.16's thread-sync pass adds named barriers inside branches only some of
    # their threads take, and the kernel deadlocks on them.
    @tilelang.jit(
        pass_configs={
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "--use_fast_math",
            *csrc_include(
                "pack.h", "moe_grouped_gemm_fp8_helper.h", "moe_grouped_gemm_mxfp4_helper.h"
            ),
        ],
    )
    def _moe_grouped_gemm_mxfp4_func(
        block_m: int, block_n: int, num_stages: int, num_sms: int
    ) -> Callable:
        MoEGroupedGEMMMXFP4Kernel._checked_config(
            (block_m, block_n, num_stages, num_sms),
            sm_count=sm_count,
            smem_limit=smem_limit,
            alignment=alignment if contiguous and not tight else 0,
            scale_bytes=scale_bytes,
            scale_k=scale_k,
            prefill=prefill,
        )
        tasks = table_task_walk(
            num_groups=num_groups,
            block_m=block_m,
            block_n=block_n,
            n=n,
            num_sms=num_sms,
            max_m=max_m,
            packing=packing,
            metadata_kind=metadata_kind,
            alignment=alignment,
        )
        m, rows_shape = tasks.m, tasks.rows_shape
        walk, tile_of = tasks.walk, tasks.tile_of
        # One math warp-group per 64 weight rows, each over every row (token) of the tile; the
        # prefill program's two warp-groups each take block_n / 2 rows, 64-row blocks one after
        # another (_prefill_blocks).
        wg_blocks = _prefill_blocks(block_n) if prefill else 1
        math_threads = block_n // WGMMA_ROWS // wg_blocks * WARPGROUP_THREADS
        math_warps = _math_warps(block_n) // wg_blocks
        fragment_regs = WGMMA_ROWS * block_m // WARPGROUP_THREADS

        def block_row0(wg_row0, block):
            """The first weight row of the warp-group's 64-row block ``block``."""
            return wg_row0 + block * WGMMA_ROWS if block else wg_row0

        # Named barriers of the math threads: shared_c free to restage, the vote on a task's
        # scale check, and shared_c staged.
        reuse_barrier, check_barrier, staged_barrier = 12, 13, 14
        # A step contracted sub-block by sub-block (float32 scales, or e8m0 ones that do not
        # fold) holds up to four sub-blocks at once in independent accumulator sets, as many
        # as _ACCUMULATOR_REGS gives each of the warp-group's blocks; a folded step takes the
        # first set alone.
        acc_sets = max(1, min(SUB_BLOCKS, _ACCUMULATOR_REGS // (fragment_regs * wg_blocks)))
        # First sub-blocks of a split step's passes after its first, acc_sets sub-blocks each.
        later_passes = tuple(range(acc_sets, SUB_BLOCKS, acc_sets))
        # A Python tuple: TileLang turns a loop over a range into a run-time loop.
        blocks = tuple(range(wg_blocks))
        # The producer keeps 40 registers a thread (its walk and copies fit them) and the
        # math threads share what it frees:
        # setmaxnreg.inc waits for registers another warp-group released, so the math count
        # is the launch count (the register file over the block's threads) plus that share.
        launch_regs = (
            SM90_REGISTERS // (math_threads + WARPGROUP_THREADS) // SETMAXNREG_GRANULARITY
        ) * SETMAXNREG_GRANULARITY
        producer_regs = 40
        math_regs = (
            launch_regs
            + (WARPGROUP_THREADS * (launch_regs - producer_regs) // math_threads)
            // SETMAXNREG_GRANULARITY
            * SETMAXNREG_GRANULARITY
        )
        # Token scales a lane holds: tokens lane + 32 j of the tile.
        token_regs = -(-block_m // 32)
        # Producer lanes each stage block_n / 32 weight rows of B scales.
        scale_rows_per_lane = block_n // 32
        # Static rings have compile-time slots; other rings retain position across tasks.
        static_ring = scale_k % num_stages == 0
        rings_per_task = scale_k // num_stages
        # Even unrolling keeps each step's register fragment buffer a compile-time choice.
        k_unroll = math.lcm(num_stages if static_ring else 1, 2)
        store_count = block_n // _STORE_BOX_COLS
        # A task's e8m0 code table: rows of 4 * scale_k bytes. Rows of whole 64-byte units
        # come by one swizzled TMA in boxes of up to 128 bytes of each row; others by one
        # contiguous bulk copy, rows back to back.
        tables = prefill or _uses_tables(
            block_m, block_n, num_stages, scale_bytes, scale_k, smem_limit
        )
        table_row_bytes = scale_k * 4
        table_box = _table_box(scale_k) if tables else 0
        copy_code_tables = _code_tables_copy(
            tasks,
            block_m=block_m,
            block_n=block_n,
            scale_k=scale_k,
            table_box=table_box,
        )
        token_run = _token_run(block_m)
        token_row = 4 * token_run
        token_slices_shape = (2, scale_k * token_row) if prefill else (math_warps, 2, block_m)
        widths = _prefill_widths(block_m)
        a_box_rows = 16

        def rows_width(cursor, tile):
            """The task's rows, past its tile's first up to ``block_m``, rounded up to the
            nearest of ``widths``."""
            rows = T.min(cursor[CURSOR.rows] - tile[0] * block_m, block_m)
            return (rows + widths[0] - 1) // widths[0] * widths[0]

        converter_warps, convert_barrier = 2, 15

        def ring_position(kk, ring_index):
            """Ring slot and barrier phase of K step ``kk`` of a task, shared by producers and
            consumers; ``ring_index`` counts the role's earlier tasks (static ring) or K steps
            (index ring)."""
            if static_ring:
                return kk % num_stages, (ring_index * rings_per_task + kk // num_stages) & 1
            return (ring_index + kk) % num_stages, ((ring_index + kk) // num_stages) & 1

        @T.macro
        def load_token_scales(A_scale, token_scales, g, m_start, kk, tx):
            """The A scales at K step ``kk`` of tokens ``lane + 32 j`` of the tile, as floats;
            a token past the tile's rows, or a row past ``a``'s, reads the last one. Under the
            code table ``A_scale`` is the task's token codes, ``A_scale(token, kk)``."""
            for j in T.unroll(token_regs):
                row = m_start + T.min(tx % 32 + 32 * j, block_m - 1)
                if callable(A_scale):
                    value = A_scale(T.min(tx % 32 + 32 * j, block_m - 1), kk)
                else:
                    value = A_scale[*tasks.rows_index(g, tasks.clamp_row(row)), kk]
                if e8m0:
                    token_scales[j] = e8m0_value(T.cast(value, "uint32"))
                else:
                    token_scales[j] = value

        @T.macro
        def promote(step, final, scales, tokens, first, sets, fold, safe, block=0):
            """final += step * row scale * token scale over the warp-group's 64 x block_m
            accumulator. The thread's rows are g and g + 8 (scales ``[0]`` and ``[1]`` when
            ``fold``, else ``[sub]`` and ``[4 + sub]`` for sub-block ``first + set``); its
            tokens 8 i + 2 (lane % 4) and the next, ``tokens(i, e)`` the scale of the token of
            fragment ``i * 4 + e``. With every row scale in [2 ** -63, 2 ** 63], (step * row) *
            token cannot overflow before the result and loses only results under 2 ** -38 to a
            flushed subnormal token scale; ``safe`` steps go through the exact split. ``final``
            holds the task accumulators of 64-row block ``block`` from ``block * fragment_regs``."""
            for i in T.unroll(block_m // 8):
                for e in T.unroll(4):
                    token = tokens(i, e)
                    for s in T.unroll(sets):
                        # An if block: TileLang's macro parser takes no conditional expression.
                        if fold:  # noqa: SIM108
                            row = scales[e // 2]
                        else:
                            row = scales[e // 2 * SUB_BLOCKS + first + s]
                        value = step[s * fragment_regs + i * 4 + e]
                        f = block * fragment_regs + i * 4 + e
                        if safe:
                            final[f] = final[f] + scaled_exact(value, row, token)
                        else:
                            final[f] = final[f] + value * row * token

        @T.macro
        def copy_check(
            table_desc,
            token_desc,
            token_codes,
            walk_source,
            B_scale,
            ahead,
            ahead_tile,
            check_codes,
            check_full,
            check_empty,
            task_id,
            check_index,
        ):
            """Copy the tile codes of the first task from ``task_id`` on, a wave apart, that
            runs (``ahead`` walked on to it; a skipped task takes no table) into table
            ``check_index % 2`` once the math threads have released it: a word of four codes a
            K step, rows up to N's last, 16-byte aligned (N a multiple of 8, tiles of 64
            rows)."""
            tasks.walk_to_running(walk_source, task_id, ahead, ahead_tile)
            # Bound to a variable so TileLang merges the per-statement guards of the body back
            # into one if; a condition that loads the cursor keeps them apart.
            ahead_running = T.bind(ahead[cur_g] < num_groups)
            if ahead_running:
                if table_box:
                    copy_code_tables(
                        table_desc,
                        token_desc,
                        check_codes,
                        token_codes,
                        check_full,
                        check_empty,
                        check_index,
                        ahead,
                        ahead_tile,
                    )
                else:
                    ahead_g = tasks.expert(ahead)
                    ahead_n = tasks.first_col(ahead_tile)
                    buf = check_index % 2
                    T.barrier_wait(check_empty[buf], (check_index // 2 & 1) ^ 1)
                    if T.shuffle_elect(32):
                        # A bulk copy of a runtime byte count; T.tma_copy takes static extents.
                        bytes_ = T.min(block_n, n - ahead_n) * table_row_bytes
                        T.mbarrier_arrive_expect_tx(check_full[buf], bytes_)
                        T.tma_load(
                            T.access_ptr(check_codes[buf, 0], "w"),
                            T.access_ptr(B_scale[ahead_g, ahead_n, 0], "r"),
                            check_full[buf],
                            bytes_,
                            0,
                        )

        @T.macro
        def rows_fast(B_scale, check_codes, table, wg_row0, g, n_start, tx, fast):
            """Whether every 128-wide K step of the thread's weight rows g and g + 8 (as
            ``decode_step`` picks them; a row past N reads the last) takes the fast path, into
            ``fast[0]``: every scale within ``code_fast``'s range and, under e8m0 scales, a step's
            four spanning at most five binades. The four lanes of a row split its steps, a lane
            past the last step rereading step 0: a word at a time, or 16-byte chunks of four
            steps of a TMA-boxed code table."""
            lane = tx % 32
            first = wg_row0 + tx // 32 % 4 * 16 + lane // 4
            per_lane = -(-scale_k // 4)
            scan = T.alloc_local((3,), "uint32")
            scan[0] = 0
            scan[1] = 0
            scan[2] = 255
            if table_box:
                words = T.alloc_local((4,), "uint32")
                for r in T.unroll(2):
                    row = T.min(first + 8 * r, n - 1 - n_start)
                    for j in T.unroll(scale_k // 16):
                        at = table_index(row, 16 * j + 4 * (lane % 4), scale_k, table_box, block_n)
                        for v in T.vectorized(4):
                            words[v] = check_codes[table, at + v]
                        for v in T.unroll(4):
                            scan_word(words[v], scan)
            elif tables:
                for r in T.unroll(2):
                    row = T.min(first + 8 * r, n - 1 - n_start)
                    for j in T.unroll(per_lane):
                        kk = 4 * j + lane % 4
                        scan_word(
                            check_codes[table, row * scale_k + T.if_then_else(kk < scale_k, kk, 0)],
                            scan,
                        )
            else:
                # Every load issued before any is used.
                # Each step's four scales of a row, one vector load.
                values = T.alloc_local((2 * per_lane * SUB_BLOCKS,), scale_dtype)
                for j in T.unroll(per_lane):
                    kk = 4 * j + lane % 4
                    for r in T.unroll(2):
                        for v in T.vectorized(SUB_BLOCKS):
                            values[(2 * j + r) * SUB_BLOCKS + v] = B_scale[
                                g,
                                n_start + T.min(first + 8 * r, n - 1 - n_start),
                                T.if_then_else(kk < scale_k, kk, 0) * SUB_BLOCKS + v,
                            ]
                if e8m0:
                    words = registers(values, 2 * per_lane, "uint32")
                    for j in T.unroll(2 * per_lane):
                        scan_word(words[j], scan)
                else:
                    in_range = T.alloc_var("int32", init=1)
                    for j in T.unroll(2 * per_lane * SUB_BLOCKS):
                        magnitude = T.abs(values[j])
                        in_range = in_range & T.cast(
                            T.And(
                                magnitude >= T.float32(2.0**-63), magnitude <= T.float32(2.0**63)
                            ),
                            "int32",
                        )
                    fast[0] = in_range
            if e8m0:
                fast[0] = T.cast(
                    T.And(scan[0] <= 5, T.And(code_fast(scan[1]), code_fast(scan[2]))), "int32"
                )

        @T.macro
        def rows_ref(check_codes, table, row0, n_start, tx, refs, block, fast):
            """Whether the thread's weight rows g and g + 8 of 64-row block ``block`` (from
            ``row0``; a row past N reads the last) fold, cleared in ``fast[0]`` when not: codes in
            ``code_fast``'s range spanning at most 11 binades over K. The four lanes of a row
            each scan a quarter of its 16-byte chunks and share their largest code by shuffles;
            ``refs[2 block + r]`` gets each row's reference, that code less 6 (e2m1's largest
            value 6 raised six binades is 384, under e4m3's largest finite 448)."""
            lane = tx % 32
            first = row0 + tx // 32 % 4 * 16 + lane // 4
            scan = T.alloc_local((3,), "uint32")
            words = T.alloc_local((4,), "uint32")
            for r in T.unroll(2):
                row = T.min(first + 8 * r, n - 1 - n_start)
                scan[0] = 0
                scan[1] = 0
                scan[2] = 255
                for j in T.unroll(scale_k // 16):
                    at = table_index(row, 16 * j + 4 * (lane % 4), scale_k, table_box, block_n)
                    for v in T.vectorized(4):
                        words[v] = check_codes[table, at + v]
                    for v in T.unroll(4):
                        scan_word(words[v], scan)
                top = T.max(scan[1], T.shfl_xor(scan[1], 1))
                top = T.max(top, T.shfl_xor(top, 2))
                fast[0] = fast[0] & T.cast(
                    T.And(top - scan[2] <= 11, T.And(code_fast(top), code_fast(scan[2]))), "int32"
                )
                refs[2 * block + r] = T.cast(top, "int32") - 6

        @T.macro
        def decode_step(
            A_scale,
            b_packed,
            scale_at,
            fold,
            token_slices,
            token_scales,
            frags,
            scales,
            slot,
            kk,
            wg_row0,
            g,
            m_start,
            tx,
            refs,
            block=0,
        ):
            """K step ``kk``'s weight fragments of 64-row block ``block`` of the warp-group's rows
            from ring ``slot`` and scales from ``scale_at(slot, kk, row, i)`` (sub-block i's
            float32 scale, or the word of the row's four e8m0 codes), and its token scales
            (``token_scales``, loaded a step ahead) into the warp's slice ``kk % 2``; loads step
            ``kk + 1``'s. ``scales`` gets rows g's then g + 8's: one each when ``fold`` (2 **
            the step's largest code, every sub-block scaled relative to it), four each
            otherwise. Under ``prefill`` a folded step's weights carry their scales relative to
            the rows' references ``refs`` instead."""
            row0 = block_row0(wg_row0, block)
            g_row = row0 + tx // 32 % 4 * 16 + tx % 32 // 4
            # The decode's temporaries live in their own scope.
            with T.sblock("mxfp4_decode_step"):
                T.reads()
                T.writes()
                T.sblock_attr({"lexical_alloc_scope": 1})
                # Each row's word of the step's four e8m0 codes and the code its sub-blocks fold to.
                words = T.alloc_local((2,), "uint32")
                row_refs = T.alloc_local((2,), "uint32")
                for r in T.unroll(2):
                    if not e8m0:
                        for i in T.vectorized(SUB_BLOCKS):
                            scales[SUB_BLOCKS * r + i] = scale_at(slot, kk, g_row + 8 * r, i)
                    else:
                        words[r] = scale_at(slot, kk, g_row + 8 * r, 0)
                        if prefill and fold:
                            row_refs[r] = T.cast(refs[2 * block + r], "uint32")
                        elif fold:
                            row_refs[r] = T.max(
                                T.max(code_byte(words[r], 0), code_byte(words[r], 1)),
                                T.max(code_byte(words[r], 2), code_byte(words[r], 3)),
                            )
                            # A folded step's codes are code_fast: 2 ** (ref - 127) is a normal float.
                            scales[r] = T.reinterpret(row_refs[r] << 23, "float32")
                        else:
                            for i in T.unroll(SUB_BLOCKS):
                                scales[SUB_BLOCKS * r + i] = e8m0_value(code_byte(words[r], i))
                if fold:
                    folds = T.meta_var(lambda r, i: magnitudes(code_byte(words[r], i), row_refs[r]))
                else:
                    folds = T.meta_var(lambda r, i: magnitudes(0, 0))
                weight_fragments(b_packed, slot, row0, frags, folds)
            if not prefill:
                # The slice is the warp's own: warp syncs order its stores against the reads of
                # this step and of the slice's previous one.
                # Stored through a view outside shared scope: no async-proxy operation reads
                # the slice, so its stores take no proxy fence before the next WGMMA.
                slice_view = T.make_tensor_from_addr(
                    T.access_ptr(token_slices[tx // 32, kk % 2, 0], "w"), (block_m,), accum_dtype
                )
                T.sync_warp()
                for j in T.unroll(token_regs):
                    if tx % 32 + 32 * j < block_m:
                        slice_view[tx % 32 + 32 * j] = token_scales[j]
                T.sync_warp()
                load_token_scales(A_scale, token_scales, g, m_start, T.min(kk + 1, scale_k - 1), tx)

        @T.macro
        def run_step(
            A_scale,
            b_packed,
            scale_at,
            fold,
            safe,
            token_slices,
            token_scales,
            final,
            step,
            frags,
            scales,
            frags_next,
            scales_next,
            full,
            empty,
            kk,
            ring_index,
            a_shared,
            wg_row0,
            g,
            m_start,
            tx,
            refs,
            width,
            block=0,
        ):
            """K step ``kk`` of 64-row block ``block``: its WGMMAs on the first ``width`` tokens
            of its ring slot while the next block's weights of the step decode, or after the
            last block the next step's first; then its promotion. Under ``prefill`` the token
            scales come from the task's token table, ``A_scale(kk, slot)`` the scale of slot
            ``slot`` of step ``kk``'s row."""
            slot, _ = ring_position(kk, ring_index)
            if prefill:
                tokens = T.meta_var(lambda i, e: A_scale(kk, tx % 4 * token_run + 2 * i + e % 2))
            else:
                tokens = T.meta_var(
                    lambda i, e: token_slices[tx // 32, kk % 2, i * 8 + tx % 4 * 2 + e % 2]
                )
            # A folded step's four slices accumulate in the tensor core; otherwise each
            # sub-block goes to its own set, acc_sets at a time.
            if fold:
                wgmma_rs(
                    step, frags, T.access_ptr(a_shared[slot, 0, 0], "r"), width, 0, SUB_BLOCKS, 1
                )
            else:
                wgmma_rs(
                    step,
                    frags,
                    T.access_ptr(a_shared[slot, 0, 0], "r"),
                    width,
                    0,
                    acc_sets,
                    acc_sets,
                )
            head = (
                A_scale,
                b_packed,
                scale_at,
                fold,
                token_slices,
                token_scales,
                frags_next,
                scales_next,
            )
            tail = (wg_row0, g, m_start, tx, refs)
            if block + 1 < wg_blocks:
                decode_step(*head, slot, kk, *tail, block + 1)
            else:
                next_slot, next_phase = ring_position(kk + 1, ring_index)
                if kk + 1 < scale_k:
                    T.barrier_wait(full[next_slot], next_phase)
                    decode_step(*head, next_slot, kk + 1, *tail)
            T.wait_wgmma(0)
            if prefill and fold:
                # final += step * token scale: the thread's tokens 8 i + 2 q + e (q its lane % 4)
                # have their scales at q * token_run + 2 i + e of the step's row, four a load.
                run_scales = T.alloc_local((4,), accum_dtype)
                for i in T.unroll(width // 16):
                    for v in T.vectorized(4):
                        run_scales[v] = A_scale(kk, tx % 4 * token_run + 4 * i + v)
                    for e in T.unroll(8):
                        reg = block * fragment_regs + 8 * i + e
                        final[reg] = final[reg] + step[8 * i + e] * run_scales[e // 4 * 2 + e % 2]
            elif fold:
                promote(step, final, scales, tokens, 0, 1, True, safe, block)
            else:
                promote(step, final, scales, tokens, 0, acc_sets, False, safe, block)
                # A Python loop: each pass's first sub-block is a template argument.
                for first in later_passes:
                    wgmma_rs(
                        step,
                        frags,
                        T.access_ptr(a_shared[slot, 0, 0], "r"),
                        width,
                        first,
                        acc_sets,
                        acc_sets,
                    )
                    T.wait_wgmma(0)
                    promote(step, final, scales, tokens, first, acc_sets, False, safe, block)
            # A build-time test of the block, then a run-time one of the lane.
            if block + 1 == wg_blocks:  # noqa: SIM102
                # Every math warp has read this step's tokens.
                if tx % 32 == 0:
                    T.barrier_arrive(empty[slot])

        @T.macro
        def task_steps(
            A_scale,
            b_packed,
            scale_at,
            token_slices,
            token_scales,
            final,
            step,
            frags0,
            scales0,
            frags1,
            scales1,
            full,
            empty,
            ring_index,
            a_shared,
            wg_row0,
            g,
            m_start,
            tx,
            fold_steps,
            safe_steps,
            refs,
            width,
        ):
            """A task's K steps from its first ring slot over its first ``width`` tokens, each
            folded into one product when ``fold_steps``, else contracted sub-block by sub-block,
            promoted exactly when ``safe_steps``; under ``prefill`` a folded step relative to the
            rows' references ``refs``. A step runs its 64-row blocks one after another, each
            block's WGMMAs while the next block's weights decode."""
            first_slot, first_phase = ring_position(0, ring_index)
            T.barrier_wait(full[first_slot], first_phase)
            decode_step(
                A_scale,
                b_packed,
                scale_at,
                fold_steps,
                token_slices,
                token_scales,
                frags0,
                scales0,
                first_slot,
                0,
                wg_row0,
                g,
                m_start,
                tx,
                refs,
            )
            for kk in T.unroll(scale_k, unroll_factor=k_unroll):
                head = (
                    A_scale,
                    b_packed,
                    scale_at,
                    fold_steps,
                    safe_steps,
                    token_slices,
                    token_scales,
                    final,
                    step,
                )
                tail = (full, empty, kk, ring_index, a_shared, wg_row0, g, m_start, tx, refs, width)
                # Even units read frags0 and decode into frags1; odd units the other way. A unit
                # is a step of one block, else a block of two (a Python loop).
                for block in blocks:
                    unit = kk if wg_blocks == 1 else block
                    if unit % 2 == 0:
                        run_step(*head, frags0, scales0, frags1, scales1, *tail, block)
                    else:
                        run_step(*head, frags1, scales1, frags0, scales0, *tail, block)

        @T.prim_func
        def _moe_grouped_gemm_mxfp4_main(
            A: T.Tensor((*rows_shape, k), a_dtype),  # type: ignore
            A_scale: T.Tensor((*rows_shape, scale_k), scale_dtype),  # type: ignore
            B: T.Tensor((num_groups, n, k // 2), "uint8"),  # type: ignore
            B_scale: T.Tensor((num_groups, n, k // B_SCALE_BLOCK), scale_dtype),  # type: ignore
            layout: T.Tensor((m,) if metadata_kind == "per_row" else (num_groups,), "int32"),  # type: ignore
            C: T.Tensor((*rows_shape, n), cd_dtype),  # type: ignore
        ) -> None:
            with T.Kernel(num_sms, threads=math_threads + WARPGROUP_THREADS) as (pid,):
                a_shared = T.alloc_shared((num_stages, block_m, block_k), a_dtype)
                b_packed = T.alloc_shared((num_stages, block_n, packed_k), "uint8")
                # B scales a stage, unless the code tables hold them (then one unused row).
                # scope="shared": a shared.dyn store here makes TileLang fence it against the TMA
                # writes with a barrier one warp cannot complete.
                b_scale_shared = T.alloc_shared(
                    (1 if tables else num_stages, block_n * SUB_BLOCKS),
                    scale_dtype,
                    scope="shared",
                )
                shared_c = T.alloc_shared((block_m * block_n,), cd_dtype)
                # Each 64-row block's task accumulators.
                final = T.alloc_local((wg_blocks * fragment_regs,), accum_dtype)
                step = T.alloc_local((acc_sets * fragment_regs,), accum_dtype)
                # Two steps' weight fragments and row scales: one a WGMMA reads while the next
                # step's decode.
                frags0 = T.alloc_local((SUB_BLOCKS * 4,), "uint32")
                frags1 = T.alloc_local((SUB_BLOCKS * 4,), "uint32")
                scales0 = T.alloc_local((2 * SUB_BLOCKS,), accum_dtype)
                scales1 = T.alloc_local((2 * SUB_BLOCKS,), accum_dtype)
                # Each math warp's token scales of two steps: the promotion of one reads them
                # while the next step's are staged. Lane l loads tokens l + 32 j a step ahead.
                token_slices = T.alloc_shared(token_slices_shape, accum_dtype)
                token_scales = T.alloc_local((token_regs,), accum_dtype)
                if prefill:
                    token_flags = T.alloc_shared((2,), "int32", scope="shared")
                    tables_ready = T.alloc_barrier([converter_warps] * 2)
                    refs = T.alloc_local((2 * wg_blocks,), "int32")
                else:
                    refs = None
                T.annotate_layout({a_shared: tilelang.layout.make_swizzled_layout(a_shared)})
                # A stage is full once its TMA bytes land and, under float32 scales, each
                # producer lane's cp.async copies of its B scales do.
                full = T.alloc_barrier([1 if tables else 32] * num_stages)
                empty = T.alloc_barrier([math_warps] * num_stages)
                # With the tables, two tasks' tables of weight-scale codes. Words: a byte buffer
                # of 2 * 32768 overflows TVM's 16-bit vector lanes.
                check_codes = T.alloc_shared((2, (block_n if tables else 1) * scale_k), "uint32")
                # With the code table by TMA, the tile's token codes, rows of scale_k bytes.
                token_codes = T.alloc_shared((2, block_m * scale_k if table_box else 16), "uint8")
                check_full = T.alloc_barrier([1, 1])
                check_empty = T.alloc_barrier([1, 1])
                # The producer's walk a wave ahead, to the task whose codes it copies next.
                ahead = T.alloc_local((tasks.cursor_len,), "int32")
                ahead_tile = T.alloc_local((2,), "int32")
                # Each role's count of the tasks it has run, the check table's phase.
                check_index = T.alloc_var("int32", init=0)
                # Each role's count of the tasks (static ring) or K steps (index ring) it has run.
                # Not the wave index: a skipped task advances no barrier.
                ring_index = T.alloc_var("int32", init=0)

                cursor = T.alloc_local((tasks.cursor_len,), "int32")
                tile = T.alloc_local((2,), "int32")
                for i in T.unroll(tasks.cursor_len):
                    cursor[i] = 0
                    ahead[i] = 0
                tx = T.get_thread_binding()
                source = tasks.prepare(layout, tx, math_threads + WARPGROUP_THREADS)
                waves = tasks.waves(source, pid, num_sms)
                # Rows of 64 packed bytes, 64B-swizzled so a warp's reads of eight rows
                # spread over the banks.
                output_desc, a_load_desc, b_load_desc = _tile_descriptors(
                    tasks, A, B, C, n, k, TMA_SWIZZLE_64B
                )
                if table_box:
                    token_desc, table_desc = _code_descriptors(
                        tasks, A_scale, B_scale, scale_k, table_box
                    )
                if prefill:
                    a_box_desc = tasks.row_tiles_descriptor(
                        TMA_DTYPE_UINT8,
                        A,
                        k,
                        k,
                        block_k,
                        TMA_SWIZZLE_128B,
                        TMA_L2_PROMOTION_256B,
                        box_rows=a_box_rows,
                    )

                if tx >= math_threads:
                    T.dec_max_nreg(producer_regs)
                    producer_tx = tx - math_threads
                    producer_warp = warp_uniform(producer_tx // 32)
                    check_args = (
                        table_desc if table_box else None,
                        token_desc if table_box else None,
                        token_codes,
                        source,
                        B_scale,
                        ahead,
                        ahead_tile,
                        check_codes,
                        check_full,
                        check_empty,
                    )
                    if T.And(tables, producer_warp == 0):
                        copy_check(*check_args, pid, 0)
                    for wave in T.serial(waves):
                        task_id = num_sms * wave + pid
                        # Skipped tasks must advance neither role's barriers.
                        walk(source, task_id, cursor)
                        # Bound to a variable, as in copy_check.
                        running = T.bind(T.And(cursor[cur_g] < num_groups, producer_warp == 0))
                        if running:
                            tile_of(task_id, cursor, tile)
                            g = T.meta_var(tasks.expert(cursor))
                            m_start = T.meta_var(tasks.first_row(cursor, tile))
                            n_start = T.meta_var(tasks.first_col(tile))
                            if tables:
                                # The next task's codes, a task ahead of its check.
                                copy_check(*check_args, task_id + num_sms, check_index + 1)
                                check_index = check_index + 1
                            for kk in T.unroll(scale_k, unroll_factor=k_unroll):
                                slot, phase = ring_position(kk, ring_index)
                                T.barrier_wait(empty[slot], phase ^ 1)
                                if T.shuffle_elect(32):
                                    if prefill:
                                        T.mbarrier_arrive_expect_tx(
                                            full[slot],
                                            rows_width(cursor, tile) * block_k + block_n * packed_k,
                                        )
                                        for box in T.serial(rows_width(cursor, tile) // a_box_rows):
                                            T.tma_load(
                                                a_box_desc,
                                                full[slot],
                                                T.address_of(a_shared[slot, box * a_box_rows, 0]),
                                                kk * block_k,
                                                m_start + box * a_box_rows,
                                                0,
                                            )
                                    elif tables:
                                        T.mbarrier_arrive_expect_tx(
                                            full[slot], block_m * block_k + block_n * packed_k
                                        )
                                    else:
                                        T.mbarrier_expect_tx(
                                            full[slot], block_m * block_k + block_n * packed_k
                                        )
                                    if not prefill:
                                        T.tma_load(
                                            a_load_desc,
                                            full[slot],
                                            T.address_of(a_shared[slot, 0, 0]),
                                            kk * block_k,
                                            *tasks.row_coords(g, m_start),
                                            0,
                                        )
                                    T.tma_load(
                                        b_load_desc,
                                        full[slot],
                                        T.address_of(b_packed[slot, 0, 0]),
                                        kk * packed_k,
                                        n_start,
                                        g,
                                        0,
                                    )
                                if not tables:
                                    # Each lane copies the four B scales of its rows; rows past
                                    # N read the last row, which no stored column uses.
                                    for r in T.unroll(scale_rows_per_lane):
                                        row = r * 32 + producer_tx
                                        b_row = T.meta_var(T.min(n_start + row, n - 1))
                                        T.ptx_cp_async(
                                            T.access_ptr(
                                                b_scale_shared[slot, row * SUB_BLOCKS], "w", 4
                                            ),
                                            T.access_ptr(
                                                B_scale[g, b_row, kk * SUB_BLOCKS], "r", 4
                                            ),
                                            SUB_BLOCKS,
                                        )
                                    # Arrives once each lane's copies land.
                                    T.cp_async_barrier_noinc(full[slot])
                            ring_index = ring_index + (1 if static_ring else scale_k)
                        if prefill:
                            converting = T.bind(
                                T.And(
                                    cursor[cur_g] < num_groups,
                                    T.And(producer_warp >= 1, producer_warp <= converter_warps),
                                )
                            )
                            if converting:
                                tile_of(task_id, cursor, tile)
                                table = check_index % 2
                                T.barrier_wait(check_full[table], check_index // 2 & 1)
                                # The task's token table: row kk holds each token's scale of K
                                # step kk, token t = 8 i + 2 q + e at q * token_run + 2 i + e, so
                                # the scales a math thread's accumulators take are contiguous.
                                # Converter thread c takes codes c, c + converter threads, ...,
                                # a warp's reads running along a token's row; ``folds`` gets
                                # whether every code of a token of the task is 0 or code_fast,
                                # the codes a folded task's promotion takes.
                                converter_tx = producer_tx - 32
                                token_rows = cursor[CURSOR.rows] - tile[0] * block_m
                                token_codes_fast = T.alloc_var("int32", init=1)
                                for j in T.unroll(
                                    block_m * scale_k // (converter_warps * 32), unroll_factor=4
                                ):
                                    entry = converter_tx + converter_warps * 32 * j
                                    token = entry // scale_k
                                    code = T.cast(token_codes[table, entry], "uint32")
                                    token_codes_fast = token_codes_fast & T.cast(
                                        T.Or(token >= token_rows, T.Or(code == 0, code_fast(code))),
                                        "int32",
                                    )
                                    token_slices[
                                        table,
                                        entry % scale_k * token_row
                                        + token % 8 // 2 * token_run
                                        + token // 8 * 2
                                        + token % 2,
                                    ] = e8m0_value(code)
                                folds = T.call_extern(
                                    "int32",
                                    "tileops::mxfp4_all_threads",
                                    token_codes_fast,
                                    convert_barrier,
                                    converter_warps * 32,
                                )
                                if producer_tx == 32:
                                    token_flags[table] = folds
                                warp_arrive(tables_ready, table)
                                check_index = check_index + 1
                else:
                    T.inc_max_nreg(math_regs)
                    # The warp-group's weight rows of the tile: 64 a block. Read off ``tx``,
                    # whose bounds keep the shared indices it enters 32-bit.
                    wg_row0 = tx // WARPGROUP_THREADS * (WGMMA_ROWS * wg_blocks)

                    for wave in T.serial(waves):
                        task_id = num_sms * wave + pid
                        walk(source, task_id, cursor)
                        # Bound to a variable, as in copy_check.
                        running = T.bind(cursor[cur_g] < num_groups)
                        if running:
                            tile_of(task_id, cursor, tile)
                            g = T.meta_var(tasks.expert(cursor))
                            m_start = T.meta_var(tasks.first_row(cursor, tile))
                            n_start = T.meta_var(tasks.first_col(tile))
                            if prefill:
                                task_width = T.meta_var(rows_width(cursor, tile))
                            T.clear(final)
                            # Whether every weight scale the task reads lies in [2 ** -63,
                            # 2 ** 63] and, under e8m0 scales, every step of every weight row
                            # folds exactly. A variable: an expression would be inlined into its
                            # use, past later writes of what it reads.
                            fast = T.alloc_var("int32")
                            # With the tables a step's weight scales are the task's code
                            # table's (and, with it by TMA, its token scales the token table's);
                            # otherwise the ring slot's. The table is the task's
                            # for the whole task (bound here, check_index moves at its end).
                            table = T.meta_var(check_index % 2)
                            if prefill:
                                token_at = T.meta_var(
                                    lambda kk, slot, t=table: token_slices[t, kk * token_row + slot]
                                )
                            elif table_box:
                                token_at = T.meta_var(
                                    lambda token, kk, t=table: token_codes[t, token * scale_k + kk]
                                )
                            else:
                                token_at = A_scale
                            if tables:
                                scale_at = T.meta_var(
                                    lambda slot, kk, row, i, t=table: check_codes[
                                        t, table_index(row, kk, scale_k, table_box, block_n)
                                    ]
                                )
                            elif e8m0:
                                # A ring stage's codes, a word a row.
                                stage_words = T.make_tensor_from_addr(
                                    T.access_ptr(b_scale_shared[0, 0], "r"),
                                    (num_stages * block_n,),
                                    "uint32",
                                    storage_scope="shared",
                                )
                                scale_at = T.meta_var(
                                    lambda slot, kk, row, i, w=stage_words: w[slot * block_n + row]
                                )
                            else:
                                scale_at = T.meta_var(
                                    lambda slot, kk, row, i: b_scale_shared[
                                        slot, row * SUB_BLOCKS + i
                                    ]
                                )
                            scanned = T.alloc_local((1,), "int32")
                            scanned[0] = 1
                            if prefill:
                                T.barrier_wait(check_full[check_index % 2], check_index // 2 & 1)
                                T.barrier_wait(tables_ready[check_index % 2], check_index // 2 & 1)
                                for block in blocks:
                                    # Each block's scan shuffles over the whole warp: a warp vote
                                    # on the scans before it runs the next block's on every lane
                                    # of a warp or on none.
                                    if block == 0:
                                        rows_ref(
                                            check_codes,
                                            table,
                                            wg_row0,
                                            n_start,
                                            tx,
                                            refs,
                                            0,
                                            scanned,
                                        )
                                    elif T.all_sync(scanned[0]) != 0:
                                        rows_ref(
                                            check_codes,
                                            table,
                                            block_row0(wg_row0, block),
                                            n_start,
                                            tx,
                                            refs,
                                            block,
                                            scanned,
                                        )
                                    else:
                                        scanned[0] = 0
                                fast = T.call_extern(
                                    "int32",
                                    "tileops::mxfp4_all_threads",
                                    T.And(scanned[0] != 0, token_flags[check_index % 2] != 0),
                                    check_barrier,
                                    math_threads,
                                )
                            else:
                                if tables:
                                    T.barrier_wait(
                                        check_full[check_index % 2], check_index // 2 & 1
                                    )
                                rows_fast(
                                    B_scale, check_codes, table, wg_row0, g, n_start, tx, scanned
                                )
                                fast = T.call_extern(
                                    "int32",
                                    "tileops::mxfp4_all_threads",
                                    scanned[0],
                                    check_barrier,
                                    math_threads,
                                )
                            if not prefill:
                                load_token_scales(token_at, token_scales, g, m_start, 0, tx)
                            steps_args = (
                                token_at,
                                b_packed,
                                scale_at,
                                token_slices,
                                token_scales,
                                final,
                                step,
                                frags0,
                                scales0,
                                frags1,
                                scales1,
                                full,
                                empty,
                                ring_index,
                                a_shared,
                                wg_row0,
                                g,
                                m_start,
                                tx,
                            )
                            if fast != 0:
                                if prefill:
                                    for width in widths:
                                        if task_width == width:
                                            task_steps(*steps_args, True, False, refs, width)
                                    # Each row times 2 ** (ref - 127), the scale its steps
                                    # left out.
                                    for block in blocks:
                                        for r in T.unroll(2):
                                            row_scale = T.reinterpret(
                                                T.cast(T.max(refs[2 * block + r], 1), "uint32")
                                                << 23,
                                                "float32",
                                            )
                                            for i in T.unroll(block_m // 8):
                                                for e in T.unroll(2):
                                                    reg = block * fragment_regs + 4 * i + 2 * r + e
                                                    final[reg] = final[reg] * row_scale
                                else:
                                    task_steps(*steps_args, e8m0, False, refs, block_m)
                            else:
                                task_steps(*steps_args, False, True, refs, block_m)
                            ring_index = ring_index + (1 if static_ring else scale_k)
                            # The previous task's output stores, issued by some math threads
                            # and read by all on a tight tail, must be done with shared_c
                            # before any math thread rewrites it.
                            if tx < store_count:
                                T.tma_store_wait(0)
                            T.sync_threads(barrier_id=reuse_barrier, arrive_count=math_threads)
                            if tables:
                                # Every math thread has decoded the task's last step (the
                                # barrier above): its table goes back to the producer.
                                if tx == 0:
                                    T.barrier_arrive(check_empty[check_index % 2])
                                check_index = check_index + 1
                            # Transposed into the staging tile: token t, column c at box c / 64,
                            # row t, 16-byte chunk (c % 64) / 8 ^ (t % 8), as the 128B-swizzled
                            # TMA store of 64-column boxes of block_m rows reads it.
                            for block in blocks:
                                for i in T.unroll(block_m // 8):
                                    for e in T.unroll(4):
                                        column = (
                                            block_row0(wg_row0, block)
                                            + tx // 32 % 4 * 16
                                            + tx % 32 // 4
                                            + e // 2 * 8
                                        )
                                        token = i * 8 + tx % 4 * 2 + e % 2
                                        shared_c[
                                            column // 64 * block_m * 64
                                            + token * 64
                                            + ((column % 64 // 8 ^ token) & 7) * 8
                                            + column % 8
                                        ] = T.cast(
                                            final[block * fragment_regs + i * 4 + e], cd_dtype
                                        )
                            T.fence_proxy_async()
                            T.sync_threads(barrier_id=staged_barrier, arrive_count=math_threads)
                            tasks.store_tile(
                                output_desc,
                                shared_c,
                                C,
                                cursor,
                                tile,
                                _STORE_BOX_COLS,
                                store_count,
                                tx,
                                math_threads,
                            )
                    if tx < store_count:
                        T.tma_store_wait(0)

        return _moe_grouped_gemm_mxfp4_main

    return _moe_grouped_gemm_mxfp4_func


def _shared_decode_smem_bytes(block_n: int, num_stages: int, scale_k: int) -> int:
    """Bytes of a shared-decode config: the ring of fp8 token rows, the packed-weight and
    decoded fp8 stages, two tasks' weight-code and token-code tables (1024 bytes of alignment),
    two tasks' row references, column scales and flags, the bfloat16 output tile and the
    barriers."""
    kernel = MoEGroupedGEMMMXFP4SharedDecodeKernel
    block_m = kernel._TILE_ROWS
    packed_stages = kernel._PACKED_STAGES
    ring = num_stages * block_m * QUANT_SCALE_BLOCK
    packed = packed_stages * block_n * QUANT_SCALE_BLOCK // 2
    # The decoded fp8 stages are as many as the token ring's.
    decoded = num_stages * block_n * QUANT_SCALE_BLOCK
    tables = 2 * (block_n * scale_k * 4 + block_m * scale_k) + SHARED_BUFFER_ALIGN_BYTES
    task_info = 2 * (2 * block_n * 4 + 4)
    barriers = (4 * num_stages + 2 * packed_stages + 4) * 8
    return ring + packed + decoded + tables + task_info + block_m * block_n * 2 + barriers


def _shared_decode_unroll(num_stages: int) -> int:
    """K steps the shared-decode loops unroll by: twice the least common multiple of the token
    ring's depth ``num_stages``, which the decoded fp8 stages share, and the packed-weight
    stages' depth. Each ring then makes an even number of round trips in the unroll, so every
    stage and barrier phase of a step is a constant."""
    return 2 * math.lcm(num_stages, MoEGroupedGEMMMXFP4SharedDecodeKernel._PACKED_STAGES)


@target_cache(maxsize=32)
def _moe_grouped_gemm_mxfp4_shared_decode_kernel(
    num_groups: int,
    n: int,
    k: int,
    sm_count: int,
    smem_limit: int,
    metadata_kind: str,
    alignment: int,
) -> Callable:
    """Build a persistent MXFP4 grouped GEMM over aligned contiguous rows under e8m0 scales that
    decodes each weight tile once into shared memory."""
    cur_g = CURSOR.g
    block_k = QUANT_SCALE_BLOCK
    packed_k = block_k // 2
    scale_k = k // block_k
    table_box = _table_box(scale_k)

    # The kernel orders its shared memory itself, through its mbarriers and named barriers.
    # Why: TileLang 0.1.16's thread-sync pass refuses to compile, wanting a sync inside a
    # branch whose threads are not warp-uniform.
    @tilelang.jit(
        pass_configs={
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "--use_fast_math",
            *csrc_include(
                "pack.h", "moe_grouped_gemm_fp8_helper.h", "moe_grouped_gemm_mxfp4_helper.h"
            ),
        ],
    )
    def _moe_grouped_gemm_mxfp4_shared_decode_func(
        block_m: int, block_n: int, num_stages: int, num_sms: int
    ) -> Callable:
        MoEGroupedGEMMMXFP4SharedDecodeKernel._checked_config(
            (block_m, block_n, num_stages, num_sms),
            sm_count=sm_count,
            smem_limit=smem_limit,
            alignment=alignment,
            scale_k=scale_k,
        )
        packed_stages = MoEGroupedGEMMMXFP4SharedDecodeKernel._PACKED_STAGES
        # The decode warps fill decoded stages as far ahead as the token rows are loaded, so
        # step kk's decoded stage and token slot share an index and a phase.
        decoded_stages = num_stages
        tasks = table_task_walk(
            num_groups=num_groups,
            block_m=block_m,
            block_n=block_n,
            n=n,
            num_sms=num_sms,
            max_m=None,
            packing="aligned",
            metadata_kind=metadata_kind,
            alignment=alignment,
        )
        m = tasks.m
        walk, tile_of = tasks.walk, tasks.tile_of
        copy_code_tables = _code_tables_copy(
            tasks,
            block_m=block_m,
            block_n=block_n,
            scale_k=scale_k,
            table_box=table_box,
        )
        math_threads = block_m // WGMMA_ROWS * WARPGROUP_THREADS
        math_warps = math_threads // 32
        fragment_regs = WGMMA_ROWS * block_n // WARPGROUP_THREADS
        store_count = block_n // _STORE_BOX_COLS
        # Named barriers: the math threads' shared_c free to restage and shared_c staged, and
        # the decode threads' vote on a task's fold.
        reuse_barrier, staged_barrier, vote_barrier = 12, 13, 14
        # Producer warp-groups: their first warp issues the TMA loads, the other seven decode,
        # two to each scheduler but one, so one decode warp's dependent chain issues while the
        # other's waits.
        producer_groups = 2
        decode_warps = producer_groups * 4 - 1
        # Registers of a math thread: a step's and the task's 64 accumulators. The producer
        # threads take what the register file leaves.
        math_regs = 168
        decode_threads = decode_warps * 32
        # Decode units (a sub-block of a weight row) a decode thread takes each step: as many
        # whole units as every thread takes, then 16-value halves of the units left to threads
        # [0, half_threads). With 512 units on 224 threads, warps 0-3 take 2.5 units a lane and
        # warps 4-6 take 2.
        whole_units = SUB_BLOCKS * block_n // decode_threads
        half_threads = 2 * (SUB_BLOCKS * block_n - whole_units * decode_threads)
        assert half_threads <= decode_threads, "a decode thread takes at most one half unit"
        unit_slots = whole_units + (half_threads > 0)
        producer_threads = producer_groups * WARPGROUP_THREADS
        producer_regs = (
            (SM90_REGISTERS - math_threads * math_regs)
            // producer_threads
            // SETMAXNREG_GRANULARITY
            * SETMAXNREG_GRANULARITY
        )

        # Every ring makes an even number of round trips a task and the K loop unrolls by
        # ``unroll``, so each step's stage and barrier phase in every ring are constants.
        unroll = _shared_decode_unroll(num_stages)

        def position(kk, depth):
            """Stage and barrier phase of a task's K step ``kk`` in a ring of ``depth``."""
            return kk % depth, (kk // depth) % 2

        @T.macro
        def copy_tables(
            table_desc,
            token_desc,
            source,
            ahead,
            ahead_tile,
            task_id,
            tab_full,
            tab_empty,
            codes,
            token_codes,
            index,
        ):
            """Copy the weight and token codes of the first task from ``task_id`` on, a wave
            apart, that runs (``ahead`` walked on to it) into tables ``index % 2`` once both
            consuming roles have released them."""
            tasks.walk_to_running(source, task_id, ahead, ahead_tile)
            if ahead[cur_g] < num_groups:
                copy_code_tables(
                    table_desc,
                    token_desc,
                    codes,
                    token_codes,
                    tab_full,
                    tab_empty,
                    index,
                    ahead,
                    ahead_tile,
                )

        @T.macro
        def scan_task(codes, token_codes, refs, column_scales, buf, last, decode_tx, fast):
            """Whether table ``buf``'s task folds, into ``fast[0]``, and each weight row's reference.
            Decode thread ``decode_tx`` scans weight rows ``decode_tx + decode_threads j`` and
            token rows ``decode_threads - 1 - decode_tx + decode_threads j``, so the two kinds of
            row fall to different threads; a weight row past ``last`` (past N) reads row
            ``last``. A weight row folds when its codes are ``code_fast`` (no product of a step
            under its token scale overflows or flushes) and span at most 11 binades; its
            reference, the largest less 6, goes to ``refs`` and 2 ** (ref - 127) to
            ``column_scales``. A token row folds when each code is 0 (2 ** -127, which the
            promotion flushes to zero, as the register-fragment path does) or ``code_fast``."""
            fast[0] = 1
            scan = T.alloc_local((3,), "uint32")
            words = T.alloc_local((4,), "uint32")
            for j in T.unroll(-(-block_n // decode_threads)):
                row = decode_tx + decode_threads * j
                if row < block_n:
                    scan[0] = 0
                    scan[1] = 0
                    scan[2] = 255
                    for c in T.unroll(scale_k // 4):
                        at = table_index(T.min(row, last), 4 * c, scale_k, table_box, block_n)
                        for v in T.vectorized(4):
                            words[v] = codes[buf, at + v]
                        for v in T.unroll(4):
                            scan_word(words[v], scan)
                    fast[0] = fast[0] & T.cast(
                        T.And(
                            scan[1] - scan[2] <= 11,
                            T.And(code_fast(scan[1]), code_fast(scan[2])),
                        ),
                        "int32",
                    )
                    ref = T.cast(scan[1], "int32") - 6
                    refs[buf, row] = ref
                    column_scales[buf, row] = T.reinterpret(
                        T.cast(T.max(ref, 1), "uint32") << 23, "float32"
                    )
            token_bytes = T.alloc_local((16,), "uint8")
            for j in T.unroll(-(-block_m // decode_threads)):
                row = decode_threads - 1 - decode_tx + decode_threads * j
                if row < block_m:
                    for c in T.unroll(scale_k // 16):
                        for v in T.vectorized(16):
                            token_bytes[v] = token_codes[buf, row * scale_k + 16 * c + v]
                        for v in T.unroll(16):
                            code = T.cast(token_bytes[v], "uint32")
                            fast[0] = fast[0] & T.cast(T.Or(code == 0, code_fast(code)), "int32")

        @T.macro
        def decode_stage(b_packed, b_decoded, packed_slot, stage, luts, decode_tx):
            """A K step's weights, decoded by thread ``decode_tx`` from packed stage
            ``packed_slot`` (rows of 64 bytes) into decoded stage ``stage``: rows of 128 bytes
            under the 128B swizzle an SS WGMMA descriptor reads (16-byte chunk c of row r at
            chunk c ^ (r % 8)), each unit under its magnitude words in ``luts``."""
            packed = T.make_tensor_from_addr(
                T.access_ptr(b_packed[packed_slot, 0, 0], "r"),
                (block_n * packed_k // 4,),
                "uint32",
                storage_scope="shared.dyn",
            )
            decoded = T.make_tensor_from_addr(
                T.access_ptr(b_decoded[stage, 0, 0], "w"),
                (block_n * block_k // 4,),
                "uint32",
                storage_scope="shared.dyn",
            )
            words = T.alloc_local((4 * whole_units + 2,), "uint32")
            out = T.alloc_local((8,), "uint32")
            # Every load issued before any is used.
            for j in T.unroll(whole_units):
                for v in T.vectorized(4):
                    words[4 * j + v] = packed[(decode_tx + decode_threads * j) * 4 + v]
            # A build-time test of the halves, then a run-time one of the thread.
            if half_threads > 0:  # noqa: SIM102
                if decode_tx < half_threads:
                    for v in T.vectorized(2):
                        words[4 * whole_units + v] = packed[
                            whole_units * decode_threads * 4 + decode_tx * 2 + v
                        ]
            for j in T.unroll(whole_units):
                unit = decode_tx + decode_threads * j
                row = unit // 4
                # The sub-block's 32 codes as 32 e4m3 bytes in k order, two 16-byte chunks. Word i
                # holds eight codes, k = 2b in byte b's low nibble and 2b + 1 in its high one; they
                # become words 2i (k 0..3) and 2i + 1 (k 4..7). The magnitudes come from the byte
                # row {high, low} of the unit's LUT words (``magnitudes``). A code's sign is bit 3
                # of its nibble: a high nibble's is its byte's top bit already, and
                # ``code_word << 4`` moves a low nibble's there, so a byte permutation of the two
                # words interleaves the signs in k order.
                for i in T.unroll(4):
                    code_word = T.meta_var(words[4 * j + i])
                    magnitude_codes = T.meta_var(code_word & T.uint32(0x77777777))
                    low_signs = T.meta_var(code_word << 4)
                    low_word = prmt(luts[2 * j], luts[2 * j + 1], magnitude_codes) | (
                        prmt(low_signs, code_word, T.uint32(0x5140)) & T.uint32(0x80808080)
                    )
                    high_word = prmt(luts[2 * j], luts[2 * j + 1], magnitude_codes >> 16) | (
                        prmt(low_signs, code_word, T.uint32(0x7362)) & T.uint32(0x80808080)
                    )
                    out[2 * i] = low_word
                    out[2 * i + 1] = high_word
                for h in T.unroll(2):
                    for v in T.vectorized(4):
                        decoded[row * 32 + ((2 * (unit % 4) + h ^ row) & 7) * 4 + v] = out[
                            4 * h + v
                        ]
            # A build-time test of the halves, then a run-time one of the thread.
            if half_threads > 0:  # noqa: SIM102
                if decode_tx < half_threads:
                    unit = whole_units * decode_threads + decode_tx // 2
                    row = unit // 4
                    # Words 4 whole_units + i as the whole units' are.
                    for i in T.unroll(2):
                        code_word = T.meta_var(words[4 * whole_units + i])
                        magnitude_codes = T.meta_var(code_word & T.uint32(0x77777777))
                        low_signs = T.meta_var(code_word << 4)
                        low_word = prmt(
                            luts[2 * whole_units], luts[2 * whole_units + 1], magnitude_codes
                        ) | (prmt(low_signs, code_word, T.uint32(0x5140)) & T.uint32(0x80808080))
                        high_word = prmt(
                            luts[2 * whole_units], luts[2 * whole_units + 1], magnitude_codes >> 16
                        ) | (prmt(low_signs, code_word, T.uint32(0x7362)) & T.uint32(0x80808080))
                        out[2 * i] = low_word
                        out[2 * i + 1] = high_word
                    for v in T.vectorized(4):
                        decoded[row * 32 + ((2 * (unit % 4) + decode_tx % 2 ^ row) & 7) * 4 + v] = (
                            out[v]
                        )

        @T.macro
        def task_steps(
            fold,
            buf,
            a_shared,
            b_decoded,
            wg_offset,
            token_codes,
            codes,
            token_words,
            tokens,
            step,
            final,
            full,
            empty,
            decoded_full,
            decoded_empty,
            acc_row0,
            tx,
        ):
            """A task's K steps, each its WGMMAs, the release of its stages and its promotion: all
            four sub-blocks at once when ``fold``, sub-block by sub-block otherwise. Folded, a
            token scale is its code shifted into a float's exponent, 0.0 at code 0, which the
            promotion takes like ``e8m0_value``'s 2 ** -127 because --use_fast_math flushes that
            subnormal."""
            # The task's token codes as words of four steps.
            token_code_words = T.make_tensor_from_addr(
                T.access_ptr(token_codes[buf, 0], "r"),
                (block_m * scale_k // 4,),
                "uint32",
                storage_scope="shared.dyn",
            )
            for kk in T.unroll(scale_k, unroll_factor=unroll):
                slot, phase = position(kk, num_stages)
                stage, stage_phase = position(kk, decoded_stages)
                # The token codes of the thread's two accumulator rows, four steps a word.
                if kk % 4 == 0:
                    for r in T.unroll(2):
                        token_words[r] = token_code_words[((acc_row0 + 8 * r) * scale_k + kk) // 4]
                for r in T.unroll(2):
                    code = code_byte(token_words[r], kk % 4)
                    if fold:
                        tokens[r] = T.reinterpret(code << 23, "float32")
                    else:
                        tokens[r] = e8m0_value(code)
                T.barrier_wait(full[slot], phase)
                T.barrier_wait(decoded_full[stage], stage_phase)
                a_operand = T.meta_var(T.access_ptr(a_shared[slot, wg_offset, 0], "r"))
                b_operand = T.meta_var(T.access_ptr(b_decoded[stage, 0, 0], "r"))
                if fold:
                    T.call_extern(
                        "handle",
                        f"tileops::moe_fp8_wgmma_64x128_by_128xN_lo<{block_n}>",
                        step.data,
                        T.call_extern(
                            "uint32",
                            "tileops::moe_fp8_wgmma_desc_lo",
                            T.address_of(a_shared[slot, wg_offset, 0]),
                        ),
                        T.call_extern(
                            "uint32",
                            "tileops::moe_fp8_wgmma_desc_lo",
                            T.address_of(b_decoded[stage, 0, 0]),
                        ),
                    )
                    T.wait_wgmma(0)
                    if tx % 32 == 0:
                        T.barrier_arrive(empty[slot])
                        T.barrier_arrive(decoded_empty[stage])
                    T.call_extern(
                        "handle",
                        f"tileops::moe_fp8_promote<{block_n}>",
                        step.data,
                        final.data,
                        tokens[0],
                        tokens[1],
                        T.float32(1.0),
                    )
                else:
                    pair = tx % 4 * 2
                    for sub_block in T.unroll(SUB_BLOCKS):
                        # K32 slice ``sub_block`` alone, overwriting ``step``.
                        with T.sblock("mxfp4_wgmma_slice"):
                            T.reads()
                            T.writes()
                            T.sblock_attr({"lexical_alloc_scope": 1})
                            a_descriptor = T.alloc_wgmma_desc()
                            b_descriptor = T.alloc_wgmma_desc()
                            T.initialize_wgmma_descriptor(a_descriptor, a_operand, 1, 1, 64)
                            T.initialize_wgmma_descriptor(b_descriptor, b_operand, 1, 1, 64)
                            T.warpgroup_fence_operand(step, num_regs=fragment_regs)
                            T.warpgroup_arrive()
                            T.ptx_wgmma_ss(
                                "float32",
                                f"m64n{block_n}k32",
                                True,
                                True,
                                "float8_e4m3fn",
                                "float8_e4m3fn",
                                "float32",
                                a_descriptor.data,
                                sub_block * 2,
                                b_descriptor.data,
                                sub_block * 2,
                                step.data,
                                0,
                                0,
                                1,
                                1,
                            )
                            T.warpgroup_commit_batch()
                            T.warpgroup_fence_operand(step, num_regs=fragment_regs)
                        T.wait_wgmma(0)
                        # Each column (weight row) under its code of the sub-block.
                        for i in T.unroll(block_n // 8):
                            for e in T.unroll(2):
                                weight = e8m0_value(
                                    code_byte(
                                        codes[
                                            buf,
                                            table_index(
                                                i * 8 + pair + e, kk, scale_k, table_box, block_n
                                            ),
                                        ],
                                        sub_block,
                                    )
                                )
                                for h in T.unroll(2):
                                    reg = 4 * i + 2 * h + e
                                    final[reg] = final[reg] + scaled_exact(
                                        step[reg], weight, tokens[h]
                                    )
                    if tx % 32 == 0:
                        T.barrier_arrive(empty[slot])
                        T.barrier_arrive(decoded_empty[stage])

        @T.prim_func
        def _moe_grouped_gemm_mxfp4_shared_decode_main(
            A: T.Tensor((m, k), "float8_e4m3fn"),  # type: ignore
            A_scale: T.Tensor((m, scale_k), "uint8"),  # type: ignore
            B: T.Tensor((num_groups, n, k // 2), "uint8"),  # type: ignore
            B_scale: T.Tensor((num_groups, n, k // B_SCALE_BLOCK), "uint8"),  # type: ignore
            layout: T.Tensor((m,) if metadata_kind == "per_row" else (num_groups,), "int32"),  # type: ignore
            C: T.Tensor((m, n), "bfloat16"),  # type: ignore
        ) -> None:
            with T.Kernel(num_sms, threads=math_threads + producer_threads) as (pid,):
                a_shared = T.alloc_shared((num_stages, block_m, block_k), "float8_e4m3fn")
                b_packed = T.alloc_shared((packed_stages, block_n, packed_k), "uint8")
                b_decoded = T.alloc_shared((decoded_stages, block_n, block_k), "float8_e4m3fn")
                shared_c = T.alloc_shared((block_m * block_n,), "bfloat16")
                # Words: a byte buffer of 2 * 32768 overflows TVM's 16-bit vector lanes.
                codes = T.alloc_shared((2, block_n * scale_k), "uint32")
                token_codes = T.alloc_shared((2, block_m * scale_k), "uint8")
                # A task's row references, column scales and fold flag, which the decode threads
                # write. scope="shared": a shared.dyn store here makes TileLang fence it against
                # the TMA writes with a barrier one warp cannot complete.
                refs = T.alloc_shared((2, block_n), "int32", scope="shared")
                column_scales = T.alloc_shared((2, block_n), "float32", scope="shared")
                flags = T.alloc_shared((2,), "int32", scope="shared")
                T.annotate_layout(
                    {
                        a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                        b_decoded: tilelang.layout.make_swizzled_layout(b_decoded),
                    }
                )
                step = T.alloc_local((fragment_regs,), "float32")
                final = T.alloc_local((fragment_regs,), "float32")
                tokens = T.alloc_local((2,), "float32")
                # The token codes of a math thread's two accumulator rows, four steps a word.
                token_words = T.alloc_local((2,), "uint32")
                unit_refs = T.alloc_local((unit_slots,), "int32")
                # Two magnitude byte-row words a unit (mxfp4_decode_luts).
                luts = T.alloc_local((2 * unit_slots,), "uint32")
                # A token-row stage is full once its TMA bytes land; the math warps release it.
                full = T.alloc_barrier([1] * num_stages)
                empty = T.alloc_barrier([math_warps] * num_stages)
                packed_full = T.alloc_barrier([1] * packed_stages)
                packed_empty = T.alloc_barrier([decode_warps] * packed_stages)
                decoded_full = T.alloc_barrier([decode_warps] * decoded_stages)
                decoded_empty = T.alloc_barrier([math_warps] * decoded_stages)
                tab_full = T.alloc_barrier([1, 1])
                tab_empty = T.alloc_barrier([decode_warps + math_warps] * 2)
                ahead = T.alloc_local((tasks.cursor_len,), "int32")
                ahead_tile = T.alloc_local((2,), "int32")
                cursor = T.alloc_local((tasks.cursor_len,), "int32")
                tile = T.alloc_local((2,), "int32")
                # Each role's count of the tasks it has run. Not the wave index: a skipped task
                # advances no barrier.
                task_index = T.alloc_var("int32", init=0)
                # A decode thread's vote on its scan of the task's codes.
                scanned = T.alloc_local((1,), "int32")
                for i in T.unroll(tasks.cursor_len):
                    cursor[i] = 0
                    ahead[i] = 0
                tx = T.get_thread_binding()
                source = tasks.prepare(layout, tx, math_threads + producer_threads)
                waves = tasks.waves(source, pid, num_sms)
                # Rows of 64 packed bytes, unswizzled: a decode warp reads 512 consecutive bytes.
                output_desc, a_load_desc, b_load_desc = _tile_descriptors(
                    tasks, A, B, C, n, k, TMA_SWIZZLE_NONE
                )
                token_desc, table_desc = _code_descriptors(
                    tasks, A_scale, B_scale, scale_k, table_box
                )

                if tx >= math_threads:
                    T.dec_max_nreg(producer_regs)
                    producer_tx = tx - math_threads
                    producer_warp = warp_uniform(producer_tx // 32)
                    if producer_warp == 0:
                        copy_tables(
                            table_desc,
                            token_desc,
                            source,
                            ahead,
                            ahead_tile,
                            pid,
                            tab_full,
                            tab_empty,
                            codes,
                            token_codes,
                            0,
                        )
                        for wave in T.serial(waves):
                            task_id = num_sms * wave + pid
                            walk(source, task_id, cursor)
                            if cursor[cur_g] < num_groups:
                                tile_of(task_id, cursor, tile)
                                g = T.meta_var(tasks.expert(cursor))
                                m_start = T.meta_var(tasks.first_row(cursor, tile))
                                n_start = T.meta_var(tasks.first_col(tile))
                                for kk in T.unroll(scale_k, unroll_factor=unroll):
                                    packed_slot, packed_phase = position(kk, packed_stages)
                                    T.barrier_wait(packed_empty[packed_slot], packed_phase ^ 1)
                                    if T.shuffle_elect(32):
                                        T.mbarrier_arrive_expect_tx(
                                            packed_full[packed_slot], block_n * packed_k
                                        )
                                        T.tma_load(
                                            b_load_desc,
                                            packed_full[packed_slot],
                                            T.address_of(b_packed[packed_slot, 0, 0]),
                                            kk * packed_k,
                                            n_start,
                                            g,
                                            0,
                                        )
                                    slot, phase = position(kk, num_stages)
                                    T.barrier_wait(empty[slot], phase ^ 1)
                                    if T.shuffle_elect(32):
                                        T.mbarrier_arrive_expect_tx(full[slot], block_m * block_k)
                                        T.tma_load(
                                            a_load_desc,
                                            full[slot],
                                            T.address_of(a_shared[slot, 0, 0]),
                                            kk * block_k,
                                            m_start,
                                            0,
                                        )
                                    # The next task's codes once this task's step num_stages - 1
                                    # has its slot: by then both consumers are past the task
                                    # before this one.
                                    if kk == num_stages - 1:
                                        copy_tables(
                                            table_desc,
                                            token_desc,
                                            source,
                                            ahead,
                                            ahead_tile,
                                            task_id + num_sms,
                                            tab_full,
                                            tab_empty,
                                            codes,
                                            token_codes,
                                            task_index + 1,
                                        )
                                task_index = task_index + 1
                    else:
                        decode_tx = producer_tx - 32
                        for wave in T.serial(waves):
                            task_id = num_sms * wave + pid
                            walk(source, task_id, cursor)
                            if cursor[cur_g] < num_groups:
                                tile_of(task_id, cursor, tile)
                                n_start = T.meta_var(tasks.first_col(tile))
                                buf = task_index % 2
                                T.barrier_wait(tab_full[buf], task_index // 2 & 1)
                                scan_task(
                                    codes,
                                    token_codes,
                                    refs,
                                    column_scales,
                                    buf,
                                    n - 1 - n_start,
                                    decode_tx,
                                    scanned,
                                )
                                fold = T.call_extern(
                                    "int32",
                                    "tileops::mxfp4_all_threads",
                                    scanned[0],
                                    vote_barrier,
                                    decode_threads,
                                )
                                # The references of the thread's units: whole units decode_tx +
                                # decode_threads j, then the unit of its half; a thread with no
                                # half keeps a clamped reference it never reads.
                                for j in T.unroll(whole_units):
                                    unit_refs[j] = refs[buf, (decode_tx + decode_threads * j) // 4]
                                if half_threads > 0:
                                    unit_refs[whole_units] = refs[
                                        buf,
                                        T.min(
                                            (whole_units * decode_threads + decode_tx // 2) // 4,
                                            block_n - 1,
                                        ),
                                    ]
                                if decode_tx == 0:
                                    flags[buf] = fold
                                for kk in T.unroll(scale_k, unroll_factor=unroll):
                                    packed_slot, packed_phase = position(kk, packed_stages)
                                    stage, stage_phase = position(kk, decoded_stages)
                                    # Each unit's magnitude words: under ``fold`` each carries
                                    # 2 ** (code - ref) of its row's reference. The codes are the
                                    # task's, resident in shared memory, so they are read before
                                    # the step's stages are waited for. A thread with no half
                                    # forms a clamped unit's words it never reads.
                                    # A Python loop: whether a slot is a whole unit is fixed.
                                    for j in tuple(range(unit_slots)):
                                        if j < whole_units:
                                            unit = decode_tx + decode_threads * j
                                        else:
                                            unit = T.min(
                                                whole_units * decode_threads + decode_tx // 2,
                                                SUB_BLOCKS * block_n - 1,
                                            )
                                        code = code_byte(
                                            codes[
                                                buf,
                                                table_index(
                                                    unit // 4, kk, scale_k, table_box, block_n
                                                ),
                                            ],
                                            unit % 4,
                                        )
                                        low_word, high_word = magnitudes(
                                            T.if_then_else(
                                                fold != 0,
                                                code - T.cast(unit_refs[j], "uint32"),
                                                T.uint32(0),
                                            ),
                                            0,
                                        )
                                        luts[2 * j] = low_word
                                        luts[2 * j + 1] = high_word
                                    T.barrier_wait(packed_full[packed_slot], packed_phase)
                                    T.barrier_wait(decoded_empty[stage], stage_phase ^ 1)
                                    decode_stage(
                                        b_packed, b_decoded, packed_slot, stage, luts, decode_tx
                                    )
                                    warp_arrive(packed_empty, packed_slot)
                                    # The WGMMA reads the stage through the async proxy.
                                    T.fence_proxy_async()
                                    warp_arrive(decoded_full, stage)
                                warp_arrive(tab_empty, buf)
                                task_index = task_index + 1
                else:
                    T.inc_max_nreg(math_regs)
                    math_wg_idx = warp_uniform(tx // WARPGROUP_THREADS)
                    math_wg_offset = math_wg_idx * WGMMA_ROWS
                    # Lanes 4i..4i+3 of warp w hold accumulator rows w*16 + i and w*16 + i + 8.
                    acc_row0 = (tx // 32) * 16 + (tx % 32) // 4
                    for wave in T.serial(waves):
                        task_id = num_sms * wave + pid
                        walk(source, task_id, cursor)
                        if cursor[cur_g] < num_groups:
                            tile_of(task_id, cursor, tile)
                            buf = task_index % 2
                            T.clear(final)
                            T.barrier_wait(tab_full[buf], task_index // 2 & 1)
                            # The decode threads set the task's flag before its first stage.
                            T.barrier_wait(decoded_full[0], 0)
                            fold = T.alloc_var("int32")
                            fold = flags[buf]
                            steps_args = (
                                buf,
                                a_shared,
                                b_decoded,
                                math_wg_offset,
                                token_codes,
                                codes,
                                token_words,
                                tokens,
                                step,
                                final,
                                full,
                                empty,
                                decoded_full,
                                decoded_empty,
                                acc_row0,
                                tx,
                            )
                            # One loop a flag, so no step branches on it.
                            if fold != 0:
                                task_steps(True, *steps_args)
                            else:
                                task_steps(False, *steps_args)
                            if fold != 0:
                                # Each column times its row reference's scale.
                                for i in T.unroll(block_n // 8):
                                    for e in T.unroll(2):
                                        column = column_scales[buf, i * 8 + tx % 4 * 2 + e]
                                        final[4 * i + e] = final[4 * i + e] * column
                                        final[4 * i + 2 + e] = final[4 * i + 2 + e] * column
                            # After every lane's last read of the task's codes and column
                            # scales: the release lets the next tables land and the decode
                            # warps rescan.
                            warp_arrive(tab_empty, buf)
                            # The previous task's stores must be done with shared_c.
                            if tx < store_count:
                                T.tma_store_wait(0)
                            T.sync_threads(barrier_id=reuse_barrier, arrive_count=math_threads)
                            T.call_extern(
                                "handle",
                                f"tileops::moe_fp8_stsm_bf16_swizzled<{block_m}, {block_n}>",
                                final.data,
                                T.address_of(shared_c[0]),
                                math_wg_offset,
                            )
                            T.fence_proxy_async()
                            T.sync_threads(barrier_id=staged_barrier, arrive_count=math_threads)
                            tasks.store_tile(
                                output_desc,
                                shared_c,
                                C,
                                cursor,
                                tile,
                                _STORE_BOX_COLS,
                                store_count,
                                tx,
                                math_threads,
                            )
                            task_index = task_index + 1
                    if tx < store_count:
                        T.tma_store_wait(0)

        return _moe_grouped_gemm_mxfp4_shared_decode_main

    return _moe_grouped_gemm_mxfp4_shared_decode_func


def mxfp4_tuning_operands(
    call: MGroupedGEMMMXFP4Call, scale_k: int, rows: tuple, device: torch.device
) -> list:
    """Random ``a`` of shape ``rows`` by K, its scales, packed e2m1 ``b`` and its scales for
    tuning *call*: e8m0 scales as the bytes of codes 123 to 128, as ``forward`` hands the
    program e8m0 codes, float32 scales in ``[0.5, 1.5)``."""

    def scales(*shape):
        if call.scale_dtype == torch.float8_e8m0fnu:
            return torch.randint(123, 129, shape, dtype=torch.uint8, device=device)
        return torch.rand(*shape, device=device) + 0.5

    return [
        torch.randn(*rows, call.k, device=device).to(torch.float8_e4m3fn),
        scales(*rows, scale_k),
        torch.randint(
            0, 256, (call.num_groups, call.n, call.k // 2), dtype=torch.uint8, device=device
        ),
        scales(call.num_groups, call.n, call.k // B_SCALE_BLOCK),
    ]


class MoEGroupedGEMMMXFP4Kernel(GroupedGEMMConfigMixin, Kernel, MGroupedGEMMMXFP4FwdInterface):
    """MXFP4 grouped GEMM over masked expert slabs or contiguous expert rows, on SM90 TMA and
    WGMMA.

    A task whose weight scales lie in ``[2 ** -63, 2 ** 63]`` (under e8m0, each step's spanning
    at most five binades) folds each e8m0 step into one contraction; any other task contracts
    sub-block by sub-block with exact scale products. Rows of a slab past its valid count,
    inside a tile that holds a valid one, are stored like the others with unspecified values;
    rows past ``max_m`` are not written. A count is clamped to ``[0, max_m]``. Contiguous rows
    past an aligned expert's end are its padding and are stored like the others; a tight
    expert's are the next expert's and are not stored. Under aligned packing ``block_m`` divides
    the alignment.

    A config is ``{block_m, block_n, num_stages, num_sms}``: ``block_m`` rows of ``a`` (the
    WGMMA N extent) by ``block_n`` weight rows (a math warp-group per 64). The default rule,
    the autotuning candidates and a caller's config all pass ``config_refusal``.

    A launch of tight rows under e8m0 scales, K a multiple of 2048, past four rows an expert on
    average (a prefill) runs the prefill program instead, on the plan ``prefill_tile`` picks
    from its rows, which tuning does not reach.
    A task there folds when each of its weight rows' codes lie in [64, 190] and span at most
    eleven binades over K and each token code of its own rows is 0 or lies in [64, 190];
    another task contracts sub-block by sub-block, its products split into mantissa and
    exponent.
    """

    supported_archs: list[int] = [90]

    _CONFIG_KEYS: ClassVar[tuple[str, ...]] = ("block_m", "block_n", "num_stages", "num_sms")
    # Row (token) tiles: the WGMMA N extent, a multiple of 8 rows of TMA box.
    _BLOCK_M: ClassVar[tuple[int, ...]] = (8, 16, 32, 64, 128)
    # Weight tiles: one 64-row math warp-group each 64 rows, whole 64-column store boxes; two
    # to four warp-groups, whose register rebalance holds their fragments.
    _BLOCK_N: ClassVar[tuple[int, ...]] = (128, 192, 256)
    # Ring depths. A depth that divides the K steps runs the constant-slot ring.
    _NUM_STAGES: ClassVar[range] = range(2, 9)
    # Kept free below the device's opt-in shared-memory limit for allocator padding
    # ``_smem_bytes`` does not model; no legal config's footprint lies in it.
    _SMEM_HEADROOM: ClassVar[int] = 2048
    _PREFILL_ROWS: ClassVar[int] = 4
    _PREFILL_BLOCK_M: ClassVar[tuple[int, ...]] = (32, 64, 128)
    # Weight tiles of the prefill program: its two math warp-groups each run one or two 64-row
    # blocks.
    _PREFILL_BLOCK_N: ClassVar[tuple[int, ...]] = (128, 256)

    @classmethod
    def config_refusal(
        cls,
        config: Mapping[str, object],
        *,
        sm_count: int,
        smem_limit: int,
        scale_bytes: int,
        scale_k: int,
        alignment: int = 0,
        prefill: bool = False,
    ) -> str | None:
        """Why the builder cannot instantiate *config*, or ``None`` when it can.

        Args:
            config: A candidate config.
            sm_count: The device's SM count, which bounds ``num_sms``: the grid is persistent.
            smem_limit: The shared memory one block may take on the device.
            scale_bytes: Bytes of one scale, 1 (e8m0) or 4 (float32).
            scale_k: The 128-wide K steps, which size the e8m0 check table.
            alignment: An aligned layout's alignment, which ``block_m`` divides; 0 for any
                other layout.
            prefill: Whether the config is of the prefill program, whose ``block_m`` is one
                of ``_PREFILL_BLOCK_M``: its task widths (``_prefill_widths``) are then whole
                16-row TMA boxes and whole 16-token promotions.

        Returns:
            The first violated constraint, or ``None``.
        """
        reason = cls._common_refusal(config, sm_count=sm_count, alignment=alignment)
        if reason is not None:
            return reason
        block_m, block_n, stages, _ = (config[key] for key in cls._CONFIG_KEYS)
        if prefill and block_m not in cls._PREFILL_BLOCK_M:
            return f"the prefill program takes block_m in {cls._PREFILL_BLOCK_M}, got {block_m}"
        if prefill and block_n not in cls._PREFILL_BLOCK_N:
            return f"the prefill program takes block_n in {cls._PREFILL_BLOCK_N}, got {block_n}"
        smem = (
            _prefill_smem_bytes(block_m, block_n, stages, scale_k)
            if prefill
            else _config_smem(block_m, block_n, stages, scale_bytes, scale_k, smem_limit)
        )
        return cls._smem_refusal(smem, smem_limit)

    @classmethod
    def refusal(cls, call: MGroupedGEMMMXFP4Call) -> str | None:
        """The layout, dtypes, extents and scale grids the kernel instantiates, and
        ``walk_refusal``."""
        if call.scale_dtype not in (torch.float8_e8m0fnu, torch.float32):
            return f"reads float8_e8m0fnu or float32 scales, got {call.scale_dtype}"
        if call.k <= 0 or call.k % QUANT_SCALE_BLOCK:
            return f"needs K a positive multiple of {QUANT_SCALE_BLOCK}, got K = {call.k}"
        # The output's TMA store moves rows of whole 16-byte units.
        if call.n % 8:
            return f"needs N a multiple of 8, got N = {call.n}"
        return cls._alignment_refusal(call) or cls.walk_refusal(call) or super().refusal(call)

    @classmethod
    def _least_smem(cls, call: MGroupedGEMMMXFP4Call) -> int:
        """The shared memory of the call's default tile on the shallowest ring, its scales a
        stage at a time."""
        scale_bytes = 1 if call.scale_dtype == torch.float8_e8m0fnu else 4
        block_m, block_n = cls.default_tile(call)
        return _smem_bytes(
            block_m, block_n, min(cls._NUM_STAGES), scale_bytes, call.k // QUANT_SCALE_BLOCK, False
        )

    @classmethod
    def walk_refusal(cls, call: MGroupedGEMMMXFP4Call) -> str | None:
        """Experts whose task-walk state does not fit in shared memory beside ``_least_smem``."""
        room = call.smem_budget - cls._SMEM_HEADROOM - cls._least_smem(call)
        return walk_refusal(call.num_groups, call.packing, call.metadata_kind, room)

    @classmethod
    def entry_for(cls, call: MGroupedGEMMMXFP4Call) -> Entry:
        """One entry for the calls of every row count, built from the first: the program takes
        the rows as a dynamic extent, and the first call's count sizes the tuning rows."""
        return dataclasses.replace(call, m=0), lambda: cls(call)

    def __init__(self, call: MGroupedGEMMMXFP4Call) -> None:
        device_index = call.device_index
        super().__init__(device_index=device_index)
        self.call = call
        self.scale_bytes = 1 if call.scale_dtype == torch.float8_e8m0fnu else 4
        self.scale_k = call.k // QUANT_SCALE_BLOCK
        self.sm_count = self.build_target.sm_count
        self.smem_limit = self._block_smem_limit()
        self.alignment = call.alignment if call.packing == "aligned" else 0
        self._prefill_tiles: dict[int, tuple[int, int, int] | None] = {}
        self.kernel = _moe_grouped_gemm_mxfp4_kernel(
            call.num_groups,
            call.n,
            call.k,
            call.max_m,
            self.scale_bytes == 1,
            self.sm_count,
            self.smem_limit,
            call.packing,
            call.metadata_kind,
            call.alignment,
        )
        self.init_config()

    def _block_smem_limit(self) -> int:
        """The shared memory one block may take beside the call's task-walk state."""
        call = self.call
        walk = walk_smem_bytes(call.num_groups, call.packing, call.metadata_kind)
        return self.build_target.smem_budget - self._SMEM_HEADROOM - walk

    def _refusal_inputs(self) -> dict:
        return {**super()._refusal_inputs(), "scale_bytes": self.scale_bytes}

    def _footprint(self, block_m: int, block_n: int) -> Callable[[int], int]:
        """The shared memory of a ``block_m`` by ``block_n`` tile, by ring depth."""
        return lambda stages: _config_smem(
            block_m, block_n, stages, self.scale_bytes, self.scale_k, self.smem_limit
        )

    @property
    def default_config(self) -> dict:
        # Four warp-groups take a 4-deep ring.
        block_m, block_n = self.default_tile(self.call)
        stages = self._stages_for(self._footprint(block_m, block_n))
        shallow = [s for s in stages if s <= 4]
        return {
            "block_m": block_m,
            "block_n": block_n,
            "num_stages": max(shallow) if block_n == 256 and shallow else max(stages),
            "num_sms": self._balanced_sms(block_m, block_n),
        }

    @classmethod
    def default_tile(cls, call: MGroupedGEMMMXFP4Call) -> tuple[int, int]:
        """The default config's ``(block_m, block_n)``. Every row tile converts its weights once,
        so aligned runs take the tallest tile their alignment allows. A masked slab's tile is
        the narrowest holding twice an expert's mean rows; float32 scales' sub-block path spills
        in four warp-groups."""
        if call.kind == "contiguous":
            # The tile of a call without row alignment; aligned calls keep its block_n.
            unaligned_m, block_n = 64, 128
            alignment = call.alignment if call.packing == "aligned" else 0
            block_m = (
                max(m for m in cls._BLOCK_M if alignment % m == 0) if alignment else unaligned_m
            )
            return block_m, block_n
        rows = 2 * call.max_m / call.num_groups
        block_m = next((m for m in cls._BLOCK_M if m >= rows), max(cls._BLOCK_M))
        groups, sms = call.num_groups, call.sm_count
        occupied = groups * (1 - (1 - 1 / groups) ** call.max_m)
        widths = (192, 256) if call.scale_dtype == torch.float8_e8m0fnu else (192,)
        block_n = min(widths, key=lambda w: math.ceil(occupied * -(-call.n // w) / sms - 1e-9) * w)
        return block_m, block_n

    @property
    def autotune_configs(self) -> list[dict]:
        # A tile wider than N computes only columns it does not store.
        widths = [n for n in self._BLOCK_N if n <= max(self.call.n, min(self._BLOCK_N))]
        heights = [m for m in self._BLOCK_M if self.alignment % m == 0]
        configs = [
            {"block_m": m, "block_n": n, "num_stages": s, "num_sms": sms}
            for m in heights
            for n in widths
            for s in self._stages_for(self._footprint(m, n))
            for sms in sorted({self._balanced_sms(m, n), self.sm_count})
        ]
        return self._legal(configs)

    def _tuning_operands(self, rows: tuple, device) -> list:
        return mxfp4_tuning_operands(self.call, self.scale_k, rows, device)

    def prefill_tile(self, m: int) -> tuple[int, int, int] | None:
        """``(block_m, block_n, num_stages)`` of the prefill program for a launch of ``m`` rows,
        or ``None`` when the launch runs ``config``'s program.

        Tight rows under e8m0 scales whose code tables come by TMA take it past
        ``_PREFILL_ROWS`` rows an expert on average. Its row tile is the shortest of
        ``_PREFILL_BLOCK_M`` that holds twice the mean rows an expert, since routing skews the
        rows. Its ring is the deepest that fits and divides the K steps, no deeper than a
        quarter of them, with the tile's unrolled width loops holding at most 16 steps. Its
        weight tile is the wide one of ``_PREFILL_BLOCK_N`` only when the accumulators fit
        ``_ACCUMULATOR_REGS``, the wide tiles pad N no further, every SM still gets a task and
        the wide ring holds as many weight bytes as the narrow one.

        The plan follows each launch's rows, which the entry's key drops, so tuning does not
        reach it.
        """
        call = self.call
        if (
            call.packing != "tight"
            or self.scale_bytes != 1
            or not _table_box(self.scale_k)
            or m <= self._PREFILL_ROWS * call.num_groups
        ):
            return None
        rows = 2 * m / call.num_groups
        block_m = next(
            (bm for bm in self._PREFILL_BLOCK_M if bm >= rows), self._PREFILL_BLOCK_M[-1]
        )
        if block_m not in self._prefill_tiles:
            unrolled = 16 // len(_prefill_widths(block_m))
            # Each weight tile's deepest ring that fits, 0 for none.
            depth = {
                block_n: max(
                    (
                        s
                        for s in self._NUM_STAGES
                        if self.scale_k % s == 0
                        and s <= min(self.scale_k // 4, unrolled)
                        and _prefill_smem_bytes(block_m, block_n, s, self.scale_k)
                        <= self.smem_limit
                    ),
                    default=0,
                )
                for block_n in self._PREFILL_BLOCK_N
            }
            narrow, wide = self._PREFILL_BLOCK_N
            fragment_regs = WGMMA_ROWS * block_m // WARPGROUP_THREADS
            tiles = lambda width: -(-call.n // width)  # noqa: E731
            block_n = (
                wide
                if _prefill_blocks(wide) * fragment_regs <= _ACCUMULATOR_REGS
                and tiles(wide) * wide == tiles(narrow) * narrow
                and call.num_groups * tiles(wide) >= self.sm_count
                and depth[wide] * wide >= depth[narrow] * narrow
                else narrow
            )
            self._prefill_tiles[block_m] = (
                (block_m, block_n, depth[block_n]) if depth[block_n] else None
            )
        return self._prefill_tiles[block_m]

    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run each expert's block-scaled product over its rows, into *out* if given."""
        if a_scale.dtype == torch.float8_e8m0fnu:
            # The program reads e8m0 codes as bytes.
            a_scale, b_scale = a_scale.view(torch.uint8), b_scale.view(torch.uint8)
        tile = self.prefill_tile(a.shape[0])
        if tile is None:
            return super().forward(a, a_scale, b, b_scale, layout_metadata, out)
        if out is None:
            out = torch.empty((a.shape[0], self.call.n), dtype=torch.bfloat16, device=a.device)
        if out.numel():
            program = self.program(self._compile_prefill, *tile)
            program(a, a_scale, b, b_scale, layout_metadata, out)
        return out

    def _compile_prefill(self, cfg: dict, block_m: int, block_n: int, num_stages: int):
        """The prefill program of tile ``block_m x block_n`` on a ``num_stages``-deep ring."""
        call = self.call
        return _moe_grouped_gemm_mxfp4_kernel(
            call.num_groups,
            call.n,
            call.k,
            call.max_m,
            True,
            self.sm_count,
            self.smem_limit,
            call.packing,
            call.metadata_kind,
            call.alignment,
            prefill=True,
        )(block_m, block_n, num_stages, self.sm_count)


class MoEGroupedGEMMMXFP4SharedDecodeKernel(MoEGroupedGEMMMXFP4Kernel):
    """MXFP4 grouped GEMM over aligned contiguous rows under e8m0 scales that decodes each
    weight tile once into shared memory (``_moe_grouped_gemm_mxfp4_shared_decode_kernel``).

    A task folds each step into one contraction when each of its weight rows' codes lie in
    [64, 190] and span at most eleven binades over K, and each of its token codes, padding
    rows' among them, is 0 or lies in [64, 190]; any other task contracts sub-block by
    sub-block with exact scale products. Rows past an aligned expert's end are its padding and
    are stored like the others.

    A config is ``{block_m, block_n, num_stages, num_sms}`` with ``block_m`` and ``block_n``
    128; ``num_stages`` is the depth of the ring of ``a``'s rows and of the decoded fp8 stages.
    """

    preferred_over: ClassVar[frozenset[str]] = frozenset({"grouped_gemm_mxfp4"})
    # Rows of a tile: two 64-row math warp-groups of tokens, the WGMMA M operand.
    _TILE_ROWS: ClassVar[int] = 2 * WGMMA_ROWS
    # Weight rows of a tile, the WGMMA N extent: a math thread holds a step's and the task's
    # accumulators, 64 floats each.
    _TILE_COLUMNS: ClassVar[int] = 128
    # Stages of packed weights: the decode warps release a stage once they have converted it,
    # ahead of the math warp-groups, so the ring of fp8 token rows sets the loads' lead.
    _PACKED_STAGES: ClassVar[int] = 2
    _BLOCK_M: ClassVar[tuple[int, ...]] = (_TILE_ROWS,)
    _BLOCK_N: ClassVar[tuple[int, ...]] = (_TILE_COLUMNS,)

    @classmethod
    def config_refusal(
        cls,
        config: Mapping[str, object],
        *,
        sm_count: int,
        smem_limit: int,
        scale_k: int,
        alignment: int,
    ) -> str | None:
        """Why the builder cannot instantiate *config*, or ``None`` when it can.

        Args:
            config: A candidate config.
            sm_count: The device's SM count, which bounds ``num_sms``: the grid is persistent.
            smem_limit: The shared memory one block may take on the device.
            scale_k: The 128-wide K steps, which size the code tables.
            alignment: The layout's alignment, which ``block_m`` divides.

        Returns:
            The first violated constraint, or ``None``.
        """
        reason = cls._common_refusal(config, sm_count=sm_count, alignment=alignment)
        if reason is not None:
            return reason
        unroll = _shared_decode_unroll(config["num_stages"])
        if scale_k % unroll:
            return f"unrolls the K steps by {unroll}, which does not divide {scale_k}"
        smem = _shared_decode_smem_bytes(config["block_n"], config["num_stages"], scale_k)
        return cls._smem_refusal(smem, smem_limit)

    @classmethod
    def refusal(cls, call: MGroupedGEMMMXFP4Call) -> str | None:
        """Aligned contiguous runs of whole 128-row tiles under e8m0 scales, K whose token code
        rows (K / 128 bytes) are whole 16-byte TMA units, and the shallowest ring fitting."""
        if call.packing != "aligned" or call.alignment % cls._TILE_ROWS:
            return f"decodes aligned runs of whole {cls._TILE_ROWS}-row tiles"
        if call.scale_dtype != torch.float8_e8m0fnu:
            return f"folds e8m0 scales only, got {call.scale_dtype}"
        scale_k = call.k // QUANT_SCALE_BLOCK
        if call.k % QUANT_SCALE_BLOCK or not _table_box(scale_k):
            return f"loads code tables by TMA, which needs K a multiple of 2048, got K = {call.k}"
        least = cls._least_smem(call)
        room = call.smem_budget - cls._SMEM_HEADROOM
        if least > room:
            return f"takes {least} bytes of shared memory on the shallowest ring, past {room}"
        return super().refusal(call)

    @classmethod
    def _least_smem(cls, call: MGroupedGEMMMXFP4Call) -> int:
        """The shared memory of the decode tile on the shallowest ring."""
        return _shared_decode_smem_bytes(
            cls._TILE_COLUMNS, min(cls._NUM_STAGES), call.k // QUANT_SCALE_BLOCK
        )

    def __init__(self, call: MGroupedGEMMMXFP4Call) -> None:
        Kernel.__init__(self, device_index=call.device_index)
        self.call = call
        self.scale_k = call.k // QUANT_SCALE_BLOCK
        self.sm_count = self.build_target.sm_count
        self.smem_limit = self._block_smem_limit()
        self.alignment = call.alignment
        self.kernel = _moe_grouped_gemm_mxfp4_shared_decode_kernel(
            call.num_groups,
            call.n,
            call.k,
            self.sm_count,
            self.smem_limit,
            call.metadata_kind,
            call.alignment,
        )
        self.init_config()

    def _refusal_inputs(self) -> dict:
        # The decode program's footprint does not read the scale width.
        return GroupedGEMMConfigMixin._refusal_inputs(self)

    @property
    def autotune_configs(self) -> list[dict]:
        # Every ring depth the builder takes: it fits beside the tiles, and its unrolled K loop
        # divides the K steps.
        configs = [
            {
                "block_m": self._TILE_ROWS,
                "block_n": self._TILE_COLUMNS,
                "num_stages": stages,
                "num_sms": self.sm_count,
            }
            for stages in self._NUM_STAGES
        ]
        return self._legal(configs)

    @property
    def default_config(self) -> dict:
        # The deepest ring that fits: it sets how far the loads of a's rows run ahead.
        return max(self.autotune_configs, key=lambda config: config["num_stages"])
