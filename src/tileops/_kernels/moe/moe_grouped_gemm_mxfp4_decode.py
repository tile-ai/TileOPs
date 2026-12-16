"""MXFP4 grouped GEMM for decode-sized calls on SM90: few rows of ``a`` in all.

One CTA computes one 64-row weight tile of one expert against a group of the expert's rows, so
every SM streams weights at once and a run no longer than a group reads its weights once. The
weights are decoded to e4m3 in registers once a K step and contracted with the group's rows on
an fp8 WGMMA chain, as ``moe_grouped_gemm_mxfp4``'s register-fragment path does, step for step.
"""

import dataclasses
from collections.abc import Callable
from typing import ClassVar

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    QUANT_SCALE_BLOCK,
    TMA_DTYPE_UINT8,
    TMA_INTERLEAVE_NONE,
    TMA_L2_PROMOTION_128B,
    TMA_L2_PROMOTION_256B,
    TMA_OOB_FILL_NONE,
    TMA_SWIZZLE_64B,
    TMA_SWIZZLE_128B,
    TMA_SWIZZLE_NONE,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.gemm.common import tma_2d
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import MGroupedGEMMMXFP4Call, MGroupedGEMMMXFP4FwdInterface
from tileops._kernels.moe.layout import layout_rows
from tileops._kernels.moe.moe_grouped_gemm_mxfp4 import (
    B_SCALE_BLOCK,
    SUB_BLOCKS,
    MoEGroupedGEMMMXFP4Kernel,
    code_byte,
    code_fast,
    e8m0_value,
    magnitudes,
    mxfp4_tuning_operands,
    scaled_exact,
    warp_arrive,
    weight_fragments,
    wgmma_rs,
)

__all__ = ["MoEGroupedGEMMMXFP4DecodeKernel"]


def _decode_smem_bytes(num_stages: int, scale_k: int) -> int:
    """Bytes of a config: the ring of row-group and packed-weight stages, its code boxes (a box's
    K steps' e8m0 codes of the weight tile's rows each), the group's token scales, a box's fold
    table and row scales, the run lookup, the vote and the barriers."""
    kernel = MoEGroupedGEMMMXFP4DecodeKernel
    rows = kernel._ROW_TILE * kernel._ROW_TILES
    ring = num_stages * (rows * QUANT_SCALE_BLOCK + WGMMA_ROWS * QUANT_SCALE_BLOCK // 2)
    codes = kernel._CODE_SLOTS * WGMMA_ROWS * kernel._CODE_STEPS * SUB_BLOCKS
    tokens = rows * scale_k * 4
    folds = WGMMA_ROWS * kernel._CODE_STEPS * (SUB_BLOCKS * 8 + 4)
    return ring + codes + tokens + folds + 32 + (2 * num_stages + 1) * 8


@target_cache(maxsize=32)
def _moe_grouped_gemm_mxfp4_decode_kernel(num_groups: int, n: int, k: int) -> Callable:
    """Build the decode MXFP4 grouped GEMM over tight contiguous rows, ``physical_psum``
    metadata and e8m0 scales.

    The grid is one CTA per 64-column weight tile and row of ``a``; the CTA of row ``r`` runs
    when ``r`` starts a group of up to ``_ROW_TILES`` row tiles of its expert's run. A group
    with a step that may not fold is streamed again and contracted sub-block by sub-block.
    """
    kernel = MoEGroupedGEMMMXFP4DecodeKernel
    row_tile, row_tiles, code_steps = kernel._ROW_TILE, kernel._ROW_TILES, kernel._CODE_STEPS
    code_slots = kernel._CODE_SLOTS
    threads, blocks_per_sm = kernel._THREADS, kernel._BLOCKS_PER_SM
    # TileLang numbers its own named barriers up from 0, so these take the last two.
    tokens_barrier, vote_barrier = 14, 15
    block_k = QUANT_SCALE_BLOCK
    packed_k = block_k // 2
    scale_k = k // block_k
    block_n = WGMMA_ROWS
    math_threads = WARPGROUP_THREADS
    tile_bytes = row_tile * block_k
    group_bytes = tile_bytes * row_tiles
    weight_bytes = block_n * packed_k
    code_bytes = block_n * code_steps * SUB_BLOCKS

    # The kernel orders its shared memory itself, through its mbarriers, named barriers and
    # warp syncs. Why: the thread-sync pass puts a block-wide bar.sync after each shared store,
    # which the producer thread never reaches.
    @tilelang.jit(
        pass_configs={
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "--use_fast_math",
            *csrc_include("pack.h", "moe_grouped_gemm_mxfp4_helper.h"),
        ],
    )
    def _moe_grouped_gemm_mxfp4_decode_func(num_stages: int) -> Callable:
        m = T.dynamic("m")
        rounds = scale_k // num_stages

        @T.macro
        def issue(
            a_desc,
            a_bytes,
            again,
            b_desc,
            s_desc,
            a_shared,
            b_packed,
            codes,
            full,
            empty,
            row,
            n0,
            g,
        ):
            """Stream the group's K steps through the ring in round ``again``: each step's box of
            ``a_bytes`` of rows and its packed weights, and every ``code_steps``-th step the codes
            of that many steps, once the last step that read their box before has released it."""
            for kk in T.serial(scale_k):
                slot = kk % num_stages
                phase = (kk // num_stages + again * rounds) & 1
                reader = kk + again * scale_k - code_steps * code_slots + code_steps - 1
                if T.And(kk % code_steps == 0, reader >= 0):
                    T.barrier_wait(empty[reader % num_stages], (reader // num_stages) & 1)
                T.barrier_wait(empty[slot], phase ^ 1)
                if kk % code_steps == 0:
                    T.mbarrier_arrive_expect_tx(full[slot], a_bytes + weight_bytes + code_bytes)
                    T.tma_load(
                        s_desc,
                        full[slot],
                        T.address_of(codes[(kk + again * scale_k) // code_steps % code_slots, 0]),
                        kk * SUB_BLOCKS,
                        n0,
                        g,
                        0,
                    )
                else:
                    T.mbarrier_arrive_expect_tx(full[slot], a_bytes + weight_bytes)
                T.tma_load(
                    a_desc, full[slot], T.address_of(a_shared[slot, 0, 0]), kk * block_k, row, 0
                )
                T.tma_load(
                    b_desc, full[slot], T.address_of(b_packed[slot, 0, 0]), kk * packed_k, n0, g, 0
                )

        @T.macro
        def decode(fold, again, b_packed, codes, full, frags, scales, fits, kk, fold_table):
            """K step ``kk``'s weight fragments and row scales once its stage has landed: folded,
            or split by sub-block, ``scales`` the rows' two or four each. Folded, at a code box's
            first step lane q of each row quad folds box step q of its rows into ``fold_table``
            (sub-blocks 0 and 1's magnitude words, then 2 and 3's, then the row scales 2 ** top,
            each 64 rows of ``code_steps`` steps) and clears ``fits`` unless that step folds;
            every step reads them back. The warp-group's vote on ``fits`` then covers every row
            and step of the box."""
            T.barrier_wait(full[kk % num_stages], (kk // num_stages + again * rounds) & 1)
            box = (kk + again * scale_k) // code_steps % code_slots
            step = kk % code_steps
            tx = T.get_thread_binding()
            lane = tx % 32
            thread_row = tx // 32 % 4 * 16 + lane // 4
            # Words of one pair of sub-blocks' table: four a row and step.
            pair_words = block_n * code_steps * 4
            # The magnitude words each sub-block of the thread's rows decodes under.
            folds = T.alloc_local((4 * SUB_BLOCKS,), "uint32")
            if fold:
                if step == 0:
                    folds_box = T.alloc_var("int32", init=1)
                    row_folds = T.alloc_local((2 * SUB_BLOCKS,), "uint32")
                    T.sync_warp()
                    for r in T.unroll(2):
                        at = (thread_row + 8 * r) * code_steps + lane % 4
                        word = codes[box, at]
                        top = T.max(
                            T.max(code_byte(word, 0), code_byte(word, 1)),
                            T.max(code_byte(word, 2), code_byte(word, 3)),
                        )
                        low = T.min(
                            T.min(code_byte(word, 0), code_byte(word, 1)),
                            T.min(code_byte(word, 2), code_byte(word, 3)),
                        )
                        # Folds exactly under 2 ** top: code_fast codes at most five binades
                        # apart (e2m1's least value 0.5 times 2 ** -5 is e4m3's least normal).
                        folds_box = folds_box & T.cast(
                            T.And(top - low <= 5, T.And(code_fast(top), code_fast(low))), "int32"
                        )
                        fold_table[2 * pair_words + at] = top << 23
                        for i in T.unroll(SUB_BLOCKS):
                            low_word, high_word = magnitudes(code_byte(word, i), top)
                            row_folds[2 * i] = low_word
                            row_folds[2 * i + 1] = high_word
                        for p in T.unroll(2):
                            for v in T.vectorized(4):
                                fold_table[p * pair_words + at * 4 + v] = row_folds[4 * p + v]
                    fits[0] = fits[0] & folds_box
                    T.sync_warp()
                for r in T.unroll(2):
                    at = (thread_row + 8 * r) * code_steps + step
                    for p in T.unroll(2):
                        for v in T.vectorized(4):
                            folds[8 * r + 4 * p + v] = fold_table[p * pair_words + at * 4 + v]
                    scales[r] = T.reinterpret(fold_table[2 * pair_words + at], "float32")
            else:
                for r in T.unroll(2):
                    word = codes[box, (thread_row + 8 * r) * code_steps + step]
                    for i in T.unroll(SUB_BLOCKS):
                        scales[4 * r + i] = e8m0_value(code_byte(word, i))
                        low_word, high_word = magnitudes(0, 0)
                        folds[8 * r + 2 * i] = low_word
                        folds[8 * r + 2 * i + 1] = high_word
            weight_fragments(
                b_packed,
                kk % num_stages,
                0,
                frags,
                T.meta_var(lambda r, i: (folds[8 * r + 2 * i], folds[8 * r + 2 * i + 1])),
            )

        @T.macro
        def wgmma(built, first, count, a_shared, slot, step, frags):
            """Sub-blocks ``[first, first + count)`` of a K step on the first ``built`` row tiles
            of stage ``slot``, as one chain into ``step``."""
            wgmma_rs(
                step,
                frags,
                T.access_ptr(a_shared[slot, 0, 0], "r"),
                row_tile * built,
                first,
                count,
                1,
            )

        @T.macro
        def promote(fold, built, step, final, scales, tokens, tiles, kk, sub):
            """``final += step * row scale * token scale`` over the warp-group's 64 x row_tile
            accumulators of the first ``tiles`` of ``built`` row tiles: the thread's weight rows
            g and g + 8, its tokens 2 (lane % 4) and the next of each tile, K step ``kk``'s token
            scales. Folded, ``step`` is the chain of the step's four sub-blocks and ``scales``
            the rows' two; split, it is sub-block ``sub`` alone and ``scales`` the rows' four
            each, applied by ``scaled_exact``."""
            pair = T.get_thread_binding() % 4 * 2
            for t in T.unroll(built):
                if t < tiles:
                    for e in T.unroll(4):
                        token = tokens[(kk * row_tiles + t) * row_tile + pair + e % 2]
                        if fold:
                            final[4 * t + e] = (
                                final[4 * t + e] + step[4 * t + e] * scales[e // 2] * token
                            )
                        else:
                            final[4 * t + e] = final[4 * t + e] + scaled_exact(
                                step[4 * t + e], scales[e // 2 * SUB_BLOCKS + sub], token
                            )

        @T.macro
        def run_step(
            fold,
            built,
            again,
            frags,
            scales,
            frags_next,
            scales_next,
            kk,
            a_shared,
            b_packed,
            codes,
            tokens,
            full,
            empty,
            final,
            step,
            fits,
            tiles,
            tx,
            fold_table,
        ):
            """K step ``kk``: its first WGMMAs while the next step's weights decode, then the rest
            of its sub-blocks when split, the release of its stage and its promotion."""
            slot = kk % num_stages
            wgmma(built, 0, SUB_BLOCKS if fold else 1, a_shared, slot, step, frags)
            if kk + 1 < scale_k:
                decode(
                    fold,
                    again,
                    b_packed,
                    codes,
                    full,
                    frags_next,
                    scales_next,
                    fits,
                    kk + 1,
                    fold_table,
                )
            if not fold:
                T.wait_wgmma(0)
                promote(fold, built, step, final, scales, tokens, tiles, kk, 0)
                wgmma(built, 1, 1, a_shared, slot, step, frags)
                T.wait_wgmma(0)
                promote(fold, built, step, final, scales, tokens, tiles, kk, 1)
                wgmma(built, 2, 1, a_shared, slot, step, frags)
                T.wait_wgmma(0)
                promote(fold, built, step, final, scales, tokens, tiles, kk, 2)
                wgmma(built, 3, 1, a_shared, slot, step, frags)
            T.wait_wgmma(0)
            if tx % 32 == 0:
                T.barrier_arrive(empty[slot])
            promote(fold, built, step, final, scales, tokens, tiles, kk, 0 if fold else 3)

        @T.macro
        def steps(
            fold,
            built,
            again,
            a_shared,
            b_packed,
            codes,
            tokens,
            full,
            empty,
            final,
            step,
            frags0,
            scales0,
            frags1,
            scales1,
            fits,
            tiles,
            tx,
            fold_table,
        ):
            """The group's K steps on ``built`` row tiles in round ``again``, folded or split by
            sub-block. The one-tile fold, a decode step's path, unrolls a ring's worth of steps so
            each step's stage is a constant; the group fold and the split, which few calls take,
            unroll two, the fragment buffers' period, which keeps the program's code within what
            the instruction caches hold when other kernels run between its calls."""
            decode(fold, again, b_packed, codes, full, frags0, scales0, fits, 0, fold_table)
            rest = (
                a_shared,
                b_packed,
                codes,
                tokens,
                full,
                empty,
                final,
                step,
                fits,
                tiles,
                tx,
                fold_table,
            )
            for kk in T.unroll(scale_k, unroll_factor=num_stages if fold and built == 1 else 2):
                if kk % 2 == 0:
                    run_step(fold, built, again, frags0, scales0, frags1, scales1, kk, *rest)
                else:
                    run_step(fold, built, again, frags1, scales1, frags0, scales0, kk, *rest)

        @T.prim_func
        def _moe_grouped_gemm_mxfp4_decode_main(
            A: T.Tensor((m, k), "float8_e4m3fn"),  # type: ignore
            A_scale: T.Tensor((m, scale_k), "uint8"),  # type: ignore
            B: T.Tensor((num_groups, n, k // 2), "uint8"),  # type: ignore
            B_scale: T.Tensor((num_groups, n, k // B_SCALE_BLOCK), "uint8"),  # type: ignore
            layout: T.Tensor((num_groups,), "int32"),  # type: ignore
            C: T.Tensor((m, n), "bfloat16"),  # type: ignore
        ) -> None:
            with T.Kernel(n // block_n, m, threads=threads) as (tile, row):
                a_shared = T.alloc_shared(
                    (num_stages, row_tile * row_tiles, block_k), "float8_e4m3fn"
                )
                b_packed = T.alloc_shared((num_stages, block_n, packed_k), "uint8")
                codes = T.alloc_shared((code_slots, block_n * code_steps), "uint32")
                tokens = T.alloc_shared((row_tile * row_tiles * scale_k,), "float32")
                fold_table = T.alloc_shared(
                    (block_n * code_steps * (SUB_BLOCKS * 2 + 1),), "uint32"
                )
                run_shared = T.alloc_shared((4,), "int32", scope="shared")
                vote = T.alloc_shared((1,), "int32", scope="shared")
                T.annotate_layout({a_shared: tilelang.layout.make_swizzled_layout(a_shared)})
                T.annotate_min_blocks_per_sm(blocks_per_sm)
                full = T.alloc_barrier([1] * num_stages)
                empty = T.alloc_barrier([math_threads // 32] * num_stages)
                voted = T.alloc_barrier([1])
                run = T.alloc_local((3,), "int32")
                fits = T.alloc_local((1,), "int32")
                final = T.alloc_local((row_tile // 2 * row_tiles,), "float32")
                step = T.alloc_local((row_tile // 2 * row_tiles,), "float32")
                split_step = T.alloc_local((row_tile // 2 * row_tiles,), "float32")
                frags0 = T.alloc_local((16,), "uint32")
                frags1 = T.alloc_local((16,), "uint32")
                scales0 = T.alloc_local((8,), "float32")
                scales1 = T.alloc_local((8,), "float32")
                tx = T.get_thread_binding()
                a_desc = tma_2d(
                    TMA_DTYPE_UINT8,
                    A.data,
                    k,
                    m,
                    k,
                    block_k,
                    row_tile,
                    swizzle=TMA_SWIZZLE_128B,
                    promotion=TMA_L2_PROMOTION_256B,
                )
                group_desc = tma_2d(
                    TMA_DTYPE_UINT8,
                    A.data,
                    k,
                    m,
                    k,
                    block_k,
                    row_tile * row_tiles,
                    swizzle=TMA_SWIZZLE_128B,
                    promotion=TMA_L2_PROMOTION_256B,
                )
                b_desc = T.create_tma_descriptor(
                    TMA_DTYPE_UINT8,
                    3,
                    B.data,
                    k // 2,
                    n,
                    num_groups,
                    1,
                    k // 2,
                    n * k // 2,
                    packed_k,
                    block_n,
                    1,
                    1,
                    1,
                    1,
                    TMA_INTERLEAVE_NONE,
                    TMA_SWIZZLE_64B,
                    TMA_L2_PROMOTION_256B,
                    TMA_OOB_FILL_NONE,
                )
                s_desc = T.create_tma_descriptor(
                    TMA_DTYPE_UINT8,
                    3,
                    B_scale.data,
                    k // B_SCALE_BLOCK,
                    n,
                    num_groups,
                    1,
                    k // B_SCALE_BLOCK,
                    n * k // B_SCALE_BLOCK,
                    code_steps * SUB_BLOCKS,
                    block_n,
                    1,
                    1,
                    1,
                    1,
                    TMA_INTERLEAVE_NONE,
                    TMA_SWIZZLE_NONE,
                    TMA_L2_PROMOTION_128B,
                    TMA_OOB_FILL_NONE,
                )
                # The run of row ``row``: thread tx scans experts tx + threads j, every load issued
                # before any is used; the one whose rows [lo, hi) hold it writes (expert, lo, hi).
                per = -(-num_groups // threads)
                ends = T.alloc_local((2 * per,), "int32")
                for j in T.unroll(per):
                    expert = tx + threads * j
                    ends[2 * j] = T.if_then_else(
                        T.And(expert > 0, expert < num_groups), layout[expert - 1], 0
                    )
                    ends[2 * j + 1] = T.if_then_else(expert < num_groups, layout[expert], 0)
                holds = T.alloc_var("int32", init=0)
                for j in T.unroll(per):
                    expert = tx + threads * j
                    if T.And(expert < num_groups, T.And(ends[2 * j] <= row, row < ends[2 * j + 1])):
                        run_shared[0] = expert
                        run_shared[1] = ends[2 * j]
                        run_shared[2] = ends[2 * j + 1]
                        holds = 1
                found = T.syncthreads_or(holds) != 0
                for i in T.unroll(3):
                    run[i] = run_shared[i]
                g = run[0]
                rows = T.min(T.min(run[2], m) - row, row_tile * row_tiles)
                tiles = (rows + row_tile - 1) // row_tile
                n0 = tile * block_n
                head = (a_shared, b_packed, codes, tokens, full, empty, final)
                state = (
                    frags0,
                    scales0,
                    frags1,
                    scales1,
                    fits,
                    tiles,
                    tx,
                    fold_table,
                )
                if T.And(found, (row - run[1]) % (row_tile * row_tiles) == 0):
                    stream = (b_desc, s_desc, a_shared, b_packed, codes, full, empty, row, n0, g)
                    if tx == math_threads:
                        if tiles == 1:
                            issue(a_desc, tile_bytes, 0, *stream)
                        else:
                            issue(group_desc, group_bytes, 0, *stream)
                        T.barrier_wait(voted[0], 0)
                        # The thread's own warp sync orders its read of the vote after the wait.
                        T.sync_warp(1)
                        if vote[0] == 0:
                            issue(group_desc, group_bytes, 1, *stream)
                    elif tx < math_threads:
                        # The group's token scales, tokens[(kk * row_tiles + t // row_tile) *
                        # row_tile + t % row_tile] for row row + t at K step kk, a row past ``a``'s
                        # reading the last.
                        group_rows = row_tile * row_tiles
                        for j in T.unroll(-(-group_rows * scale_k // math_threads)):
                            entry = tx + math_threads * j
                            if entry < group_rows * scale_k:
                                tokens[entry] = e8m0_value(
                                    T.cast(
                                        A_scale[
                                            T.min(row + entry % group_rows, m - 1),
                                            entry // group_rows,
                                        ],
                                        "uint32",
                                    )
                                )
                        T.sync_threads(barrier_id=tokens_barrier, arrive_count=math_threads)
                        T.clear(final)
                        fits[0] = 1
                        if tiles == 1:
                            steps(True, 1, 0, *head, step, *state)
                        else:
                            steps(True, row_tiles, 0, *head, step, *state)
                        folds = T.call_extern(
                            "int32",
                            "tileops::mxfp4_all_threads",
                            fits[0],
                            vote_barrier,
                            math_threads,
                        )
                        # The vote, released to the producer by warp 0's arrival on ``voted``.
                        if tx < 32:
                            if tx == 0:
                                vote[0] = folds
                            warp_arrive(voted, 0)
                        if folds == 0:
                            T.clear(final)
                            steps(False, row_tiles, 1, *head, split_step, *state)
                        # The warp-group's 64 x row_tile accumulators of the built row tiles in
                        # bfloat16: token 2 (lane % 4) and the next of each tile at their rows,
                        # weight rows g and g + 8 at columns n0 + g and n0 + g + 8.
                        column = n0 + tx // 32 % 4 * 16 + tx % 32 // 4
                        if tiles == 1:
                            for t in T.unroll(1):
                                for e in T.unroll(4):
                                    token = t * row_tile + tx % 4 * 2 + e % 2
                                    if token < rows:
                                        C[row + token, column + e // 2 * 8] = T.cast(
                                            final[4 * t + e], "bfloat16"
                                        )
                        else:
                            for t in T.unroll(row_tiles):
                                for e in T.unroll(4):
                                    token = t * row_tile + tx % 4 * 2 + e % 2
                                    if token < rows:
                                        C[row + token, column + e // 2 * 8] = T.cast(
                                            final[4 * t + e], "bfloat16"
                                        )

        return _moe_grouped_gemm_mxfp4_decode_main

    return _moe_grouped_gemm_mxfp4_decode_func


class MoEGroupedGEMMMXFP4DecodeKernel(Kernel, MGroupedGEMMMXFP4FwdInterface):
    """MXFP4 grouped GEMM over few rows in all: up to ``_MAX_ROWS`` tight contiguous rows of
    ``physical_psum`` metadata under e8m0 scales.

    Each CTA takes one 64-row weight tile of one expert against a group of up to ``_ROW_TILES``
    tiles of ``_ROW_TILE`` of its rows, decoding each 128-wide K step of the weights to e4m3 in
    registers once and contracting it with the group's rows in one fp8 WGMMA chain. A group whose
    weight rows' scales each lie in ``[2 ** -63, 2 ** 63]`` and span at most five binades within
    every step folds each step's four sub-blocks into one contraction under the step's largest
    scale; another contracts sub-block by sub-block, its scale products split into mantissa and
    exponent.
    """

    supported_archs: list[int] = [90]
    preferred_over: ClassVar[frozenset[str]] = frozenset({"grouped_gemm_mxfp4"})
    # The fp8 WGMMA's least N.
    _ROW_TILE: ClassVar[int] = 8
    # Past two tiles of rows the general kernel's 64-row tiles take over.
    _ROW_TILES: ClassVar[int] = 2
    _MAX_ROWS: ClassVar[int] = _ROW_TILE * _ROW_TILES
    _CODE_STEPS: ClassVar[int] = 4
    _CODE_SLOTS: ClassVar[int] = 2
    # Experts' ends a thread of the run lookup holds in registers.
    _LOOKUP_ENDS: ClassVar[int] = 16
    _THREADS: ClassVar[int] = WARPGROUP_THREADS + 32
    # Caps registers at 128 so three CTAs share an SM.
    _BLOCKS_PER_SM: ClassVar[int] = 3
    # The ring holds the steps of all its code boxes: a shallower one lets round 0's last
    # releases run the redo round's first code-box barrier two phases ahead, a wait that never
    # returns.
    _NUM_STAGES: ClassVar[int] = _CODE_SLOTS * _CODE_STEPS
    _SMEM_HEADROOM: ClassVar[int] = MoEGroupedGEMMMXFP4Kernel._SMEM_HEADROOM

    @classmethod
    def refusal(cls, call: MGroupedGEMMMXFP4Call) -> str | None:
        """At most ``_MAX_ROWS`` rows in all, in tight ``physical_psum`` runs under e8m0 scales,
        experts the run lookup holds, ``K`` a positive multiple of the ring's K steps, ``N`` of 64,
        and the ring fitting in shared memory."""
        if call.kind != "contiguous" or call.packing != "tight":
            return f"reads tight contiguous rows, got {call.kind} {call.packing}"
        if call.metadata_kind != "physical_psum":
            return f"finds runs from physical_psum ends, got {call.metadata_kind}"
        if call.scale_dtype != torch.float8_e8m0fnu:
            return f"folds e8m0 scales only, got {call.scale_dtype}"
        if call.m > cls._MAX_ROWS:
            return f"serves at most {cls._MAX_ROWS} rows, got m = {call.m}"
        most = cls._LOOKUP_ENDS * cls._THREADS
        if call.num_groups > most:
            return f"looks up a row's run among at most {most} experts, got {call.num_groups}"
        ring_k = QUANT_SCALE_BLOCK * cls._NUM_STAGES
        if call.k <= 0 or call.k % ring_k:
            return f"redoes a tile from the ring's first slot, so needs K a multiple of {ring_k}"
        if call.n % WGMMA_ROWS:
            return f"tiles N by {WGMMA_ROWS} weight rows, got N = {call.n}"
        least = _decode_smem_bytes(cls._NUM_STAGES, call.k // QUANT_SCALE_BLOCK)
        room = call.smem_budget - cls._SMEM_HEADROOM
        if least > room:
            return f"takes {least} bytes of shared memory on its ring, past {room}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: MGroupedGEMMMXFP4Call) -> Entry:
        """One entry for the calls of every row count, built from the first: the program takes
        the rows as a dynamic extent, and the first call's count sizes the tuning rows."""
        return dataclasses.replace(call, m=0), lambda: cls(call)

    def __init__(self, call: MGroupedGEMMMXFP4Call) -> None:
        super().__init__(device_index=call.device_index)
        self.call = call
        self.scale_k = call.k // QUANT_SCALE_BLOCK
        self.kernel = _moe_grouped_gemm_mxfp4_decode_kernel(call.num_groups, call.n, call.k)
        self.init_config()

    @property
    def autotune_supply_prog(self) -> Callable:
        """Supply the call's rows spread evenly over its experts, under e8m0 codes, for tuning."""
        from tilelang.utils.device import get_current_device

        call = self.call

        def supply_prog(params: list) -> list:
            device = get_current_device()
            rows, layout = layout_rows(call, device)
            return [
                *mxfp4_tuning_operands(call, self.scale_k, rows, device),
                layout,
                torch.empty(*rows, call.n, dtype=torch.bfloat16, device=device),
            ]

        return supply_prog

    @property
    def autotune_configs(self) -> list[dict]:
        # ``refusal`` makes the ring divide the K steps and fit in shared memory.
        return [self.default_config]

    @property
    def default_config(self) -> dict:
        return {"num_stages": self._NUM_STAGES}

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
        if out is None:
            out = torch.empty((*a.shape[:-1], self.call.n), dtype=torch.bfloat16, device=a.device)
        if out.numel() == 0:
            return out
        self.program(self._compile)(
            a, a_scale.view(torch.uint8), b, b_scale.view(torch.uint8), layout_metadata, out
        )
        return out
