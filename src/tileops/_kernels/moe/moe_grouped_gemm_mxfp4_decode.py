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
from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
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
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import MGroupedGEMMMXFP4Call, MGroupedGEMMMXFP4FwdInterface
from tileops._kernels.moe.moe_grouped_gemm_mxfp4 import (
    _B_SCALE_BLOCK,
    _SUB_BLOCKS,
    MoEGroupedGEMMMXFP4Kernel,
    mxfp4_tuning_operands,
)
from tileops.manifest.primitives import moe_layout_metadata

__all__ = ["MoEGroupedGEMMMXFP4DecodeKernel"]


def _decode_smem_bytes(num_stages: int, scale_k: int) -> int:
    """Bytes of a config: the ring of row-group and packed-weight stages, its code boxes (a box's
    K steps' e8m0 codes of the weight tile's rows each), the group's token scales, a box's fold
    table and row scales, the run lookup, the vote and the barriers."""
    kernel = MoEGroupedGEMMMXFP4DecodeKernel
    rows = kernel._ROW_TILE * kernel._ROW_TILES
    ring = num_stages * (rows * QUANT_SCALE_BLOCK + WGMMA_ROWS * QUANT_SCALE_BLOCK // 2)
    codes = kernel._CODE_SLOTS * WGMMA_ROWS * kernel._CODE_STEPS * _SUB_BLOCKS
    tokens = rows * scale_k * 4
    folds = WGMMA_ROWS * kernel._CODE_STEPS * (_SUB_BLOCKS * 8 + 4)
    return ring + codes + tokens + folds + 32 + (2 * num_stages + 1) * 8


@target_cache(maxsize=32)
def _moe_grouped_gemm_mxfp4_decode_kernel(num_groups: int, n: int, k: int) -> Callable:
    """Build the decode MXFP4 grouped GEMM over tight contiguous rows, ``physical_psum``
    metadata and e8m0 scales.

    The grid is one CTA per 64-column weight tile and row of ``a``; the CTA of row ``r`` runs
    when ``r`` starts a group of up to ``_ROW_TILES`` row tiles of its expert's run, and takes
    the one-tile path when the group is one tile. A producer thread streams each K step's rows,
    one tile's box on the one-tile path and the group's box otherwise, its packed weights, and
    every ``_CODE_STEPS``-th step's weight codes, through a ring. The math warp-group decodes each
    step once (``mxfp4_decode_fold_step``), folding it and checking that it may, and contracts it
    with the group's rows in one WGMMA chain; a group with a step that may not fold is streamed
    again in the group's box and contracted sub-block by sub-block on the group's full width,
    one split path for every group.
    """
    kernel = MoEGroupedGEMMMXFP4DecodeKernel
    row_tile, row_tiles, code_steps = kernel._ROW_TILE, kernel._ROW_TILES, kernel._CODE_STEPS
    code_slots = kernel._CODE_SLOTS
    threads, blocks_per_sm = kernel._THREADS, kernel._BLOCKS_PER_SM
    tokens_barrier, vote_barrier = kernel._TOKENS_BARRIER, kernel._VOTE_BARRIER
    block_k = QUANT_SCALE_BLOCK
    packed_k = block_k // 2
    scale_k = k // block_k
    block_n = WGMMA_ROWS
    math_threads = WARPGROUP_THREADS
    tile_bytes = row_tile * block_k
    group_bytes = tile_bytes * row_tiles
    weight_bytes = block_n * packed_k
    code_bytes = block_n * code_steps * _SUB_BLOCKS

    @tilelang.jit(
        pass_configs={
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        },
        compile_flags=[
            *CUDA_COMPILE_FLAGS,
            "--use_fast_math",
            "-DENABLE_BF16",
            *csrc_include("moe_grouped_gemm_mxfp4_decode_helper.h"),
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
                        kk * _SUB_BLOCKS,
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
            or split by sub-block. Folded, only a code box's first step clears ``fits``, unless
            box step ``lane & 3``'s codes of the thread's rows may fold; the warp-group's vote on
            ``fits`` then covers every row and step of the box."""
            T.barrier_wait(full[kk % num_stages], (kk // num_stages + again * rounds) & 1)
            box = T.address_of(codes[(kk + again * scale_k) // code_steps % code_slots, 0])
            if fold:
                T.call_extern(
                    "handle",
                    f"tileops::mxfp4_decode_fold_step<{code_steps}>",
                    T.address_of(b_packed[kk % num_stages, 0, 0]),
                    box,
                    kk % code_steps,
                    frags.data,
                    scales.data,
                    fits.data,
                    T.address_of(fold_table[0]),
                )
            else:
                T.call_extern(
                    "handle",
                    f"tileops::mxfp4_weight_step<tileops::kMxfp4SplitE8M0, {code_steps}, 0, "
                    f"{block_n}>",
                    T.address_of(b_packed[kk % num_stages, 0, 0]),
                    box,
                    0,
                    frags.data,
                    scales.data,
                    kk % code_steps,
                )

        @T.macro
        def wgmma(built, first, count, a_shared, slot, step, frags):
            """Sub-blocks ``[first, first + count)`` of a K step on the first ``built`` row tiles
            of stage ``slot``, as one chain into ``step``."""
            T.call_extern(
                "handle",
                f"tileops::mxfp4_decode_wgmma<{row_tile * built}, {first}, {count}>",
                step.data,
                frags.data,
                T.address_of(a_shared[slot, 0, 0]),
            )

        @T.macro
        def promote(fold, built, step, final, scales, tokens, tiles, kk, sub):
            """K step ``kk``'s contraction (sub-block ``sub`` alone when split) under its row and
            token scales into the first ``tiles`` row tiles' accumulators."""
            T.call_extern(
                "handle",
                f"tileops::mxfp4_decode_promote<{row_tile}, {built}, {str(fold).lower()}>",
                step.data,
                final.data,
                scales.data,
                T.address_of(tokens[kk * row_tile * row_tiles]),
                tiles,
                sub,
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
            wgmma(built, 0, _SUB_BLOCKS if fold else 1, a_shared, slot, step, frags)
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
            B_scale: T.Tensor((num_groups, n, k // _B_SCALE_BLOCK), "uint8"),  # type: ignore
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
                    (block_n * code_steps * (_SUB_BLOCKS * 2 + 1),), "uint32"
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
                a_desc = T.create_tma_descriptor(
                    TMA_DTYPE_UINT8,
                    2,
                    A.data,
                    k,
                    m,
                    1,
                    k,
                    block_k,
                    row_tile,
                    1,
                    1,
                    TMA_INTERLEAVE_NONE,
                    TMA_SWIZZLE_128B,
                    TMA_L2_PROMOTION_256B,
                    TMA_OOB_FILL_NONE,
                )
                group_desc = T.create_tma_descriptor(
                    TMA_DTYPE_UINT8,
                    2,
                    A.data,
                    k,
                    m,
                    1,
                    k,
                    block_k,
                    row_tile * row_tiles,
                    1,
                    1,
                    TMA_INTERLEAVE_NONE,
                    TMA_SWIZZLE_128B,
                    TMA_L2_PROMOTION_256B,
                    TMA_OOB_FILL_NONE,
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
                    k // _B_SCALE_BLOCK,
                    n,
                    num_groups,
                    1,
                    k // _B_SCALE_BLOCK,
                    n * k // _B_SCALE_BLOCK,
                    code_steps * _SUB_BLOCKS,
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
                found = T.call_extern(
                    "bool",
                    f"tileops::mxfp4_decode_find_run<{threads}, {num_groups}>",
                    layout.data,
                    row,
                    T.address_of(run_shared[0]),
                    run.data,
                )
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
                        if T.call_extern("int32", "tileops::mxfp4_decode_read", vote.data) == 0:
                            issue(group_desc, group_bytes, 1, *stream)
                    elif tx < math_threads:
                        T.call_extern(
                            "handle",
                            f"tileops::mxfp4_decode_tokens<{scale_k}, {math_threads}, "
                            f"{row_tile * row_tiles}>",
                            A_scale.data,
                            row,
                            m,
                            T.address_of(tokens[0]),
                            tx,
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
                        if tx == 0:
                            T.call_extern(
                                "handle",
                                "tileops::mxfp4_decode_publish",
                                vote.data,
                                folds,
                                T.address_of(voted[0]),
                            )
                        if folds == 0:
                            T.clear(final)
                            steps(False, row_tiles, 1, *head, split_step, *state)
                        if tiles == 1:
                            T.call_extern(
                                "handle",
                                f"tileops::mxfp4_decode_store<{row_tile}, 1>",
                                final.data,
                                T.access_ptr(C[row, n0], "w"),
                                n,
                                rows,
                            )
                        else:
                            T.call_extern(
                                "handle",
                                f"tileops::mxfp4_decode_store<{row_tile}, {row_tiles}>",
                                final.data,
                                T.access_ptr(C[row, n0], "w"),
                                n,
                                rows,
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

    ``_ROW_TILE`` is the fp8 WGMMA's least N. ``_MAX_ROWS`` is one group, so each run streams its
    weights once; a group is ``_ROW_TILES`` tiles because past 16 rows the general kernel's
    64-row tiles are faster. ``_BLOCKS_PER_SM`` caps registers at 128 so that three CTAs share a
    SM, which streams a decode step's weights faster than two; their shared memory holds three
    to K = 31744. The ring of row and weight stages, ``num_stages``
    deep, holds the steps of its ``_CODE_SLOTS`` code boxes: a shallower ring lets round 0's
    last releases run the redo round's first code-box barrier two phases ahead, and that wait
    never returns. ``K`` is a whole number of rings, so the redo round starts on the
    ring's and the code boxes' first slots. The run lookup holds ``_LOOKUP_ENDS`` experts' ends a
    thread in registers it frees before the K steps, which serves ``_LOOKUP_ENDS * _THREADS``
    experts. The math warp-group of a CTA that serves a group fills the group's token scales
    after the lookup, so the CTAs of rows that start no group exit after the lookup without
    loading token scales. TileLang numbers its own named barriers up from 0, so the warp-group's
    token and vote barriers take the last two.
    """

    supported_archs: list[int] = [90]
    preferred_over: ClassVar[frozenset[str]] = frozenset({"grouped_gemm_mxfp4"})
    _ROW_TILE: ClassVar[int] = 8
    _ROW_TILES: ClassVar[int] = 2
    _MAX_ROWS: ClassVar[int] = _ROW_TILE * _ROW_TILES
    _CODE_STEPS: ClassVar[int] = 4
    _CODE_SLOTS: ClassVar[int] = 2
    _LOOKUP_ENDS: ClassVar[int] = 16
    _THREADS: ClassVar[int] = WARPGROUP_THREADS + 32
    _BLOCKS_PER_SM: ClassVar[int] = 3
    _TOKENS_BARRIER: ClassVar[int] = 14
    _VOTE_BARRIER: ClassVar[int] = 15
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
            metadata = moe_layout_metadata(call, call.m, call.num_groups)
            return [
                *mxfp4_tuning_operands(call, self.scale_k, (call.m,), device),
                torch.tensor(metadata, dtype=torch.int32, device=device),
                torch.empty(call.m, call.n, dtype=torch.bfloat16, device=device),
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

    def _compile(self, cfg: dict):
        """The program of config *cfg*."""
        return self.kernel(**cfg)
