"""W4A8 GEMM for small token counts over the unified INT4 weight order.

The weight rows are the WGMMA M extent and the tokens its N extent. A *unit* is
``unit_warpgroups`` consumer warpgroups and one producer warp sharing a ring of stages; its
*tile* is ``unit_warpgroups * 64`` weight rows, and an *item* is one tile's ``block_k`` chunk
of K. Each CTA runs a contiguous range of items, split over its units; the partial sums of a
tile held by several units or CTAs are added by the holder of the tile's last item.
"""

from collections.abc import Callable
from typing import NamedTuple

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    SHARED_BUFFER_ALIGN_BYTES,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.gemm.call_spec import GEMMW4A8Call, GEMMW4A8FwdInterface
from tileops._kernels.gemm.common import flat_view
from tileops._kernels.gemm.w4a8_repack import GROUP_SIZE, W4A8_LAYOUT
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.tiling import align_up

__all__ = ["GEMMW4A8DecodeKernel"]

# Shared by the shared-memory model, the builder and the workspace sizing.
# Token tiles from which the epilogue stages its output through shared memory.
_STAGED_MIN_TOKENS = 16
# Row stride of the output staging buffer: successive token rows offset by four banks.
_STAGE_STRIDE = WGMMA_ROWS + 8
# Partial-sum slots of one warpgroup: the head and tail tiles of its unit's item range.
_PARTIAL_SLOTS = 2


def _shared_bytes(m_tile: int, nw: int, uw: int, block_k: int, stages: int) -> tuple[int, int]:
    """Shared memory of a config's buffers, each rounded up to the buffer alignment.

    Returns:
        The bytes without and with the in-CTA partial-sum slots.
    """
    nu = nw // uw
    groups = block_k // GROUP_SIZE

    def footprint(nbytes: int) -> int:
        return align_up(nbytes, SHARED_BUFFER_ALIGN_BYTES)

    ring = (
        footprint(nu * stages * groups * m_tile * GROUP_SIZE)
        + footprint(nu * stages * uw * (block_k // W4A8_LAYOUT.tile_k) * W4A8_LAYOUT.tile_bytes)
        + footprint(nu * stages * WGMMA_ROWS * uw * groups)
    )
    staged = (
        footprint(nw * m_tile * _STAGE_STRIDE * torch.bfloat16.itemsize)
        if m_tile >= _STAGED_MIN_TOKENS
        else 0
    )
    slot_bytes = WGMMA_ROWS * m_tile * torch.float32.itemsize
    slots = footprint(nw * _PARTIAL_SLOTS * slot_bytes) if nu > 1 else 0
    base = ring + staged + footprint(m_tile * torch.float32.itemsize)
    return base, base + slots


def _check_config(m: int, n: int, k: int, cfg: dict, smem_budget: int, sm_count: int) -> str | None:
    """Return why the builder cannot run *cfg* for ``(m, n, k)``, or ``None``."""
    nt, nw, uw = cfg["block_tokens"], cfg["warpgroups"], cfg["unit_warpgroups"]
    bk, stages, ctas = cfg["block_k"], cfg["num_stages"], cfg["num_ctas"]
    if nt not in GEMMW4A8DecodeKernel.token_tiles or nt < m:
        return f"block_tokens {nt} must be one of {GEMMW4A8DecodeKernel.token_tiles} and at least m={m}"
    if uw not in (1, 2) or nw not in range(uw, 5, uw):
        return f"warpgroups {nw} must be 1..4 and a multiple of unit_warpgroups {uw} (1 or 2)"
    if uw == 2 and n % (2 * WGMMA_ROWS):
        return f"unit_warpgroups 2 needs n a multiple of {2 * WGMMA_ROWS}, got {n}"
    block_ks = tuple(GROUP_SIZE * groups for groups in (1, 2, 4))
    if bk not in block_ks:
        return f"block_k {bk} must be one of {block_ks}"
    if stages < 2:
        return f"num_stages {stages} must be at least 2"
    if _shared_bytes(nt, nw, uw, bk, stages)[0] > smem_budget:
        return f"stages of {cfg} exceed {smem_budget} bytes of shared memory"
    items = -(-n // (WGMMA_ROWS * uw)) * -(-k // bk)
    if not 1 <= ctas <= min(sm_count, items):
        return f"num_ctas {ctas} must be in 1..{min(sm_count, items)}"
    return None


def _select_config(m: int, n: int, k: int, smem_budget: int, sm_count: int) -> dict:
    """Select a config that passes the builder's single legality check, with a ring shallow
    enough to keep the units' partial sums in shared memory.

    Raises:
        ValueError: No stage count of the selected family keeps the units' partial sums in
            shared memory on the device.
    """
    # The thresholds below are fitted to the H200.
    # 8-token tiles: a weight past 32 MiB runs three warpgroups on three stages, a smaller
    # one two on four.
    small_weight_bytes, small_units, small_stages = 32 * 1024 * 1024, (2, 3), (4, 3)
    # 16-, 32- and 40-token tiles: two warpgroups on three stages.
    wide_units, wide_stages = 2, 3
    # 512-K chunks where K allows, else 256-K chunks with twice the stages in flight.
    narrow_k, wide_k = 256, GEMMW4A8DecodeKernel._WIDE_ITEM_K
    # A unit's K run up to which each 64-row tile stays in one CTA.
    exchange_free_unit_k = 4 * wide_k
    nt = next(t for t in GEMMW4A8DecodeKernel.token_tiles if t >= m)
    if nt == GEMMW4A8DecodeKernel.token_tiles[0]:
        large_weight = n * k // 2 > small_weight_bytes
        nw = small_units[large_weight]
        uw = 1
        stages = small_stages[large_weight]
    else:
        nw = wide_units
        pair = GEMMW4A8DecodeKernel._WIDE_UNIT_WARPGROUPS
        uw = pair if n % (pair * WGMMA_ROWS) == 0 else 1
        stages = wide_stages
    bk = wide_k if k % wide_k == 0 else narrow_k
    if bk == narrow_k:
        stages *= wide_k // narrow_k
    # One CTA per 64-row tile, its items split over the CTA's one-warpgroup units, when the
    # tiles fit in one wave and each unit's K run is short enough; the units add their partial
    # sums in shared memory.
    row_tiles = -(-n // WGMMA_ROWS)
    nchunk = -(-k // bk)
    unit_items = -(-nchunk // nw)
    tiles = -(-n // (WGMMA_ROWS * uw))
    if row_tiles <= sm_count and unit_items * bk <= exchange_free_unit_k:
        uw = 1
        ctas = row_tiles
    elif 4 * tiles >= 3 * sm_count and tiles <= sm_count:
        # One CTA per tile once the tiles fill three quarters of the SMs within one wave.
        ctas = tiles
    else:
        ctas = min(sm_count, tiles * nchunk)
    for st in range(stages, 1, -1):
        cfg = dict(
            block_tokens=nt,
            warpgroups=nw,
            unit_warpgroups=uw,
            block_k=bk,
            num_stages=st,
            num_ctas=ctas,
        )
        # The deepest ring that keeps the units' partial sums in shared memory.
        if (
            _check_config(m, n, k, cfg, smem_budget, sm_count) is None
            and _shared_bytes(nt, nw, uw, bk, st)[1] <= smem_budget
        ):
            return cfg
    raise ValueError(f"no legal W4A8 decode config for m={m}, n={n}, k={k}")


@target_cache(maxsize=32)
def _gemm_w4a8_decode_kernel(
    m: int,
    n: int,
    k: int,
    block_tokens: int,
    warpgroups: int,
    unit_warpgroups: int,
    block_k: int,
    num_stages: int,
    num_ctas: int,
    shared_slots: bool,
) -> Callable:
    """Compile the decode GEMM for one shape and config.

    The tensors are ``(activation, full_blocks, compact_block, group_scale, channel_scale,
    activation_scale, partials, flags, unit_partials, out)``: the packed weight's whole 64-row
    blocks as ``[n // 64, k // 64 * 4, 64]`` uint64 and its compact last block (``n % 64`` rows)
    as ``[k // 64 * (n % 64 // 16), 64]`` uint64, one 512-byte unit a row, each a placeholder
    when absent. *shared_slots* keeps the in-CTA partial sums in shared memory instead of
    *unit_partials*.
    """
    nt, nw, uw, bk, st = block_tokens, warpgroups, unit_warpgroups, block_k, num_stages
    nu = nw // uw
    groups_per_chunk = bk // GROUP_SIZE
    k_groups = k // GROUP_SIZE
    unit_k = W4A8_LAYOUT.unit_k
    k_slices = k // unit_k
    chunk_slices = bk // unit_k
    nchunk = -(-k // bk)
    full_blocks = n // W4A8_LAYOUT.tile_rows
    compact_units = (n % W4A8_LAYOUT.tile_rows) // W4A8_LAYOUT.unit_rows
    ragged = compact_units > 0
    # K slices of the last chunk when bk does not divide K, else 0.
    tail_slices = k_slices % chunk_slices
    tiles = -(-n // (WGMMA_ROWS * uw))
    items = tiles * nchunk
    unit_scale_rows = WGMMA_ROWS * uw
    stage_scale_bytes = unit_scale_rows * groups_per_chunk
    # A lane loads the group scales of these rows of its unit's tile, one 32-bit word per row.
    scale_words = unit_scale_rows // WARP_LANES
    # FP32 accumulator registers per thread of one m64 x nt WGMMA.
    acc_regs = WGMMA_ROWS * nt // WARPGROUP_THREADS
    # Thread-contiguous FP32 partial sums of one warpgroup.
    slot = WARPGROUP_THREADS * acc_regs
    warps_per_warpgroup = WARPGROUP_THREADS // WARP_LANES
    threads = WARPGROUP_THREADS * nw + WARP_LANES * nu
    staged = nt >= _STAGED_MIN_TOKENS
    # A staged output row is written in 16-byte pieces.
    piece_rows = VECTOR_ACCESS_BYTES // torch.bfloat16.itemsize
    piece_count = WGMMA_ROWS // piece_rows
    # A one-unit CTA runs its items rotated, the tail it hands to a later CTA first and the head
    # whose earlier parts it receives last.
    rotated = nu == 1
    # WGMMA descriptors address shared memory in 16-byte units.
    desc_unit = 16
    act_stage16 = groups_per_chunk * nt * GROUP_SIZE // desc_unit
    # Named barriers: the consumer warpgroups sync on 4, and each consumer warpgroup takes
    # 8 + its index, below the hardware's 16.
    consumer_bar, consumer_threads = 4, WARPGROUP_THREADS * nw
    bar_base = 8
    unit_rows = W4A8_LAYOUT.unit_rows
    # A thread's accumulator rows are srow0 and srow0 + row_pair.
    row_pair = unit_rows // 2
    units_per_block = W4A8_LAYOUT.tile_rows // unit_rows
    # The weight views and the ring hold units as rows of uint64.
    unit_bytes = W4A8_LAYOUT.unit_bytes
    unit_words = unit_bytes // torch.uint64.itemsize
    chunk_units = chunk_slices * units_per_block
    # A lane's share of one unit: 16 bytes, one vector load.
    lane_words = unit_bytes // WARP_LANES // torch.uint32.itemsize
    # K of one WGMMA instruction for FP8 operands.
    mma_k = 32
    steps_per_group = GROUP_SIZE // mma_k
    steps_per_slice = unit_k // mma_k
    slices_per_group = GROUP_SIZE // unit_k
    # Two K64 slices of A fragments: decoding one overlaps the other's WGMMAs.
    ring_slices = 2
    ring = ring_slices * steps_per_slice
    # Registers of one plus/minus A fragment pair, each m64 x k32 FP8 fragment one byte per
    # element over the warpgroup's 32-bit registers.
    frag_regs = 2 * WGMMA_ROWS * mma_k // (WARPGROUP_THREADS * torch.uint32.itemsize)
    # In-CTA partial-sum workspace; a placeholder, never read, when the slots are shared.
    ws_floats = num_ctas * nw * _PARTIAL_SLOTS * slot if not shared_slots else 4

    # The kernel orders its shared memory itself, through the ring's mbarriers and its per-role
    # named barriers. Why: TileLang 0.1.16's thread-sync pass adds named barriers inside branches
    # only some consumer warpgroups take, and the M=32 tile deadlocks on them.
    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS, *csrc_include("pack.h")],
    )
    def build():
        def channel_scale(ch, tile, row):
            # A volatile load, issued where it is written.
            row = tile * WGMMA_ROWS * uw + row
            return T.reinterpret(
                T.ldg32(ch[T.Cast("uint32", T.min(row, n - 1) if ragged else row)]), "float32"
            )

        def prmt(a, b, sel):
            return T.call_extern("uint32", "tileops::prmt", a, b, sel)

        def units_of(item):
            # A slice of the compact last tile holds only its ragged units.
            if not ragged:
                return units_per_block
            return T.if_then_else(item // nchunk < full_blocks, units_per_block, compact_units)

        def item_of(kk, gb, ge, he, ts):
            # Rotated order: [ts, ge), then [he, ts), then [gb, he).
            tail = ge - ts
            return T.if_then_else(
                kk < tail,
                ts + kk,
                T.if_then_else(kk < ge - he, he + kk - tail, gb + kk - (ge - he)),
            )

        @T.macro
        def load_slice(v, wwords, stage, atom, s2, units_per_slice, lane):
            """This lane's 16 bytes of K slice ``s2`` of unit row ``atom``. A stage holds
            [row block][slice][units_per_slice][unit]; a compact last block has fewer units per
            slice than ``units_per_block``."""
            unit = (
                stage * uw * chunk_units
                + atom // units_per_block * chunk_units
                + s2 * units_per_slice
                + atom % units_per_block
            )
            src = flat_view(wwords, (unit * WARP_LANES + lane) * lane_words, extent=lane_words)
            for q in T.vectorized(lane_words):
                v[q] = src[q]

        @T.macro
        def item_tables(tables, negative, scring, stage, srow0, lane):
            """Build this lane's tables of group ``lane % groups_per_chunk`` from the stage's
            ``[row][group]`` scale bytes: ``tables`` = {a0, a1, b0, b1, scale bytes}, a0 and a1
            Tm[0..3] and Tm[4..7] of row ``srow0``, b0 and b1 those of row ``srow0 + 8``;
            ``negative`` is non-zero when any lane of the warp holds a negative scale."""
            sc = flat_view(
                scring,
                stage * stage_scale_bytes + srow0 * groups_per_chunk + lane % groups_per_chunk,
                extent=row_pair * groups_per_chunk + 1,
            )
            sb = T.Cast("uint32", sc[0]) | (T.Cast("uint32", sc[row_pair * groups_per_chunk]) << 8)
            # |s| of both rows. Every product |s| * m with m <= 8 is exact in fp16, so the e4m3
            # conversion is the only rounding.
            s2 = T.cast(T.reinterpret(T.Cast("uint16", sb & 0x7F7F), "float8_e4m3x2"), "float16x2")
            # e[i - 1] holds Tm[i - 1] of both rows: fp16 i in both halves, i = 1..8.
            e = T.alloc_local((8,), "uint32")
            for i, m16 in enumerate(
                (0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800)
            ):
                e[i] = T.Cast(
                    "uint32",
                    T.reinterpret(
                        T.cast(
                            s2 * T.reinterpret(T.uint32(m16 * 0x10001), "float16x2"),
                            "float8_e4m3x2",
                        ),
                        "uint16",
                    ),
                )
            q01, q23 = prmt(e[0], e[1], 0x5410), prmt(e[2], e[3], 0x5410)
            q45, q67 = prmt(e[4], e[5], 0x5410), prmt(e[6], e[7], 0x5410)
            tables[0] = prmt(q01, q23, 0x6420)
            tables[2] = prmt(q01, q23, 0x7531)
            tables[1] = prmt(q45, q67, 0x6420)
            tables[3] = prmt(q45, q67, 0x7531)
            tables[4] = sb
            negative[0] = T.any_sync(T.Cast("int32", sb & 0x8080) != 0)

        @T.macro
        def dequant_step(flip, frag, f0, v, group, pp):
            """Plus (``frag[f0 .. f0 + 3]``) and minus (``frag[f0 + 4 .. f0 + 7]``) A fragments of
            K32 step ``pp`` of a loaded slice. A selector nibble with bit 3 set makes PRMT
            replicate a table byte's sign bit, 0 for every entry, so the other sign's nibbles
            give 0x00."""
            w0, w1 = v[2 * pp], v[2 * pp + 1]
            a0, a1, b0, b1, pa1, pb1 = group[0], group[1], group[2], group[3], group[4], group[5]
            # sel = {plus a, plus b, minus a, minus b}: selectors held in registers, so each word's
            # high half is the shift of the same value.
            sel = T.alloc_local((4,), "uint32")
            if not flip:
                ta_p, ta_m, tb_p, tb_m = pa1, a1, pb1, b1
                sel[0] = w0
                sel[1] = w1
            else:
                fa, fb = group[6], group[7]
                # fa and fb are 0 or 0x88888888.
                na, nb = T.Cast("int32", fa & 8) != 0, T.Cast("int32", fb & 8) != 0
                ta_p, ta_m = T.if_then_else(na, a1, pa1), T.if_then_else(na, pa1, a1)
                tb_p, tb_m = T.if_then_else(nb, b1, pb1), T.if_then_else(nb, pb1, b1)
                sel[0] = w0 ^ fa
                sel[1] = w1 ^ fb
            sel[2] = sel[0] ^ T.uint32(0x88888888)
            sel[3] = sel[1] ^ T.uint32(0x88888888)
            frag[f0] = prmt(a0, ta_p, sel[0])
            frag[f0 + 2] = prmt(a0, ta_p, sel[0] >> 16)
            frag[f0 + 4] = prmt(a0, ta_m, sel[2])
            frag[f0 + 6] = prmt(a0, ta_m, sel[2] >> 16)
            frag[f0 + 1] = prmt(b0, tb_p, sel[1])
            frag[f0 + 3] = prmt(b0, tb_p, sel[1] >> 16)
            frag[f0 + 5] = prmt(b0, tb_m, sel[3])
            frag[f0 + 7] = prmt(b0, tb_m, sel[3] >> 16)

        @T.macro
        def item_body(
            flip,
            acc,
            frag,
            tables,
            group,
            vnext,
            vcur,
            desc,
            wwords,
            empty,
            stage,
            atom,
            kc,
            fresh,
            release,
            lane,
            units_per_slice,
        ):
            load_slice(vnext, wwords, stage, atom, 0, units_per_slice, lane)
            for gi in T.unroll(groups_per_chunk):
                if (not flip) or gi * GROUP_SIZE < kc:
                    # Tables of group gi from the quad lane that built them: {a0, a1, b0, b1,
                    # a1 and b1 with entry 7 cleared, selector flips of a negative scale for rows
                    # srow0 and srow0 + 8}.
                    src = lane - lane % 4 + gi
                    for i in T.unroll(4):
                        group[i] = T.shfl_sync(tables[i], src)
                    group[4] = group[1] & T.uint32(0x00FFFFFF)
                    group[5] = group[3] & T.uint32(0x00FFFFFF)
                    if flip:
                        sb = T.shfl_sync(tables[4], src)
                        group[6] = T.if_then_else(
                            T.Cast("int32", sb & 0x80) != 0, T.uint32(0x88888888), T.uint32(0)
                        )
                        group[7] = T.if_then_else(
                            T.Cast("int32", sb & 0x8000) != 0, T.uint32(0x88888888), T.uint32(0)
                        )
                    for h2 in T.unroll(slices_per_group):
                        sl = gi * slices_per_group + h2
                        for q in T.unroll(lane_words):
                            vcur[q] = vnext[q]
                        if sl + 1 < chunk_slices:
                            load_slice(vnext, wwords, stage, atom, sl + 1, units_per_slice, lane)
                        for pp in T.unroll(steps_per_slice):
                            dequant_step(
                                flip,
                                frag,
                                ((sl * steps_per_slice + pp) % ring) * frag_regs,
                                vcur,
                                group,
                                pp,
                            )
                        T.warpgroup_fence_operand(acc, num_regs=acc_regs)
                        T.warpgroup_arrive()
                        for pp in T.unroll(steps_per_slice):
                            s = sl * steps_per_slice + pp
                            boff = (
                                stage * act_stage16
                                + (
                                    (s // steps_per_group) * nt * GROUP_SIZE
                                    + (s % steps_per_group) * mma_k
                                )
                                // desc_unit
                            )
                            # The plus fragment, then the minus one with A negated.
                            for minus in (False, True):
                                T.ptx_wgmma_rs(
                                    "float32",
                                    f"m{WGMMA_ROWS}n{nt}k{mma_k}",
                                    True,
                                    "e4m3",
                                    "e4m3",
                                    "fp32",
                                    frag.data,
                                    (s % ring) * frag_regs + frag_regs // 2
                                    if minus
                                    else (s % ring) * frag_regs,
                                    desc.data,
                                    boff,
                                    acc.data,
                                    0,
                                    1 if minus else T.if_then_else(fresh != 0 and s == 0, 0, 1),
                                    not minus,
                                    True,
                                )
                        T.warpgroup_commit_batch()
                        T.warpgroup_fence_operand(acc, num_regs=acc_regs)
                        T.warpgroup_wait(ring_slices - 1)
                        # The previous item's stage is free once its WGMMAs have retired.
                        if sl == ring_slices - 1 and release >= 0:
                            T.sync_warp()
                            if lane == 0:
                                T.barrier_arrive(empty[release])

        @T.macro
        def consume(fixed, stage, kc, fresh, release, units_per_slice):
            acc, frag, tables, group, vnext, vcur, desc, negative, wwords, scring, empty = fixed[
                :11
            ]
            atom, srow0, lane = fixed[11:]
            # Both branches read the tables item_tables fills.
            item_tables(tables, negative, scring, stage, srow0, lane)
            body = (acc, frag, tables, group, vnext, vcur, desc, wwords, empty, stage, atom, kc)
            body += (fresh, release, lane, units_per_slice)
            if negative[0] == 0 and kc == bk:
                item_body(False, *body)
            else:
                item_body(True, *body)

        @T.macro
        def publish(xs, xf, owner, partial, wg, tw):
            """Hand ``partial`` to the CTA that owns its tile, in slot ``owner``: write it, then
            set the slot's flag to 1 with release semantics. A CTA publishes at most once per
            launch, and only the owner reads its flag."""
            dst = flat_view(xs, (owner * WARPGROUP_THREADS + tw) * acc_regs, extent=acc_regs)
            for q in T.unroll(acc_regs // 4):
                for v in T.vectorized(4):
                    dst[4 * q + v] = partial[4 * q + v]
            T.sync_threads(bar_base + wg, WARPGROUP_THREADS)
            if tw == 0:
                T.atomic_store(xf[owner], 1, memory_order="release")

        @T.macro
        def receive_all(xs, xf, partial, first_item, cid, sub, wg, tw):
            """Add every part published for the tile whose first item is ``first_item``: the parts
            of CTAs [first CTA holding it, ``cid``). Each flag is waited for (acquire) and cleared,
            so the flags are zero again when the launch ends and a graph replays without a
            reset."""
            c0 = T.alloc_var("int32", init=0)
            c0 = T.Cast("int32", T.Cast("int64", first_item) * num_ctas // items)
            while T.Cast("int64", c0 + 1) * items // num_ctas <= first_item:
                c0 = c0 + 1
            while T.Cast("int64", c0) * items // num_ctas > first_item:
                c0 = c0 - 1
            for c in T.serial(c0, cid):
                owner = c * uw + sub
                if tw == 0:
                    while T.atomic_load(xf[owner], memory_order="acquire") != 1:
                        pass
                    xf[owner] = 0
                T.sync_threads(bar_base + wg, WARPGROUP_THREADS)
                src = flat_view(xs, (owner * WARPGROUP_THREADS + tw) * acc_regs, extent=acc_regs)
                for q in T.unroll(acc_regs // 4):
                    for v in T.vectorized(4):
                        partial[4 * q + v] = partial[4 * q + v] + src[4 * q + v]

        @T.macro
        def park(slots, base, v, tw):
            """Write a warpgroup's partial sums thread-contiguous at ``slots[base]``."""
            dst = flat_view(slots, base + tw * acc_regs, extent=acc_regs)
            for q in T.unroll(acc_regs // 4):
                for e in T.vectorized(4):
                    dst[4 * q + e] = v[4 * q + e]

        @T.macro
        def load_item_scales(r, gs, item, lane):
            """Scale bytes of item ``item`` for this lane's rows ``h * 32 + lane`` of its tile, one
            word per row whose byte j is group ``groups_per_chunk * (item % nchunk) + j``, 0 past
            the last group. Rows past N read row N - 1, whose outputs are never stored; the loads
            stay unconditional so they issue early."""
            tile = T.truncdiv(item, nchunk)
            g0 = (item - tile * nchunk) * groups_per_chunk
            for h in T.unroll(scale_words):
                q = flat_view(
                    gs,
                    T.min(tile * unit_scale_rows + h * WARP_LANES + lane, n - 1),
                    g0,
                    extent=groups_per_chunk,
                )
                r[h] = T.uint32(0)
                for j in T.unroll(groups_per_chunk):
                    if j < k_groups - g0:
                        r[h] = r[h] | (T.Cast("uint32", q[j]) << (8 * j))

        @T.macro
        def drain(acc):
            T.warpgroup_wait(0)
            T.warpgroup_fence_operand(acc, num_regs=acc_regs)

        @T.macro
        def store_tile(v, tile, ch0, ch1, fixed):
            out, sub, wi, g, srow0, as_s, stage_out, wg, lane = fixed
            if staged:
                # Stage the warpgroup's [token][64 rows] bf16 tile between two barriers of its
                # threads, then write 16-byte row pieces of tokens below m and rows below n.
                base = wg * nt * _STAGE_STRIDE
                row0 = tile * WGMMA_ROWS * uw + sub * WGMMA_ROWS
                T.sync_threads(bar_base + wg, WARPGROUP_THREADS)
                for c in T.unroll(acc_regs):
                    tok = (c // 4) * 8 + 2 * (lane % 4) + c % 2
                    row = wi * unit_rows + g + row_pair * ((c // 2) % 2)
                    flat_view(stage_out, base + tok * _STAGE_STRIDE + row)[0] = T.cast(
                        v[c] * T.if_then_else((c // 2) % 2 == 1, ch1, ch0) * as_s[tok], "bfloat16"
                    )
                T.sync_threads(bar_base + wg, WARPGROUP_THREADS)
                for jj in T.unroll(-(-nt * piece_count // WARPGROUP_THREADS)):
                    j = jj * WARPGROUP_THREADS + wi * WARP_LANES + lane
                    tok = j // piece_count
                    piece = j % piece_count
                    if j < nt * piece_count and tok < m and row0 + piece * piece_rows < n:
                        dst = flat_view(out, tok, row0 + piece * piece_rows, extent=piece_rows)
                        src = flat_view(
                            stage_out,
                            base + tok * _STAGE_STRIDE + piece * piece_rows,
                            extent=piece_rows,
                        )
                        for e in T.vectorized(piece_rows):
                            dst[e] = src[e]
            else:
                # WGMMA accumulator layout: element c of lane 4 g + t is row g + 8 ((c >> 1) & 1),
                # token 8 (c >> 2) + 2 t + (c & 1).
                for c in T.unroll(acc_regs):
                    tok = (c // 4) * 8 + 2 * (lane % 4) + c % 2
                    row = tile * WGMMA_ROWS * uw + srow0 + row_pair * ((c // 2) % 2)
                    if tok < m and row < n:
                        out[tok, row] = T.cast(
                            v[c] * T.if_then_else((c // 2) % 2 == 1, ch1, ch0) * as_s[tok],
                            "bfloat16",
                        )

        @T.macro
        def store_or_park(
            end,
            acc,
            park0,
            park1,
            parked0: T.Ref,
            parked1: T.Ref,
            ct_cur: T.Ref,
            seg_begin: T.Ref,
            ib,
            pch0: T.Ref,
            pch1: T.Ref,
            stores,
        ):
            """Store tile ``ct_cur`` when the segment ``[seg_begin, end)`` covers all of it;
            else park the segment's partial sum, in slot 0 when it opens the unit's run.

            The loop state is ``T.Ref`` so it is read in place: a by-value copy hides
            ``ct_cur``'s range from the output index, which then widens to int64.
            """
            if seg_begin == ct_cur * nchunk and end == (ct_cur + 1) * nchunk:
                store_tile(acc, ct_cur, pch0, pch1, stores)
            elif seg_begin == ib:
                for q in T.unroll(acc_regs):
                    park0[q] = acc[q]
                parked0 = 1  # noqa: F841 -- stores through the T.Ref
            else:
                for q in T.unroll(acc_regs):
                    park1[q] = acc[q]
                parked1 = 1  # noqa: F841 -- stores through the T.Ref

        @T.prim_func
        def main(
            act: T.Tensor((m, k), "float8_e4m3"),  # type: ignore
            wfull: T.Tensor(
                (max(full_blocks, 1), k_slices * units_per_block, unit_words), "uint64"
            ),  # type: ignore
            wtail: T.Tensor((max(compact_units, 1) * k_slices, unit_words), "uint64"),  # type: ignore
            gs: T.Tensor((n, k_groups), "uint8"),  # type: ignore
            ch: T.Tensor((n,), "float32"),  # type: ignore
            asc: T.Tensor((m,), "float32"),  # type: ignore
            xs: T.Tensor((num_ctas * uw * slot,), "float32"),  # type: ignore
            xf: T.Tensor((num_ctas * uw,), "int32"),  # type: ignore
            ws: T.Tensor((ws_floats,), "float32"),  # type: ignore
            out: T.Tensor((m, n), "bfloat16"),  # type: ignore
        ):
            with T.Kernel(num_ctas, threads=threads) as cid:
                aring = T.alloc_shared((nu * st * groups_per_chunk, nt, GROUP_SIZE), "float8_e4m3")
                wring = T.alloc_shared((nu * st, uw, chunk_units, unit_words), "uint64")
                scring = T.alloc_shared((nu * st * stage_scale_bytes,), "uint8")
                slots = (
                    T.alloc_shared((nw * _PARTIAL_SLOTS * slot if not rotated else 4,), "float32")
                    if shared_slots
                    else ws
                )
                sbase = 0 if shared_slots else cid * (nw * _PARTIAL_SLOTS * slot)
                stage_out = T.alloc_shared((nw * nt * _STAGE_STRIDE if staged else 8,), "bfloat16")
                as_s = T.alloc_shared((nt,), "float32")
                full = T.alloc_barrier([1] * (nu * st))
                # Each consumer warp of the unit arrives once.
                empty = T.alloc_barrier([warps_per_warpgroup * uw] * (nu * st))
                T.annotate_layout({aring: tilelang.layout.make_swizzled_layout(aring)})

                tx = T.get_thread_binding()
                warp = tx // WARP_LANES
                lane = tx % WARP_LANES
                gb = T.alloc_var("int32", init=0)
                ge = T.alloc_var("int32", init=0)
                count = T.alloc_var("int32", init=0)
                gb = cid * items // num_ctas
                ge = (cid + 1) * items // num_ctas
                count = ge - gb
                he = T.alloc_var("int32", init=0)
                ts = T.alloc_var("int32", init=0)
                he = T.if_then_else(
                    gb % nchunk == 0 or (gb // nchunk + 1) * nchunk > ge,
                    gb,
                    (gb // nchunk + 1) * nchunk,
                )
                ts = T.if_then_else(
                    ((ge - 1) // nchunk + 1) * nchunk <= ge,
                    ge,
                    T.max(he, ((ge - 1) // nchunk) * nchunk),
                )

                if tx == 0:
                    for i in T.serial(m):
                        as_s[i] = asc[i]
                    for i in T.serial(nt - m):
                        as_s[m + i] = T.float32(0)

                if warp >= warps_per_warpgroup * nw:
                    # The warps past the consumer warpgroups are the producers, one per unit.
                    pu = warp - warps_per_warpgroup * nw
                    ib = T.alloc_var("int32", init=0)
                    ie = T.alloc_var("int32", init=0)
                    ib = gb + pu * count // nu
                    ie = gb + (pu + 1) * count // nu
                    nx = T.alloc_local((scale_words,), "uint32")
                    cur = T.alloc_local((scale_words,), "uint32")
                    if ib < ie:
                        load_item_scales(
                            nx, gs, item_of(0, gb, ge, he, ts) if rotated else ib, lane
                        )
                    for kk in T.serial(count // nu + 1):
                        i = item_of(kk, gb, ge, he, ts) if rotated else ib + kk
                        if (kk < count) if rotated else (i < ie):
                            s = kk % st
                            T.barrier_wait(empty[pu * st + s], ((kk // st) & 1) ^ 1)
                            tile = i // nchunk
                            c = i % nchunk
                            if not ragged or tile < full_blocks:
                                T.tma_copy(
                                    wfull[
                                        tile * uw : tile * uw + uw,
                                        c * chunk_units : c * chunk_units + chunk_units,
                                        0:unit_words,
                                    ],
                                    wring[pu * st + s, :, :, :],
                                    barrier=full[pu * st + s],
                                    leader_scope_threads=WARP_LANES,
                                )
                            else:
                                # The compact last block's chunk: [slice][compact unit] rows, fewer
                                # slices in a last chunk that K leaves short.
                                u0 = c * chunk_slices * compact_units
                                if tail_slices == 0 or c < k_slices // chunk_slices:
                                    T.tma_copy(
                                        wtail[u0 : u0 + chunk_slices * compact_units, 0:unit_words],
                                        wring[pu * st + s, 0, 0 : chunk_slices * compact_units, :],
                                        barrier=full[pu * st + s],
                                        leader_scope_threads=WARP_LANES,
                                    )
                                elif tail_slices > 0:
                                    T.tma_copy(
                                        wtail[u0 : u0 + tail_slices * compact_units, 0:unit_words],
                                        wring[pu * st + s, 0, 0 : tail_slices * compact_units, :],
                                        barrier=full[pu * st + s],
                                        leader_scope_threads=WARP_LANES,
                                    )
                            for bx in T.unroll(groups_per_chunk):
                                k0 = c * bk + bx * GROUP_SIZE
                                T.tma_copy(
                                    act[0:nt, k0 : k0 + GROUP_SIZE],
                                    aring[(pu * st + s) * groups_per_chunk + bx, :, :],
                                    barrier=full[pu * st + s],
                                    leader_scope_threads=WARP_LANES,
                                )
                            for h in T.unroll(scale_words):
                                cur[h] = nx[h]
                            if (kk + 1 < count) if rotated else (i + 1 < ie):
                                load_item_scales(
                                    nx,
                                    gs,
                                    item_of(kk + 1, gb, ge, he, ts) if rotated else i + 1,
                                    lane,
                                )
                            # The stage's [row][group] scale bytes.
                            word = f"uint{8 * groups_per_chunk}"
                            rows = flat_view(
                                scring,
                                (pu * st + s) * stage_scale_bytes,
                                extent=unit_scale_rows,
                                dtype=word,
                            )
                            for h in T.unroll(scale_words):
                                rows[h * WARP_LANES + lane] = T.Cast(word, cur[h])
                            T.sync_warp()
                            if lane == 0:
                                T.barrier_arrive(full[pu * st + s])
                else:
                    # Consumer warpgroup wg computes rows [sub * 64, sub * 64 + 64) of each tile
                    # of unit ul.
                    wg = T.alloc_var("int32", init=0)
                    # truncdiv, not //: the signed division the kernel's schedule is built from.
                    wg = T.shfl_sync(T.truncdiv(tx, WARPGROUP_THREADS), 0)
                    ul = wg // uw
                    sub = wg % uw
                    wi = warp % warps_per_warpgroup
                    tw = wi * WARP_LANES + lane
                    g = lane // 4
                    srow0 = sub * WGMMA_ROWS + wi * unit_rows + g
                    ib = T.alloc_var("int32", init=0)
                    ie = T.alloc_var("int32", init=0)
                    ib = gb + ul * count // nu
                    ie = gb + (ul + 1) * count // nu
                    acc = T.alloc_local((acc_regs,), "float32")
                    frag = T.alloc_local((ring * frag_regs,), "uint32")
                    # The words item_tables and the group shuffles fill.
                    tables = T.alloc_local((5,), "uint32")
                    group = T.alloc_local((8,), "uint32")
                    vnext = T.alloc_local((lane_words,), "uint32")
                    vcur = T.alloc_local((lane_words,), "uint32")
                    negative = T.alloc_local((1,), "int32")
                    # K-major, 128-byte-swizzled activation (LBO 16 B, SBO 1024 B).
                    desc = T.alloc_wgmma_desc()
                    T.initialize_wgmma_descriptor(desc, aring.access_ptr("r"), 1, 1, 64)
                    wwords = T.make_tensor_from_addr(
                        T.access_ptr(wring[0, 0, 0, 0], "r"),
                        (nu * st * uw * chunk_units * WARP_LANES * lane_words,),
                        "uint32",
                        storage_scope="shared.dyn",
                    )
                    park0 = T.alloc_local((acc_regs,), "float32")
                    park1 = T.alloc_local((acc_regs,), "float32")
                    ct_cur = T.alloc_var("int32", init=-1)
                    seg_begin = T.alloc_var("int32", init=0)
                    prev_st = T.alloc_var("int32", init=-1)
                    fresh = T.alloc_var("int32", init=1)
                    parked0 = T.alloc_var("int32", init=0)
                    parked1 = T.alloc_var("int32", init=0)
                    pch0 = T.alloc_var("float32", init=0)
                    pch1 = T.alloc_var("float32", init=0)
                    stores = (out, sub, wi, g, srow0, as_s, stage_out, wg, lane)
                    consumes = (
                        acc,
                        frag,
                        tables,
                        group,
                        vnext,
                        vcur,
                        desc,
                        negative,
                        wwords,
                        scring,
                    )
                    consumes += (empty, sub * units_per_block + wi, srow0, lane)
                    T.sync_threads(consumer_bar, consumer_threads)

                    if rotated:
                        seg_end = T.alloc_var("int32", init=0)
                        for kk in T.serial(count + 1):
                            i = item_of(kk, gb, ge, he, ts)
                            # -2 is no tile and not ct_cur's initial -1: kk == count flushes.
                            ct = T.if_then_else(kk < count, i // nchunk, -2)
                            if ct != ct_cur:
                                if ct_cur >= 0:
                                    drain(acc)
                                    if seg_end < (ct_cur + 1) * nchunk:
                                        # A part of a tile another CTA owns: handed on at once.
                                        publish(xs, xf, cid * uw + sub, acc, wg, tw)
                                    else:
                                        if seg_begin > ct_cur * nchunk:
                                            receive_all(
                                                xs, xf, acc, ct_cur * nchunk, cid, sub, wg, tw
                                            )
                                        store_tile(acc, ct_cur, pch0, pch1, stores)
                                if kk < count:
                                    ct_cur = ct
                                    seg_begin = i
                                    pch0 = channel_scale(ch, ct, srow0)
                                    pch1 = channel_scale(ch, ct, srow0 + row_pair)
                                    fresh = 1
                            if kk < count:
                                s = kk % st
                                T.barrier_wait(full[s], (kk // st) & 1)
                                c = i % nchunk
                                consume(
                                    consumes,
                                    s,
                                    T.min(bk, k - c * bk),
                                    fresh,
                                    T.if_then_else(prev_st >= 0, prev_st, -1),
                                    units_of(i),
                                )
                                fresh = 0
                                prev_st = s
                                seg_end = i + 1
                        drain(acc)
                        if prev_st >= 0 and lane == 0:
                            T.barrier_arrive(empty[prev_st])
                    else:
                        for kk in T.serial(count // nu + 1):
                            i = ib + kk
                            if i < ie:
                                ct = i // nchunk
                                if ct != ct_cur:
                                    if ct_cur >= 0:
                                        drain(acc)
                                        store_or_park(
                                            i,
                                            acc,
                                            park0,
                                            park1,
                                            parked0,
                                            parked1,
                                            ct_cur,
                                            seg_begin,
                                            ib,
                                            pch0,
                                            pch1,
                                            stores,
                                        )
                                    ct_cur = ct
                                    seg_begin = i
                                    pch0 = channel_scale(ch, ct, srow0)
                                    pch1 = channel_scale(ch, ct, srow0 + row_pair)
                                    fresh = 1
                                s = kk % st
                                T.barrier_wait(full[ul * st + s], (kk // st) & 1)
                                c = i % nchunk
                                consume(
                                    consumes,
                                    ul * st + s,
                                    T.min(bk, k - c * bk),
                                    fresh,
                                    T.if_then_else(prev_st >= 0, ul * st + prev_st, -1),
                                    units_of(i),
                                )
                                fresh = 0
                                prev_st = s
                        drain(acc)
                        if ct_cur >= 0 and prev_st >= 0 and lane == 0:
                            T.barrier_arrive(empty[ul * st + prev_st])
                        if ct_cur >= 0:
                            store_or_park(
                                ie,
                                acc,
                                park0,
                                park1,
                                parked0,
                                parked1,
                                ct_cur,
                                seg_begin,
                                ib,
                                pch0,
                                pch1,
                                stores,
                            )
                        # Each warpgroup parks its head and tail partial sums in its own two slots.
                        if parked0 == 1:
                            park(slots, sbase + (wg * _PARTIAL_SLOTS) * slot, park0, tw)
                        if parked1 == 1:
                            park(slots, sbase + (wg * _PARTIAL_SLOTS + 1) * slot, park1, tw)
                        T.sync_threads(consumer_bar, consumer_threads)
                        if ib < ie:
                            cto = ib // nchunk
                            lfirst = T.max(gb, cto * nchunk)
                            llast = T.min(ge, (cto + 1) * nchunk) - 1
                            tl_last = (ge - 1) // nchunk
                            # This CTA's part of its last tile goes out first; publishing never waits.
                            if ie == ge and tl_last != cto and (tl_last + 1) * nchunk > ge:
                                publish(xs, xf, cid * uw + sub, park1, wg, tw)
                            if llast < ie and (ib > cto * nchunk or (cto + 1) * nchunk > ge):
                                # This unit holds tile cto's last in-CTA item: add the earlier units'.
                                for v in T.serial(nu):
                                    if v < ul:
                                        vb = gb + v * count // nu
                                        ve = gb + (v + 1) * count // nu
                                        if vb < ve and ve > lfirst:
                                            # Add the partial sums park wrote for unit v.
                                            src = flat_view(
                                                slots,
                                                sbase
                                                + (
                                                    (v * uw + sub) * _PARTIAL_SLOTS
                                                    + T.if_then_else(vb >= cto * nchunk, 0, 1)
                                                )
                                                * slot
                                                + tw * acc_regs,
                                                extent=acc_regs,
                                            )
                                            for q in T.unroll(acc_regs // 4):
                                                for e in T.vectorized(4):
                                                    park0[4 * q + e] = (
                                                        park0[4 * q + e] + src[4 * q + e]
                                                    )
                                # Tile cto starts in an earlier CTA: add every earlier CTA's part.
                                if (cto + 1) * nchunk <= ge and cto * nchunk < gb:
                                    receive_all(xs, xf, park0, cto * nchunk, cid, sub, wg, tw)
                                if (cto + 1) * nchunk > ge:
                                    publish(xs, xf, cid * uw + sub, park0, wg, tw)
                                else:
                                    c0 = channel_scale(ch, cto, srow0)
                                    c1 = channel_scale(ch, cto, srow0 + row_pair)
                                    store_tile(park0, cto, c0, c1, stores)
                        T.sync_threads(consumer_bar, consumer_threads)

        return main

    return build()


class _FortyTokenBoard(NamedTuple):
    """The facts of one calibrated board the 40-token dispatch rule is measured on."""

    sm_count: int
    # The smallest power-of-two stride between 64-row weight blocks that slows the
    # 40-token tile on this board's DRAM system.
    min_slow_block_stride: int


class GEMMW4A8DecodeKernel(Kernel, GEMMW4A8FwdInterface):
    """W4A8 NT GEMM for small token counts over the prepacked weight.

    Each instance owns its cross-CTA flag workspace, so one instance must not run on two
    streams at once; the flags are zero again when a launch ends, so CUDA graph replays need
    no reset.

    Args:
        m: Token rows, 1..40; dispatch takes 33..40 only on the grids the 40-token tile wins.
        n: Output columns, a multiple of 16.
        k: Contraction dim, a multiple of 128.
    """

    # A 16- to 40-token unit's warpgroups where N allows off the exchange-free grid, and its
    # item's K where K allows: the config selection picks them and the 40-token dispatch rule
    # counts in them.
    _WIDE_UNIT_WARPGROUPS = 2
    _WIDE_ITEM_K = 4 * GROUP_SIZE
    base_token_limit = 32
    token_tiles = (8, 16, base_token_limit, 40)
    preferred_over = frozenset({"gemm_w4a8_prefill"})

    # WGMMA, TMA and mbarrier transaction counts.
    supported_archs: list[int] = [90]
    # The tuner times one JIT launch, while a config here also sizes the workspaces.
    autotune_configs = None

    @classmethod
    def refusal(cls, call: GEMMW4A8Call) -> str | None:
        """Serve small token counts, and 33 to 40 tokens on the grids the 40-token tile wins."""
        if call.m > cls.token_tiles[-1]:
            return f"serves m <= {cls.token_tiles[-1]}, got {call.m}"
        if call.m > cls.base_token_limit:
            # By calibration key (``tileops._utils.calibration_key``). A board without an
            # entry keeps 33 to 40 tokens on the prefill kernel.
            boards = {"h200": _FortyTokenBoard(sm_count=132, min_slow_block_stride=512 * 1024)}
            board = boards.get(call.calibration)
            if board is None or call.sm_count != board.sm_count:
                return "40-token tiles have no rule measured on this board"
            # Whole two-warpgroup units and wide items only.
            tile_rows = cls._WIDE_UNIT_WARPGROUPS * WGMMA_ROWS
            item_k = cls._WIDE_ITEM_K
            if call.n % tile_rows or call.k % item_k:
                return f"40-token tiles need N a multiple of {tile_rows} and K of {item_k}"
            tiles = call.n // tile_rows
            # Past one wave the prefill kernel splits tiles with stream-K; one contiguous item
            # run per SM finishes first.
            if tiles <= call.sm_count:
                return f"40-token tiles serve more than one wave of {tile_rows}-row tiles"
            # Equal item runs on every SM, or 64-row weight blocks a power-of-two stride of at
            # least the board's slow stride apart, put every SM's weight stream on a common
            # stride; such grids stay with the prefill kernel.
            items = tiles * (call.k // item_k)
            if items % call.sm_count == 0:
                return f"40-token tiles need {items} items not to divide over {call.sm_count} SMs"
            block_bytes = W4A8_LAYOUT.tile_rows * call.k // 2
            if block_bytes >= board.min_slow_block_stride and block_bytes & (block_bytes - 1) == 0:
                return f"40-token tiles need {block_bytes}-byte weight blocks off a power of two"
        if call.group_size != GROUP_SIZE:
            return f"requires group_size {GROUP_SIZE}"
        if (
            call.m < 1
            or call.n <= 0
            or call.k <= 0
            or call.n % W4A8_LAYOUT.unit_rows
            or call.k % W4A8_LAYOUT.tile_k
        ):
            return f"no config covers m={call.m}, n={call.n}, k={call.k}"
        try:
            _select_config(call.m, call.n, call.k, call.smem_budget, call.sm_count)
        except ValueError as exc:
            return str(exc)
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMW4A8Call) -> Entry:
        index = call.device_index
        identity = (call.m, call.n, call.k, call.group_size, index)
        return identity, lambda: cls(call.m, call.n, call.k, device_index=index)

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m, self.n, self.k = m, n, k
        self.init_config()
        self._smem = self.build_target.smem_budget
        self.program(self._compile)
        device = self._build_device
        layout = W4A8_LAYOUT
        full, compact = n // layout.tile_rows, (n % layout.tile_rows) // layout.unit_rows
        unit_words = layout.unit_bytes // torch.uint64.itemsize
        k_units = k // layout.unit_k * (layout.tile_rows // layout.unit_rows)
        # Views the kernel takes for a block kind the weight does not have; never read.
        self._full_placeholder = (
            None
            if full
            else torch.zeros((1, k_units, unit_words), dtype=torch.uint64, device=device)
        )
        self._compact_placeholder = (
            None
            if compact
            else torch.zeros((k // layout.unit_k, unit_words), dtype=torch.uint64, device=device)
        )

    def _compile(self, cfg: dict) -> tuple:
        """The decode program compiled from *cfg*, and the workspace *cfg* sizes for it:
        partial sums, their ready flags and the in-CTA partial slots, which the kernel holds."""
        reason = _check_config(self.m, self.n, self.k, cfg, self._smem, self.build_target.sm_count)
        if reason is not None:
            raise ValueError(reason)
        nt, nw, uw, ctas = (
            cfg["block_tokens"],
            cfg["warpgroups"],
            cfg["unit_warpgroups"],
            cfg["num_ctas"],
        )
        # Whether the in-CTA partial sums fit in shared memory beside the ring.
        shared_slots = _shared_bytes(nt, nw, uw, cfg["block_k"], cfg["num_stages"])[1] <= self._smem
        device = self._build_device
        # FP32 partial sums of one warpgroup's m64 x nt accumulator.
        slot = WGMMA_ROWS * nt
        size = ctas * uw * slot
        partials = self._workspace(
            ("partials", size), lambda: torch.empty(size, dtype=torch.float32, device=device)
        )
        # Zero between launches: a publisher sets its flag to 1 and its one reader clears it.
        flags = self._workspace(
            ("flags", ctas * uw),
            lambda: torch.zeros(ctas * uw, dtype=torch.int32, device=device),
        )
        unit_size = 4 if shared_slots else ctas * nw * _PARTIAL_SLOTS * slot
        unit_partials = self._workspace(
            ("unit_partials", unit_size),
            lambda: torch.empty(unit_size, dtype=torch.float32, device=device),
        )
        program = _gemm_w4a8_decode_kernel(
            self.m,
            self.n,
            self.k,
            nt,
            nw,
            uw,
            cfg["block_k"],
            cfg["num_stages"],
            ctas,
            shared_slots,
        )
        return CompiledProgram(program), partials, flags, unit_partials

    @property
    def default_config(self) -> dict:
        """A legal config for this shape and device."""
        return _select_config(
            self.m,
            self.n,
            self.k,
            self.build_target.smem_budget,
            self.build_target.sm_count,
        )

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_group_scale: torch.Tensor,
        weight_channel_scale: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        n, k, layout = self.n, self.k, W4A8_LAYOUT
        full = n // layout.tile_rows
        flat = packed_weight.reshape(-1)
        # Whole row blocks of tile_rows * K / 2 bytes, then the compact last block, as rows of
        # one unit.
        full_bytes = full * (k // layout.tile_k) * layout.tile_bytes
        unit_words = layout.unit_bytes // torch.uint64.itemsize
        wfull = (
            flat[:full_bytes].view(torch.uint64).view(full, -1, unit_words)
            if full
            else self._full_placeholder
        )
        wtail = (
            flat[full_bytes:].view(torch.uint64).view(-1, unit_words)
            if self._compact_placeholder is None
            else self._compact_placeholder
        )
        out = torch.empty((self.m, n), dtype=torch.bfloat16, device=activation.device)
        program, partials, flags, unit_partials = self.program(self._compile)
        program(
            activation,
            wfull,
            wtail,
            weight_group_scale.view(torch.uint8),
            weight_channel_scale,
            activation_scale,
            partials,
            flags,
            unit_partials,
            out,
        )
        return out
