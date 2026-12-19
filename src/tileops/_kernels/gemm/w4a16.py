"""W4A16 GEMM over the weight layout produced by ``W4A16RepackKernel``."""

import functools
import itertools
import math
import operator
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._kernels.gemm.call_spec import GEMMW4A16Call, GEMMW4A16FwdInterface
from tileops._kernels.gemm.common import splitk_reduce_kernel
from tileops._kernels.gemm.wgmma import store_trans_64
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.tiling import align_up


@dataclass(frozen=True)
class W4A16Layout:
    """Constants fixed by the packed-weight ABI, not tuning parameters."""

    mma_step_k: int = 128
    lanes: int = 4
    fp16_nibble_bias: int = 1024


@dataclass(frozen=True)
class _Calibration:
    """Cost-model coefficients fitted on one calibrated board; they only rank legal configs."""

    dequant: float = 1.627e-08
    dequant_ws: float = 3.475e-08
    mma: float = 3.0e-10
    iter_ns: float = 1.071e-03
    stage_fill: float = 2.950e-04
    wave: float = 2.922e-03
    reduce_bytes_per_ms: float = 1.345e9
    meta_staging_crossover_bytes: int = 48 * 1024
    # Stream-K is offered only when at least this fraction of the SMs would idle.
    stream_min_idle_fraction: float = 0.02
    # Ring depth a 128-row tile split at most two ways takes on 128-wide K tiles, which the
    # cross-tile mainloop runs (`_cross_tile_wgmma`).
    cross_tile_stages: int = 4


@dataclass(frozen=True)
class _ConfigSpace:
    """Search space and SM90 resource limits."""

    block_ms: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
    block_ns: tuple[int, ...] = (64, 128)
    block_ks: tuple[int, ...] = (128, 256, 512)
    stages: tuple[int, ...] = (2, 3, 4)
    threads: tuple[int, ...] = (128, 256)
    split_ks: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 16)
    max_m_tiles: int = 64
    # Headroom below the opt-in limit for the allocator's rounding and the static barriers,
    # which ``_smem_bytes`` does not model.
    smem_bytes: int = BLOCK_SHARED_BYTES_OPT_IN[90] - 1024
    # Warp-specialized allocations must satisfy
    # (producer_reg + consumer_reg) * threads <= 65536 registers per SM90 SM.
    producer_reg: int = 32
    consumer_reg: int = 224
    # Most CTAs that write one N tile's stream-K partials.
    stream_slots: int = 3


W4A16_LAYOUT = W4A16Layout()
# The cost model's fit, calibrated on H200; every board ranks with it.
_CALIBRATION = _Calibration()
# One space for the enumeration, the cost model, the builder's register split and the
# kernel's stream-K reduce, so the configs ranked are the configs built.
_CONFIG_SPACE = _ConfigSpace()

__all__ = [
    "W4A16_LAYOUT",
    "GEMMW4A16Kernel",
    "GEMMW4A16MMAKernel",
    "GEMMW4A16TwoGroupKernel",
]


@target_cache(maxsize=32)
def _w4a16_streamk_reduce_kernel(
    tiles_n: int, slots: int, m: int, n: int, block_n: int, dtype: str
) -> Callable:
    """Sum the ``[tiles_n, slots, m, block_n]`` FP32 stream-K partials into ``[m, n]``."""

    @tilelang.jit(compile_flags=[*CUDA_BF16_COMPILE_FLAGS])
    def build(elems_per_cta: int = 1024) -> Callable:
        def slot_sum(partials, tile, row, offset):
            return functools.reduce(
                operator.add, [partials[tile, slot, row, offset] for slot in range(slots)]
            )

        @T.prim_func
        def main(
            partials: T.Tensor((tiles_n, slots, m, block_n), "float"),  # type: ignore
            output: T.Tensor((m, n), dtype),  # type: ignore
        ) -> None:
            total = m * n
            with T.Kernel(T.ceildiv(total, elems_per_cta), threads=256) as bx:
                for t in T.Parallel(elems_per_cta):
                    index = bx * elems_per_cta + t
                    if index < total:
                        row = index // n
                        col = index % n
                        tile = col // block_n
                        offset = col % block_n
                        output[row, col] = T.cast(slot_sum(partials, tile, row, offset), dtype)

        return main

    return build


def _stream_tile_ctas(tiles_n: int, k_iters: int, stream_ctas: int) -> list[list[int]]:
    """Each N tile's first CTA and how many CTAs run its units, with CTA ``c`` running units
    ``c * units // stream_ctas`` up to the next CTA's first, as the streamed kernel splits
    them. A CTA's slot in a tile is its index past the tile's first CTA."""
    units = tiles_n * k_iters
    first, used = [stream_ctas] * tiles_n, [0] * tiles_n
    for cta in range(stream_ctas):
        start, end = cta * units // stream_ctas, (cta + 1) * units // stream_ctas
        for tile in range(start // k_iters, -(-end // k_iters)):
            first[tile] = min(first[tile], cta)
            used[tile] += 1
    return [first, used]


def _stage_meta_per_tile(
    threads: int, block_m: int, block_k: int, block_n: int, all_groups: int
) -> bool:
    """Whether a tile reloads scale and zero every K tile instead of staging all of K once.

    A 128-thread tile reloads on narrow K tiles, and on wide ones when staging all
    metadata exceeds the calibrated crossover. A 256-thread tile reloads on 128-wide K
    tiles of at most 128 rows, and on every K tile when it defers its scale; wider K tiles
    of more rows, and the 256-row variant, exceed assembler constraints.
    """
    if threads == 256:
        return block_m <= 128 and (block_k == 128 or block_m <= 32)
    return threads == 128 and (
        block_k <= 256 or block_n * all_groups * 3 > _CALIBRATION.meta_staging_crossover_bytes
    )


def _meta_window(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    threads: int,
    split_k: int,
    stream_ctas: int,
    k: int,
    group_size: int,
) -> int:
    """Groups of a per-K-tile metadata copy that goes out as ``cp.async``, or 0 for a plain copy.

    A K tile's zero points are under four bytes a row, a load the producer waits for before it
    issues the K tile's TMA. Where one consumer warpgroup's ring is never refilled, the producer
    instead copies the four groups at a multiple of four that hold the K tile's groups, as 4-
    and 8-byte copies. These are aligned and inside the row when K's groups are a multiple of
    four, and hold the K tile's groups when their count divides four.
    """
    window = 4
    per_tile_meta = _stage_meta_per_tile(threads, block_m, block_k, block_n, k // group_size)
    k_tiles = -(-k // block_k)
    # The producer refills a stage when the longest slice has more K tiles than the ring has
    # stages, or when the CTA streams a varying K range.
    unrefilled = stream_ctas <= 0 and -(-k_tiles // split_k) <= num_stages
    aligned = (k // group_size) % window == 0 and window % (block_k // group_size) == 0
    return window if threads == 128 and per_tile_meta and unrefilled and aligned else 0


def _narrow_tile(block_m: int) -> bool:
    """Whether this is the one-WGMMA-column tile that serves decode.

    It uses the logical M extent. Wider tiles use a whole-tile M.
    """
    return block_m == 8


def _pair_reduced(m: int, n: int, k: int, group_size: int, sms: int, cfg: dict) -> bool:
    """Whether ``cfg``'s split runs as a two-CTA cluster that sums its two K slices over
    distributed shared memory instead of launching a reduction. The two-warpgroup pair always
    does. One consumer warpgroup on 64 weight rows sends its whole partial to the peer, and
    pairs only where that landing area fits beside its ring and every cluster launches in the
    first wave; past it, where a later cluster waits for two SMs of one GPC to free at once, it
    keeps the reduction launch."""
    block_m, block_n = cfg["block_m"], cfg["block_n"]
    threads, split_k = cfg["threads"], cfg["split_k"]
    if split_k == 2 and threads == 256 and block_n == 128:
        return True
    if split_k != 2 or threads != 128 or block_n != 64:
        return False
    ctas = -(-m // block_m) * -(-n // block_n) * split_k
    ring = _pipelined_smem_bytes(
        block_m, block_n, cfg["block_k"], cfg["num_stages"], threads, k, group_size, split_k
    )
    # A pair's landing area holds one consumer warpgroup's FP32 partial.
    landing = block_n * block_m // threads * 128 * 4
    return ctas <= sms and ring + landing <= _CONFIG_SPACE.smem_bytes


def _cross_tile_smem_bytes(
    block_m: int, block_n: int, block_k: int, num_stages: int, k: int, split_k: int
) -> int:
    """Shared memory of the cross-tile mainloop: the ring, the slice's metadata held whole,
    and a pair's landing area. Its output is staged in the drained ring."""
    k_tiles = -(-k // block_k)
    k_slice = -(-k_tiles // split_k)
    # The slice's metadata groups, rounded up to even so that 128 weight rows of them split
    # evenly over 256 consumer threads.
    meta_cols = k_slice + k_slice % 2
    total = num_stages * (block_m * block_k * 2 + block_n * block_k // 2)
    total += block_n * meta_cols * 3
    if split_k == 2:
        total += block_n * block_m // 256 * 128 * 4
    return total


def _cross_tile_wgmma(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    threads: int,
    k: int,
    group_size: int,
    split_k: int,
    stream_ctas: int = 0,
) -> bool:
    """Whether the tile runs the hand-written warp-specialized mainloop that keeps one WGMMA
    in flight across K tiles: 128 rows by 128 weight rows on two consumer warpgroups, one
    group per 128-wide K tile, a ring of at least three stages, split at most two ways, with
    the slice's metadata resident in shared memory."""
    return (
        block_m == 128
        and block_n == 128
        and threads == 256
        and block_k == group_size == W4A16_LAYOUT.mma_step_k
        and num_stages >= 3
        and split_k <= 2
        and stream_ctas == 0
        and _cross_tile_smem_bytes(block_m, block_n, block_k, num_stages, k, split_k)
        <= _CONFIG_SPACE.smem_bytes
    )


def _drained_ring(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    threads: int,
    n: int,
    k: int,
    group_size: int,
    split_k: int,
) -> bool:
    """Whether the tile runs the hand-written ring that drains each K tile's WGMMA before it
    releases the stage: two consumer warpgroups of 64 weight rows, one group per 128-wide K
    tile, whole K in one slice with its metadata staged once. Each warpgroup stores its rows
    from a drained stage, which holds the output tile because a K tile is as wide as the weight
    rows, with a TMA store, whose global rows must be 16-byte aligned: N a multiple of 8. The
    stage is the next-to-last K tile's, which the last K tile refills on a one-stage ring."""
    return (
        threads == 256
        and num_stages >= 2
        and n % 8 == 0
        and block_n == 128
        and block_k == group_size == W4A16_LAYOUT.mma_step_k
        and split_k == 1
        and not _stage_meta_per_tile(threads, block_m, block_k, block_n, k // group_size)
        and _cross_tile_smem_bytes(block_m, block_n, block_k, num_stages, k, split_k)
        <= _CONFIG_SPACE.smem_bytes
    )


def _pipelined_smem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    threads: int,
    k: int,
    group_size: int,
    split_k: int,
) -> int:
    """Shared memory of the pipelined mainloop's ring and metadata, without a pair's landing."""
    per_tile_meta = _stage_meta_per_tile(threads, block_m, block_k, block_n, k // group_size)
    k_tiles = -(-k // block_k)
    k_slice = -(-k_tiles // split_k)
    meta_groups = block_k // group_size if per_tile_meta else k_slice * (block_k // group_size)
    ring = num_stages * (block_m * block_k * 2 + block_n * block_k // 2)
    # Each stage holds its K tile's metadata window.
    window = _meta_window(block_m, block_n, block_k, num_stages, threads, split_k, 0, k, group_size)
    if window:
        return ring + num_stages * block_n * window * 3
    return ring + block_n * meta_groups * 3


def _smem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    threads: int,
    k: int,
    group_size: int,
    split_k: int = 1,
    *,
    n: int,
) -> int:
    """Return dynamic shared memory required by one CTA; *n* picks the drained ring."""
    if _cross_tile_wgmma(
        block_m, block_n, block_k, num_stages, threads, k, group_size, split_k
    ) or _drained_ring(block_m, block_n, block_k, num_stages, threads, n, k, group_size, split_k):
        return _cross_tile_smem_bytes(block_m, block_n, block_k, num_stages, k, split_k)
    total = _pipelined_smem_bytes(
        block_m, block_n, block_k, num_stages, threads, k, group_size, split_k
    )
    # A two-warpgroup pair's landing area. A one-warpgroup split pairs only where its landing
    # fits (`_pair_reduced`), so the landing never decides its legality.
    if split_k == 2 and threads == 256 and block_n == 128:
        total += block_n * block_m // threads * 128 * 4
    return total


@target_cache(maxsize=8)
def _warn_off_calibration_board(calibration: str | None, device: torch.device | None) -> None:
    """Warn once per device that the tile ranking is running off its fit."""
    if calibration != "h200":
        warnings.warn(
            f"{torch.cuda.get_device_name(device)} is not a board the W4A16 tile "
            "cost model was fitted on, so `default_config` ranks tiles by coefficients "
            "that do not describe this board; pass `config=` to choose one yourself",
            RuntimeWarning,
            stacklevel=3,
        )


def _legal_configs(m: int, n: int, k: int, group_size: int, sms: int | None = None):
    """Every tile the builder accepts for a shape the signature admits; stream-K variants only
    when ``sms`` is given. The signature requires ``k`` a multiple of ``group_size`` and the
    builder raises without it, so this enumeration assumes it rather than testing it."""
    for block_m in _CONFIG_SPACE.block_ms:
        if block_m > max(8, 2 * m) or -(-m // block_m) > _CONFIG_SPACE.max_m_tiles:
            continue
        for block_n in _CONFIG_SPACE.block_ns:
            for threads in _CONFIG_SPACE.threads:
                if threads < 128 * (block_n // 64) or block_m * block_n // threads > 256:
                    continue
                if block_n == 64 and threads > 128:
                    continue
                for block_k in _CONFIG_SPACE.block_ks:
                    # A K tile wider than K, or a ring deeper than K's tiles, only stages
                    # padding.
                    if block_k > max(k, _CONFIG_SPACE.block_ks[0]):
                        continue
                    k_iters = -(-k // block_k)
                    for num_stages in _CONFIG_SPACE.stages:
                        if num_stages > max(k_iters, _CONFIG_SPACE.stages[0]):
                            continue
                        for split_k in _CONFIG_SPACE.split_ks:
                            # The builder takes 1 to ``k_iters`` slices.
                            if split_k > k_iters or (split_k > 1 and k_iters // split_k < 2):
                                continue
                            smem = _smem_bytes(
                                block_m,
                                block_n,
                                block_k,
                                num_stages,
                                threads,
                                k,
                                group_size,
                                split_k,
                                n=n,
                            )
                            if smem > _CONFIG_SPACE.smem_bytes:
                                continue
                            config = {
                                "block_m": block_m,
                                "block_n": block_n,
                                "block_k": block_k,
                                "num_stages": num_stages,
                                "threads": threads,
                                "producer_reg": _CONFIG_SPACE.producer_reg if threads > 128 else 0,
                                "consumer_reg": _CONFIG_SPACE.consumer_reg if threads > 128 else 0,
                                "split_k": split_k,
                                "stream_ctas": 0,
                            }
                            yield config
                            ctas = -(-m // block_m) * -(-n // block_n)
                            stream_eligible = (
                                sms is not None
                                and split_k == 1
                                and _narrow_tile(block_m)
                                # The streamed kernel accumulates one consumer warpgroup.
                                and threads == 128
                                and block_k == 512
                                and -(-m // block_m) == 1
                                and n % block_n == 0
                                and _stage_meta_per_tile(
                                    threads, block_m, block_k, block_n, k // group_size
                                )
                                and ctas < sms
                                and sms <= (_CONFIG_SPACE.stream_slots - 1) * ctas
                                and (sms - ctas) / sms >= _CALIBRATION.stream_min_idle_fraction
                            )
                            if stream_eligible:
                                yield {**config, "stream_ctas": sms}


class _TileBuffers(NamedTuple):
    """The shared and register tiles one CTA holds; ``tmps``/``scales`` have one per K sub-step.

    With ``split_last``, ``activation_shared`` holds the K tile's columns but the last
    sub-step's, which ``activation_last`` holds, so that each is released after the WGMMAs
    reading it retire; otherwise ``activation_last`` is ``None``.
    """

    activation_shared: Any
    activation_last: Any
    packed_shared: Any
    scale_shared: Any
    zero_shared: Any
    frag_a: Any
    frag_b: Any
    frag_c: Any
    frag_d: Any
    output_local: Any
    run_local: Any
    scale_scalar: Any
    tmps: tuple
    scales: tuple
    out_shared: Any
    anchor: Any


@functools.lru_cache(maxsize=32)  # lint: target-cache allow: shape-only legality
def _has_legal_config(m: int, n: int, k: int, group_size: int) -> bool:
    """Whether :func:`_select_config` finds a legal config for this shape on any device."""
    return next(_legal_configs(m, n, k, group_size), None) is not None


def _select_config(m: int, n: int, k: int, group_size: int, sms: int) -> dict:
    """Choose the legal tile and K slicing the cost model puts fastest.

    The cost model has no term for the cross-tile mainloop: a pick that mainloop can run on
    ``cross_tile_stages`` 128-wide K tiles takes that ring instead. Nor has it a term for the
    issue rate of a deferred-scale tile's one consumer warpgroup: such a pick takes twice
    its weight rows on two consumer warpgroups, split over as many K slices as keep its CTA
    count, where its N tiles pair up, that config is legal, and the pair shortens the CTA.
    """

    def _config_cost(m: int, n: int, k: int, cfg: dict, sms: int) -> float:
        """Modelled milliseconds for one launch of ``cfg``."""
        block_m, block_n = cfg["block_m"], cfg["block_n"]
        block_k, num_stages, threads = cfg["block_k"], cfg["num_stages"], cfg["threads"]
        split_k = cfg["split_k"]
        fit = _CALIBRATION
        # A split that does not divide the K tiles runs as long as its longest slice.
        k_tiles = -(-k // block_k)
        k_eff = -(-k_tiles // split_k) * block_k
        waves = -(-((-(-m // block_m)) * (-(-n // block_n)) * split_k) // sms)
        math_warpgroups = min(threads // 128, block_n // 64)
        rows_per_warpgroup = block_n / math_warpgroups
        warp_specialized = threads > 128
        # A deeper ring hides more of each K tile's latency but takes longer to fill.
        cost = waves * (
            rows_per_warpgroup * k_eff * (fit.dequant + fit.dequant_ws * warp_specialized)
            + rows_per_warpgroup * block_m * k_eff * fit.mma
            + (k_eff / block_k) * fit.iter_ns / num_stages
            + num_stages * fit.stage_fill
            + fit.wave
        )
        if split_k > 1:
            cost += (split_k * m * n * 4 + m * n * 2) / fit.reduce_bytes_per_ms
        if cfg["stream_ctas"]:
            ctas = -(-m // block_m) * -(-n // block_n)
            cost *= ctas / cfg["stream_ctas"]
            reduce_bytes = _CONFIG_SPACE.stream_slots * m * n * 4 + m * n * 2
            cost += reduce_bytes / fit.reduce_bytes_per_ms
        return cost

    legal = list(_legal_configs(m, n, k, group_size, sms))
    if not legal:
        raise ValueError(f"no legal W4A16 tile for m={m}, n={n}, k={k}")
    best = min(legal, key=lambda cfg: _config_cost(m, n, k, cfg, sms))
    # Half as many N tiles, each split over twice the K slices: at most the pick's CTAs.
    if best["threads"] == 128 and best["block_m"] <= 32 and n % (2 * best["block_n"]) == 0:
        tiles = -(-m // best["block_m"]) * (n // best["block_n"])
        ctas = best["stream_ctas"] or tiles * best["split_k"]
        paired = {
            **best,
            "block_n": 2 * best["block_n"],
            "threads": 2 * best["threads"],
            "producer_reg": _CONFIG_SPACE.producer_reg,
            "consumer_reg": _CONFIG_SPACE.consumer_reg,
            "split_k": 2 * ctas // tiles,
            "stream_ctas": 0,
        }
        k_iters = -(-k // best["block_k"])
        k_slice = -(-k_iters // paired["split_k"])
        pick_slice = -(-k_iters // best["split_k"])
        cluster = paired["split_k"] == 2 and paired["threads"] == 256 and paired["block_n"] == 128
        # The second warpgroup doubles the rate the consumers free ring stages at, which a
        # paired slice longer than the ring keeps on the path. A slice the ring holds has
        # every K tile in flight from the start: the pair then pays only if it adds no K
        # tile to the longest slice, and a cluster pair, which also exchanges halves, only
        # if the pick's own slice refilled its ring and every cluster launches in the first
        # wave; a later cluster waits for two SMs of one GPC to free at once.
        if paired in legal and (
            k_slice > paired["num_stages"]
            or (
                2 * k_slice <= pick_slice
                and (not cluster or (pick_slice > best["num_stages"] and ctas <= sms))
            )
        ):
            return paired
    stages = _CALIBRATION.cross_tile_stages
    deeper = {**best, "block_k": W4A16_LAYOUT.mma_step_k, "num_stages": stages}
    if deeper in legal and _cross_tile_wgmma(
        deeper["block_m"],
        deeper["block_n"],
        deeper["block_k"],
        stages,
        deeper["threads"],
        k,
        group_size,
        deeper["split_k"],
        deeper["stream_ctas"],
    ):
        return deeper
    return best


@target_cache(maxsize=32)
def _gemm_w4a16_kernel(
    m: int,
    n: int,
    k: int,
    dtype: str,
    group_size: int,
    sms: int,
) -> Callable:
    """The W4A16 tile builder for one shape; ``sms`` is the build target's SM count, which
    decides whether a one-warpgroup split runs as a cluster pair (`_pair_reduced`)."""
    if k % group_size != 0:
        raise ValueError(f"K must be divisible by group_size={group_size}, got {k}")

    @tilelang.jit(
        # An int: TileLang rewrites a list's -1 in place to the first program's last index, and
        # the stream program has one more parameter than the others.
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            *csrc_include("cluster_partials.h", "w4a16_decode_helper.h"),
        ],
    )
    def build(
        block_m: int = 256,
        block_n: int = 128,
        block_k: int = 128,
        num_stages: int = 2,
        threads: int = 256,
        producer_reg: int = _CONFIG_SPACE.producer_reg,
        consumer_reg: int = _CONFIG_SPACE.consumer_reg,
        split_k: int = 1,
        stream_ctas: int = 0,
    ) -> Callable:
        """Build the tile; ``stream_ctas > 0`` spreads the K tiles over that many CTAs."""
        step_k = W4A16_LAYOUT.mma_step_k
        lanes = W4A16_LAYOUT.lanes
        fp16_nibble_bias = W4A16_LAYOUT.fp16_nibble_bias
        packed_k = block_k // 2
        run = (step_k // 2) // lanes
        steps = block_k // step_k
        if steps not in (1, 2, 3, 4):
            raise ValueError(
                f"block_k // step_k must be 1..4, got {steps}: the sub-steps are unrolled so"
                " each can own a weight fragment, and there are four of those"
            )
        all_groups = k // group_size
        tile_groups = block_k // group_size
        tiles_m = -(-m // block_m)
        tiles_n = -(-n // block_n)
        k_iters = -(-k // block_k)
        has_k_tail = k % block_k != 0
        if not 1 <= split_k <= k_iters:
            raise ValueError(f"split_k={split_k} must be 1 to the {k_iters} K tiles")
        # Slice ``bz`` takes K tiles ``bz * k_iters // split_k`` up to the next slice's first:
        # a split that does not divide the K tiles gives slices one K tile apart in length.
        # ``k_slice`` is the longest.
        even_slices = k_iters % split_k == 0
        k_slice = -(-k_iters // split_k)
        # Per-K-tile staging frees shared budget at the cost of re-reading. Otherwise a CTA
        # stages its slice's groups once; a partial K tile is zero-filled, so only the scale
        # and zero reads need the clamp below.
        per_tile_meta = _stage_meta_per_tile(threads, block_m, block_k, block_n, all_groups)
        stream_k = stream_ctas > 0
        # Only a refilled stage's release must wait for the WGMMAs reading it.
        refills = stream_k or k_slice > num_stages
        meta_window = _meta_window(
            block_m, block_n, block_k, num_stages, threads, split_k, stream_ctas, k, group_size
        )
        meta_groups = meta_window or (tile_groups if per_tile_meta else k_slice * tile_groups)
        # Groups per vectorized load of a split's metadata: its slice starts at a multiple of
        # the slice's length when the split divides the K tiles, else of a K tile's groups.
        # A partial K tile pads past the last group, so its loads clamp one group at a time.
        meta_vec = (
            1
            if has_k_tail
            else math.gcd(16, meta_groups, all_groups, meta_groups if even_slices else tile_groups)
        )
        # A tile of at most 32 rows is bound by the instructions its consumer issues, and
        # scaling its FP32 partials takes fewer of them than scaling every decoded weight.
        defer_scale = block_m <= 32
        # A two-stage ring refills a stage while the consumer runs only the next K tile, so the
        # wait for the last WGMMA before its release reaches the consumer; there the last
        # sub-step's columns get a buffer of their own and the rest is released before it.
        split_last = steps > 1 and num_stages == 2 and refills
        # Columns of the K tile held by ``activation_shared``.
        lead_k = block_k - step_k if split_last else block_k
        stream_slots = _CONFIG_SPACE.stream_slots
        stream_units = tiles_n * k_iters
        # Exactly two CTAs per N tile partition K without crossing an N-tile
        # boundary, so the streamed kernel has no second accumulator to infer.
        stream_two_way = stream_k and stream_ctas == 2 * tiles_n

        def centered_pair(word, bias, j):
            """Weights ``j`` and ``j + 4`` of ``word``, minus their zero point, as two FP16s.

            ``bias[0:2]`` holds 1024 + zero and, on the decode tile, ``bias[2:4]`` the odd pairs'
            64 + zero. The FP16 pattern 0x6400 ORed with an unsigned nibble ``q`` reads back as
            1024 + q. ``repack_w4a16_weight`` arranges the nibble order.

            The decode tile shifts a word once: odd pairs are masked four bits up, read back as
            1024 + 16q, and one FMA by 1/16 centers them. Wider tiles shift per pair.
            """
            low = T.uint32(0x000F000F)
            # ``tileops::and_or`` keeps the masked nibbles and ORs in 0x6400 in both halves.
            if not _narrow_tile(block_m):
                bits = T.call_extern(
                    "uint32",
                    "tileops::and_or",
                    word >> T.cast(4 * j, "uint32"),
                    low,
                    T.uint32(0x64006400),
                )
                return T.reinterpret(bits, f"{dtype}x2") - bias[T.Ramp(0, 1, 2)]
            odd = j % 2 == 1
            src = T.if_then_else(j < 2, word, word >> T.uint32(8))
            bits = T.call_extern(
                "uint32",
                "tileops::and_or",
                src,
                T.if_then_else(odd, T.uint32(0x00F000F0), low),
                T.uint32(0x64006400),
            )
            step = T.if_then_else(odd, T.cast(0.0625, dtype), T.cast(1, dtype))
            shift = bias[T.Ramp(T.if_then_else(odd, 2, 0), 1, 2)]
            return T.reinterpret(bits, f"{dtype}x2") * T.Broadcast(step, 2) - shift

        @T.macro
        def decode_step(ks, weight_frag, group, buf):
            """Decode one zero-centered K sub-step into ``weight_frag``."""
            packed_shared, scale_shared, zero_shared = (
                buf.packed_shared,
                buf.scale_shared,
                buf.zero_shared,
            )
            run_local, scale_scalar = buf.run_local, buf.scale_scalar
            centered = T.alloc_local((2,), dtype)
            bias = T.alloc_local((4,), dtype)
            for i, c in T.Parallel(block_n, lanes):
                for v in T.vectorized(run // 4):
                    run_local[v] = packed_shared[i, ks * (step_k // 8) + c * (run // 4) + v]
                if not defer_scale:
                    scale_scalar[0] = scale_shared[i, group]
                zero = zero_shared[i, group]
                bias[0] = T.cast(fp16_nibble_bias + T.cast(zero, "int32"), dtype)
                bias[1] = bias[0]
                if _narrow_tile(block_m):
                    # (1024 + 16q) / 16 - (64 + zero); 960 = 1024 - 1024 / 16.
                    bias[2] = bias[0] - T.cast(960, dtype)
                    bias[3] = bias[2]
                for wd in T.serial(run // 4):
                    for j in T.serial(4):
                        weights = centered_pair(run_local[wd], bias, j)
                        if not defer_scale:
                            weights = weights * T.Broadcast(scale_scalar[0], 2)
                        centered[T.Ramp(0, 1, 2)] = weights
                        for v in T.vectorized(2):
                            weight_frag[i, 32 * wd + 8 * j + 2 * c + v] = centered[v]

        def meta_group(meta_k, ks):
            """The staged metadata column of sub-step ``ks`` of the K tile at ``meta_k``."""
            if per_tile_meta and not meta_window:
                return (ks * step_k) // group_size
            return meta_k // group_size + (ks * step_k) // group_size

        @T.macro
        def read_scales(ks, meta_k, buf):
            """Copy sub-step ``ks``'s group scales into ``buf.scales[ks]`` for the deferred
            scaling; ``meta_k`` is the K tile's offset into the staged metadata."""
            group = meta_group(meta_k, ks)
            for i, j in T.Parallel(block_n, block_m):
                buf.scales[ks][i, j] = T.cast(buf.scale_shared[i, group], "float32")

        @T.macro
        def sub_step(ks, weight_frag, act, meta_k, buf):
            """Decode one K sub-step and issue its WGMMA on ``act``, its slice of the K tile.

            The pipeline releases a stage after the last statement that reads it, and an
            asynchronous WGMMA still reads its operand after it is issued. Every sub-step's
            WGMMA is asynchronous but the last one of a scale-in-decode tile, which waits for
            all of them before its stage is released. With ``split_last``, the earlier
            sub-steps' WGMMAs retire during the last decode, and ``activation_shared`` is
            released before the last WGMMA. A deferred-scale tile drains in ``tile_body``.
            """
            last = ks == steps - 1
            group = meta_group(meta_k, ks)
            decode_step(ks, weight_frag, group, buf)
            if defer_scale and (steps == 1 or not refills):
                # The scales are read after the decode. With one sub-step, the read of the
                # packed weight below keeps a refilled metadata stage until then.
                read_scales(ks, meta_k, buf)
                if refills:
                    buf.anchor[0] = T.cast(buf.packed_shared[0, 0], dtype)
            if last and split_last:
                T.wait_wgmma(0)
                # The read releases the stage at this point.
                buf.anchor[0] = buf.activation_shared[0, 0]
            policy = T.GemmWarpPolicy.FullRow
            if defer_scale:
                # Kept next to the WGMMA: TileLang drops a clear moved out of this scope.
                T.clear(buf.tmps[ks])
                T.wgmma_gemm(weight_frag, act, buf.tmps[ks], transpose_B=True, policy=policy)
            elif not last:
                T.wgmma_gemm(weight_frag, act, buf.output_local, transpose_B=True, policy=policy)
            else:
                T.gemm(weight_frag, act, buf.output_local, transpose_B=True, policy=policy)

        @T.macro
        def k_tile_decode(k_start, meta_k, n_start, m_start, tensors, buf):
            """Load one K tile and decode its sub-steps; ``meta_k`` is its offset into the
            staged metadata, or into the metadata window.

            With ``defer_scale`` the drained partials are left in ``buf.tmps`` and
            ``buf.scales``; otherwise they accumulate into ``buf.output_local``.
            """
            activation, packed_weight, weight_scale, weight_zero = tensors
            if meta_window:
                window = k_start // group_size // meta_window * meta_window
                for i in T.Parallel(block_n):
                    for v in T.vectorized(meta_window):
                        buf.scale_shared[i, v] = weight_scale[n_start + i, window + v]
                        buf.zero_shared[i, v] = weight_zero[n_start + i, window + v]
            elif per_tile_meta:
                for i, g in T.Parallel(block_n, tile_groups):
                    # A partial K tile is zero-filled; clamp its metadata to a valid group.
                    g_src = (
                        T.min(k_start // group_size + g, all_groups - 1)
                        if not stream_k or has_k_tail
                        else k_start // group_size + g
                    )
                    buf.scale_shared[i, g] = weight_scale[n_start + i, g_src]
                    buf.zero_shared[i, g] = weight_zero[n_start + i, g_src]
            # The producer issues these loads in this order, each after its stage frees.
            # The weight's stage frees once the decode has read it, before the K tile's
            # WGMMA, so its load from DRAM goes out ahead of the activation's.
            T.copy(
                packed_weight[
                    n_start : n_start + block_n,
                    k_start // 8 : k_start // 8 + packed_k // 4,
                ],
                buf.packed_shared,
            )
            T.copy(
                activation[m_start : m_start + block_m, k_start : k_start + lead_k],
                buf.activation_shared,
            )
            if split_last:
                T.copy(
                    activation[m_start : m_start + block_m, k_start + lead_k : k_start + block_k],
                    buf.activation_last,
                )
            if defer_scale and steps > 1 and refills:
                # Every scale of the K tile is read before its first decode: the last decode
                # is the last read that keeps a per-K-tile metadata stage, so a scale read
                # after it could see the next K tile's.
                for ks in tuple(range(steps)):
                    read_scales(ks, meta_k, buf)
            frags = (buf.frag_a, buf.frag_b, buf.frag_c, buf.frag_d)
            # A tuple loop unrolls in Python: TileLang turns a range loop in a macro into a
            # device loop, and each sub-step owns its own fragment.
            for ks in tuple(range(steps)):
                sub_step(
                    ks,
                    frags[ks],
                    buf.activation_last
                    if split_last and ks == steps - 1
                    else buf.activation_shared[:, ks * step_k : (ks + 1) * step_k],
                    meta_k,
                    buf,
                )

        @T.macro
        def tile_body(kk_first, kk_count, tensors, buf, m_start, n_start):
            """Accumulate K tiles ``kk_first .. kk_first + kk_count`` into ``buf.output_local``."""
            _, _, weight_scale, weight_zero = tensors
            if not per_tile_meta and split_k == 1:
                for i, g in T.Parallel(block_n, meta_groups):
                    g_src = T.min(g, all_groups - 1)
                    buf.scale_shared[i, g] = weight_scale[n_start + i, g_src]
                    buf.zero_shared[i, g] = weight_zero[n_start + i, g_src]
            elif not per_tile_meta:
                g_first = kk_first * tile_groups
                for i, gv in T.Parallel(block_n, meta_groups // meta_vec):
                    for v in T.vectorized(meta_vec):
                        g = g_first + gv * meta_vec + v
                        g_src = T.min(g, all_groups - 1) if has_k_tail else g
                        buf.scale_shared[i, gv * meta_vec + v] = weight_scale[n_start + i, g_src]
                        buf.zero_shared[i, gv * meta_vec + v] = weight_zero[n_start + i, g_src]
            T.clear(buf.output_local)

            for kk_local in T.Pipelined(kk_count, num_stages=num_stages):
                kk = kk_first + kk_local
                meta_k = (
                    kk * block_k % (meta_window * group_size) if meta_window else kk_local * block_k
                )
                k_tile_decode(kk * block_k, meta_k, n_start, m_start, tensors, buf)
                # A deferred-scale K tile adds the earlier sub-steps' partials while the last
                # WGMMA runs and releases the last WGMMA's stage once it has retired.
                if defer_scale:
                    if not refills:
                        # No stage is refilled, so no release waits on a WGMMA: drain once.
                        T.wait_wgmma(0)
                        for ks in tuple(range(steps)):
                            for i, j in T.Parallel(block_n, block_m):
                                buf.output_local[i, j] += buf.tmps[ks][i, j] * buf.scales[ks][i, j]
                    else:
                        if steps > 1:
                            T.wait_wgmma(1)
                            for ks in tuple(range(steps - 1)):
                                for i, j in T.Parallel(block_n, block_m):
                                    buf.output_local[i, j] += (
                                        buf.tmps[ks][i, j] * buf.scales[ks][i, j]
                                    )
                        T.wait_wgmma(0)
                        if split_last:
                            buf.anchor[0] = buf.activation_last[0, 0]
                        elif refills:
                            buf.anchor[0] = buf.activation_shared[0, 0]
                        for ks in tuple(range(steps - 1, steps)):
                            for i, j in T.Parallel(block_n, block_m):
                                buf.output_local[i, j] += buf.tmps[ks][i, j] * buf.scales[ks][i, j]

        @T.macro
        def name_tile_buffers(buf):
            """Give tuple-carried buffers stable names for TileLang shared-memory planning."""
            activation_shared = buf.activation_shared
            packed_shared = buf.packed_shared
            scale_shared = buf.scale_shared
            zero_shared = buf.zero_shared
            frag_a = buf.frag_a
            frag_b = buf.frag_b
            frag_c = buf.frag_c
            frag_d = buf.frag_d
            output_local = buf.output_local
            run_local = buf.run_local
            scale_scalar = buf.scale_scalar
            out_shared = buf.out_shared
            if split_last:
                activation_last = buf.activation_last
                _ = activation_last
            if split_last or (defer_scale and refills):
                anchor = buf.anchor
                _ = anchor
            _ = (
                activation_shared,
                packed_shared,
                scale_shared,
                zero_shared,
                frag_a,
                frag_b,
                frag_c,
                frag_d,
                output_local,
                run_local,
                scale_scalar,
                out_shared,
            )

        def _tile_buffers(out_dtype):
            """The shared and register tiles one CTA of the pipelined path holds."""
            activation_shared = T.alloc_shared((block_m, lead_k), dtype)
            activation_last = T.alloc_shared((block_m, step_k), dtype) if split_last else None
            packed_shared = T.alloc_shared((block_n, packed_k // 4), "uint32")
            scale_shared = T.alloc_shared((block_n, meta_groups), dtype)
            zero_shared = T.alloc_shared((block_n, meta_groups), "uint8")
            # One per sub-step, so none is overwritten while its WGMMA is
            # still reading; that keeps `steps - 1` in flight.
            frag_a = T.alloc_fragment((block_n, step_k), dtype)
            frag_b = T.alloc_fragment((block_n, step_k), dtype)
            frag_c = T.alloc_fragment((block_n, step_k), dtype)
            frag_d = T.alloc_fragment((block_n, step_k), dtype)
            output_local = T.alloc_fragment((block_n, block_m), "float")
            deferred = steps if defer_scale else 0
            tmps = tuple(T.alloc_fragment((block_n, block_m), "float") for _ in range(deferred))
            scales = tuple(T.alloc_fragment((block_n, block_m), "float") for _ in range(deferred))
            missing = (None,) * (4 - deferred)
            out_shared = T.alloc_shared((block_m, block_n), out_dtype)
            run_local = T.alloc_local((run // 4,), "uint32")
            scale_scalar = T.alloc_local((1,), dtype)

            layouts = {activation_shared: tilelang.layout.make_swizzled_layout(activation_shared)}
            if split_last:
                layouts[activation_last] = tilelang.layout.make_swizzled_layout(activation_last)
            layouts[packed_shared] = tilelang.layout.make_half_bank_swizzled_layout(packed_shared)
            T.annotate_layout(layouts)

            return _TileBuffers(
                activation_shared=activation_shared,
                activation_last=activation_last,
                packed_shared=packed_shared,
                scale_shared=scale_shared,
                zero_shared=zero_shared,
                frag_a=frag_a,
                frag_b=frag_b,
                frag_c=frag_c,
                frag_d=frag_d,
                output_local=output_local,
                run_local=run_local,
                scale_scalar=scale_scalar,
                tmps=tmps + missing,
                scales=scales + missing,
                out_shared=out_shared,
                anchor=T.alloc_local((1,), dtype)
                if split_last or (defer_scale and refills)
                else None,
            )

        @T.macro
        def split_registers():
            """Give the producer its minimum register budget and the consumers the rest."""
            if producer_reg > 0:
                T.annotate_producer_reg_dealloc(producer_reg)
            if consumer_reg > 0:
                T.annotate_consumer_reg_alloc(consumer_reg)

        @T.macro
        def slice_body(bz, tensors, buf, m_start, n_start):
            """`tile_body` over K slice ``bz``."""
            if even_slices:
                tile_body(bz * k_slice, k_slice, tensors, buf, m_start, n_start)
            else:
                kk_first = bz * k_iters // split_k
                kk_count = (bz + 1) * k_iters // split_k - kk_first
                tile_body(kk_first, kk_count, tensors, buf, m_start, n_start)

        tile = {
            "block_m": block_m,
            "block_n": block_n,
            "block_k": block_k,
            "num_stages": num_stages,
            "threads": threads,
            "split_k": split_k,
        }
        pair = _pair_reduced(m, n, k, group_size, sms, tile)
        cross_tile = _cross_tile_wgmma(
            block_m, block_n, block_k, num_stages, threads, k, group_size, split_k, stream_ctas
        )
        # The cross-tile mainloop takes precedence where both hand-written rings fit.
        drained = not cross_tile and _drained_ring(
            block_m, block_n, block_k, num_stages, threads, n, k, group_size, split_k
        )

        if split_k == 1 and not (stream_k or cross_tile or drained):

            @T.prim_func
            def main(
                activation: T.Tensor((m, k), dtype),  # type: ignore
                packed_weight: T.Tensor((n, k // 8), "uint32"),  # type: ignore
                weight_scale: T.Tensor((n, all_groups), dtype),  # type: ignore
                weight_zero: T.Tensor((n, all_groups), "uint8"),  # type: ignore
                output: T.Tensor((m, n), dtype),  # type: ignore
            ) -> None:
                with T.Kernel(tiles_m, tiles_n, threads=threads) as (bx, by):
                    buf = _tile_buffers(dtype)
                    name_tile_buffers(buf)
                    split_registers()
                    m_start = bx * block_m
                    n_start = by * block_n
                    tensors = (activation, packed_weight, weight_scale, weight_zero)
                    tile_body(0, k_iters, tensors, buf, m_start, n_start)
                    for i, j in T.Parallel(block_n, block_m):
                        buf.out_shared[j, i] = T.cast(buf.output_local[i, j], dtype)
                    T.copy(
                        buf.out_shared,
                        output[m_start : m_start + block_m, n_start : n_start + block_n],
                    )

            return main

        if split_k > 1 and not (cross_tile or pair):

            @T.prim_func
            def sliced(
                activation: T.Tensor((m, k), dtype),  # type: ignore
                packed_weight: T.Tensor((n, k // 8), "uint32"),  # type: ignore
                weight_scale: T.Tensor((n, all_groups), dtype),  # type: ignore
                weight_zero: T.Tensor((n, all_groups), "uint8"),  # type: ignore
                partials: T.Tensor((split_k, m, n), "float"),  # type: ignore
            ) -> None:
                """`main` over one K slice per grid-z index, leaving fp32 partials to reduce."""
                with T.Kernel(tiles_m, tiles_n, split_k, threads=threads) as (bx, by, bz):
                    buf = _tile_buffers("float")
                    name_tile_buffers(buf)
                    split_registers()
                    m_start = bx * block_m
                    n_start = by * block_n
                    tensors = (activation, packed_weight, weight_scale, weight_zero)
                    slice_body(bz, tensors, buf, m_start, n_start)
                    for i, j in T.Parallel(block_n, block_m):
                        buf.out_shared[j, i] = buf.output_local[i, j]
                    T.copy(
                        buf.out_shared,
                        partials[bz, m_start : m_start + block_m, n_start : n_start + block_n],
                    )

            return sliced

        wg_regs = block_n * block_m // threads
        wg_rows = block_n // 2

        # A pair kernel's peer barrier is one plain shared word, not one per pipeline stage.
        # The cluster barrier orders its init against the peer's sends, so the thread-sync
        # pass is not shown the word (``barrier_word``).
        def barrier_word(received):
            """``received`` as an mbarrier word the thread-sync pass does not track."""
            return T.make_tensor_from_addr(received.data, (1,), "uint64", storage_scope="local")

        if split_k > 1 and not cross_tile:

            @T.prim_func
            def sliced_pair(
                activation: T.Tensor((m, k), dtype),  # type: ignore
                packed_weight: T.Tensor((n, k // 8), "uint32"),  # type: ignore
                weight_scale: T.Tensor((n, all_groups), dtype),  # type: ignore
                weight_zero: T.Tensor((n, all_groups), "uint8"),  # type: ignore
                output: T.Tensor((m, n), dtype),  # type: ignore
            ) -> None:
                """`sliced` over a two-CTA cluster: CTA ``bz`` keeps consumer warpgroup ``bz``'s
                rows, adds the peer's partial of them from ``landing``, and stores them. With one
                consumer warpgroup, CTA 0 keeps every row and CTA 1 only sends.

                ``landing`` may share memory with ``out_shared``, so both warpgroups meet at a
                barrier between the last read of one and the first write of the other.
                """
                with T.ClusterKernel(
                    tiles_m, tiles_n, split_k, cluster_dims=(1, 1, 2), threads=threads
                ) as (bx, by, bz):
                    buf = _tile_buffers(dtype)
                    name_tile_buffers(buf)
                    landing = T.alloc_shared((wg_regs // 4, 128, 4), "float32")
                    received = T.alloc_shared((1,), "uint64")
                    split_registers()
                    tx = T.get_thread_binding()
                    if tx == 0:
                        # Initialize the peer barrier for one arrival and arrive on it expecting a
                        # peer warpgroup's partials into ``landing``.
                        T.call_extern(  # lint: extern-target allow: received is not a Barrier
                            "handle", "tl::mbarrier_init", barrier_word(received)[0], 1
                        )
                        T.ptx_fence_barrier_init()
                        T.call_extern(
                            "handle",
                            f"tileops::expect_peer_partials<{wg_regs}>",
                            received.data,
                            T.access_ptr(landing[0, 0, 0], "r"),
                        )
                    T.cluster_arrive_relaxed()
                    m_start = bx * block_m
                    n_start = by * block_n
                    tensors = (activation, packed_weight, weight_scale, weight_zero)
                    slice_body(bz, tensors, buf, m_start, n_start)
                    wg = tx // 128
                    if wg == bz:
                        # Spin on phase 0 of the peer barrier until the partials land.
                        landed = T.alloc_var("uint32", init=0)
                        while landed == 0:
                            landed = T.call_extern(  # lint: extern-target allow: received is not a Barrier
                                "uint32", "tl::mbarrier_try_wait", barrier_word(received)[0], 0
                            )
                        T.call_extern(
                            "handle",
                            f"tileops::add_partials<{wg_regs}>",
                            buf.output_local.data,
                            T.address_of(landing[0, 0, 0]),
                            tx % 128,
                        )
                        T.sync_threads(barrier_id=5, arrive_count=128)
                    else:
                        T.cluster_wait()
                        T.call_extern(
                            "handle",
                            f"tileops::send_partials<{wg_regs}>",
                            buf.output_local.data,
                            T.address_of(landing[0, 0, 0]),
                            T.address_of(received[0]),
                            1 - bz,
                            tx % 128,
                        )
                    T.sync_threads(barrier_id=6, arrive_count=threads)
                    # Every warpgroup stages so no inserted barrier sits in a one-warpgroup branch.
                    for i, j in T.Parallel(block_n, block_m):
                        buf.out_shared[j, i] = T.cast(buf.output_local[i, j], dtype)
                    if threads == 128:
                        if bz == 0:
                            T.copy(
                                buf.out_shared,
                                output[m_start : m_start + block_m, n_start : n_start + block_n],
                            )
                    elif bz == 0:
                        T.copy(
                            buf.out_shared[:, 0:wg_rows],
                            output[m_start : m_start + block_m, n_start : n_start + wg_rows],
                        )
                    else:
                        T.copy(
                            buf.out_shared[:, wg_rows:block_n],
                            output[
                                m_start : m_start + block_m, n_start + wg_rows : n_start + block_n
                            ],
                        )

            return sliced_pair

        consumer_warps = threads // 32
        meta_cols = k_slice + k_slice % 2

        def ring_buffers():
            """The ring stages and the slice's metadata a hand-written ring holds in shared memory,
            with the activation and packed-weight stages swizzled for TMA and WGMMA."""
            act_s = T.alloc_shared((num_stages, block_m, block_k), dtype)
            packed_s = T.alloc_shared((num_stages, block_n, block_k // 8), "uint32")
            scale_s = T.alloc_shared((block_n, meta_cols), dtype)
            zero_s = T.alloc_shared((block_n, meta_cols), "uint8")
            T.annotate_layout(
                {
                    act_s: tilelang.layout.make_swizzled_layout(act_s),
                    packed_s: tilelang.layout.make_half_bank_swizzled_layout(packed_s),
                }
            )
            return act_s, packed_s, scale_s, zero_s

        @T.macro
        def stage_meta(kk_first, n_start, weight_scale, weight_zero, scale_s, zero_s):
            """The consumers raise their register budget, stage the slice's scale and zero point
            from K tile ``kk_first`` on, then meet at barrier 5, which only they reach."""
            T.inc_max_nreg(consumer_reg)
            for i, g in T.Parallel(block_n, meta_cols):
                g_src = T.min(kk_first + g, all_groups - 1)
                scale_s[i, g] = weight_scale[n_start + i, g_src]
                zero_s[i, g] = weight_zero[n_start + i, g_src]
            T.sync_threads(barrier_id=5, arrive_count=threads)

        @T.macro
        def ring_decode(slot, r0, weight_frag, packed_s, scale_s, zero_s, run_local, scale, group):
            """Decode warpgroup rows ``r0 .. r0 + wg_rows`` of ring stage ``slot``."""
            centered = T.alloc_local((2,), dtype)
            bias = T.alloc_local((4,), dtype)
            for i, c in T.Parallel(wg_rows, lanes):
                for v in T.vectorized(run // 4):
                    run_local[v] = packed_s[slot, r0 + i, c * (run // 4) + v]
                scale[0] = scale_s[r0 + i, group]
                zero = zero_s[r0 + i, group]
                bias[0] = T.cast(fp16_nibble_bias + T.cast(zero, "int32"), dtype)
                bias[1] = bias[0]
                if _narrow_tile(block_m):
                    # (1024 + 16q) / 16 - (64 + zero); 960 = 1024 - 1024 / 16.
                    bias[2] = bias[0] - T.cast(960, dtype)
                    bias[3] = bias[2]
                for wd in T.serial(run // 4):
                    for j in T.serial(4):
                        centered[T.Ramp(0, 1, 2)] = centered_pair(
                            run_local[wd], bias, j
                        ) * T.Broadcast(scale[0], 2)
                        for v in T.vectorized(2):
                            weight_frag[i, 32 * wd + 8 * j + 2 * c + v] = centered[v]

        @T.macro
        def ring_step(kk, r0, frag, ring, acc, run_local, scale, prev_slot, lane):
            """Decode K tile ``kk`` and issue its WGMMA; once the previous one retires, release
            the stage it read."""
            act_s, packed_s, scale_s, zero_s, full, empty = ring
            slot = kk % num_stages
            T.barrier_wait(full[slot], (kk // num_stages) & 1)
            ring_decode(slot, r0, frag, packed_s, scale_s, zero_s, run_local, scale, kk)
            T.wgmma_gemm(
                frag, act_s[slot, :, :], acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow
            )
            T.wait_wgmma(1)
            if kk > 0 and lane == 0:
                T.mbarrier_arrive(empty[prev_slot[0]])
            prev_slot[0] = slot

        @T.macro
        def ring_consumer(kk_count, r0, ring, frag_a, frag_b, acc, run_local, scale, prev_slot):
            """One consumer warpgroup over its slice into ``acc``, alternating fragments so the
            one an in-flight WGMMA reads is never rewritten."""
            _, _, _, _, _, empty = ring
            lane = T.get_thread_binding() % 32
            T.clear(acc)
            for kp in T.serial(kk_count // 2):
                ring_step(2 * kp, r0, frag_a, ring, acc, run_local, scale, prev_slot, lane)
                ring_step(2 * kp + 1, r0, frag_b, ring, acc, run_local, scale, prev_slot, lane)
            if kk_count % 2 == 1:
                ring_step(kk_count - 1, r0, frag_a, ring, acc, run_local, scale, prev_slot, lane)
            T.wait_wgmma(0)
            if lane == 0:
                T.mbarrier_arrive(empty[prev_slot[0]])

        @T.macro
        def ring_producer(kk_first, kk_count, m_start, n_start, activation, packed_weight, ring):
            """One warp loads the slice's packed weight and activation K tiles into the ring."""
            act_s, packed_s, _, _, full, empty = ring
            T.dec_max_nreg(producer_reg)
            if T.get_thread_binding() < 32:
                for kk in T.serial(kk_count):
                    slot = kk % num_stages
                    T.barrier_wait(empty[slot], ((kk // num_stages) & 1) ^ 1)
                    k_start = (kk_first + kk) * block_k
                    T.tma_copy(
                        packed_weight[
                            n_start : n_start + block_n, k_start // 8 : k_start // 8 + block_k // 8
                        ],
                        packed_s[slot, :, :],
                        barrier=full[slot],
                    )
                    T.tma_copy(
                        activation[m_start : m_start + block_m, k_start : k_start + block_k],
                        act_s[slot, :, :],
                        barrier=full[slot],
                    )
                    T.barrier_arrive(full[slot])

        @T.macro
        def ring_pair_finish(wg, acc, act_s, landing, received, bz, tx):
            """Consumer warpgroup ``wg`` of a pair: CTA ``wg`` keeps its rows, adds the peer's
            partial of them and stages them; the other CTA sends its partial to the peer."""
            if (tx - 128) // 128 == wg:
                if bz == wg:
                    # Spin on phase 0 of the peer barrier until the partials land.
                    landed = T.alloc_var("uint32", init=0)
                    while landed == 0:
                        landed = (
                            T.call_extern(  # lint: extern-target allow: received is not a Barrier
                                "uint32", "tl::mbarrier_try_wait", barrier_word(received)[0], 0
                            )
                        )
                    T.call_extern(
                        "handle",
                        f"tileops::add_partials<{wg_regs}>",
                        acc.data,
                        T.address_of(landing[0, 0, 0]),
                        tx % 128,
                    )
                    for i, j in T.Parallel(wg_rows, block_m):
                        act_s[0, j, i] = T.cast(acc[i, j], dtype)
                else:
                    T.cluster_wait()
                    T.call_extern(
                        "handle",
                        f"tileops::send_partials<{wg_regs}>",
                        acc.data,
                        T.address_of(landing[0, 0, 0]),
                        T.address_of(received[0]),
                        wg,
                        tx % 128,
                    )

        if cross_tile:

            @T.prim_func
            def cross_tile_main(
                activation: T.Tensor((m, k), dtype),  # type: ignore
                packed_weight: T.Tensor((n, k // 8), "uint32"),  # type: ignore
                weight_scale: T.Tensor((n, all_groups), dtype),  # type: ignore
                weight_zero: T.Tensor((n, all_groups), "uint8"),  # type: ignore
                output: T.Tensor((m, n), dtype),  # type: ignore
            ) -> None:
                """A producer warpgroup feeds a ring that two consumer warpgroups, 64 weight rows
                each, drain with one WGMMA in flight across K tiles. Split two ways, the slices
                run as a cluster pair that sums over distributed shared memory as `sliced_pair`
                does. The output is staged in ring stage 0 once both consumers have drained it."""
                with (
                    T.ClusterKernel(
                        tiles_m, tiles_n, split_k, cluster_dims=(1, 1, 2), threads=threads + 128
                    )
                    if pair
                    else T.Kernel(tiles_m, tiles_n, split_k, threads=threads + 128)
                ) as (bx, by, bz):
                    act_s, packed_s, scale_s, zero_s = ring_buffers()
                    frag_a0 = T.alloc_fragment((wg_rows, block_k), dtype)
                    frag_b0 = T.alloc_fragment((wg_rows, block_k), dtype)
                    acc0 = T.alloc_fragment((wg_rows, block_m), "float")
                    frag_a1 = T.alloc_fragment((wg_rows, block_k), dtype)
                    frag_b1 = T.alloc_fragment((wg_rows, block_k), dtype)
                    acc1 = T.alloc_fragment((wg_rows, block_m), "float")
                    run_local = T.alloc_local((run // 4,), "uint32")
                    scale = T.alloc_local((1,), dtype)
                    prev_slot = T.alloc_local((1,), "int32")
                    full = T.alloc_barrier([32] * num_stages)
                    empty = T.alloc_barrier([consumer_warps] * num_stages)
                    landing = T.alloc_shared(
                        (wg_regs // 4, 128, 4) if pair else (1, 1, 1), "float32"
                    )
                    received = T.alloc_shared((1,), "uint64") if pair else None
                    ring = (act_s, packed_s, scale_s, zero_s, full, empty)
                    tx = T.get_thread_binding()
                    if pair:
                        if tx == 0:
                            # Initialize the peer barrier for one arrival and arrive on it expecting
                            # a peer warpgroup's partials into ``landing``.
                            T.call_extern(  # lint: extern-target allow: received is not a Barrier
                                "handle", "tl::mbarrier_init", barrier_word(received)[0], 1
                            )
                            T.ptx_fence_barrier_init()
                            T.call_extern(
                                "handle",
                                f"tileops::expect_peer_partials<{wg_regs}>",
                                received.data,
                                T.access_ptr(landing[0, 0, 0], "r"),
                            )
                        T.cluster_arrive_relaxed()
                    m_start = bx * block_m
                    n_start = by * block_n
                    kk_first = bz * k_iters // split_k
                    kk_count = (bz + 1) * k_iters // split_k - kk_first
                    if tx < 128:
                        ring_producer(
                            kk_first, kk_count, m_start, n_start, activation, packed_weight, ring
                        )
                    else:
                        stage_meta(kk_first, n_start, weight_scale, weight_zero, scale_s, zero_s)
                        if tx < 256:
                            ring_consumer(
                                kk_count,
                                0,
                                ring,
                                frag_a0,
                                frag_b0,
                                acc0,
                                run_local,
                                scale,
                                prev_slot,
                            )
                        else:
                            ring_consumer(
                                kk_count,
                                wg_rows,
                                ring,
                                frag_a1,
                                frag_b1,
                                acc1,
                                run_local,
                                scale,
                                prev_slot,
                            )
                        T.sync_threads(barrier_id=6, arrive_count=threads)
                        if pair:
                            ring_pair_finish(0, acc0, act_s, landing, received, bz, tx)
                            ring_pair_finish(1, acc1, act_s, landing, received, bz, tx)
                            T.sync_threads(barrier_id=7, arrive_count=threads)
                            T.copy(
                                act_s[0, :, 0:wg_rows],
                                output[
                                    m_start : m_start + block_m,
                                    n_start + bz * wg_rows : n_start + (bz + 1) * wg_rows,
                                ],
                            )
                        else:
                            if tx < 256:
                                for i, j in T.Parallel(wg_rows, block_m):
                                    act_s[0, j, i] = T.cast(acc0[i, j], dtype)
                            else:
                                for i, j in T.Parallel(wg_rows, block_m):
                                    act_s[0, j, wg_rows + i] = T.cast(acc1[i, j], dtype)
                            T.sync_threads(barrier_id=7, arrive_count=threads)
                            T.copy(
                                act_s[0, :, 0:block_n],
                                output[m_start : m_start + block_m, n_start : n_start + block_n],
                            )

            return cross_tile_main

        # The stage the next-to-last K tile used: once both warpgroups release it, the other
        # one reads at most the last K tile's stage.
        out_tile = max(k_iters - 2, 0)
        out_slot = out_tile % num_stages

        @T.macro
        def drained_step(kk, r0, frag, ring, acc, run_local, scale, lane):
            """Decode K tile ``kk`` and free its weight, then run its WGMMA to completion and free
            its activation, so the producer refills each while the consumer runs the next K
            tile."""
            act_s, packed_s, scale_s, zero_s, full_w, empty_w, full_a, empty_a = ring
            slot = kk % num_stages
            phase = (kk // num_stages) & 1
            T.barrier_wait(full_w[slot], phase)
            ring_decode(slot, r0, frag, packed_s, scale_s, zero_s, run_local, scale, kk)
            if lane == 0:
                T.mbarrier_arrive(empty_w[slot])
            T.barrier_wait(full_a[slot], phase)
            T.wgmma_gemm(
                frag, act_s[slot, :, :], acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow
            )
            T.wait_wgmma(0)
            if lane == 0:
                T.mbarrier_arrive(empty_a[slot])

        @T.macro
        def drained_store(wg, ring, acc, output, m_start, n_start):
            """Stage warpgroup ``wg``'s rows, transposed, in its half of ``out_slot`` once both
            warpgroups have released that stage, and store them."""
            act_s, _, _, _, _, _, _, empty_a = ring
            T.barrier_wait(empty_a[out_slot], (out_tile // num_stages) & 1)
            store_trans_64(
                acc,
                T.access_ptr(act_s[out_slot, 0, wg * wg_rows], "w", extent=block_m * wg_rows),
                block_m,
                block_m,
                0,
                dtype,
            )
            T.fence_proxy_async()
            # Barrier 6 + wg holds only warpgroup wg's 128 threads, apart from barrier 5's
            # consumer meeting, so neither warpgroup waits for the other before its store.
            T.sync_threads(barrier_id=6 + wg, arrive_count=128)
            T.tma_copy(
                act_s[out_slot, :, wg * wg_rows : (wg + 1) * wg_rows],
                output[
                    m_start : m_start + block_m,
                    n_start + wg * wg_rows : n_start + (wg + 1) * wg_rows,
                ],
                leader_scope_threads=128,
            )
            T.tma_store_wait(0)

        if drained:

            @T.prim_func
            def drained_main(
                activation: T.Tensor((m, k), dtype),  # type: ignore
                packed_weight: T.Tensor((n, k // 8), "uint32"),  # type: ignore
                weight_scale: T.Tensor((n, all_groups), dtype),  # type: ignore
                weight_zero: T.Tensor((n, all_groups), "uint8"),  # type: ignore
                output: T.Tensor((m, n), dtype),  # type: ignore
            ) -> None:
                """A producer warp issues the ring's loads from the kernel's start while two
                consumer warpgroups, 64 weight rows each, stage the metadata, then drain one K tile
                at a time; each stores its rows as soon as its own last WGMMA retires."""
                with T.Kernel(tiles_m, tiles_n, threads=threads + 128) as (bx, by):
                    act_s, packed_s, scale_s, zero_s = ring_buffers()
                    frag0 = T.alloc_fragment((wg_rows, block_k), dtype)
                    acc0 = T.alloc_fragment((wg_rows, block_m), "float")
                    frag1 = T.alloc_fragment((wg_rows, block_k), dtype)
                    acc1 = T.alloc_fragment((wg_rows, block_m), "float")
                    run_local = T.alloc_local((run // 4,), "uint32")
                    scale = T.alloc_local((1,), dtype)
                    full_w = T.alloc_barrier([32] * num_stages)
                    empty_w = T.alloc_barrier([consumer_warps] * num_stages)
                    full_a = T.alloc_barrier([32] * num_stages)
                    empty_a = T.alloc_barrier([consumer_warps] * num_stages)
                    ring = (act_s, packed_s, scale_s, zero_s, full_w, empty_w, full_a, empty_a)
                    tx = T.get_thread_binding()
                    m_start = bx * block_m
                    n_start = by * block_n
                    if tx < 128:
                        T.dec_max_nreg(producer_reg)
                        if tx < 32:
                            for kk in T.serial(k_iters):
                                slot = kk % num_stages
                                phase = ((kk // num_stages) & 1) ^ 1
                                k_start = kk * block_k
                                T.barrier_wait(empty_w[slot], phase)
                                T.tma_copy(
                                    packed_weight[
                                        n_start : n_start + block_n,
                                        k_start // 8 : k_start // 8 + block_k // 8,
                                    ],
                                    packed_s[slot, :, :],
                                    barrier=full_w[slot],
                                )
                                T.barrier_arrive(full_w[slot])
                                T.barrier_wait(empty_a[slot], phase)
                                T.tma_copy(
                                    activation[
                                        m_start : m_start + block_m, k_start : k_start + block_k
                                    ],
                                    act_s[slot, :, :],
                                    barrier=full_a[slot],
                                )
                                T.barrier_arrive(full_a[slot])
                    else:
                        stage_meta(0, n_start, weight_scale, weight_zero, scale_s, zero_s)
                        lane = tx % 32
                        if tx < 256:
                            T.clear(acc0)
                            for kk in T.serial(k_iters):
                                drained_step(kk, 0, frag0, ring, acc0, run_local, scale, lane)
                            drained_store(0, ring, acc0, output, m_start, n_start)
                        else:
                            T.clear(acc1)
                            for kk in T.serial(k_iters):
                                drained_step(kk, wg_rows, frag1, ring, acc1, run_local, scale, lane)
                            drained_store(1, ring, acc1, output, m_start, n_start)

            return drained_main

        @T.prim_func
        def streamed(
            activation: T.Tensor((m, k), dtype),  # type: ignore
            packed_weight: T.Tensor((n, k // 8), "uint32"),  # type: ignore
            weight_scale: T.Tensor((n, all_groups), dtype),  # type: ignore
            weight_zero: T.Tensor((n, all_groups), "uint8"),  # type: ignore
            tile_ctas: T.Tensor((2, tiles_n), "int32"),  # type: ignore
            partials: T.Tensor((tiles_n, stream_slots, m, block_n), "float"),  # type: ignore
        ) -> None:
            with T.Kernel(stream_ctas, threads=threads) as bx:
                buf = _tile_buffers("float")
                name_tile_buffers(buf)
                if stream_two_way:
                    output_local_b = buf.output_local
                else:
                    output_local_b = T.alloc_fragment((block_n, block_m), "float")
                split_registers()
                start_unit = (bx * stream_units) // stream_ctas
                end_unit = ((bx + 1) * stream_units) // stream_ctas
                first_tile = start_unit // k_iters
                boundary = (first_tile + 1) * k_iters
                tensors = (activation, packed_weight, weight_scale, weight_zero)
                T.clear(buf.output_local)
                if not stream_two_way:
                    T.clear(output_local_b)
                for stream_local in T.Pipelined(end_unit - start_unit, num_stages=num_stages):
                    unit = start_unit + stream_local
                    stream_tile = unit // k_iters
                    kk = unit % k_iters
                    k_start = kk * block_k
                    n_start = stream_tile * block_n
                    k_tile_decode(k_start, k_start, n_start, 0, tensors, buf)
                    # A CTA may cross one N-tile boundary; route both segments
                    # through one accumulation loop. The earlier sub-steps are added while
                    # the last WGMMA runs.
                    tmps, scales = buf.tmps, buf.scales
                    T.wait_wgmma(1)
                    for i, j in T.Parallel(block_n, block_m):
                        if unit < boundary:
                            for ks in tuple(range(steps - 1)):
                                buf.output_local[i, j] += tmps[ks][i, j] * scales[ks][i, j]
                        else:
                            for ks in tuple(range(steps - 1)):
                                output_local_b[i, j] += tmps[ks][i, j] * scales[ks][i, j]
                    T.wait_wgmma(0)
                    if split_last:
                        buf.anchor[0] = buf.activation_last[0, 0]
                    elif refills:
                        buf.anchor[0] = buf.activation_shared[0, 0]
                    last = steps - 1
                    for i, j in T.Parallel(block_n, block_m):
                        if unit < boundary:
                            buf.output_local[i, j] += tmps[last][i, j] * scales[last][i, j]
                        else:
                            output_local_b[i, j] += tmps[last][i, j] * scales[last][i, j]
                # Each segment goes to this CTA's slot of its N tile; ``tile_ctas`` holds each
                # tile's first CTA and its count of CTAs. Every CTA of a tile zeroes the slots
                # no CTA of the tile writes.
                for i, j in T.Parallel(block_n, block_m):
                    if j < m:
                        partials[first_tile, bx - tile_ctas[0, first_tile], j, i] = (
                            buf.output_local[i, j]
                        )
                for unused, i, j in T.Parallel(stream_slots, block_n, block_m):
                    if unused >= tile_ctas[1, first_tile] and j < m:
                        partials[first_tile, unused, j, i] = T.float32(0)
                if end_unit > boundary:
                    for i, j in T.Parallel(block_n, block_m):
                        if j < m:
                            partials[first_tile + 1, bx - tile_ctas[0, first_tile + 1], j, i] = (
                                output_local_b[i, j]
                            )
                    for unused, i, j in T.Parallel(stream_slots, block_n, block_m):
                        if unused >= tile_ctas[1, first_tile + 1] and j < m:
                            partials[first_tile + 1, unused, j, i] = T.float32(0)

        return streamed

    return build


@target_cache(maxsize=32)
@tilelang.jit(out_idx=[4])
def _two_group_gemm(rows: int, cols: int, groups: int):
    """Read ``W`` as the bytes of the words ``W4A16RepackKernel`` writes: K ``j`` of a
    128-wide group is the nibble at bit ``4 * (j // 8 % 2)`` of the group's byte ``byte``,
    the layout ``_gemm_w4a16_mma_kernel`` reads as 32-bit words."""

    @T.prim_func
    def main(
        A: T.Tensor((rows, groups * 128), "float16"),
        W: T.Tensor((cols, groups * 64), "uint8"),
        S: T.Tensor((cols, groups), "float16"),
        Z: T.Tensor((cols, groups), "uint8"),
        C: T.Tensor((rows, cols), "float16"),
    ):
        with T.Kernel(cols // 16, rows // 16, threads=64) as (bx, by):
            activation_shared = T.alloc_shared((16, 128), "float16")
            weight_frag = T.alloc_fragment((16, 128), "float16")
            acc = T.alloc_fragment((16, 16), "float32")
            T.clear(acc)
            partial = T.alloc_fragment((16, 16), "float32")
            for g in T.unroll(groups):
                T.clear(partial)
                T.copy(A[by * 16, g * 128], activation_shared)
                for n, j in T.Parallel(16, 128):
                    row = bx * 16 + n
                    byte = (j // 2 % 4) * 16 + (j // 32) * 4 + j % 2 * 2 + j // 16 % 2
                    packed = T.cast(W[row, g * 64 + byte], "int32")
                    nibble = (packed >> (j // 8 % 2 * 4)) & 15
                    weight_frag[n, j] = T.cast(nibble - T.cast(Z[row, g], "int32"), "float16")
                T.gemm(activation_shared, weight_frag, partial, transpose_B=True)
                for m, n in T.Parallel(16, 16):
                    acc[m, n] += partial[m, n] * T.cast(S[bx * 16 + n, g], "float32")
            T.copy(acc, C[by * 16, bx * 16])

    return main


class GEMMW4A16TwoGroupKernel(Kernel, GEMMW4A16FwdInterface):
    """Accumulate the two 128-column groups separately, applying their per-row scales."""

    supported_archs = [90]
    preferred_over = frozenset({"gemm_w4a16"})

    @classmethod
    def refusal(cls, call: GEMMW4A16Call) -> str | None:
        if call.k not in (128, 256) or call.group_size != 128 or call.dtype != torch.float16:
            return "requires one or two 128-column FP16 groups"
        max_cols = 304 if call.m == 128 else 256
        if call.m % 16 or call.n % 16 or call.m > 128 or call.n > max_cols:
            return "requires whole 16-by-16 tiles in a small projection"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMW4A16Call) -> Entry:
        index = call.device_index
        return (call.m, call.n, call.k, index), lambda: cls(call.m, call.n, call.k // 128, index)

    def __init__(self, m, n, groups, device_index):
        super().__init__(device_index=device_index)
        self.m, self.n, self.groups = m, n, groups
        self.dtype = torch.float16
        self.init_config()

    def forward(self, activation, packed_weight, weight_scale, weight_zero):
        return self.program(self._compile)(activation, packed_weight, weight_scale, weight_zero)

    def _compile(self, cfg):
        return _two_group_gemm(self.m, self.n, self.groups)


class GEMMW4A16Kernel(Kernel, GEMMW4A16FwdInterface):
    """W4A16 NT GEMM reading a prepacked weight, dequantized into the A fragment.

    The weight must have been through `W4A16RepackKernel`. The row-major nibble
    packing has the same shape, so passing it produces wrong results rather than
    an error.

    Args:
        dtype: Activation/output torch dtype; the accumulation is FP32.
        group_size: Weights per dequantization group.
    """

    # ``packed_weight`` and ``weight_zero`` are uint8 payloads, not extents.
    autotune_accepts_random_int_inputs: bool = True

    # WGMMA, warp specialization and `setmaxnreg`; `GEMMW4A16MMAKernel` serves below SM90.
    supported_archs: list[int] = [90]
    # Where both run, a caller's replacement of this key wins over the MMA kernel.
    preferred_over = frozenset({"gemm_w4a16_mma"})

    # The generic tuner measures one JIT launch, while this kernel's config also
    # decides the M padding and whether a reduction launch follows.
    autotune_configs = None

    # The weight group along K this kernel serves.
    _GROUP_SIZE = 128

    @classmethod
    def refusal(cls, call: GEMMW4A16Call) -> str | None:
        """Serve every FP16 call with 128-wide groups that some legal config covers."""
        if call.dtype != torch.float16:
            # The decode helpers and the drained ring's store produce FP16.
            return f"requires float16, got {call.dtype}"
        if call.group_size != cls._GROUP_SIZE:
            return f"requires group_size {cls._GROUP_SIZE}"
        if not _has_legal_config(call.m, call.n, call.k, call.group_size):
            return f"no tile covers m={call.m}, n={call.n}, k={call.k}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMW4A16Call) -> Entry:
        index = call.device_index
        identity = (call.m, call.n, call.k, call.dtype, call.group_size, index)
        return identity, lambda: cls(
            call.m,
            call.n,
            call.k,
            call.dtype,
            group_size=call.group_size,
            device_index=index,
        )

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        group_size: int = _GROUP_SIZE,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.group_size = group_size
        self.init_config()
        self.kernel = self._builder(self._padded_m(self.config))

    def _padded_m(self, cfg: dict) -> int:
        """The M extent *cfg*'s tile runs: logical M for the narrow decode tile, else whole
        tiles."""
        block_m = cfg["block_m"]
        return self.m if _narrow_tile(block_m) else align_up(self.m, block_m)

    def _builder(self, m_pad: int) -> Callable:
        return _gemm_w4a16_kernel(
            m_pad, self.n, self.k, self.dtype_str, self.group_size, self.build_target.sm_count
        )

    @property
    def default_config(self) -> dict:
        """The cheapest legal tile, scored against this device's SM count.

        Returns:
            One tile config. The ranking comes from a calibrated board's fit; on
            another board it still returns a legal tile and warns that it did.
        """
        target = self.build_target
        _warn_off_calibration_board(target.calibration, self._build_device)
        return _select_config(self.m, self.n, self.k, self.group_size, target.sm_count)

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Keep the calibrated selector; generic tuning cannot measure this composite path."""
        del warmup, rep
        warnings.warn(
            "GEMMW4A16Kernel does not support generic autotuning because its config also "
            "decides the M padding and a reduction launch; keeping the calibrated config",
            UserWarning,
            stacklevel=2,
        )

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zero: torch.Tensor,
    ) -> torch.Tensor:
        launch, m_pad = self.program(self._launcher)
        if m_pad != self.m:
            # Uninitialized on purpose: an output row depends only on the
            # activation row with the same index, and these are sliced off.
            padded = activation.new_empty((m_pad, self.k))
            padded[: self.m] = activation
            activation = padded
        # The kernel decodes 32-bit words; the operand stays UINT8 for the caller.
        words = packed_weight.view(torch.uint32)
        out = launch(activation, words, weight_scale, weight_zero)
        return out[: self.m] if m_pad != self.m else out

    def _launcher(self, cfg: dict) -> tuple:
        """What one launch under *cfg* runs on operands padded to the M extent it returns
        beside it: the mainloop, followed by the reduction of its FP32 partials when it
        streams K or splits it beyond a cluster pair."""
        m_pad = self._padded_m(cfg)
        mainloop = self._builder(m_pad)(**cfg)
        n, block_n = self.n, cfg["block_n"]
        # The stream-K mainloop also reads each N tile's first CTA and count of CTAs; the
        # kernel holds the table, which a graph captured under this config still reads.
        tables = ()
        if cfg["stream_ctas"] > 0:
            tiles_n = -(-n // block_n)
            split = (tiles_n, -(-self.k // cfg["block_k"]), cfg["stream_ctas"])
            tile_ctas = self._workspace(
                ("stream_tile_ctas", *split),
                lambda: torch.tensor(
                    _stream_tile_ctas(*split), dtype=torch.int32, device=self._build_device
                ),
            )
            tables = (tile_ctas,)
            reduce_ = _w4a16_streamk_reduce_kernel(
                tiles_n, _CONFIG_SPACE.stream_slots, m_pad, n, block_n, self.dtype_str
            )()
        elif cfg["split_k"] > 1 and not _pair_reduced(
            m_pad, n, self.k, self.group_size, self.build_target.sm_count, cfg
        ):
            reduce_ = splitk_reduce_kernel(cfg["split_k"], m_pad, n, self.dtype_str)()
        else:
            return CompiledProgram(mainloop), m_pad
        mainloop, reduce_ = CompiledProgram(mainloop), CompiledProgram(reduce_)

        def reduced(activation, words, weight_scale, weight_zero):
            out = activation.new_empty((m_pad, n))
            reduce_(mainloop(activation, words, weight_scale, weight_zero, *tables), out)
            return out

        return reduced, m_pad


@target_cache(maxsize=32)
def _gemm_w4a16_mma_kernel(m: int, n: int, k: int, dtype: str) -> Callable:
    """Within a K step, byte ``b`` of a row-major weight row (K ``2b`` in its low nibble) sits
    in word ``(b % lanes) * words_per_lane + b // 16`` at bit ``4 * (b % 16 // 4)``, its
    high nibble 16 bits above, as ``W4A16RepackKernel`` writes it.
    """
    accum_dtype = "float"
    step_k = W4A16_LAYOUT.mma_step_k
    words = step_k // 8
    words_per_lane = words // W4A16_LAYOUT.lanes

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3", "-DENABLE_BF16"])
    def _gemm_w4a16_mma_func(block_m: int, block_n: int, num_stages: int, threads: int):
        @T.prim_func
        def _gemm_w4a16_mma_main(
            activation: T.Tensor((m, k), dtype),  # type: ignore
            packed: T.Tensor((n, k // 8), "uint32"),  # type: ignore
            scale: T.Tensor((n, k // step_k), dtype),  # type: ignore
            zero: T.Tensor((n, k // step_k), "uint8"),  # type: ignore
            out: T.Tensor((m, n), dtype),  # type: ignore
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                activation_shared = T.alloc_shared((block_m, step_k), dtype)
                packed_shared = T.alloc_shared((block_n, words), "uint32")
                weight_shared = T.alloc_shared((block_n, step_k), dtype)
                acc = T.alloc_fragment((block_m, block_n), accum_dtype)
                m_start = by * block_m
                n_start = bx * block_n
                T.clear(acc)
                for s in T.Pipelined(k // step_k, num_stages=num_stages):
                    T.copy(
                        activation[m_start : m_start + block_m, s * step_k : (s + 1) * step_k],
                        activation_shared,
                    )
                    T.copy(
                        packed[n_start : n_start + block_n, s * words : (s + 1) * words],
                        packed_shared,
                    )
                    for j, kk in T.Parallel(block_n, step_k):
                        byte = kk // 2
                        word = byte % W4A16_LAYOUT.lanes * words_per_lane + byte // 16
                        shift = 4 * (byte % 16 // 4) + 16 * (kk % 2)
                        nibble = T.cast(
                            (packed_shared[j, word] >> shift) & T.uint32(0xF), accum_dtype
                        )
                        if n_start + j < n:
                            weight_shared[j, kk] = T.cast(
                                (nibble - T.cast(zero[n_start + j, s], accum_dtype))
                                * T.cast(scale[n_start + j, s], accum_dtype),
                                dtype,
                            )
                        else:
                            weight_shared[j, kk] = T.cast(0, dtype)
                    T.gemm(activation_shared, weight_shared, acc, transpose_B=True)
                T.copy(acc, out[m_start : m_start + block_m, n_start : n_start + block_n])

        return _gemm_w4a16_mma_main

    return _gemm_w4a16_mma_func


class GEMMW4A16MMAKernel(Kernel, GEMMW4A16FwdInterface):
    """The `GEMMW4A16Kernel` GEMM on MMA tiles, for GPUs without WGMMA; the weight is
    dequantized in shared memory one 128-wide group at a time.

    Args:
        dtype: Activation/output torch dtype; the accumulation is FP32.
    """

    # ``packed_weight`` and ``weight_zero`` are uint8 payloads, not extents.
    autotune_accepts_random_int_inputs: bool = True

    supported_archs: list[int] = [80, 86, 89]

    @classmethod
    def refusal(cls, call: GEMMW4A16Call) -> str | None:
        step_k = W4A16_LAYOUT.mma_step_k
        if call.group_size != step_k:
            return f"needs one {step_k}-wide group per K step, got group_size {call.group_size}"
        if call.k % step_k:
            return f"requires k a multiple of {step_k}, got {call.k}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMW4A16Call) -> Entry:
        index = call.device_index
        identity = (call.m, call.n, call.k, call.dtype, index)
        return identity, lambda: cls(call.m, call.n, call.k, call.dtype, device_index=index)

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.kernel = _gemm_w4a16_mma_kernel(m, n, k, self.dtype_str)
        self.init_config()

    @property
    def default_config(self) -> dict:
        arch = self.build_target.arch
        block_m = 16 if self.m <= 16 else 64
        return {
            "block_m": block_m,
            "block_n": 64 if arch == 89 and self.m <= 64 else 128,
            "num_stages": 2,
            "threads": 128,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        limit = self.build_target.smem_budget
        step_k = W4A16_LAYOUT.mma_step_k
        # Shared memory: staged activation and packed weight tiles plus one dequantized
        # weight tile.
        return [
            {"block_m": block_m, "block_n": block_n, "num_stages": stages, "threads": 128}
            for block_m, block_n, stages in itertools.product([16, 64], [64, 128], [2, 3])
            if stages * (block_m * step_k * 2 + block_n * step_k // 2) + block_n * step_k * 2
            <= limit
        ]

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zero: torch.Tensor,
    ) -> torch.Tensor:
        program = self.program(self._compile)
        return program(activation, packed_weight.view(torch.uint32), weight_scale, weight_zero)
