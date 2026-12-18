"""W4A8 GEMM for prefill token counts over the unified INT4 weight order."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    SHARED_BUFFER_ALIGN_BYTES,
    TMA_DTYPE_UINT8,
    TMA_SWIZZLE_128B,
    WARP_LANES,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.gemm.call_spec import GEMMW4A8Call, GEMMW4A8FwdInterface
from tileops._kernels.gemm.common import flat_view, tma_2d
from tileops._kernels.gemm.w4a8_decode import GEMMW4A8DecodeKernel
from tileops._kernels.gemm.w4a8_repack import (
    GROUP_SIZE,
    W4A8_LAYOUT,
    store_scale_table,
    stored_scale_tables,
)
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.tiling import align_up, grouped_tile_id

__all__ = ["GEMMW4A8PrefillKernel"]


@dataclass(frozen=True)
class W4A8PrefillLayout:
    """Extents of the CTA plan that the schedule, the config check and the builder share.

    An n-tile is ``block_n`` weight rows: one unified-order row block per consumer warpgroup.
    """

    consumer_warpgroups: int = 2
    # Row width of the 2D view of the packed weight the TMA reads: the widest TMA box row
    # (boxDim <= 256), and a divisor of the 1024 bytes of a tile's 16 rows.
    tma_row_bytes: int = 256
    # A row's table for one K step, as the repack writes it.
    table_bytes: int = W4A8_LAYOUT.table_bytes
    # Token rows of one activation TMA box: half the largest token tile, so a 2-CTA cluster
    # multicasts one box from each CTA.
    act_box_tokens: int = 128

    @property
    def block_n(self) -> int:
        """Weight rows of one n-tile."""
        return self.consumer_warpgroups * W4A8_LAYOUT.tile_rows

    @property
    def consumer_threads(self) -> int:
        """Threads of the consumer warpgroups."""
        return self.consumer_warpgroups * WARPGROUP_THREADS

    @property
    def rom_bytes(self) -> int:
        """Bytes of the scale ROM: one table per value of the e4m3 scale byte."""
        return 256 * self.table_bytes


LAYOUT = W4A8PrefillLayout()
# An n-tile's TMA box of tables must stay inside the rows the repack pads its tables to.
assert LAYOUT.block_n == W4A8_LAYOUT.table_rows, "the repack pads tables to the prefill n-tile"


def _schedule(m: int, n: int, k: int, sms: int, cluster: int, stream_k: int, block_m: int) -> dict:
    """Plan the persistent grid: the K-step range of each tile that each worker runs.

    A tile is ``block_m`` tokens by ``block_n`` weight rows, and a worker is one CTA, or the
    pair of a 2-CTA cluster running two adjacent n-tiles. With ``tiles % workers`` non-zero and
    ``stream_k`` set, tile ids below ``sk_tiles`` (that remainder, plus one wave of ``workers``
    tiles when ``stream_k`` is 2 and ``tiles > workers``) are split over all workers in units of
    two K steps; an odd K-step count makes step 0 of each tile a unit of its own, so only a
    segment starting at step 0 has odd length. Worker ``w`` runs the other tiles whole, tile
    ``sk_tiles + w + workers * i`` in wave ``i``.

    Returns:
        The grid extents (``tiles_m``, ``tiles_n``, ``workers``, ``tiles``, ``sk_tiles``,
        ``dp_waves``), ``segments[w]``: ``max(1, max_segs)`` rows of (tile, first K step,
        end K step, contributor slot), empty rows padding; ``contributor_counts[t]``: the
        workers holding a non-empty range of stream-K tile ``t``; ``partial_tiles``: one
        counter per CTA of each stream-K tile, at least one; and ``workspace_floats``: one
        ``block_m x block_n`` FP32 partial per counter and contributor slot.
    """
    k_groups = k // W4A8_LAYOUT.tile_k
    tiles_m = -(-m // block_m)
    tiles_n = -(-n // LAYOUT.block_n)
    workers = sms // cluster
    tiles = tiles_m * (tiles_n // cluster)
    if stream_k == 0 or tiles % workers == 0:
        sk_tiles = 0
    else:
        sk_tiles = tiles % workers + (workers if (stream_k == 2 and tiles > workers) else 0)
    dp_waves = -(-(tiles - sk_tiles) // workers)
    units_per_tile = (k_groups + 1) // 2
    units = sk_tiles * units_per_tile

    rows = [[] for _ in range(workers)]
    contributors = [[] for _ in range(sk_tiles)]
    if units:
        for w in range(workers):
            unit_begin, unit_end = w * units // workers, (w + 1) * units // workers
            if unit_end <= unit_begin:
                continue
            for t in range(unit_begin // units_per_tile, (unit_end - 1) // units_per_tile + 1):
                tile_unit_begin = max(unit_begin, t * units_per_tile) - t * units_per_tile
                tile_unit_end = min(unit_end, (t + 1) * units_per_tile) - t * units_per_tile
                # An odd K-step count makes step 0 a unit of its own.
                first_step = (
                    2 * tile_unit_begin if k_groups % 2 == 0 else max(0, 2 * tile_unit_begin - 1)
                )
                end_step = 2 * tile_unit_end if k_groups % 2 == 0 else max(0, 2 * tile_unit_end - 1)
                rows[w].append((t, first_step, end_step, len(contributors[t])))
                contributors[t].append(w)
    max_segs = max((len(r) for r in rows), default=0)
    max_contributors = max([1] + [len(c) for c in contributors])
    partial_tiles = max(1, sk_tiles * cluster)
    return {
        "tiles_m": tiles_m,
        "tiles_n": tiles_n,
        "workers": workers,
        "tiles": tiles,
        "sk_tiles": sk_tiles,
        "dp_waves": dp_waves,
        "max_segs": max_segs,
        "max_contributors": max_contributors,
        "segments": [r + [(0, 0, 0, 0)] * (max(1, max_segs) - len(r)) for r in rows],
        "contributor_counts": [len(c) for c in contributors] or [0],
        "partial_tiles": partial_tiles,
        "workspace_floats": partial_tiles * max_contributors * block_m * LAYOUT.block_n,
    }


def _weight_view(n: int, k: int) -> tuple:
    """Shape of the ``tma_row_bytes``-wide view the TMA reads of a ``[N, K/2]`` unified weight.

    ``[row block, K step x tile row, byte]`` when ``block_n`` divides N; otherwise flat rows,
    since the last n-tile then holds a missing or compact row block, which the TMA copies alone.
    """
    rows = n * k // 2 // LAYOUT.tma_row_bytes
    if n % LAYOUT.block_n:
        return (rows, LAYOUT.tma_row_bytes)
    blocks = n // W4A8_LAYOUT.tile_rows
    return (blocks, rows // blocks, LAYOUT.tma_row_bytes)


def _check_config(n: int, config: dict, shared_limit: int) -> None:
    """Reject a config the program cannot run.

    Raises:
        ValueError: A key is off its domain, the cluster does not fit the tile, or the
            config's shared memory exceeds ``shared_limit`` bytes.
    """
    block_m, cluster = config["block_m"], config["cluster"]
    if block_m not in GEMMW4A8PrefillKernel.token_tiles:
        raise ValueError(
            f"block_m must be one of {GEMMW4A8PrefillKernel.token_tiles}, got {block_m}"
        )
    if (
        config["epilogue_tokens"] not in (32, 48, 64, 80, 96, 128)
        or block_m % config["epilogue_tokens"]
    ):
        raise ValueError(f"epilogue_tokens must be 32, 48, 64, 80, 96 or 128 and divide {block_m}")
    if config["epilogue_buffers"] not in (1, 2) or config["stream_k"] not in (0, 1, 2):
        raise ValueError("epilogue_buffers must be 1 or 2 and stream_k 0, 1 or 2")
    if config["num_stages"] < 2 or config["group_m"] < 1:
        raise ValueError("num_stages must be at least 2 and group_m at least 1")
    if cluster not in (1, 2):
        raise ValueError(f"cluster must be 1 or 2, got {cluster}")
    if config["sliced"] and not config["prepacked"]:
        raise ValueError("a sliced tile loads the repack's tables, so sliced needs prepacked")
    if cluster > 1 and (
        block_m != cluster * LAYOUT.act_box_tokens or n % (cluster * LAYOUT.block_n)
    ):
        # Each CTA multicasts one activation box of the tile, and the cluster takes whole
        # n-tiles.
        raise ValueError(
            f"cluster {cluster} needs block_m {cluster * LAYOUT.act_box_tokens} and n a multiple"
            f" of {cluster * LAYOUT.block_n}, got {block_m}, {n}"
        )

    n_pairs = -(-n // LAYOUT.block_n) // cluster
    # The tile id mapping stores group_m and group_m * n_pairs in signed 32-bit TIR indices.
    group_limit = torch.iinfo(torch.int32).max // n_pairs
    if config["group_m"] > group_limit:
        raise ValueError(f"group_m must be at most {group_limit} for signed 32-bit tile indices")

    def aligned(nbytes: int) -> int:
        return align_up(nbytes, SHARED_BUFFER_ALIGN_BYTES)

    # An upper bound: every shared buffer the builder allocates, each rounded up to the
    # alignment, the last term the stream-K flag.
    need = (
        aligned(config["num_stages"] * block_m * W4A8_LAYOUT.tile_k)
        + aligned(config["num_stages"] * LAYOUT.consumer_warpgroups * W4A8_LAYOUT.tile_bytes)
        + aligned(config["num_stages"] * LAYOUT.block_n * LAYOUT.table_bytes)
        + config["epilogue_buffers"]
        * aligned(config["epilogue_tokens"] * LAYOUT.block_n * torch.bfloat16.itemsize)
        + aligned(LAYOUT.rom_bytes)
        + aligned(block_m * torch.float32.itemsize)
        + SHARED_BUFFER_ALIGN_BYTES
    )
    if need > shared_limit:
        raise ValueError(f"config needs {need} bytes of shared memory, over {shared_limit}")


def _worker_count(
    m: int, n: int, k: int, sms: int, block_m: int, cluster: int, stream_k: int
) -> int:
    """Choose the resident worker count shared by the launch and workspace plan."""
    # The balanced grid pays only for 48- and 64-token tiles from K = 3072, and only while
    # the idle SMs would leave at most 22 K groups each.
    if not (
        GEMMW4A8DecodeKernel.base_token_limit < m <= block_m
        and block_m in (48, 64)
        and cluster == 1
        and stream_k != 0
    ):
        return sms
    if k < 3072 or n % LAYOUT.block_n:
        return sms
    balanced = 2 * (n // LAYOUT.block_n)
    # The balanced grid fills between five sixths and one full wave.
    if (
        5 * sms <= 6 * balanced <= 6 * sms
        and (k // W4A8_LAYOUT.tile_k) * (sms - balanced) <= 22 * sms
    ):
        return balanced
    return sms


@target_cache(maxsize=32)
def _gemm_w4a8_prefill_kernel(m: int, n: int, k: int, sms: int) -> Callable:
    step_k, block_n = W4A8_LAYOUT.tile_k, LAYOUT.block_n
    k_groups = k // step_k
    # An n-tile holds rows past N, whose scale reads clamp, only when block_n does not divide N.
    ragged = n % block_n != 0
    full_blocks = n // W4A8_LAYOUT.tile_rows
    ragged_units = (n % W4A8_LAYOUT.tile_rows) // W4A8_LAYOUT.unit_rows
    rows_per_tma = W4A8_LAYOUT.tile_bytes // LAYOUT.tma_row_bytes
    # A tile's 16-row slice: one unit from each 64-K half.
    slice_bytes = 2 * W4A8_LAYOUT.unit_bytes
    rows_per_slice = slice_bytes // LAYOUT.tma_row_bytes
    # K steps the table warps prefetch scale bytes ahead: two ring registers per step.
    depth = 4
    odd_k = k_groups % 2 == 1
    n_rows = W4A8_LAYOUT.table_row_count(n)
    # One producer warpgroup: the TMA warp, then the table warps.
    threads = WARPGROUP_THREADS + LAYOUT.consumer_threads
    # Each table lane builds the tables of two rows WARP_LANES apart.
    table_warps = block_n // (2 * WARP_LANES)
    # setmaxnreg split: the producer warpgroup issues TMA and builds tables in 40 registers;
    # each consumer warpgroup holds an accumulator of up to 128 registers in 232.
    # 128 * 40 + 256 * 232 fits the 64K-register file.
    producer_reg, consumer_reg = 40, 232

    # The kernel orders its shared memory itself, through the ring's mbarriers, the start-up
    # barriers and named barriers.
    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True},
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "--use_fast_math",
            *csrc_include("w4a8_prefill_helper.h"),
        ],
    )
    def _gemm_w4a8_prefill_func(
        block_m: int,
        num_stages: int,
        group_m: int,
        stream_k: int,
        cluster: int,
        sliced: bool,
        prepacked: bool,
        epilogue_tokens: int,
        epilogue_buffers: int,
    ):
        plan = _schedule(m, n, k, sms, cluster, stream_k, block_m)
        tiles_m, workers, tiles = plan["tiles_m"], plan["workers"], plan["tiles"]
        sk_tiles, dp_waves, max_segs = plan["sk_tiles"], plan["dp_waves"], plan["max_segs"]
        max_contributors, partial_tiles = plan["max_contributors"], plan["partial_tiles"]
        n_pairs = plan["tiles_n"] // cluster
        acc_regs = WGMMA_ROWS * block_m // WARPGROUP_THREADS
        passes = block_m // epilogue_tokens
        consumers = LAYOUT.consumer_threads
        # The first warp of the last consumer warpgroup issues the output stores.
        store_warp = (threads - WARPGROUP_THREADS) // WARP_LANES
        # A single M tile runs only the whole eight-token MMA groups covering m; several M
        # tiles run the full width. The activation, output and workspace keep the full
        # tile's pitch; only the live accumulator prefix moves.
        active_tokens = min(block_m, -(-m // 8) * 8)
        active_regs = active_tokens // 2
        # A cluster multicasts one activation box per CTA. A lone CTA loads only the active
        # tokens rounded up to 16 rows, in boxes of the largest divisor of full_box that
        # divides that prefix; a 192-token tile takes 64-row boxes.
        if cluster > 1:
            sub_m = LAYOUT.act_box_tokens
        else:
            full_box = 64 if block_m == 192 else min(block_m, LAYOUT.act_box_tokens)
            sub_m = math.gcd(full_box, align_up(active_tokens, 16))
        nsub = block_m // sub_m
        act_boxes = -(-active_tokens // sub_m)
        # A program whose table warps build the tables takes one unread table.
        table_shape = (
            (k_groups, n_rows, LAYOUT.table_bytes) if prepacked else (1, 1, LAYOUT.table_bytes)
        )
        stmatrix = tvm.ir.Op.get("tl.ptx_stmatrix")
        # Tiles whose table warps build the tables keep the selector constant, so they run
        # the program of a weight without tables.
        mma = (
            f"tileops::w4a8_decode_mma<{active_tokens}, {cluster}>"
            if sliced
            else f"tileops::w4a8_decode_mma_whole<{active_tokens}, {str(prepacked).lower()}>"
        )

        @T.macro
        def segment(w, s, seg, segments):
            # seg = [tile, first K step, end K step, stream-K tile or -1, contributor slot].
            if s < max_segs:
                seg[0] = segments[w, s, 0]
                seg[1] = segments[w, s, 1]
                seg[2] = segments[w, s, 2]
                seg[3] = segments[w, s, 0]
                seg[4] = segments[w, s, 3]
            else:
                seg[0] = sk_tiles + w + workers * (s - max_segs)
                seg[1] = 0
                seg[2] = T.if_then_else(seg[0] < tiles, k_groups, 0)
                seg[3] = -1
                seg[4] = 0

        # Stage and phase of pipeline step i, a counter that starts at zero. A stage count that
        # is not a power of two divides unsigned, which skips the sign fixups of a signed division.
        pow2_stages = num_stages & (num_stages - 1) == 0

        def stage_slot(i):
            if pow2_stages:
                return i % num_stages
            return T.Cast("int32", T.Cast("uint32", i) % T.uint32(num_stages))

        def stage_phase(i):
            if pow2_stages:
                return (i // num_stages) & 1
            return T.Cast("int32", (T.Cast("uint32", i) // T.uint32(num_stages)) & T.uint32(1))

        def prev_slot(i):
            # Stage of step i - 1.
            if pow2_stages:
                return (i + num_stages - 1) % num_stages
            slot = stage_slot(i)
            return T.if_then_else(slot == 0, num_stages - 1, slot - 1)

        @T.macro
        def count_partials(take, flag_s, cnt, wsi, parts, tx):
            # One consumer thread reads (take) or adds to the tile's count and shares whether
            # this CTA finishes the tile in flag_s; the thread that finishes it clears the count.
            # Barrier 5 orders any partial the consumers just stored before the count, and
            # follows their reads of flag_s from the previous call. Named barriers 1, 2, 4, 5 and
            # 6 span the consumers.
            T.sync_threads(barrier_id=5, arrive_count=consumers)
            if tx == WARPGROUP_THREADS:
                flag_s[0] = 0
                if take:
                    if T.atomic_load(cnt[wsi], memory_order="acquire") == parts:
                        cnt[wsi] = 0
                        flag_s[0] = 1
                elif (
                    T.atomic_add(cnt[wsi], 1, memory_order="acq_rel", return_prev=True) == parts - 1
                ):
                    cnt[wsi] = 0
                    flag_s[0] = 1
            T.sync_threads(barrier_id=6, arrive_count=consumers)

        @T.macro
        def k_step(kk, a_cur, a_prev, ops, ci, kfirst):
            acc, a_s, w_s, tab_s, full, empty, wg, tx, hs = ops
            slot = stage_slot(ci)
            T.barrier_wait(full[slot], stage_phase(ci))
            # The helper writes registers, but only reads shared weights, tables
            # and activations. The activation pointer spans the ring because its
            # stage offset is passed separately.
            T.call_extern(
                "handle",
                mma,
                acc.data,
                a_cur.data,
                T.access_ptr(w_s[slot, wg, 0, 0], "r", rows_per_tma * LAYOUT.tma_row_bytes),
                T.access_ptr(tab_s[slot, 0, 0], "r", block_n * LAYOUT.table_bytes),
                wg,
                T.access_ptr(a_s[0, 0, 0], "r", num_stages * block_m * step_k),
                slot * (block_m * step_k),
                T.if_then_else(kk == kfirst, 1, 0),
                hs[0] if ragged else W4A8_LAYOUT.tile_bytes // 2,
                *(
                    (
                        T.address_of(empty[prev_slot(ci)]),
                        T.if_then_else(kk > kfirst, 1, 0),
                    )
                    if sliced
                    else ()
                ),
            )
            if not sliced:
                # Leaves this step's WGMMAs in flight and retires the previous step's, which
                # read a_prev and the previous stage.
                T.wait_wgmma(1)
                T.warpgroup_fence_operand(a_prev, num_regs=16)
                if kk > kfirst and tx % WARP_LANES == 0:
                    # Frees the stage step ci - 1 read, across the cluster when the activation
                    # is shared.
                    if cluster > 1:
                        # Warp c of each consumer warpgroup frees the stage in cluster CTA c.
                        if (T.get_thread_binding() // WARP_LANES) % 4 < cluster:
                            T.ptx_arrive_cluster_barrier(
                                empty[prev_slot(ci)], (T.get_thread_binding() // WARP_LANES) % 4
                            )
                    else:
                        T.barrier_arrive(empty[prev_slot(ci)])

        @T.macro
        def ring_load(ring, d, gscale, n0, row0, kk, ke, rlim):
            """Load ring slot d with the scale bytes of rows row0 and row0 + 32 at K step kk, step
            ke - 1 from ke on; rows from rlim on read row rlim - 1 (rows past N, whose results
            are never stored)."""
            for j in T.unroll(2):
                row = row0 + 32 * j
                byte = flat_view(
                    gscale,
                    n0 + (T.min(row, rlim - 1) if ragged else row),
                    T.min(kk, ke - 1),
                    dtype="uint8",
                )
                ring[2 * d + j] = T.Cast("uint32", byte[0])

        @T.macro
        def epilogue(acc, o_buf, wg, p, cs0, cs1, as_s, mlim, tx):
            """Write pass p (epilogue_tokens tokens) of warpgroup wg's accumulator as
            bf16(acc * cs * as) into o_buf, a 128B-swizzled [tokens][128 rows] tile of two
            [tokens][64] halves: element (m, n) of 16-byte column n8 = n / 8 sits at
            (n8 / 8) * tokens * 64 + m * 64 + ((n8 % 8) ^ (m % 8)) * 8. Tokens from mlim on read
            the scale of token mlim - 1 (they are never stored). Reads only the live accumulator
            prefix and zeros inactive eight-token groups."""
            lane = tx % WARP_LANES
            w = tx % WARPGROUP_THREADS // WARP_LANES
            c = lane % 4
            q = lane // 8
            n8 = wg * 8 + w * 2 + q % 2
            f = T.alloc_local((8,), "float32")
            r = T.alloc_local((8,), "bfloat16")
            for jj in T.unroll(epilogue_tokens // 16):
                ii = 2 * jj
                i = p * (epilogue_tokens // 8) + ii
                for h in T.unroll(2):
                    if (i + h) * 4 < active_regs:
                        for e in T.unroll(2):
                            sa = as_s[
                                p * epilogue_tokens + T.min(ii * 8 + 8 * h + 2 * c + e, mlim - 1)
                            ]
                            f[4 * h + e] = acc[(i + h) * 4 + e] * cs0 * sa
                            f[4 * h + 2 + e] = acc[(i + h) * 4 + 2 + e] * cs1 * sa
                    else:
                        for e in T.unroll(4):
                            f[4 * h + e] = T.float32(0)
                for e in T.vectorized(8):
                    r[e] = T.cast(f[e], "bfloat16")
                m8 = ii * 8 + q // 2 * 8 + lane % 8
                T.call_intrin(
                    "handle",
                    stmatrix,
                    1,
                    4,
                    T.access_ptr(o_buf[m8, n8 * 8], "w", extent=8),
                    T.reinterpret(r[T.Ramp(0, 1, 2)], "uint32"),
                    T.reinterpret(r[T.Ramp(2, 1, 2)], "uint32"),
                    T.reinterpret(r[T.Ramp(4, 1, 2)], "uint32"),
                    T.reinterpret(r[T.Ramp(6, 1, 2)], "uint32"),
                    "m8n8",
                )

        @T.prim_func
        def _gemm_w4a8_prefill_main(
            act: T.Tensor((m, k), "float8_e4m3"),  # type: ignore
            wq: T.Tensor(_weight_view(n, k), "uint8"),  # type: ignore
            gscale: T.Tensor((n, k_groups), "float8_e4m3"),  # type: ignore
            cscale: T.Tensor((n,), "float32"),  # type: ignore
            ascale: T.Tensor((m,), "float32"),  # type: ignore
            tables: T.Tensor(table_shape, "uint8"),  # type: ignore
            ws: T.Tensor((plan["workspace_floats"],), "float32"),  # type: ignore
            cnt: T.Tensor((partial_tiles,), "int32"),  # type: ignore
            segments: T.Tensor((workers, max(1, max_segs), 4), "int32"),  # type: ignore
            contributor_counts: T.Tensor((max(1, sk_tiles),), "int32"),  # type: ignore
            out: T.Tensor((m, n), "bfloat16"),  # type: ignore
        ) -> None:
            with T.ClusterKernel(sms, cluster_dims=cluster, threads=threads) as pid:
                rank = pid % cluster
                w = pid // cluster
                a_s = T.alloc_shared((num_stages * nsub, sub_m, step_k), "float8_e4m3")
                w_s = T.alloc_shared(
                    (num_stages, LAYOUT.consumer_warpgroups, rows_per_tma, LAYOUT.tma_row_bytes),
                    "uint8",
                )
                tab_s = T.alloc_shared((num_stages, block_n, LAYOUT.table_bytes), "uint8")
                o_s = T.alloc_shared((epilogue_tokens, block_n), "bfloat16")
                o_t = (
                    T.alloc_shared((epilogue_tokens, block_n), "bfloat16")
                    if epilogue_buffers == 2
                    else o_s
                )
                flag_s = T.alloc_shared((1,), "int32")
                as_s = T.alloc_shared((block_m,), "float32")
                rom_s = T.alloc_shared((LAYOUT.rom_bytes,), "uint8")
                T.annotate_layout(
                    {
                        a_s: tilelang.layout.make_swizzled_layout(a_s),
                        w_s: tilelang.layout.make_linear_layout(w_s),
                        tab_s: tilelang.layout.make_linear_layout(tab_s),
                        o_s: tilelang.layout.make_swizzled_layout(o_s),
                        **(
                            {o_t: tilelang.layout.make_swizzled_layout(o_t)}
                            if epilogue_buffers == 2
                            else {}
                        ),
                    }
                )
                acc = T.alloc_local((acc_regs,), "float32")
                # The A fragment the K step writes: 16 words of e4m3 weights per thread.
                a0 = T.alloc_local((16,), "uint32")
                a1 = T.alloc_local((16,), "uint32")
                # The whole-step issue order decodes a step into a1 while the previous step's
                # WGMMAs read a0; the sliced order retires each slice's registers in place.
                ax = a0 if sliced else a1
                # The TMA lane, and every table lane when the tables are built, arrive once per
                # stage. Each table lane writes only its own two rows of a stage's tables, after
                # its own wait on empty, so no barrier spans the table warps.
                full = T.alloc_barrier(
                    [1 if prepacked else 1 + WARP_LANES * table_warps] * num_stages
                )
                # Every consumer warp arrives once per stage; in a cluster, one warp of each
                # consumer warpgroup of every CTA.
                empty = T.alloc_barrier(
                    [
                        (
                            consumers // WARP_LANES
                            if cluster == 1
                            else LAYOUT.consumer_warpgroups * cluster
                        )
                    ]
                    * num_stages
                )
                ring = T.alloc_local((depth * 2,), "uint32")
                p_idx = T.alloc_var("int32", init=0)
                c_idx = T.alloc_var("int32", init=0)
                mt = T.alloc_local((1,), "int32")
                nt = T.alloc_local((1,), "int32")
                seg = T.alloc_local((5,), "int32")
                do_epi = T.alloc_var("int32", init=1)
                nc = T.alloc_var("int32", init=0)
                sc = T.alloc_local((2,), "float32")
                hs = T.alloc_local((1,), "int32")
                tx = T.get_thread_binding()
                if cluster > 1:
                    T.cluster_sync()
                act_desc = tma_2d(
                    TMA_DTYPE_UINT8, act.data, k, m, k, step_k, sub_m, swizzle=TMA_SWIZZLE_128B
                )
                if not prepacked:
                    # rom_s[s * 16 .. s * 16 + 15] is the table of scale byte s, for every s.
                    for s in T.serial(tx, 256, threads):
                        store_scale_table(
                            T.make_tensor_from_addr(
                                T.access_ptr(rom_s[s * LAYOUT.table_bytes], "w"),
                                (4,),
                                "uint32",
                                storage_scope="shared.dyn",
                            ),
                            s,
                        )
                T.sync_threads()
                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(producer_reg)
                    if tx < WARP_LANES:
                        # TMA warp: the activation and the packed weight of each K step.
                        for s in T.serial(max_segs + dp_waves):
                            segment(w, s, seg, segments)
                            # Tile id -> (M tile, n-tile of the worker): ids run over group_m M
                            # tiles first, then over the n-tiles, then the next group_m M tiles.
                            grouped_tile_id(
                                seg[0],
                                mt,
                                nt,
                                group_size_m=group_m,
                                num_pid_m=tiles_m,
                                num_pid_n=n_pairs,
                            )
                            m0 = mt[0] * block_m
                            rb0 = (nt[0] * cluster + rank) * LAYOUT.consumer_warpgroups
                            n0 = rb0 * W4A8_LAYOUT.tile_rows
                            for kk in T.serial(seg[1], seg[2]):
                                slot = stage_slot(p_idx)
                                T.barrier_wait(empty[slot], stage_phase(p_idx) ^ 1)
                                # Queue packed weights first; publish the stage only after
                                # both weight and activation requests have been issued.
                                if ragged:
                                    # Per 64-row block: a whole tile, the compact last tile, or
                                    # nothing past N.
                                    # A Python loop, so no ragged copy is emitted under a branch
                                    # no rb0 can take: TileLang rejects it there.
                                    for b in tuple(range(LAYOUT.consumer_warpgroups)):
                                        if rb0 + b < full_blocks:
                                            T.tma_copy(
                                                wq[
                                                    ((rb0 + b) * k_groups + kk) * rows_per_tma : (
                                                        (rb0 + b) * k_groups + kk
                                                    )
                                                    * rows_per_tma
                                                    + rows_per_tma,
                                                    0 : LAYOUT.tma_row_bytes,
                                                ],
                                                w_s[slot, b, :, :],
                                                barrier=full[slot],
                                            )
                                        if (
                                            ragged_units > 0
                                            and b == full_blocks % LAYOUT.consumer_warpgroups
                                            and rb0 + b == full_blocks
                                        ):
                                            T.tma_copy(
                                                wq[
                                                    full_blocks * k_groups * rows_per_tma
                                                    + kk
                                                    * ragged_units
                                                    * rows_per_slice : full_blocks
                                                    * k_groups
                                                    * rows_per_tma
                                                    + (kk + 1) * ragged_units * rows_per_slice,
                                                    0 : LAYOUT.tma_row_bytes,
                                                ],
                                                w_s[
                                                    slot,
                                                    b,
                                                    0 : ragged_units * rows_per_slice,
                                                    :,
                                                ],
                                                barrier=full[slot],
                                            )
                                else:
                                    T.tma_copy(
                                        wq[
                                            rb0 : rb0 + LAYOUT.consumer_warpgroups,
                                            kk * rows_per_tma : (kk + 1) * rows_per_tma,
                                            0 : LAYOUT.tma_row_bytes,
                                        ],
                                        w_s[slot, :, :, :],
                                        barrier=full[slot],
                                    )
                                if prepacked:
                                    T.tma_copy(
                                        tables[kk, n0 : n0 + block_n, 0 : LAYOUT.table_bytes],
                                        tab_s[slot, :, :],
                                        barrier=full[slot],
                                    )
                                if cluster > 1:
                                    if tx == 0:
                                        # This CTA's barrier counts the whole tile: its own box
                                        # and the boxes the other CTAs multicast to it.
                                        T.mbarrier_expect_tx(full[slot], block_m * step_k)
                                        T.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.tma_load_multicast"),
                                            act_desc,
                                            full[slot],
                                            T.access_ptr(a_s[slot * nsub + rank, 0, 0], "w"),
                                            (1 << cluster) - 1,
                                            kk * step_k,
                                            m0 + rank * sub_m,
                                            0,
                                        )
                                else:
                                    for sb in T.unroll(act_boxes, explicit=True):
                                        T.tma_copy(
                                            act[
                                                m0 + sb * sub_m : m0 + (sb + 1) * sub_m,
                                                kk * step_k : (kk + 1) * step_k,
                                            ],
                                            a_s[slot * nsub + sb, :, :],
                                            barrier=full[slot],
                                        )
                                if tx == 0:
                                    T.barrier_arrive(full[slot])
                                p_idx = p_idx + 1
                    elif not prepacked and tx < WARP_LANES + WARP_LANES * table_warps:
                        # Table warps: each lane builds the tables of rows row0 and row0 + 32
                        # from the raw scale bytes, prefetched `depth` K steps ahead.
                        row0 = (tx // WARP_LANES - 1) * (block_n // table_warps) + tx % WARP_LANES
                        for s in T.serial(max_segs + dp_waves):
                            segment(w, s, seg, segments)
                            grouped_tile_id(
                                seg[0],
                                mt,
                                nt,
                                group_size_m=group_m,
                                num_pid_m=tiles_m,
                                num_pid_n=n_pairs,
                            )
                            n0 = (nt[0] * cluster + rank) * block_n
                            rlim = T.min(n - n0, block_n)
                            if seg[2] > seg[1]:
                                for d in T.unroll(depth):
                                    ring_load(ring, d, gscale, n0, row0, seg[1] + d, seg[2], rlim)
                            if odd_k:
                                # Slot d always serves step base + d, so a loaded byte is first
                                # read `depth` steps later and never moved.
                                for kq in T.serial((seg[2] - seg[1] + depth - 1) // depth):
                                    for d in T.unroll(depth, explicit=True):
                                        if seg[1] + depth * kq + d < seg[2]:
                                            slot = stage_slot(p_idx)
                                            T.barrier_wait(empty[slot], stage_phase(p_idx) ^ 1)
                                            # This lane alone writes its two rows; see full.
                                            for j in T.unroll(2):
                                                for v in T.vectorized(LAYOUT.table_bytes):
                                                    tab_s[slot, row0 + 32 * j, v] = rom_s[
                                                        ring[2 * d + j] * LAYOUT.table_bytes + v
                                                    ]
                                            T.barrier_arrive(full[slot])
                                            ring_load(
                                                ring,
                                                d,
                                                gscale,
                                                n0,
                                                row0,
                                                seg[1] + depth * kq + d + depth,
                                                seg[2],
                                                rlim,
                                            )
                                            p_idx = p_idx + 1
                            else:
                                for kk in T.serial(seg[1], seg[2]):
                                    slot = stage_slot(p_idx)
                                    T.barrier_wait(empty[slot], stage_phase(p_idx) ^ 1)
                                    # This lane alone writes its two rows; see full.
                                    for j in T.unroll(2):
                                        for v in T.vectorized(LAYOUT.table_bytes):
                                            tab_s[slot, row0 + 32 * j, v] = rom_s[
                                                ring[j] * LAYOUT.table_bytes + v
                                            ]
                                    T.barrier_arrive(full[slot])
                                    # Drop slot 0 and load K step kk + depth into the last slot.
                                    for i in T.unroll(2 * (depth - 1)):
                                        ring[i] = ring[i + 2]
                                    ring_load(
                                        ring, depth - 1, gscale, n0, row0, kk + depth, seg[2], rlim
                                    )
                                    p_idx = p_idx + 1
                else:
                    T.inc_max_nreg(consumer_reg)
                    wg = tx // WARPGROUP_THREADS - 1
                    lt = tx - WARPGROUP_THREADS
                    # This thread's accumulator rows are r0 and r0 + 8 of its warpgroup's 64,
                    # four lanes to a row: the layout the epilogue reads.
                    r0 = (
                        tx % WARPGROUP_THREADS
                    ) // WARP_LANES * W4A8_LAYOUT.unit_rows + tx % WARP_LANES // 4
                    ops = (acc, a_s, w_s, tab_s, full, empty, wg, tx, hs)
                    for s in T.serial(max_segs + dp_waves):
                        # Without a reconvergence point ptxas keeps the ring stage index and WGMMA
                        # descriptor in vector registers and copies them to uniform registers
                        # before every WGMMA.
                        T.sync_warp()
                        segment(w, s, seg, segments)
                        if seg[2] > seg[1]:
                            grouped_tile_id(
                                seg[0],
                                mt,
                                nt,
                                group_size_m=group_m,
                                num_pid_m=tiles_m,
                                num_pid_n=n_pairs,
                            )
                            m0 = mt[0] * block_m
                            n0 = (nt[0] * cluster + rank) * block_n
                            nrow = n0 + wg * WGMMA_ROWS + r0
                            # Every consumer thread has passed barrier 2 of the previous tile's
                            # last epilogue pass, after its last read of as_s.
                            if lt < block_m:
                                as_s[lt] = T.if_then_else(
                                    m0 + lt < m, ascale[T.min(m0 + lt, m - 1)], T.float32(0)
                                )
                            if ragged:
                                sc[0] = cscale[T.min(nrow, n - 1)]
                                sc[1] = cscale[T.min(nrow + 8, n - 1)]
                                # The second 64-K half of this warpgroup's tile: half a 4 KB
                                # tile, or half the compact last tile.
                                hs[0] = T.if_then_else(
                                    n0 // W4A8_LAYOUT.tile_rows + wg == full_blocks,
                                    ragged_units * slice_bytes // 2,
                                    W4A8_LAYOUT.tile_bytes // 2,
                                )
                            else:
                                sc[0] = cscale[nrow]
                                sc[1] = cscale[nrow + 8]
                            nk = seg[2] - seg[1]
                            if sk_tiles > 0 or prepacked:
                                # Barrier 4 orders no data (barrier 1 orders as_s, barriers 5
                                # and 6 order flag_s); it starts both consumer warpgroups' K
                                # loop together. Table-warp kernels without stream-K tiles skip
                                # it: their full mbarrier, which counts every table lane,
                                # already gates each stage for both warpgroups.
                                T.sync_threads(barrier_id=4, arrive_count=consumers)
                            if not odd_k:
                                if nk == k_groups:
                                    # A whole tile runs a compile-time trip count.
                                    for kp in T.serial(k_groups // 2):
                                        k_step(2 * kp, a0, ax, ops, c_idx, 0)
                                        c_idx = c_idx + 1
                                        k_step(2 * kp + 1, ax, a0, ops, c_idx, 0)
                                        c_idx = c_idx + 1
                                # A stream-K segment has even length; a branch around a single
                                # WGMMA makes ptxas serialize every WGMMA.
                                for kp in T.serial(T.if_then_else(nk == k_groups, 0, nk // 2)):
                                    k_step(seg[1] + 2 * kp, a0, ax, ops, c_idx, seg[1])
                                    c_idx = c_idx + 1
                                    k_step(seg[1] + 2 * kp + 1, ax, a0, ops, c_idx, seg[1])
                                    c_idx = c_idx + 1
                            else:
                                # Step 0 runs ahead of the pairs: straight-line for a whole tile,
                                # a 0/1-trip loop for a segment (odd only when it starts at 0).
                                if nk == k_groups:
                                    k_step(0, ax, a0, ops, c_idx, 0)
                                    c_idx = c_idx + 1
                                    for kp in T.serial(k_groups // 2):
                                        k_step(2 * kp + 1, a0, ax, ops, c_idx, 0)
                                        c_idx = c_idx + 1
                                        k_step(2 * kp + 2, ax, a0, ops, c_idx, 0)
                                        c_idx = c_idx + 1
                                if sk_tiles > 0:
                                    for kt in T.serial(T.if_then_else(nk == k_groups, 0, nk % 2)):
                                        k_step(seg[1] + kt, ax, a0, ops, c_idx, seg[1])
                                        c_idx = c_idx + 1
                                    for kp in T.serial(T.if_then_else(nk == k_groups, 0, nk // 2)):
                                        k_step(seg[1] + nk % 2 + 2 * kp, a0, ax, ops, c_idx, seg[1])
                                        c_idx = c_idx + 1
                                        k_step(
                                            seg[1] + nk % 2 + 2 * kp + 1, ax, a0, ops, c_idx, seg[1]
                                        )
                                        c_idx = c_idx + 1
                            T.wait_wgmma(0)
                            if tx % WARP_LANES == 0:
                                # Frees the last step's stage, across the cluster when the
                                # activation is shared.
                                if cluster > 1:
                                    # Warp c of each consumer warpgroup frees the stage in
                                    # cluster CTA c.
                                    if (T.get_thread_binding() // WARP_LANES) % 4 < cluster:
                                        T.ptx_arrive_cluster_barrier(
                                            empty[prev_slot(c_idx)],
                                            (T.get_thread_binding() // WARP_LANES) % 4,
                                        )
                                else:
                                    T.barrier_arrive(empty[prev_slot(c_idx)])
                            # Stream-K: contributor 0 holds the tile's first K steps, which end
                            # its range, so it tends to reach the tile last. Finding every other
                            # partial stored, it adds them without storing its own; otherwise it
                            # stores its own like the others, and the contributor whose count
                            # completes the tile adds the rest and runs the epilogue. No CTA
                            # waits.
                            do_epi = 1
                            if sk_tiles > 0:
                                # Read before the counter atomics, which order later loads, and
                                # on every tile, so no value lives across tiles.
                                nc = contributor_counts[T.max(seg[3], 0)]
                            if sk_tiles > 0 and seg[3] >= 0 and (seg[1] > 0 or seg[2] < k_groups):
                                t = seg[3]
                                wsi = t * cluster + rank
                                base = wsi * max_contributors * acc_regs * consumers
                                do_epi = 0
                                if seg[4] == 0:
                                    count_partials(True, flag_s, cnt, wsi, nc - 1, tx)
                                    do_epi = flag_s[0]
                                if do_epi == 0:
                                    # Float4 chunk j of consumer thread lt sits at
                                    # (j * consumers + lt) * 4 in its contributor's partial.
                                    part = flat_view(
                                        ws,
                                        base + seg[4] * acc_regs * consumers + lt * 4,
                                        extent=acc_regs * consumers,
                                    )
                                    for j in T.unroll(active_regs // 4):
                                        for v in T.vectorized(4):
                                            part[j * consumers * 4 + v] = acc[4 * j + v]
                                    count_partials(False, flag_s, cnt, wsi, nc, tx)
                                    do_epi = flag_s[0]
                                # The contributor that completes the tile keeps its accumulator,
                                # so FP32 addition order can vary between launches (see the op API).
                                if do_epi == 1:
                                    for c in T.serial(nc):
                                        if c != seg[4]:
                                            part = flat_view(
                                                ws,
                                                base + c * acc_regs * consumers + lt * 4,
                                                extent=acc_regs * consumers,
                                            )
                                            for j in T.unroll(active_regs // 4):
                                                for v in T.vectorized(4):
                                                    acc[4 * j + v] = (
                                                        acc[4 * j + v] + part[j * consumers * 4 + v]
                                                    )
                            if do_epi == 1:
                                for p in T.unroll(passes, explicit=True):
                                    # The buffer this pass writes is free once at most
                                    # epilogue_buffers - 1 stores are in flight.
                                    if tx // WARP_LANES == store_warp:
                                        # An odd number of double-buffered passes ends on
                                        # the buffer the next tile starts with. Drain that
                                        # store before the first pass overwrites it.
                                        if passes % epilogue_buffers != 0 and p == 0:
                                            T.tma_store_wait(0)
                                        else:
                                            T.tma_store_wait(epilogue_buffers - 1)
                                    T.sync_threads(barrier_id=1, arrive_count=consumers)
                                    for bsel, o_buf in enumerate((o_s, o_t)[:epilogue_buffers]):
                                        if p % epilogue_buffers == bsel:
                                            epilogue(
                                                acc,
                                                o_buf,
                                                wg,
                                                p,
                                                sc[0],
                                                sc[1],
                                                as_s,
                                                m - (m0 + p * epilogue_tokens),
                                                tx,
                                            )
                                    T.fence_proxy_async()
                                    T.sync_threads(barrier_id=2, arrive_count=consumers)
                                    if tx // WARP_LANES == store_warp:
                                        if p % epilogue_buffers == 0:
                                            T.tma_copy(
                                                o_s[:, :],
                                                out[
                                                    m0 + p * epilogue_tokens : m0
                                                    + (p + 1) * epilogue_tokens,
                                                    n0 : n0 + block_n,
                                                ],
                                            )
                                        else:
                                            T.tma_copy(
                                                o_t[:, :],
                                                out[
                                                    m0 + p * epilogue_tokens : m0
                                                    + (p + 1) * epilogue_tokens,
                                                    n0 : n0 + block_n,
                                                ],
                                            )
                    if tx // WARP_LANES == store_warp:
                        T.tma_store_wait(0)
                if cluster > 1:
                    T.cluster_sync()

        return _gemm_w4a8_prefill_main

    return _gemm_w4a8_prefill_func


class GEMMW4A8PrefillKernel(Kernel, GEMMW4A8FwdInterface):
    """W4A8 GEMM for prefill token counts over the unified INT4 weight order.

    Calls of one instance must run in stream order: stream-K tiles meet on counters and a
    workspace the instance owns.

    Args:
        m: Token rows.
        n: Output columns, a multiple of 16.
        k: Contraction dim, a multiple of 128.
        device_index: CUDA device the kernel is built for.
    """

    token_tiles = (32, 48, 64, 80, 96, 128, 192, 256)

    # WGMMA, setmaxnreg, TMA multicast and thread-block clusters.
    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: GEMMW4A8Call) -> str | None:
        """Serve prefill token counts with 128-wide groups, N a multiple of 16 and K of 128."""
        if call.m <= GEMMW4A8DecodeKernel.base_token_limit:
            return (
                f"m={call.m} is a decode token count "
                f"(serves m > {GEMMW4A8DecodeKernel.base_token_limit})"
            )
        if call.group_size != GROUP_SIZE:
            return f"requires group_size {GROUP_SIZE}, got {call.group_size}"
        if call.n <= 0 or call.k <= 0:
            return f"requires positive N and K, got n={call.n}, k={call.k}"
        if call.k % W4A8_LAYOUT.tile_k:
            return f"requires k a multiple of {W4A8_LAYOUT.tile_k}, got {call.k}"
        if call.n % W4A8_LAYOUT.unit_rows:
            return f"requires n a multiple of {W4A8_LAYOUT.unit_rows}, got {call.n}"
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
        self.m = m
        self.n = n
        self.k = k
        self.init_config()
        # A weight repacked with its group scales holds the tables.
        self.program(self._compile, True)

    @property
    def default_config(self) -> dict:
        """A legal tile and schedule for this shape and device."""
        m, n, k = self.m, self.n, self.k
        hardware_sms = self.build_target.sm_count
        block_m = next((t for t in self.token_tiles if m <= t), self.token_tiles[-1])
        if m > 128 and -(-m // 192) == -(-m // 256):
            block_m = 192
        # Up to K = 3584 a tile has few K steps, so an extra segment or a
        # stream-K split costs more than it saves; from K = 7168 it can pay.
        short_k, long_k = 3584, 7168
        base_workers = _worker_count(m, n, k, hardware_sms, block_m, 1, 2)
        one_segment = False
        if block_m < 192 and k <= short_k:
            one_segment = _schedule(m, n, k, base_workers, 1, 2, block_m)["max_segs"] <= 1
        short_dp = False
        balanced = 2 * -(-n // LAYOUT.block_n)
        if (
            k <= short_k
            and n % LAYOUT.block_n == 0
            and 5 * hardware_sms <= 6 * balanced <= 6 * hardware_sms
            and not one_segment
        ):
            trial = next((t for t in self.token_tiles if -(-m // 2) <= t), 256)
            if trial <= 128 and -(-m // trial) == 2:
                block_m, short_dp = trial, True
        # Larger token tiles leave shared memory for fewer stages.
        num_stages = 8 if block_m <= 80 else 6 if block_m <= 128 else 4
        # 192- and 256-token tiles store their output in two 64-token buffers.
        epilogue_tokens = block_m if block_m <= 128 else 64
        epilogue_buffers = 2 if block_m in (192, 256) else 1
        # A two-CTA cluster multicasts the activation, which pays only on outputs at most
        # 2304 wide.
        cluster = 2 if block_m == 256 and n % (2 * LAYOUT.block_n) == 0 and n <= 2304 else 1
        # 16 consecutive tiles span 4 M x 4 n-tiles, which balances activation and weight reuse
        # in L2.
        group_m = 16 if cluster == 2 else 4
        if short_dp:
            stream_k = 0
        elif block_m < 192:
            # short_dp is false here, so block_m is the one base_workers was counted for.
            sms = base_workers
            stream_k = 2
            idle_group_bound = 16 * sms
            # Stream-K is dropped where the idle SMs would leave at most 16 K groups each and
            # it would still split a tile into several segments.
            if block_m in (48, 64) and k <= short_k:
                tiles = -(-n // LAYOUT.block_n)
                if tiles < sms and (k // W4A8_LAYOUT.tile_k) * (sms - tiles) <= idle_group_bound:
                    plan = _schedule(m, n, k, sms, 1, stream_k, block_m)
                    if plan["max_segs"] > 1:
                        stream_k = 0
            # A partial wave filling at least three quarters of the SMs runs a tile a CTA under
            # the same 16-group bound: stream-K's partial-tile fixups cost more than it recovers.
            # A whole wave already runs a tile a CTA under stream-K.
            tiles = -(-m // block_m) * -(-n // LAYOUT.block_n)
            idle_groups = (k // W4A8_LAYOUT.tile_k) * (sms - tiles)
            if 3 * sms <= 4 * tiles < 4 * sms and idle_groups <= idle_group_bound:
                stream_k = 0
        else:
            # A worker is one CTA, or the pair of a 2-CTA cluster, as in _schedule.
            workers = hardware_sms // cluster
            tiles = -(-m // block_m) * (-(-n // LAYOUT.block_n) // cluster)
            waves, tail = divmod(tiles, workers)
            # Below long_k a 192-token tile runs data-parallel; from long_k stream-K pays when
            # under three quarters of the workers have a tile and the idle ones would have at
            # least 28 K groups each, or when one wave ends at most half full.
            if block_m == 192 and k < long_k:
                stream_k = 0
            elif k >= long_k and (
                (
                    4 * tiles < 3 * workers
                    and (k // W4A8_LAYOUT.tile_k) * (workers - tiles) >= 28 * workers
                )
                or (waves == 1 and 0 < tail <= workers // 2)
            ):
                stream_k = 2
            else:
                stream_k = 1 if 2 <= waves <= 4 and 0 < tail <= workers // 2 else 0
        # When the weight holds the repack's tables, the tiles load them by TMA, or table warps
        # build them from the scale bytes; the three conditions pick the source.
        all_tiles = -(-m // block_m) * -(-n // LAYOUT.block_n)
        prepacked = not (
            (block_m >= 192 and m % block_m)
            or (stream_k and base_workers > 4 * all_tiles)
            or (block_m == 64 and all_tiles > base_workers)
        )
        return {
            "block_m": block_m,
            "num_stages": num_stages,
            "group_m": group_m,
            "stream_k": stream_k,
            "cluster": cluster,
            # One WGMMA group per K32 slice hides the decode behind the tensor queue; a
            # 64-token or narrower WGMMA is too short to cover the per-slice wait and commit,
            # so those tiles issue a whole K step at once, and so do tiles whose table warps
            # build the tables.
            "sliced": prepacked and block_m > 64,
            "prepacked": prepacked,
            "epilogue_tokens": epilogue_tokens,
            "epilogue_buffers": epilogue_buffers,
        }

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_group_scale: torch.Tensor,
        weight_channel_scale: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        # A weight the repack stored no tables with, or a copy of one, runs the program whose
        # table warps build them.
        stored = stored_scale_tables(packed_weight)
        program, no_tables, workspace = self.program(self._compile, stored is not None)
        tables = stored if no_tables is None else no_tables
        return program(
            activation,
            packed_weight.view(_weight_view(self.n, self.k)),
            weight_group_scale,
            weight_channel_scale,
            activation_scale,
            tables,
            *workspace,
        )

    def _compile(self, cfg: dict, stored: bool) -> tuple:
        """The prefill program compiled from *cfg* for a weight that holds the repack's tables
        when *stored*; the tables argument of a program whose table warps build the tables, or
        None when it loads the repack's; and the schedule and workspace *cfg* sizes for it:
        partial sums, per-tile counters, segments and contributor counts, which the kernel
        holds."""
        m, n, k, target = self.m, self.n, self.k, self.build_target
        _check_config(n, cfg, target.smem_budget)
        if not stored:
            cfg = {**cfg, "prepacked": False, "sliced": False}
        workers = _worker_count(
            m, n, k, target.sm_count, cfg["block_m"], cfg["cluster"], cfg["stream_k"]
        )
        plan = _schedule(m, n, k, workers, cfg["cluster"], cfg["stream_k"], cfg["block_m"])
        device = self._build_device
        floats, tiles = plan["workspace_floats"], plan["partial_tiles"]
        segments, contributors = plan["segments"], plan["contributor_counts"]
        workspace = (
            self._workspace(
                ("partials", floats),
                lambda: torch.empty(floats, dtype=torch.float32, device=device),
            ),
            # Each tile's counter returns to zero when its last contributor arrives.
            self._workspace(
                ("counters", tiles), lambda: torch.zeros(tiles, dtype=torch.int32, device=device)
            ),
            self._workspace(
                ("segments", tuple(map(tuple, segments))),
                lambda: torch.tensor(segments, dtype=torch.int32, device=device),
            ),
            self._workspace(
                ("contributors", tuple(contributors)),
                lambda: torch.tensor(contributors, dtype=torch.int32, device=device),
            ),
        )
        program = _gemm_w4a8_prefill_kernel(m, n, k, workers)(**cfg)
        no_tables = (
            None
            if cfg["prepacked"]
            else self._workspace(
                ("no_tables",),
                lambda: torch.zeros(1, 1, LAYOUT.table_bytes, dtype=torch.uint8, device=device),
            )
        )
        return CompiledProgram(program), no_tables, workspace
