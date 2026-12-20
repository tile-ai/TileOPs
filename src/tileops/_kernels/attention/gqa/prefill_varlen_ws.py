"""SM90 warp-specialized packed variable-length GQA prefill kernel."""

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm
from tilelang.layout import make_swizzled_layout

from tileops._csrc import csrc_include
from tileops._kernels.attention.call_spec import ATTENTION_DTYPES
from tileops._kernels.attention.online_softmax import (
    finite_max_floor,
    make_add_partial_sums,
    make_apply_softcap,
    make_sink_scale,
    make_ws_online_softmax,
)
from tileops._kernels.attention.varlen import VarlenKernel
from tileops._kernels.attention.varlen_rope import make_varlen_query_rope
from tileops._kernels.attention.ws_schedule import claim_work, release_work, stop_consumers
from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.stream_counter import stream_counter
from tileops._kernels.tiling import align_up

__all__ = ["GQAPrefillVarlenWSFwdKernel", "GQAVarlenPackedWSFwdKernel"]


def _merge_counters(batch: int, heads_kv: int, tail_n: int) -> int:
    """Merge counters a splitting program takes: one a warpgroup of each (request, KV head)
    item and of each split tail item."""
    return (batch * heads_kv + tail_n) * 2


# Channels of a 16-bit TMA box under a 128-byte swizzle: a head splits into such boxes and an
# edge, and the packed program loads its query positions in boxes no wider.
_BOX = 64


def _head_parts(dim: int) -> tuple[int, int]:
    """Channels of a head's two shared tiles: whole boxes, then an edge of the rest rounded up
    to 16, the K step of a 16-bit WGMMA. A head under one box is one part."""
    width = dim // _BOX * _BOX or align_up(dim, 16)
    return width, align_up(dim - width, 16) if dim > width else 0


@target_cache(maxsize=32)
# No out_idx: resolving a symbolic output shape costs host time on every call.
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        # A packed tile's row r stores position (64 wg + r) // groups of head r % groups,
        # which is injective in r; the checker cannot prove it and reports the store as a race.
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
    compile_flags=[
        *CUDA_COMPILE_FLAGS,
        *csrc_include("attn_wgmma.h", "value_wait_anchor.h"),
    ],
)
def _gqa_prefill_varlen_ws_kernel(
    batch,
    heads,
    heads_kv,
    dim,
    is_causal,
    sm_scale,
    softcap,
    dtype,
    block_m,
    block_n,
    stages,
    ranked_max_batch,
    num_ctas,
    fuse_rope=False,
    max_position=1,
    rotary_dim=0,
    rope_layout="neox",
    rope_dtype="",
    window_left=-1,
    window_right=-1,
    has_sinks=False,
    pack=False,
    chunked=False,
    wide=True,
    tail_n=0,
    tail_p=1,
    anchored=False,
):
    """A persistent CTA per SM: a TMA producer warp claims work, consumer warpgroups of 64 query
    rows each run it, ``block_m // 64`` of them.

    With *pack*, a request's tiles may hold its KV head's group position by position."""
    has_window = window_left >= 0 or window_right >= 0
    use_softcap = softcap > 0.0
    scale = LOG2E if use_softcap else sm_scale * LOG2E
    max_floor = finite_max_floor(scale)
    groups = heads // heads_kv
    accum = "float"
    half = 64  # rows per consumer warpgroup: one m64 WGMMA
    wgs = block_m // half
    # Three consumer warpgroups hold 160 registers a thread, too few for a 64 x 128 tile of
    # probabilities beside the scores and the output: P goes through shared memory, read by an
    # SS P V. The row sums stay per-thread partials, so a key step reduces only the row max
    # across threads.
    shared_p = wgs == 3
    sink_scale = make_sink_scale(scale, accum, half)
    # TMA loads a head's row in 64-channel boxes under a 128-byte swizzle and the channels past
    # them in an edge tile, whose swizzle its own width sets; it fills the channels past the
    # head with zeros on load and drops them on store.
    width, edge = _head_parts(dim)
    # Channels of one box of the packed query load: one swizzle atom of the tile (128, 64 or
    # 32 bytes, the widest that divides a row).
    box = next(b for b in (_BOX, 32, 16) if width % b == 0)
    # Key steps over 128 channels issue their products as raw WGMMAs.
    step_wgmma = dim == 128 and block_n == 128
    # So do the three consumers' key steps, over a 64-channel block and an edge of at most 16,
    # from descriptors built once an item: an issue turn holds only the products.
    assert not shared_p or (width == _BOX and edge <= 16 and block_n == 128 and not pack), (
        "three consumers take a 64-channel block, an edge of at most 16 and 128-key tiles"
    )
    # A K or V stage's size in descriptor address units (16 bytes): its block, its edge.
    stage_desc = block_n * width * 2 // 16
    edge_desc = block_n * edge * 2 // 16
    mma_dtype = "bf16" if dtype == "bfloat16" else "fp16"
    stmatrix = tvm.ir.Op.get("tl.ptx_stmatrix")
    pack_b16 = tvm.ir.Op.get("tl.pack_b16")
    consumers = 128 * wgs  # threads of the consumer warpgroups
    # The warpgroups take turns at the tensor cores in a ring: each waits on its own named
    # barrier, which the warpgroup before it arrives on once its products are issued.
    turn = 2 * 128  # the waiting warpgroup and the one before it
    # The producer warpgroup only issues TMA; the consumers split the rest of the 64K registers,
    # in the steps of 8 setmaxnreg takes.
    producer_regs = 24
    consumer_regs = (65536 // 128 - producer_regs) // wgs // 8 * 8
    policy = T.GemmWarpPolicy.FullRow
    total_q = T.dynamic("total_q")
    total_kv = T.dynamic("total_kv")
    q_tiling = GroupTiling(batch, block_m)
    # Quadratic ranking prioritizes long key scans with few query tiles.
    ordered = is_causal and not has_window and batch <= ranked_max_batch
    # Packed row r of tile t maps to position (128*t + r)//groups, head r%groups.
    # Whole positions must fit each warpgroup for contiguous TMA query loads.
    packs = pack and groups > 1 and half % groups == 0
    positions_per_wg = half // groups if packs else half
    sink_scale_packed = make_sink_scale(scale, accum, half, head_group=groups) if packs else None
    # Metadata: head, Q/KV starts, Q/KV lengths, first query, key-tile count,
    # then packed flag and first key tile. Packed heads index KV groups.
    packed_at = 7
    first_at = packed_at + int(packs)
    meta_count = first_at + int(has_window or packs)
    # Split metadata: part count, (request, KV head) group, part index, base slot, void flag.
    # Part p uses workspace slot base + p*heads_kv; the last arrival merges it. A void claim
    # (flag 2) is a tail part of an item too short to split: the producer skips it.
    splits = packs and ordered
    # Splitting a request by chunk of keys: compiled only for a call that may leave SMs idle.
    chunks = splits and chunked
    parts_at = meta_count
    if splits:
        meta_count += 5
    # Tail split: the last tail_n wide claims of a call whose items fill the SMs each scan
    # their keys in tail_p parts, merged like a split request's (producer decides).
    tail_split = splits and tail_n > 0 and tail_p > 1
    # Each part scans four key tiles or more, enough to outweigh merging its partial.
    tail_min = 4 * tail_p
    # Per-request item prefix for tile/head decoding.
    item_tiling = GroupTiling(batch, 1)

    def packed_request(q_len):
        """Whether a request of *q_len* queries packs: it needs fewer packed tiles than
        one-head tiles; a tie keeps one head a tile."""
        if not packs:
            return False
        return T.ceildiv(q_len * groups, block_m) < groups * T.ceildiv(q_len, block_m)

    def request_items(q_len):
        """Work items of a request of *q_len* queries: its query tiles a head; packed, the item
        heads are KV heads."""
        if not packs:
            return T.ceildiv(q_len, block_m) * heads
        packed = packed_request(q_len)
        return T.if_then_else(
            packed, T.ceildiv(q_len * groups, block_m), T.ceildiv(q_len, block_m)
        ) * T.if_then_else(packed, heads_kv, heads)

    items_prefix = item_tiling.cumsum_by(
        lambda offsets, request_index: request_items(
            offsets[request_index + 1] - offsets[request_index]
        )
    )
    rope_half = rotary_dim // 2
    table_dtype = rope_dtype or dtype
    # Vectorized RoPE loads precede arithmetic to overlap memory latency.
    rope_vec = 8  # 16-bit channels in one 16-byte shared access
    neox = rope_layout == "neox"
    # Channels a run of one rotation pairs with another run: neox pairs the halves of the
    # rotated width, interleaved the neighbors inside one run.
    rope_width = rope_half if neox else rotary_dim
    rope_runs = rope_width // rope_vec
    # The runs must tile the width and split evenly over a warpgroup's 128 threads.
    vector_rope = fuse_rope and rope_runs * rope_vec == rope_width and half * rope_runs % 128 == 0
    # Table entries a run reads: one a channel under neox, one a channel pair interleaved.
    table_vec = rope_vec if neox else rope_vec // 2
    rope_units = half * rope_runs // 128  # runs each consumer thread moves
    rotate_query_tile = (
        make_varlen_query_rope(half, rotary_dim, rope_layout, max_position, dtype, tile_axes=2)
        if fuse_rope and not vector_rope
        else None
    )
    rotate_packed_tile = (
        make_varlen_query_rope(
            half,
            rotary_dim,
            rope_layout,
            max_position,
            dtype,
            tile_axes=2,
            rows_per_position=groups,
        )
        if fuse_rope and not vector_rope and packs
        else None
    )

    @T.macro
    def rotate_half_tile(Qs, rope_cos, rope_sin, base, slot, wg, xa, xb, ca, sa, packed=False):
        """Rotate warpgroup *wg*'s 64 rows of Qs[slot] in place; row i sits at base + i, or at
        base + i // groups when the tile packs."""
        lane = T.get_thread_binding(0)
        for u in T.unroll(rope_units):
            idx = u * 128 + lane
            row = idx // rope_runs
            run = idx % rope_runs
            # Rows past the request hold padding whose rotation is never read.
            pos = T.max(
                0,
                T.min(
                    base + (T.if_then_else(packed, row // groups, row) if packs else row),
                    max_position - 1,
                ),
            )
            for v in T.vectorized(rope_vec):
                xa[u * rope_vec + v] = Qs[slot, wg, row, run * rope_vec + v]
            if neox:
                for v in T.vectorized(rope_vec):
                    xb[u * rope_vec + v] = Qs[slot, wg, row, rope_half + run * rope_vec + v]
            # The tables are in the call's 16-bit dtype, so a run's entries are one access.
            for v in T.vectorized(table_vec):
                ca[u * table_vec + v] = rope_cos[pos, run * table_vec + v]
            for v in T.vectorized(table_vec):
                sa[u * table_vec + v] = rope_sin[pos, run * table_vec + v]
        for u in T.unroll(rope_units):
            idx = u * 128 + lane
            row = idx // rope_runs
            run = idx % rope_runs
            if neox:
                for v in T.unroll(rope_vec):
                    x0 = T.Cast(accum, xa[u * rope_vec + v])
                    x1 = T.Cast(accum, xb[u * rope_vec + v])
                    cos_value = T.Cast(accum, ca[u * table_vec + v])
                    sin_value = T.Cast(accum, sa[u * table_vec + v])
                    xa[u * rope_vec + v] = T.Cast(dtype, x0 * cos_value - x1 * sin_value)
                    xb[u * rope_vec + v] = T.Cast(dtype, x1 * cos_value + x0 * sin_value)
                for v in T.vectorized(rope_vec):
                    Qs[slot, wg, row, rope_half + run * rope_vec + v] = xb[u * rope_vec + v]
            else:
                for f in T.unroll(table_vec):
                    x0 = T.Cast(accum, xa[u * rope_vec + 2 * f])
                    x1 = T.Cast(accum, xa[u * rope_vec + 2 * f + 1])
                    cos_value = T.Cast(accum, ca[u * table_vec + f])
                    sin_value = T.Cast(accum, sa[u * table_vec + f])
                    xa[u * rope_vec + 2 * f] = T.Cast(dtype, x0 * cos_value - x1 * sin_value)
                    xa[u * rope_vec + 2 * f + 1] = T.Cast(dtype, x1 * cos_value + x0 * sin_value)
            for v in T.vectorized(rope_vec):
                Qs[slot, wg, row, run * rope_vec + v] = xa[u * rope_vec + v]

    @T.macro
    def desc_of(buf, offset, leading_byte_offset):
        """The descriptor of a tile under the 128-byte swizzle: 8 rows 1024 bytes apart."""
        return T.call_extern(
            "uint64",
            f"tileops::attn_desc_swizzled<1, {leading_byte_offset}, 64>",
            buf.access_ptr("r", offset=offset),
        )

    @T.macro
    def ss_mma(acc, a_desc, a_off, b_desc, b_off, cols, b_k_major, accumulate):
        T.ptx_wgmma_ss(
            "float32",
            f"m64n{cols}k16",
            True,
            b_k_major,
            mma_dtype,
            mma_dtype,
            "fp32",
            a_desc,
            a_off,
            b_desc,
            b_off,
            acc.data,
            0,
            accumulate,
            1,
            1,
        )

    @T.macro
    def pv_d128(acc_o, pcast, v_desc):
        """acc_o += pcast v over 128 keys, pcast in registers, v given by its descriptor v_desc."""
        T.warpgroup_fence_operand(pcast, num_regs=32)
        T.warpgroup_fence_operand(acc_o, num_regs=64)
        T.warpgroup_arrive()
        for ki in T.unroll(8):
            T.ptx_wgmma_rs(
                "float32",
                "m64n128k16",
                False,
                mma_dtype,
                mma_dtype,
                "fp32",
                pcast.data,
                ki * 8,
                v_desc,
                ki * 2048 // 16,
                acc_o.data,
                0,
                1,
                1,
                1,
            )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(acc_o, num_regs=64)
        T.warpgroup_fence_operand(pcast, num_regs=32)

    @T.macro
    def pv_w64(acc_o, acc_e, p_desc, v_desc, v_edge_desc):
        """acc_o += P v and acc_e += P ve, with P the 64 x 128 shared tile of descriptor p_desc
        and v, ve MN-major, of descriptors v_desc and v_edge_desc."""
        T.warpgroup_fence_operand(acc_o, num_regs=32)
        if edge > 0:
            T.warpgroup_fence_operand(acc_e, num_regs=edge // 2)
        T.warpgroup_arrive()
        # P's 16-bit rows of 128 channels are two 64-channel column blocks under the 128-byte
        # swizzle, 64 * 128 bytes apart; a K step of 16 channels is 32 bytes.
        for ki in T.unroll(8):
            ss_mma(
                acc_o,
                p_desc,
                (ki // 4 * 64 * 128 + ki % 4 * 32) // 16,
                v_desc,
                ki * 128,
                64,
                False,
                1,
            )
        if edge > 0:
            for ki in T.unroll(8):
                ss_mma(
                    acc_e,
                    p_desc,
                    (ki // 4 * 64 * 128 + ki % 4 * 32) // 16,
                    v_edge_desc,
                    ki * 32,
                    edge,
                    False,
                    1,
                )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(acc_o, num_regs=32)
        if edge > 0:
            T.warpgroup_fence_operand(acc_e, num_regs=edge // 2)

    @T.macro
    def store_p(pcast, acc_s):
        """Store the warpgroup's probabilities acc_s to its P tile in 16 bits, one stmatrix a
        pair of 8-column groups; *pcast* holds the tile and 8 registers to stage a stmatrix in.
        A warp's WGMMA reads only its own 16 rows of P, so the proxy fence and a warp barrier
        hand them to it."""
        flat, p16 = pcast
        tx = T.get_thread_binding(0)
        lane = tx % 32
        # The thread's stmatrix row, and its first accumulator row and column.
        row = T.alloc_var("int32")
        row = tx // 32 * 16 + lane // 8 % 2 * 8 + lane % 8
        acc_row = tx // 32 * 16 + lane // 4
        acc_col = lane % 4 * 2
        for j in T.unroll(block_n // 16):
            for h in T.unroll(4):
                for e in T.unroll(2):
                    p16[h * 2 + e] = T.cast(
                        acc_s[acc_row + h % 2 * 8, (2 * j + h // 2) * 8 + acc_col + e], dtype
                    )
            T.call_intrin(
                "handle",
                stmatrix,
                0,
                4,
                T.access_ptr(
                    flat[j // 4 * half * 64 + row * 64 + ((j % 4 * 2 + lane // 16) ^ row % 8) * 8],
                    "w",
                    extent=8,
                ),
                *[T.call_intrin("uint32", pack_b16, p16[2 * h], p16[2 * h + 1]) for h in range(4)],
                "m8n8",
            )
        T.fence_proxy_async()
        T.sync_warp()

    add_partial_sums = make_add_partial_sums(half, block_n)

    apply_softcap = make_apply_softcap(sm_scale, softcap, accum, half, block_n)

    def p_operand(Ps, pcast, wg):
        """The A operand of a warpgroup's P V: its rows of the shared P, or its P fragment.
        A region named inside a macro becomes a handle, so the macro takes it from here."""
        return Ps[wg, :, :] if shared_p else pcast

    def position(row, qpos, i):
        """The request position of the warpgroup's row i: row + i, or qpos[i] in the packed
        program."""
        return row + i if qpos is None else qpos[i]

    ws_online_softmax = make_ws_online_softmax(half, block_n)

    @T.macro
    def kv_step(
        q_tile,
        Ks,
        Vs,
        kready,
        kfree,
        vready,
        vfree,
        acc_s,
        pcast,
        acc_o,
        scores_max,
        scores_max_prev,
        alpha,
        row_sums,
        red,
        logsum,
        own_barrier,
        next_barrier,
        key_tile,
        tile_count,
        row,
        causal_offset,
        kv_len,
        tail: bool,
        qpos=None,
        descs=None,
        edges=None,
    ):
        """QK of key tile *key_tile* overlapped with PV of the tile before it; *tile_count*
        counts tiles across work items.
        *edges* holds a split head's edge query tiles, the item's slot and warpgroup in them,
        its key and value stages and its edge output. With P in shared memory, *pcast* is the
        warpgroup's P tile."""
        k_stage = tile_count % stages
        v_stage = (tile_count - 1) % stages
        if step_wgmma:
            # The tile's descriptors of stage 0 plus this step's stage offset.
            q_desc, k_desc0, v_desc0, anchor = descs
            k_desc = k_desc0 + T.cast(k_stage, "uint64") * stage_desc
            v_desc = v_desc0 + T.cast(v_stage, "uint64") * stage_desc
        if shared_p:
            # The item's descriptors: its query block and edge, its P tile, and stage 0 of
            # the key and value blocks and edges, which this step offsets by its stages.
            q_desc, q_edge_desc, p_desc, k_desc0, k_edge_desc0, v_desc0, v_edge_desc0 = descs
            k_desc = k_desc0 + T.cast(k_stage, "uint64") * stage_desc
            k_edge_desc = k_edge_desc0 + T.cast(k_stage, "uint64") * edge_desc
            v_desc = v_desc0 + T.cast(v_stage, "uint64") * stage_desc
            v_edge_desc = v_edge_desc0 + T.cast(v_stage, "uint64") * edge_desc
        T.sync_threads(own_barrier, turn)
        T.mbarrier_wait_parity(kready[k_stage], (tile_count // stages) % 2)
        if step_wgmma:
            T.warpgroup_fence_operand(acc_s, num_regs=64)
            T.warpgroup_arrive()
            # 16-bit rows of 128 channels are two 64-channel column blocks under the 128-byte
            # swizzle, 64 * 128 bytes apart for Q and 128 * 128 for K; a K step of 16 channels
            # is 32 bytes.
            for ki in T.unroll(8):
                ss_mma(
                    acc_s,
                    q_desc,
                    (ki // 4 * 64 * 128 + ki % 4 * 32) // 16,
                    k_desc,
                    (ki // 4 * 128 * 128 + ki % 4 * 32) // 16,
                    128,
                    True,
                    ki > 0,
                )
            T.warpgroup_commit_batch()
            T.warpgroup_fence_operand(acc_s, num_regs=64)
        elif shared_p:
            T.warpgroup_fence_operand(acc_s, num_regs=64)
            T.warpgroup_arrive()
            for ki in T.unroll(4):
                ss_mma(acc_s, q_desc, ki * 2, k_desc, ki * 2, 128, True, ki > 0)
            if edge > 0:
                ss_mma(acc_s, q_edge_desc, 0, k_edge_desc, 0, 128, True, 1)
            T.warpgroup_commit_batch()
            T.warpgroup_fence_operand(acc_s, num_regs=64)
        else:
            T.wgmma_gemm(
                q_tile, Ks[k_stage, :, :], acc_s, transpose_B=True, policy=policy, clear_accum=True
            )
        if edges is not None:
            Qe, slot, wg, Ke, Ve, acc_e = edges
        if edges is not None and not shared_p:
            T.wgmma_gemm(
                Qe[slot, wg, :, :],
                Ke[k_stage, :, :],
                acc_s,
                transpose_B=True,
                policy=policy,
                clear_accum=False,
            )
        rescale = T.alloc_var("int32", init=0)
        for i in T.Parallel(half):
            if alpha[i] != 1.0:
                rescale = 1
        if rescale == 1:
            for i, j in T.Parallel(half, width):
                acc_o[i, j] *= alpha[i]
            if edges is not None:
                for i, j in T.Parallel(half, edge):
                    acc_e[i, j] *= alpha[i]
        T.mbarrier_wait_parity(vready[v_stage], ((tile_count - 1) // stages) % 2)
        if step_wgmma:
            pv_d128(acc_o, pcast, v_desc)
        elif shared_p:
            pv_w64(acc_o, None if edges is None else acc_e, p_desc, v_desc, v_edge_desc)
        else:
            T.wgmma_gemm(pcast, Vs[v_stage, :, :], acc_o, policy=policy, clear_accum=False)
        if edges is not None and not shared_p:
            T.wgmma_gemm(pcast, Ve[v_stage, :, :], acc_e, policy=policy, clear_accum=False)
        T.named_barrier_arrive(next_barrier, turn)
        # The QK groups are done; the PV groups, one a part, may still run.
        T.wait_wgmma(1 if edges is None or shared_p else 2)
        T.mbarrier_arrive(kfree[k_stage])
        if tail:
            if has_window:
                key0 = key_tile * block_n
                for i, j in T.Parallel(half, block_n):
                    visible = key0 + j < kv_len
                    if is_causal:
                        visible = visible & (key0 + j <= position(row, qpos, i) + causal_offset)
                    if window_left >= 0:
                        visible = visible & (
                            key0 + j >= position(row, qpos, i) + causal_offset - window_left
                        )
                    if window_right >= 0:
                        visible = visible & (
                            key0 + j <= position(row, qpos, i) + causal_offset + window_right
                        )
                    acc_s[i, j] = T.if_then_else(visible, acc_s[i, j], -T.infinity(accum))
            elif qpos is not None:
                if is_causal:
                    limit = causal_offset - key_tile * block_n
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] = T.if_then_else(
                            limit + qpos[i] >= j, acc_s[i, j], -T.infinity(accum)
                        )
                else:
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] = T.if_then_else(
                            key_tile * block_n + j < kv_len, acc_s[i, j], -T.infinity(accum)
                        )
            else:
                if is_causal:
                    limit = row + causal_offset - key_tile * block_n
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] = T.if_then_else(
                            limit + i >= j, acc_s[i, j], -T.infinity(accum)
                        )
                else:
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] = T.if_then_else(
                            key_tile * block_n + j < kv_len, acc_s[i, j], -T.infinity(accum)
                        )
        # A call of long requests waits on the 128-channel PV and releases its V stage before
        # the softmax, since ptxas moves a release placed after it to the end of the step,
        # unless an anchor holds the release there. Short requests keep the PV beside the
        # softmax of their single warpgroup.
        held = step_wgmma and anchor is not None
        early_v = step_wgmma and wide and not held
        if early_v:
            T.wait_wgmma(0)
            T.mbarrier_arrive(vfree[v_stage])
        if use_softcap:
            apply_softcap(acc_s)
        ws_online_softmax(acc_s, scores_max, scores_max_prev, alpha, red, scale)
        if shared_p:
            add_partial_sums(acc_s, row_sums, alpha)
        else:
            T.reduce_sum(acc_s, row_sums, dim=1, batch=2)
        if held:
            # A store here keeps the exponentials ahead of the value wait. Passed as a read:
            # no async-proxy op reads the anchor, so its store needs no proxy fence.
            T.call_extern("handle", "tileops::value_wait_anchor_slot", T.access_ptr(anchor, "r"))
        if not early_v:
            T.wait_wgmma(0)
            T.mbarrier_arrive(vfree[v_stage])
        if shared_p:
            store_p(pcast, acc_s)
        else:
            for i in T.Parallel(half):
                logsum[i] = logsum[i] * alpha[i] + row_sums[i]
            T.copy(acc_s, pcast)

    @T.macro
    def request_key(CuQ, CuKV, request_index):
        """Sort key of request *request_index*: fewer query tiles first, then a longer last
        tile."""
        q_len = CuQ[request_index + 1] - CuQ[request_index]
        kv_len = CuKV[request_index + 1] - CuKV[request_index]
        tiles = T.ceildiv(q_len, block_m)
        # Key tiles the request's last query tile scans, as scan_tiles counts them.
        last = T.max(
            1,
            T.min(
                T.ceildiv(kv_len, block_n),
                T.ceildiv(tiles * block_m + kv_len - q_len, block_n),
            ),
        )
        # Tile count in the high half; the low half falls as the last tile grows.
        return T.min(tiles, 32767) * 65536 + 65535 - T.min(last, 65535)

    @T.macro
    def rank_requests(CuQ, CuKV, tile_cum, order, lane):
        """Fill the claim order and its tile prefix sum: a lane ranks each of its requests
        against every request and sums the tiles placed before it."""
        for i in T.unroll(T.ceildiv(batch, 32)):
            request_index = i * 32 + lane
            if request_index < batch:
                key = request_key(CuQ, CuKV, request_index)
                rank = T.alloc_var("int32", init=0)
                start = T.alloc_var("int32", init=0)
                every = T.alloc_var("int32", init=0)
                for j in T.serial(batch):
                    other = request_key(CuQ, CuKV, j)
                    tiles = T.ceildiv(CuQ[j + 1] - CuQ[j], block_m)
                    ahead = (other < key) | ((other == key) & (j < request_index))
                    rank += T.if_then_else(ahead, 1, 0)
                    # Items are claimed from the last position backwards.
                    start += T.if_then_else(ahead | (j == request_index), 0, tiles)
                    every += tiles
                order[batch - 1 - rank] = request_index
                tile_cum[batch - 1 - rank] = start
                if request_index == 0:
                    tile_cum[batch] = every
        T.sync_warp()

    @T.macro
    def scan_tiles(meta, positions):
        """Fill meta[6], the key tiles the item meta[0:6] describes scans, and meta[first_at],
        the first, where the program keeps it; the item's tile spans *positions* positions."""
        if has_window:
            last_q = T.min(meta[3] - 1, meta[5] + positions - 1) + meta[4] - meta[3]
            key_end = T.alloc_var("int32", init=meta[4])
            if is_causal:
                key_end = T.min(key_end, last_q + 1)
            if window_right >= 0:
                key_end = T.min(key_end, last_q + window_right + 1)
            first_key_tile = T.alloc_var("int32", init=0)
            if window_left >= 0:
                first_key_tile = T.max(0, meta[5] + meta[4] - meta[3] - window_left) // block_n
            meta[first_at] = first_key_tile
            # The first transfer must still be issued for an entirely masked query tile.
            meta[6] = T.max(1, T.ceildiv(key_end, block_n) - first_key_tile)
        else:
            if packs:
                meta[first_at] = 0
            if is_causal:
                meta[6] = T.max(
                    1,
                    T.min(
                        T.ceildiv(meta[4], block_n),
                        T.ceildiv(meta[5] + positions + meta[4] - meta[3], block_n),
                    ),
                )
            else:
                # At least one tile: the consumers always wait on tile 0.
                meta[6] = T.max(1, T.ceildiv(meta[4], block_n))

    @T.macro
    def packed_request_key(CuQ, CuKV, request_index):
        """Sort key of request *request_index*: wide requests before narrow ones, then fewer
        query tiles, then a longer last tile."""
        q_len = CuQ[request_index + 1] - CuQ[request_index]
        kv_len = CuKV[request_index + 1] - CuKV[request_index]
        packed = packed_request(q_len)
        tiles = T.if_then_else(
            packed, T.ceildiv(q_len * groups, block_m), T.ceildiv(q_len, block_m)
        )
        # Key tiles the request's last query tile scans, as scan_tiles counts them.
        last = T.max(
            1,
            T.min(
                T.ceildiv(kv_len, block_n),
                T.ceildiv(
                    tiles * T.if_then_else(packed, block_m // groups, block_m) + kv_len - q_len,
                    block_n,
                ),
            ),
        )
        # Class in the top bit, tile count below it; the low half falls as the last tile grows.
        narrow = T.if_then_else(packed & (q_len * groups <= half), 1 << 30, 0) if packs else 0
        return narrow + T.min(tiles, 16383) * 65536 + 65535 - T.min(last, 65535)

    @T.macro
    def rank_packed_requests(CuQ, CuKV, tile_cum, order, keys, tx, chunk):
        """Rank requests and build the item prefix; reuse keys for split workspace offsets."""
        request_index = tx
        if request_index < batch:
            keys[request_index] = packed_request_key(CuQ, CuKV, request_index)
        T.sync_threads()
        slot = T.alloc_var("int32", init=0)
        if request_index < batch:
            key = keys[request_index]
            rank = T.alloc_var("int32", init=0)
            start = T.alloc_var("int32", init=0)
            every = T.alloc_var("int32", init=0)
            narrow = T.alloc_var("int32", init=0)
            for j in T.serial(batch):
                other = keys[j]
                q_len = CuQ[j + 1] - CuQ[j]
                # A packed request whose rows fit one tile scans every key, in parts of
                # *chunk* key tiles when *chunk* is set.
                parts = (
                    T.if_then_else(
                        packed_request(q_len) & (q_len * groups <= block_m) & (chunk > 0),
                        T.ceildiv(
                            T.max(1, T.ceildiv(CuKV[j + 1] - CuKV[j], block_n)), T.max(chunk, 1)
                        ),
                        1,
                    )
                    if chunks
                    else 1
                )
                items = request_items(q_len) * parts
                ahead = (other < key) | ((other == key) & (j < request_index))
                rank += T.if_then_else(ahead, 1, 0)
                # Items are claimed from the last position backwards.
                start += T.if_then_else(ahead | (j == request_index), 0, items)
                every += items
                # The narrow class is the top bit of the key.
                narrow += T.if_then_else(other >= (1 << 30), items, 0)
                # A split request takes a slot an item, in request order.
                slot += T.if_then_else((j < request_index) & (parts > 1), items, 0)
            order[batch - 1 - rank] = request_index
            tile_cum[batch - 1 - rank] = start
            if request_index == 0:
                tile_cum[batch] = every
                tile_cum[batch + 1] = narrow
        if splits:
            T.sync_threads()
            if request_index < batch:
                keys[request_index] = slot
        T.sync_threads()

    def claimed_item(work, tile_cum):
        """Interleave wide and narrow items in reverse rank order to balance SM work."""
        total = tile_cum[batch]
        if not (ordered and packs):
            return total - 1 - work
        narrow = tile_cum[batch + 1]
        wide = total - narrow
        both = T.min(wide, narrow)
        rest = work - 2 * both
        return T.if_then_else(
            work < 2 * both,
            T.if_then_else(work % 2 == 0, total - 1 - work // 2, narrow - 1 - work // 2),
            T.if_then_else(wide > narrow, total - 1 - both - rest, narrow - 1 - both - rest),
        )

    @T.macro
    def locate_packed(
        work,
        CuQ,
        CuKV,
        tile_cum,
        lo,
        hi,
        request,
        q_row,
        meta,
        order=None,
        chunk=0,
        slots=None,
        tail_base=0,
        tail_nt=0,
        item_index=None,
        tails=True,
    ):
        """Fill meta (head, q_start, kv_start, q_len, kv_len, q0, num_key_tiles[, packed]
        [, first key tile]) for work item *work*: a request's items run from its last tile
        back, heads innermost."""
        if tail_split and tails:
            # Claim work maps to an item; a tail claim also to its part tail_part and tail
            # index tail_index.
            total = tile_cum[batch]
            narrow = tile_cum[batch + 1]
            wide = total - narrow
            # The call's last tail_nt wide items split (the producer decides tail_nt).
            plain = wide - tail_nt
            tail_part = T.alloc_var("int32", init=-1)
            tail_index = T.alloc_var("int32", init=0)
            item = T.alloc_var("int32", init=claimed_item(work, tile_cum))
            if item_index is not None:
                item = item_index
            elif tail_nt > 0:
                # With a split tail, narrow claims spread evenly over the claims before it.
                pre = plain + narrow
                before = T.min(work, pre) * narrow // pre
                is_wide = (work >= pre) | ((T.min(work, pre) + 1) * narrow // pre == before)
                kind_rank = T.if_then_else(is_wide, work - before, before)
                if is_wide:
                    if kind_rank < plain:
                        item = total - 1 - kind_rank
                    else:
                        tail_index = (kind_rank - plain) // tail_p
                        tail_part = (kind_rank - plain) % tail_p
                        item = total - 1 - plain - tail_index
                else:
                    item = narrow - 1 - kind_rank
            item_tiling.decode(item, tile_cum, lo, hi, request, q_row)
        else:
            item_tiling.decode(claimed_item(work, tile_cum), tile_cum, lo, hi, request, q_row)
        if ordered:
            request[0] = order[request[0]]
        meta[1] = CuQ[request[0]]
        meta[2] = CuKV[request[0]]
        meta[3] = CuQ[request[0] + 1] - meta[1]
        meta[4] = CuKV[request[0] + 1] - meta[2]
        packed = packed_request(meta[3])
        if packs:
            # Two divisions by constants and a select cost less than one by a runtime count.
            meta[0] = T.if_then_else(packed, q_row[0] % heads_kv, q_row[0] % heads)
            meta[5] = T.if_then_else(
                packed, q_row[0] // heads_kv * (block_m // groups), q_row[0] // heads * block_m
            )
            meta[packed_at] = T.if_then_else(packed, 1, 0)
        else:
            meta[0] = q_row[0] % heads
            meta[5] = q_row[0] // heads * block_m
        scan_tiles(meta, T.if_then_else(packed, block_m // groups, block_m) if packs else block_m)
        if splits:
            parts = (
                T.if_then_else(
                    packed_request(meta[3]) & (meta[3] * groups <= block_m) & (chunk > 0),
                    T.ceildiv(T.max(1, T.ceildiv(meta[4], block_n)), T.max(chunk, 1)),
                    1,
                )
                if chunks
                else 1
            )
            # A split request has one tile; part p of KV head h is its item p * heads_kv + h.
            part = q_row[0] // heads_kv % parts
            meta[parts_at] = parts
            meta[parts_at + 1] = request[0] * heads_kv + meta[0]
            meta[parts_at + 2] = part
            meta[parts_at + 3] = slots[request[0]] + meta[0]
            meta[parts_at + 4] = 0
            if parts > 1:
                meta[5] = 0
                meta[first_at] = part * chunk
                meta[6] = T.min(chunk, meta[6] - part * chunk)
            if tail_split and tails:
                # Each part keeps at least four key tiles; a shorter item runs whole as part 0
                # and its other parts are void.
                too_short = meta[6] < tail_min
                if (tail_part > 0) & too_short:
                    meta[parts_at + 4] = 2
                if (tail_part >= 0) & ~too_short:
                    # Part q of p scans key tiles [q n // p, (q + 1) n // p) of n.
                    part_first = tail_part * meta[6] // tail_p
                    part_end = (tail_part + 1) * meta[6] // tail_p
                    meta[parts_at] = tail_p
                    meta[parts_at + 1] = batch * heads_kv + tail_index
                    meta[parts_at + 2] = tail_part
                    meta[parts_at + 3] = (
                        tail_base
                        + tail_index // heads_kv * tail_p * heads_kv
                        + tail_index % heads_kv
                    )
                    meta[first_at] = meta[first_at] + part_first
                    meta[6] = part_end - part_first

    @T.macro
    def load_packed_q(Q, Qs, slot, q_bar, q_start, q_end, kv_head):
        """Load a warpgroup's positions as boxes of (position, head, *box* channels): its rows
        are the packed rows in order. A warpgroup the request does not fill loads its
        positions one by one."""
        for wg in T.unroll(2):
            base = q_start + wg * positions_per_wg
            if q_end - base >= positions_per_wg:
                for c in T.unroll(dim // box):
                    T.tma_copy(
                        Q[
                            base : base + positions_per_wg,
                            kv_head * groups : (kv_head + 1) * groups,
                            c * box : (c + 1) * box,
                        ],
                        T.reshape(Qs, [2, 2, positions_per_wg, groups, dim])[
                            slot, wg, :, :, c * box : (c + 1) * box
                        ],
                        barrier=q_bar[slot],
                    )
            else:
                for p in T.serial(T.max(0, q_end - base)):
                    for c in T.unroll(dim // box):
                        T.tma_copy(
                            Q[
                                base + p,
                                kv_head * groups : (kv_head + 1) * groups,
                                c * box : (c + 1) * box,
                            ],
                            Qs[slot, wg, p * groups : (p + 1) * groups, c * box : (c + 1) * box],
                            barrier=q_bar[slot],
                        )

    @T.macro
    def load_q(Q, Qs, slot, q_bar, q_start, head, edges=None):
        """TMA block_m positions of one head, 64 rows a warpgroup."""
        for wg in T.unroll(wgs):
            T.tma_copy(
                Q[q_start + wg * half : q_start + (wg + 1) * half, head, 0:width],
                Qs[slot, wg, :, :],
                barrier=q_bar[slot],
            )
        if edges is not None:
            Qe = edges[0]
            for wg in T.unroll(wgs):
                T.tma_copy(
                    Q[q_start + wg * half : q_start + (wg + 1) * half, head, width : width + edge],
                    Qe[slot, wg, :, :],
                    barrier=q_bar[slot],
                )

    @T.macro
    def claim_items(
        Q,
        K,
        V,
        CuQ,
        CuKV,
        Sched,
        Qs,
        Ks,
        Vs,
        item_slot,
        q_bar,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        tile_cum,
        lo,
        hi,
        request,
        q_row,
        meta,
        lane,
        order,
        chunk,
        slots,
        tail_base,
        tail_nt,
        claims,
        tails: bool,
        edges=None,
    ):
        """Claim work items until none remain; load each one's Q, then its KV tiles. With
        *tails*, the claims of a split tail map to their parts."""
        issued = T.alloc_var("int32", init=0)
        loaded = T.alloc_var("int32", init=0)
        work = T.alloc_local([1], "int32")
        claim_work(Sched, lane, work)
        while work[0] < claims:
            if packs:
                locate_packed(
                    work[0],
                    CuQ,
                    CuKV,
                    tile_cum,
                    lo,
                    hi,
                    request,
                    q_row,
                    meta,
                    order,
                    chunk,
                    slots,
                    tail_base,
                    tail_nt,
                    tails=tails,
                )
            else:
                # meta: head, q_start, kv_start, q_len, kv_len, q0, num_key_tiles.
                q_tiling.decode(
                    tile_cum[batch] - 1 - work[0] // heads, tile_cum, lo, hi, request, q_row
                )
                if ordered:
                    request[0] = order[request[0]]
                meta[0] = work[0] % heads
                meta[1] = CuQ[request[0]]
                meta[2] = CuKV[request[0]]
                meta[3] = CuQ[request[0] + 1] - meta[1]
                meta[4] = CuKV[request[0] + 1] - meta[2]
                meta[5] = q_row[0]
                scan_tiles(meta, block_m)
            # A void tail part (its item too short to split) loads nothing.
            if (meta[parts_at + 4] != 2) if tail_split and tails else True:
                head = meta[0]
                q_start = meta[1] + meta[5]
                kv_start = meta[2] + (meta[first_at] * block_n if has_window or packs else 0)
                kv_head = (
                    T.if_then_else(meta[packed_at] == 1, head, head // groups)
                    if packs
                    else head // groups
                )
                slot = loaded % 2
                T.mbarrier_wait_parity(qfree[slot], ((loaded // 2) % 2) ^ 1)
                # The consumers read the item's geometry here rather than decode it again.
                for i in T.unroll(meta_count):
                    item_slot[slot, i] = meta[i]
                item_slot[slot, meta_count] = work[0]
                if packs:
                    if meta[packed_at] == 1:
                        load_packed_q(Q, Qs, slot, q_bar, q_start, meta[1] + meta[3], head)
                    else:
                        load_q(Q, Qs, slot, q_bar, q_start, head)
                else:
                    load_q(Q, Qs, slot, q_bar, q_start, head, edges)
                T.mbarrier_arrive(q_bar[slot])
                if packs or shared_p:
                    # Values trail keys by one tile, the order the consumers take them in: a
                    # key load never waits behind the release of a value stage.
                    for k in T.serial(meta[6] + 1):
                        if k < meta[6]:
                            k_stage = (issued + k) % stages
                            T.mbarrier_wait_parity(
                                kfree[k_stage], (((issued + k) // stages) % 2) ^ 1
                            )
                            key0 = kv_start + k * block_n
                            T.tma_copy(
                                K[key0 : key0 + block_n, kv_head, 0:width],
                                Ks[k_stage, :, :],
                                barrier=kready[k_stage],
                            )
                            if edges is not None:
                                T.tma_copy(
                                    K[key0 : key0 + block_n, kv_head, width : width + edge],
                                    edges[1][k_stage, :, :],
                                    barrier=kready[k_stage],
                                )
                            T.mbarrier_arrive(kready[k_stage])
                        if k > 0:
                            v_stage = (issued + k - 1) % stages
                            T.mbarrier_wait_parity(
                                vfree[v_stage], (((issued + k - 1) // stages) % 2) ^ 1
                            )
                            val0 = kv_start + (k - 1) * block_n
                            T.tma_copy(
                                V[val0 : val0 + block_n, kv_head, 0:width],
                                Vs[v_stage, :, :],
                                barrier=vready[v_stage],
                            )
                            if edges is not None:
                                T.tma_copy(
                                    V[val0 : val0 + block_n, kv_head, width : width + edge],
                                    edges[2][v_stage, :, :],
                                    barrier=vready[v_stage],
                                )
                            T.mbarrier_arrive(vready[v_stage])
                else:
                    for k in T.serial(meta[6]):
                        tile = issued + k
                        stage = tile % stages
                        T.mbarrier_wait_parity(kfree[stage], ((tile // stages) % 2) ^ 1)
                        T.tma_copy(
                            K[
                                kv_start + k * block_n : kv_start + (k + 1) * block_n,
                                kv_head,
                                0:width,
                            ],
                            Ks[stage, :, :],
                            barrier=kready[stage],
                        )
                        if edges is not None:
                            T.tma_copy(
                                K[
                                    kv_start + k * block_n : kv_start + (k + 1) * block_n,
                                    kv_head,
                                    width : width + edge,
                                ],
                                edges[1][stage, :, :],
                                barrier=kready[stage],
                            )
                        T.mbarrier_arrive(kready[stage])
                        T.mbarrier_wait_parity(vfree[stage], ((tile // stages) % 2) ^ 1)
                        T.tma_copy(
                            V[
                                kv_start + k * block_n : kv_start + (k + 1) * block_n,
                                kv_head,
                                0:width,
                            ],
                            Vs[stage, :, :],
                            barrier=vready[stage],
                        )
                        if edges is not None:
                            T.tma_copy(
                                V[
                                    kv_start + k * block_n : kv_start + (k + 1) * block_n,
                                    kv_head,
                                    width : width + edge,
                                ],
                                edges[2][stage, :, :],
                                barrier=vready[stage],
                            )
                        T.mbarrier_arrive(vready[stage])
                issued += meta[6]
                loaded += 1
            claim_work(Sched, lane, work)

        # Stop the consumers, then leave the counters zeroed for the next launch.
        stop_consumers(qfree, q_bar, item_slot, loaded, 2, meta_count)
        release_work(Sched, lane, num_ctas)

    @T.macro
    def producer(
        Q,
        K,
        V,
        CuQ,
        CuKV,
        Sched,
        Qs,
        Ks,
        Vs,
        item_slot,
        q_bar,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        total,
        tile_cum,
        lo,
        hi,
        request,
        q_row,
        meta,
        lane,
        order=None,
        chunk=0,
        slots=None,
        tail_base=0,
        edges=None,
    ):
        """Decide the split tail, then claim and load work items until none remain."""
        claims = T.alloc_var("int32", init=total)
        tail_nt = T.alloc_var("int32", init=0)
        if tail_split:
            # A call whose items fill the SMs, with fewer narrow items than SMs, splits its last
            # tail_n wide claims, if the longest of them holds tail_min key tiles.
            narrow = tile_cum[batch + 1]
            tail_candidates = T.if_then_else(
                ((chunk > 0) if chunks else False) | (narrow == 0) | (2 * narrow >= num_ctas),
                0,
                T.min(total - narrow, tail_n),
            )
            if tail_candidates > 0:
                locate_packed(
                    0,
                    CuQ,
                    CuKV,
                    tile_cum,
                    lo,
                    hi,
                    request,
                    q_row,
                    meta,
                    order,
                    chunk,
                    slots,
                    tail_base,
                    0,
                    total - 1 - (total - narrow - tail_candidates),
                )
                if meta[6] >= tail_min:
                    tail_nt = tail_candidates
            claims = total + tail_nt * (tail_p - 1)
        claim = (
            Q,
            K,
            V,
            CuQ,
            CuKV,
            Sched,
            Qs,
            Ks,
            Vs,
            item_slot,
            q_bar,
            qfree,
            kready,
            kfree,
            vready,
            vfree,
            tile_cum,
            lo,
            hi,
            request,
            q_row,
            meta,
            lane,
            order,
            chunk,
            slots,
            tail_base,
            tail_nt,
            claims,
        )
        if tail_split:
            # A call with no split tail claims without the tail mapping.
            if tail_nt > 0:
                claim_items(*claim, True)
            else:
                claim_items(*claim, False)
        else:
            claim_items(*claim, False, edges)

    @T.macro
    def consumer(
        wg: int,
        Qs,
        Ks,
        Vs,
        Os,
        O,
        item_slot,
        q_bar,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        meta,
        Sinks,
        rope_cos=None,
        rope_sin=None,
        edges=None,
        Ps=None,
        anchor=None,
    ):
        """Consumer warpgroup *wg*: rows ``q0 + wg*64`` onward of each claimed query tile."""
        T.set_max_nreg(consumer_regs, 1)
        own_barrier = 1 + wg
        next_barrier = 1 + (wg + 1) % wgs
        acc_s = T.alloc_fragment([half, block_n], accum)
        # P: a register fragment, or the warpgroup's tile of the shared P as flat elements with
        # the 128-byte swizzle explicit: row r's 8-element chunk c of a 64-column block sits at
        # chunk c ^ (r % 8).
        if shared_p:
            pcast = (
                T.make_tensor_from_addr(
                    T.access_ptr(Ps[wg, 0, 0], "w"),
                    (half * block_n,),
                    dtype,
                    storage_scope="shared.dyn",
                ),
                T.alloc_local([8], dtype),
            )
        else:
            pcast = T.alloc_fragment([half, block_n], dtype)
        acc_o = T.alloc_fragment([half, width], accum)
        acc_e = None
        if edges is not None:
            Qe, Ke, Ve, Oe = edges
            acc_e = T.alloc_fragment([half, edge], accum)
        scores_max = T.alloc_fragment([half], accum)
        scores_max_prev = T.alloc_fragment([half], accum)
        alpha = T.alloc_fragment([half], accum)
        # A tile's row sums, or with P in shared memory the running per-thread partial sums.
        row_sums = T.alloc_fragment([half, 16] if shared_p else [half], accum)
        red = T.alloc_fragment([half, 8], accum)
        logsum = T.alloc_fragment([half], accum)
        if vector_rope:
            # The thread's runs of channels and their table entries, all loaded at once.
            rope_xa = T.alloc_local([rope_units * rope_vec], dtype)
            rope_xb = T.alloc_local([rope_units * rope_vec], dtype)
            rope_ca = T.alloc_local([rope_units * table_vec], table_dtype)
            rope_sa = T.alloc_local([rope_units * table_vec], table_dtype)
        full = T.alloc_var("int32", init=0)
        if has_window:
            first_full = T.alloc_var("int32", init=0)
        # Finished KV tiles and items: they carry the barrier phases.
        done = T.alloc_var("int32", init=0)
        served = T.alloc_var("int32", init=0)
        work = T.alloc_var("int32", init=0)
        T.mbarrier_wait_parity(q_bar[0], 0)
        work = item_slot[0, meta_count]
        while work >= 0:
            for i in T.unroll(meta_count):
                meta[i] = item_slot[served % 2, i]
            head = meta[0]
            q_start = meta[1]
            q_len = meta[3]
            kv_len = meta[4]
            causal_offset = meta[4] - meta[3]
            row = meta[5] + wg * half
            num_key_tiles = meta[6]
            first_key_tile = meta[first_at] if has_window else 0
            T.fill(acc_o, 0)
            if edges is not None:
                T.fill(acc_e, 0)
            T.fill(logsum, 0)
            T.fill(alpha, 1.0)
            T.fill(scores_max, -T.infinity(accum))
            if rope_cos is not None:
                # Query token i of a request sits at position kv_len - q_len + i. A
                # warpgroup rotates its own 64 rows, which the named-barrier sync before the
                # first WGMMA fences.
                if vector_rope:
                    rotate_half_tile(
                        Qs,
                        rope_cos,
                        rope_sin,
                        causal_offset + row,
                        served % 2,
                        wg,
                        rope_xa,
                        rope_xb,
                        rope_ca,
                        rope_sa,
                    )
                else:
                    rotate_query_tile(Qs, rope_cos, rope_sin, causal_offset + row, served % 2, wg)
            if (wg == wgs - 1) & (served == 0):
                T.named_barrier_arrive(1, turn)  # let warpgroup 0 go first

            first_stage = done % stages
            T.sync_threads(own_barrier, turn)
            T.mbarrier_wait_parity(kready[first_stage], (done // stages) % 2)
            T.wgmma_gemm(
                Qs[served % 2, wg, :, :],
                Ks[first_stage, :, :],
                acc_s,
                transpose_B=True,
                policy=policy,
                clear_accum=True,
            )
            if edges is not None:
                T.wgmma_gemm(
                    Qe[served % 2, wg, :, :],
                    Ke[first_stage, :, :],
                    acc_s,
                    transpose_B=True,
                    policy=policy,
                    clear_accum=False,
                )
            T.named_barrier_arrive(next_barrier, turn)
            T.wait_wgmma(0)
            T.mbarrier_arrive(kfree[first_stage])
            if has_window:
                first_full = 0
                if window_left >= 0:
                    last_q = T.min(row + half - 1, q_len - 1) + causal_offset
                    first_full = T.min(
                        num_key_tiles,
                        T.max(0, T.ceildiv(last_q - window_left, block_n) - first_key_tile),
                    )
                full = T.min(num_key_tiles, kv_len // block_n - first_key_tile)
                if is_causal:
                    full = T.min(
                        full, T.max(0, (row + causal_offset + 1) // block_n - first_key_tile)
                    )
                if window_right >= 0:
                    full = T.min(
                        full,
                        T.max(
                            0, (row + causal_offset + window_right + 1) // block_n - first_key_tile
                        ),
                    )
                full = T.max(first_full, full)
                if first_full > 0 or full < 1:
                    key0 = first_key_tile * block_n
                    for i, j in T.Parallel(half, block_n):
                        visible = key0 + j < kv_len
                        if is_causal:
                            visible = visible & (key0 + j <= row + i + causal_offset)
                        if window_left >= 0:
                            visible = visible & (key0 + j >= row + i + causal_offset - window_left)
                        if window_right >= 0:
                            visible = visible & (key0 + j <= row + i + causal_offset + window_right)
                        acc_s[i, j] = T.if_then_else(visible, acc_s[i, j], -T.infinity(accum))
            else:
                if is_causal and row + causal_offset < block_n - 1:
                    limit = row + causal_offset
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] = T.if_then_else(
                            limit + i >= j, acc_s[i, j], -T.infinity(accum)
                        )
                elif not is_causal and kv_len < block_n:
                    for i, j in T.Parallel(half, block_n):
                        acc_s[i, j] = T.if_then_else(j < kv_len, acc_s[i, j], -T.infinity(accum))
            if use_softcap:
                apply_softcap(acc_s)
            T.reduce_max(acc_s, scores_max, dim=1, clear=False)
            if has_window or has_sinks:
                for i in T.Parallel(half):
                    scores_max[i] = T.max(scores_max[i], max_floor)
            for i, j in T.Parallel(half, block_n):
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
            if shared_p:
                T.fill(row_sums, 0)
                add_partial_sums(acc_s, row_sums)
                store_p(pcast, acc_s)
            else:
                T.reduce_sum(acc_s, row_sums, dim=1, batch=2)
                for i in T.Parallel(half):
                    logsum[i] = row_sums[i]
                T.copy(acc_s, pcast)

            # Only tiles intersecting either window boundary need masking.
            if not has_window:
                if is_causal:
                    full = T.max(
                        1, T.min(num_key_tiles, T.floordiv(row + causal_offset + 1, block_n))
                    )
                else:
                    full = T.max(1, T.floordiv(kv_len, block_n))
            step = (
                Ks,
                Vs,
                kready,
                kfree,
                vready,
                vfree,
                acc_s,
                pcast,
                acc_o,
                scores_max,
                scores_max_prev,
            )
            descs = None
            if step_wgmma:
                q_desc = T.alloc_var("uint64")
                k_desc0 = T.alloc_var("uint64")
                v_desc0 = T.alloc_var("uint64")
                q_desc = desc_of(Qs, ((served % 2) * wgs + wg) * half * dim, 1)
                k_desc0 = desc_of(Ks, 0, 1)
                v_desc0 = desc_of(Vs, 0, 1024)
                descs = (q_desc, k_desc0, v_desc0, None if anchor is None else anchor[0])
            if shared_p:
                tile = (served % 2) * wgs + wg
                q_desc = T.alloc_var("uint64")
                p_desc = T.alloc_var("uint64")
                k_desc0 = T.alloc_var("uint64")
                v_desc0 = T.alloc_var("uint64")
                q_desc = desc_of(Qs, tile * half * width, 1)
                p_desc = desc_of(Ps, wg * half * block_n, 1)
                k_desc0 = desc_of(Ks, 0, 1)
                v_desc0 = desc_of(Vs, 0, 0)
                # A head without an edge passes its block's descriptors in the edge's place.
                descs = (q_desc, q_desc, p_desc, k_desc0, k_desc0, v_desc0, v_desc0)
                if edges is not None:
                    q_edge_desc = T.alloc_var("uint64")
                    k_edge_desc0 = T.alloc_var("uint64")
                    v_edge_desc0 = T.alloc_var("uint64")
                    # An edge tile is under the 32-byte swizzle: 8 rows 256 bytes apart.
                    q_edge_desc = T.call_extern(
                        "uint64",
                        "tileops::attn_desc_swizzled<3, 1, 16>",
                        Qe.access_ptr("r", offset=tile * half * edge),
                    )
                    k_edge_desc0 = T.call_extern(
                        "uint64",
                        "tileops::attn_desc_swizzled<3, 1, 16>",
                        Ke.access_ptr("r", offset=0),
                    )
                    v_edge_desc0 = T.call_extern(
                        "uint64",
                        "tileops::attn_desc_swizzled<3, 0, 16>",
                        Ve.access_ptr("r", offset=0),
                    )
                    descs = (
                        q_desc,
                        q_edge_desc,
                        p_desc,
                        k_desc0,
                        k_edge_desc0,
                        v_desc0,
                        v_edge_desc0,
                    )
            step_edges = None if edges is None else (Qe, served % 2, wg, Ke, Ve, acc_e)
            if has_window:
                # One loop masks the tiles at both window edges: a short scan stays in the
                # instruction cache.
                for k in T.serial(1, num_key_tiles):
                    kv_step(
                        Qs[served % 2, wg, :, :],
                        *step,
                        alpha,
                        row_sums,
                        red,
                        logsum,
                        own_barrier,
                        next_barrier,
                        first_key_tile + k,
                        done + k,
                        row,
                        causal_offset,
                        kv_len,
                        (k < T.max(1, first_full)) | (k >= T.max(1, full)),
                        descs=descs,
                        edges=step_edges,
                    )
            else:
                for k in T.serial(1, T.max(1, full)):
                    kv_step(
                        Qs[served % 2, wg, :, :],
                        *step,
                        alpha,
                        row_sums,
                        red,
                        logsum,
                        own_barrier,
                        next_barrier,
                        first_key_tile + k,
                        done + k,
                        row,
                        causal_offset,
                        kv_len,
                        False,
                        descs=descs,
                        edges=step_edges,
                    )
                for k in T.serial(T.max(1, full), num_key_tiles):
                    kv_step(
                        Qs[served % 2, wg, :, :],
                        *step,
                        alpha,
                        row_sums,
                        red,
                        logsum,
                        own_barrier,
                        next_barrier,
                        first_key_tile + k,
                        done + k,
                        row,
                        causal_offset,
                        kv_len,
                        True,
                        descs=descs,
                        edges=step_edges,
                    )
            # Every QK is done, so the producer may reload Q.
            T.mbarrier_arrive(qfree[served % 2])

            v_stage = (done + num_key_tiles - 1) % stages
            for i, j in T.Parallel(half, width):
                acc_o[i, j] *= alpha[i]
            if acc_e is not None:
                for i, j in T.Parallel(half, edge):
                    acc_e[i, j] *= alpha[i]
            T.mbarrier_wait_parity(vready[v_stage], ((done + num_key_tiles - 1) // stages) % 2)
            # These products fix the output fragments' layouts, which pv_d128 and pv_w64 share.
            T.wgmma_gemm(
                p_operand(Ps, pcast, wg), Vs[v_stage, :, :], acc_o, policy=policy, clear_accum=False
            )
            if edges is not None:
                T.wgmma_gemm(
                    p_operand(Ps, pcast, wg),
                    Ve[v_stage, :, :],
                    acc_e,
                    policy=policy,
                    clear_accum=False,
                )
            T.wait_wgmma(0)
            T.mbarrier_arrive(vfree[v_stage])
            if shared_p:
                T.reduce_sum(row_sums, logsum, dim=1)
            if has_sinks:
                sink_scale(scores_max, logsum, Sinks, head, alpha)
            # Every row sees a key: causal needs kv_len >= q_len, non-causal kv_len > 0.
            if row + half <= q_len and kv_len >= (q_len if is_causal else 1):
                if not has_sinks:
                    for i in T.Parallel(half):
                        if has_window:
                            alpha[i] = T.if_then_else(logsum[i] > 0, 1.0 / logsum[i], 0)
                        else:
                            alpha[i] = 1.0 / logsum[i]
                for i, j in T.Parallel(half, width):
                    acc_o[i, j] *= alpha[i]
                if acc_e is not None:
                    for i, j in T.Parallel(half, edge):
                        acc_e[i, j] *= alpha[i]
                # The warpgroup has stored the previous item before Os is reused.
                T.sync_threads(1 + wgs + wg, 128)
                T.copy(acc_o, Os[wg, :, :])
                if edges is not None:
                    T.copy(acc_e, Oe[wg, :, :])
                T.sync_threads(1 + wgs + wg, 128)
                T.copy(Os[wg, :, :], O[q_start + row : q_start + row + half, head, 0:width])
                if edges is not None:
                    T.copy(
                        Oe[wg, :, :],
                        O[q_start + row : q_start + row + half, head, width : width + edge],
                    )
            else:
                # The rows of a partial tile, rows with no visible key as zero.
                for i, j in T.Parallel(half, width):
                    if (row + i < q_len) & (j < dim):
                        if has_sinks:
                            O[q_start + row + i, head, j] = T.cast(acc_o[i, j] * alpha[i], dtype)
                        else:
                            O[q_start + row + i, head, j] = T.if_then_else(
                                logsum[i] > 0,
                                T.cast(acc_o[i, j] / logsum[i], dtype),
                                T.cast(0, dtype),
                            )
                if edges is not None:
                    for i, j in T.Parallel(half, edge):
                        if (row + i < q_len) & (width + j < dim):
                            if has_sinks:
                                O[q_start + row + i, head, width + j] = T.cast(
                                    acc_e[i, j] * alpha[i], dtype
                                )
                            else:
                                O[q_start + row + i, head, width + j] = T.if_then_else(
                                    logsum[i] > 0,
                                    T.cast(acc_e[i, j] / logsum[i], dtype),
                                    T.cast(0, dtype),
                                )
            done += num_key_tiles
            served += 1
            T.mbarrier_wait_parity(q_bar[served % 2], (served // 2) % 2)
            work = item_slot[served % 2, meta_count]

    @T.macro
    def scan(
        wg: int,
        slot,
        Qs,
        Ks,
        Vs,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        acc_s,
        pcast,
        acc_o,
        scores_max,
        scores_max_prev,
        alpha,
        row_sums,
        red,
        logsum,
        done,
        num_key_tiles,
        first_key_tile,
        q_len,
        kv_len,
        causal_offset,
        row,
        first_q,
        last_q,
        qpos,
        anchor=None,
    ):
        """The warpgroup's scan of an item's key tiles, through the last product. Its rows'
        positions run from *first_q* to *last_q*."""
        own_barrier = 1 + wg
        next_barrier = 2 - wg
        full = T.alloc_var("int32", init=0)
        if has_window:
            first_full = T.alloc_var("int32", init=0)
        first_stage = done % stages
        T.sync_threads(own_barrier, turn)
        T.mbarrier_wait_parity(kready[first_stage], (done // stages) % 2)
        T.wgmma_gemm(
            Qs[slot, wg, :, :],
            Ks[first_stage, :, :],
            acc_s,
            transpose_B=True,
            policy=policy,
            clear_accum=True,
        )
        T.named_barrier_arrive(next_barrier, turn)
        T.wait_wgmma(0)
        T.mbarrier_arrive(kfree[first_stage])
        if has_window:
            first_full = 0
            if window_left >= 0:
                first_full = T.min(
                    num_key_tiles,
                    T.max(
                        0,
                        T.ceildiv(T.min(last_q, q_len - 1) + causal_offset - window_left, block_n)
                        - first_key_tile,
                    ),
                )
            full = T.min(num_key_tiles, kv_len // block_n - first_key_tile)
            if is_causal:
                full = T.min(
                    full, T.max(0, (first_q + causal_offset + 1) // block_n - first_key_tile)
                )
            if window_right >= 0:
                full = T.min(
                    full,
                    T.max(
                        0, (first_q + causal_offset + window_right + 1) // block_n - first_key_tile
                    ),
                )
            full = T.max(first_full, full)
            if first_full > 0 or full < 1:
                key0 = first_key_tile * block_n
                for i, j in T.Parallel(half, block_n):
                    visible = key0 + j < kv_len
                    if is_causal:
                        visible = visible & (key0 + j <= position(row, qpos, i) + causal_offset)
                    if window_left >= 0:
                        visible = visible & (
                            key0 + j >= position(row, qpos, i) + causal_offset - window_left
                        )
                    if window_right >= 0:
                        visible = visible & (
                            key0 + j <= position(row, qpos, i) + causal_offset + window_right
                        )
                    acc_s[i, j] = T.if_then_else(visible, acc_s[i, j], -T.infinity(accum))
        else:
            # A split item's part starts its scan past key tile 0.
            if is_causal and first_q + causal_offset < (first_key_tile + 1) * block_n - 1:
                for i, j in T.Parallel(half, block_n):
                    acc_s[i, j] = T.if_then_else(
                        causal_offset + position(row, qpos, i) - first_key_tile * block_n >= j,
                        acc_s[i, j],
                        -T.infinity(accum),
                    )
            elif not is_causal and kv_len < (first_key_tile + 1) * block_n:
                for i, j in T.Parallel(half, block_n):
                    acc_s[i, j] = T.if_then_else(
                        j < kv_len - first_key_tile * block_n, acc_s[i, j], -T.infinity(accum)
                    )
        if use_softcap:
            apply_softcap(acc_s)
        T.reduce_max(acc_s, scores_max, dim=1, clear=False)
        # The store scales rows, so a NaN would survive a zero factor.
        for i in T.Parallel(half):
            scores_max[i] = T.max(scores_max[i], max_floor)
        for i, j in T.Parallel(half, block_n):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        T.reduce_sum(acc_s, row_sums, dim=1, batch=2)
        for i in T.Parallel(half):
            logsum[i] = row_sums[i]
        T.copy(acc_s, pcast)

        # Only tiles intersecting either window boundary need masking.
        if not has_window:
            if is_causal:
                full = T.max(
                    1,
                    T.min(
                        num_key_tiles,
                        T.floordiv(first_q + causal_offset + 1, block_n) - first_key_tile,
                    ),
                )
            else:
                full = T.max(1, T.floordiv(kv_len, block_n) - first_key_tile)
        step = (
            Ks,
            Vs,
            kready,
            kfree,
            vready,
            vfree,
            acc_s,
            pcast,
            acc_o,
            scores_max,
            scores_max_prev,
        )
        descs = None
        if step_wgmma:
            q_desc = T.alloc_var("uint64")
            k_desc0 = T.alloc_var("uint64")
            v_desc0 = T.alloc_var("uint64")
            q_desc = desc_of(Qs, (slot * 2 + wg) * half * dim, 1)
            k_desc0 = desc_of(Ks, 0, 1)
            v_desc0 = desc_of(Vs, 0, 1024)
            descs = (q_desc, k_desc0, v_desc0, None if anchor is None else anchor[0])
        if has_window:
            for k in T.serial(1, T.max(1, first_full)):
                kv_step(
                    Qs[slot, wg, :, :],
                    *step,
                    alpha,
                    row_sums,
                    red,
                    logsum,
                    own_barrier,
                    next_barrier,
                    first_key_tile + k,
                    done + k,
                    row,
                    causal_offset,
                    kv_len,
                    True,
                    qpos,
                    descs=descs,
                )
        start = T.max(1, first_full) if has_window else 1
        # Unmasked tiles run without the mask branch; an idle warpgroup 1 scans only
        # num_key_tiles tiles.
        stop = T.min(num_key_tiles, T.max(1, full))
        for k in T.serial(start, stop):
            kv_step(
                Qs[slot, wg, :, :],
                *step,
                alpha,
                row_sums,
                red,
                logsum,
                own_barrier,
                next_barrier,
                first_key_tile + k,
                done + k,
                row,
                causal_offset,
                kv_len,
                False,
                qpos,
                descs=descs,
            )
        for k in T.serial(stop, num_key_tiles):
            kv_step(
                Qs[slot, wg, :, :],
                *step,
                alpha,
                row_sums,
                red,
                logsum,
                own_barrier,
                next_barrier,
                first_key_tile + k,
                done + k,
                row,
                causal_offset,
                kv_len,
                True,
                qpos,
                descs=descs,
            )
        # Every QK is done, so the producer may reload Q.
        T.mbarrier_arrive(qfree[slot])

        v_stage = (done + num_key_tiles - 1) % stages
        for i, j in T.Parallel(half, dim):
            acc_o[i, j] *= alpha[i]
        T.mbarrier_wait_parity(vready[v_stage], ((done + num_key_tiles - 1) // stages) % 2)
        T.wgmma_gemm(pcast, Vs[v_stage, :, :], acc_o, policy=policy, clear_accum=False)
        T.wait_wgmma(0)
        T.mbarrier_arrive(vfree[v_stage])

    @T.macro
    def finish_part(
        wg: int,
        slot,
        item_slot,
        Part,
        Stat,
        Merge,
        acc_o,
        scores_max,
        logsum,
        own_factor,
        other_factor,
        meta,
        first_q,
        q_len,
    ):
        """Publish partial statistics; the last arrival merges and resets the counter.

        Only warpgroups containing valid query rows participate.
        """
        parts = meta[parts_at]
        group = meta[parts_at + 1]
        own = meta[parts_at + 2]
        base = meta[parts_at + 3]
        if first_q < q_len:
            for i, d in T.Parallel(half, dim):
                Part[base + own * heads_kv, wg * half + i, d] = acc_o[i, d]
            for i in T.Parallel(half):
                Stat[base + own * heads_kv, wg * half + i, 0] = scores_max[i]
                Stat[base + own * heads_kv, wg * half + i, 1] = logsum[i]
            # The barrier orders every thread's stores before the count, which releases them
            # to the part that counts last and acquires the earlier parts' for it.
            T.sync_threads(3 + wg, 128)
            if T.get_thread_binding(0) == 0:
                item_slot[slot, meta_count + 1 + wg] = T.atomic_add(
                    Merge[group * 2 + wg], 1, memory_order="acq_rel", return_prev=True
                )
            T.sync_threads(3 + wg, 128)
            if item_slot[slot, meta_count + 1 + wg] == parts - 1:
                if T.get_thread_binding(0) == 0:
                    Merge[group * 2 + wg] = 0
                for c in T.serial(parts):
                    if c != own:
                        for i in T.Parallel(half):
                            peak = T.max(scores_max[i], Stat[base + c * heads_kv, wg * half + i, 0])
                            own_factor[i] = T.exp2((scores_max[i] - peak) * scale)
                            other_factor[i] = T.exp2(
                                (Stat[base + c * heads_kv, wg * half + i, 0] - peak) * scale
                            )
                            logsum[i] = (
                                logsum[i] * own_factor[i]
                                + Stat[base + c * heads_kv, wg * half + i, 1] * other_factor[i]
                            )
                            scores_max[i] = peak
                        for i, d in T.Parallel(half, dim):
                            acc_o[i, d] = (
                                acc_o[i, d] * own_factor[i]
                                + Part[base + c * heads_kv, wg * half + i, d] * other_factor[i]
                            )

    @T.macro
    def store(
        Os,
        O,
        Sinks,
        acc_o,
        scores_max,
        logsum,
        alpha,
        wg: int,
        head,
        q_start,
        q_len,
        q0,
        row,
        packed,
    ):
        """Normalize and store the warpgroup's rows: positions row .. row + 63 of query head
        *head*, or, packed, position q0 + (64 wg + r) // groups of head r % groups of KV head
        *head*'s group for row r. Rows past the request are not stored."""
        if has_sinks:
            if packed:
                sink_scale_packed(scores_max, logsum, Sinks, head * groups, alpha)
            else:
                sink_scale(scores_max, logsum, Sinks, head, alpha)
        else:
            # A row with no visible key is written as zero.
            for i in T.Parallel(half):
                alpha[i] = T.if_then_else(logsum[i] > 0, 1.0 / logsum[i], 0)
        for i, j in T.Parallel(half, dim):
            acc_o[i, j] *= alpha[i]
        # The warpgroup has stored the previous item before Os is reused.
        T.sync_threads(3 + wg, 128)
        T.copy(acc_o, Os[wg, :, :])
        T.sync_threads(3 + wg, 128)
        # Whole rows of one head: one TMA store.
        whole = row + half <= q_len
        whole = T.if_then_else(packed, False, whole)
        if whole:
            T.copy(Os[wg, :, :], O[q_start + row : q_start + row + half, head, :])
        else:
            # A thread stores 16-byte runs of the rows inside the request.
            lane = T.get_thread_binding(0)
            runs = dim // 8
            for u in T.serial(half * runs // 128):
                tile_row = (u * 128 + lane) // runs
                run = (u * 128 + lane) % runs
                pos = T.if_then_else(packed, q0 + (wg * half + tile_row) // groups, row + tile_row)
                if pos < q_len:
                    out_head = T.if_then_else(packed, head * groups + tile_row % groups, head)
                    for v in T.vectorized(8):
                        O[q_start + pos, out_head, run * 8 + v] = Os[wg, tile_row, run * 8 + v]

    @T.macro
    def consumer_item(
        wg: int,
        Qs,
        Ks,
        Vs,
        Os,
        O,
        item_slot,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        meta,
        Sinks,
        rope_cos,
        rope_sin,
        Part,
        Stat,
        Merge,
        acc_s,
        pcast,
        acc_o,
        scores_max,
        scores_max_prev,
        alpha,
        row_sums,
        red,
        logsum,
        rope_xa,
        rope_xb,
        rope_ca,
        rope_sa,
        done,
        served,
        head,
        q_start,
        q_len,
        kv_len,
        causal_offset,
        q0,
        row,
        num_key_tiles,
        first_key_tile,
        slot,
        packed,
        qpos,
        anchor=None,
    ):
        """Warpgroup *wg*'s work on one claimed item: its scan, then its merge or store.
        *packed* and *qpos* are compile-time for a known item kind."""
        # Request-relative query bounds of this warpgroup.
        first_q = T.if_then_else(packed, q0 + wg * positions_per_wg, row)
        last_q = T.if_then_else(packed, first_q + positions_per_wg - 1, row + half - 1)
        if qpos is not None:
            for i in T.Parallel(half):
                qpos[i] = first_q + T.if_then_else(packed, i // groups, i)
        T.fill(acc_o, 0)
        T.fill(logsum, 0)
        T.fill(alpha, 1.0)
        T.fill(scores_max, -T.infinity(accum))
        if rope_cos is not None:
            # Query token i of a request sits at position kv_len - q_len + i. A
            # warpgroup rotates its own half, which the named-barrier sync before the
            # first WGMMA fences.
            if vector_rope:
                rotate_half_tile(
                    Qs,
                    rope_cos,
                    rope_sin,
                    causal_offset + first_q,
                    slot,
                    wg,
                    rope_xa,
                    rope_xb,
                    rope_ca,
                    rope_sa,
                    packed,
                )
            elif packed:
                rotate_packed_tile(Qs, rope_cos, rope_sin, causal_offset + first_q, slot, wg)
            else:
                rotate_query_tile(Qs, rope_cos, rope_sin, causal_offset + row, slot, wg)
        if (wg == 1) & (served == 0):
            T.named_barrier_arrive(1, turn)  # let warpgroup 0 go first
        # The scan runs unconditionally: under a branch ptxas keeps the WGMMA descriptors
        # out of uniform registers. Warpgroup 1 of a narrow item, which holds no row, scans
        # the first key tile only and passes on the rest.
        idle = (wg == 1) & packed & (q_len * groups <= half)
        scan(
            wg,
            slot,
            Qs,
            Ks,
            Vs,
            qfree,
            kready,
            kfree,
            vready,
            vfree,
            acc_s,
            pcast,
            acc_o,
            scores_max,
            scores_max_prev,
            alpha,
            row_sums,
            red,
            logsum,
            done,
            T.if_then_else(idle, 1, num_key_tiles),
            first_key_tile,
            q_len,
            kv_len,
            causal_offset,
            row,
            first_q,
            last_q,
            qpos,
            anchor=anchor,
        )
        # The product turns of the key tiles it skips, released without computing.
        for k in T.serial(1, T.if_then_else(idle, num_key_tiles, 1)):
            tile_count = done + k
            T.sync_threads(2, turn)
            T.mbarrier_wait_parity(kready[tile_count % stages], (tile_count // stages) % 2)
            T.named_barrier_arrive(1, turn)
            T.mbarrier_arrive(kfree[tile_count % stages])
            T.mbarrier_wait_parity(vready[tile_count % stages], (tile_count // stages) % 2)
            T.mbarrier_arrive(vfree[tile_count % stages])
        out = (
            Os,
            O,
            Sinks,
            acc_o,
            scores_max,
            logsum,
            alpha,
            wg,
            head,
            q_start,
            q_len,
            q0,
            row,
            packed,
        )
        if splits:
            if meta[parts_at] > 1:
                # Only the part that finishes a warpgroup's rows last stores them.
                finish_part(
                    wg,
                    slot,
                    item_slot,
                    Part,
                    Stat,
                    Merge,
                    acc_o,
                    scores_max,
                    logsum,
                    alpha,
                    row_sums,
                    meta,
                    first_q,
                    q_len,
                )
                if (first_q < q_len) & (item_slot[slot, meta_count + 1 + wg] == meta[parts_at] - 1):
                    store(*out)
            else:
                store(*out)
        else:
            store(*out)

    @T.macro
    def packed_consumer(
        wg: int,
        Qs,
        Ks,
        Vs,
        Os,
        O,
        item_slot,
        q_bar,
        qfree,
        kready,
        kfree,
        vready,
        vfree,
        meta,
        Sinks,
        rope_cos=None,
        rope_sin=None,
        Part=None,
        Stat=None,
        Merge=None,
        anchor=None,
    ):
        """Consumer warpgroup *wg*: its 64 rows of each claimed tile."""
        T.set_max_nreg(consumer_regs, 1)
        acc_s = T.alloc_fragment([half, block_n], accum)
        pcast = T.alloc_fragment([half, block_n], dtype)
        acc_o = T.alloc_fragment([half, width], accum)
        scores_max = T.alloc_fragment([half], accum)
        scores_max_prev = T.alloc_fragment([half], accum)
        alpha = T.alloc_fragment([half], accum)
        row_sums = T.alloc_fragment([half], accum)
        red = T.alloc_fragment([half, 8], accum)
        logsum = T.alloc_fragment([half], accum)
        # Query positions repeat across the heads of a packed group.
        qpos = T.alloc_fragment([half], "int32")
        if vector_rope:
            # The thread's runs of channels and their table entries, all loaded at once.
            rope_xa = T.alloc_local([rope_units * rope_vec], dtype)
            rope_xb = T.alloc_local([rope_units * rope_vec], dtype)
            rope_ca = T.alloc_local([rope_units * table_vec], table_dtype)
            rope_sa = T.alloc_local([rope_units * table_vec], table_dtype)
        rope_regs = (rope_xa, rope_xb, rope_ca, rope_sa) if vector_rope else (None,) * 4
        # Finished KV tiles and items: they carry the barrier phases.
        done = T.alloc_var("int32", init=0)
        served = T.alloc_var("int32", init=0)
        work = T.alloc_var("int32", init=0)
        T.mbarrier_wait_parity(q_bar[0], 0)
        work = item_slot[0, meta_count]
        while work >= 0:
            for i in T.unroll(meta_count):
                meta[i] = item_slot[served % 2, i]
            head = meta[0]
            q_start = meta[1]
            q_len = meta[3]
            kv_len = meta[4]
            causal_offset = meta[4] - meta[3]
            q0 = meta[5]
            row = q0 + wg * half
            num_key_tiles = meta[6]
            first_key_tile = meta[first_at]
            slot = served % 2
            packed = meta[packed_at] == 1
            item = (
                wg,
                Qs,
                Ks,
                Vs,
                Os,
                O,
                item_slot,
                qfree,
                kready,
                kfree,
                vready,
                vfree,
                meta,
                Sinks,
                rope_cos,
                rope_sin,
                Part,
                Stat,
                Merge,
                acc_s,
                pcast,
                acc_o,
                scores_max,
                scores_max_prev,
                alpha,
                row_sums,
                red,
                logsum,
                *rope_regs,
                done,
                served,
                head,
                q_start,
                q_len,
                kv_len,
                causal_offset,
                q0,
                row,
                num_key_tiles,
                first_key_tile,
                slot,
            )
            if wide:
                # Each item kind runs its own copy of the item code.
                if packed:
                    consumer_item(*item, True, qpos, anchor=anchor)
                else:
                    consumer_item(*item, False, None, anchor=anchor)
            else:
                consumer_item(*item, packed, qpos, anchor=anchor)
            done += num_key_tiles
            served += 1
            T.mbarrier_wait_parity(q_bar[served % 2], (served // 2) % 2)
            work = item_slot[served % 2, meta_count]

    @T.macro
    def launch(
        Q,
        K,
        V,
        CuQ,
        CuKV,
        O,
        Sched,
        Sinks,
        rope_cos=None,
        rope_sin=None,
        Part=None,
        Stat=None,
        Merge=None,
        chunk=0,
        tail_base=0,
    ):
        """One persistent CTA: the TMA producer warp, then the consumer warpgroups."""
        Qs = T.alloc_shared([2, wgs, half, width], dtype)
        Ks = T.alloc_shared([stages, block_n, width], dtype)
        Vs = T.alloc_shared([stages, block_n, width], dtype)
        Os = T.alloc_shared([wgs, half, width], dtype)
        # A ranked packed program keeps the narrow items' total past the prefix.
        tile_cum = T.alloc_shared([batch + 2 if ordered and packs else batch + 1], "int32")
        order = T.alloc_shared([batch], "int32") if ordered else None
        # The packed program's ranking keys, then each split request's first workspace slot.
        keys = T.alloc_shared([batch], "int32") if ordered and packs else None
        # Past an item's geometry and claim, a split item's two warpgroups read their part count.
        item_slot = T.alloc_shared([2, meta_count + 1 + 2 * int(splits)], "int32")
        shared = (Qs, Ks, Vs, Os)
        edges = None
        if edge:
            edges = (
                T.alloc_shared([2, wgs, half, edge], dtype),
                T.alloc_shared([stages, block_n, edge], dtype),
                T.alloc_shared([stages, block_n, edge], dtype),
                T.alloc_shared([wgs, half, edge], dtype),
            )
            shared = shared + edges
        # Each warpgroup's 64 x block_n probabilities, which its P V reads.
        Ps = T.alloc_shared([wgs, half, block_n], dtype) if shared_p else None
        if shared_p:
            shared = shared + (Ps,)
        # The value-wait anchor is static: the dynamic planner could give it tile_cum's bytes,
        # which the producer still reads. No one reads its stores, so the warpgroups share one
        # slot: two would not fit beside the largest batch's tile_cum.
        anchor = T.alloc_shared([128], accum, scope="shared") if anchored else None
        T.annotate_layout({buf: make_swizzled_layout(buf) for buf in shared})
        q_bar = T.alloc_barrier([32, 32])
        qfree = T.alloc_barrier([consumers, consumers])
        kready = T.alloc_barrier([32] * stages)
        kfree = T.alloc_barrier([consumers] * stages)
        vready = T.alloc_barrier([32] * stages)
        vfree = T.alloc_barrier([consumers] * stages)
        lo = T.alloc_local([1], "int32")
        hi = T.alloc_local([1], "int32")
        q_row = T.alloc_local([1], "int32")
        request = T.alloc_local([1], "int32")
        meta = T.alloc_local([meta_count], "int32")

        tx = T.get_thread_binding(1) * 128 + T.get_thread_binding(0)
        # Only the producer warp reads the tile prefix sum; the ordered one it builds itself.
        if not ordered:
            if packs:
                items_prefix(CuQ, tile_cum)
            else:
                q_tiling.cumsum_offsets(CuQ, tile_cum)
            T.sync_threads()
        if chunks:
            # The call splits keys only if its unsplit items leave SMs idle.
            unsplit = T.alloc_shared([1], "int32")
            if tx == 0:
                unsplit[0] = 0
            T.sync_threads()
            if tx < batch:
                T.atomic_add(unsplit[0], request_items(CuQ[tx + 1] - CuQ[tx]))
            T.sync_threads()
            chunk = T.if_then_else(unsplit[0] < num_ctas, chunk, 0)
        if packs:
            if ordered:
                rank_packed_requests(CuQ, CuKV, tile_cum, order, keys, tx, chunk)
        elif ordered and tx >= consumers and tx < consumers + 32:
            rank_requests(CuQ, CuKV, tile_cum, order, tx - consumers)
        if tx >= consumers:
            T.set_max_nreg(producer_regs, 0)
        if tx >= consumers and tx < consumers + 32:
            total_items = tile_cum[batch] if packs else tile_cum[batch] * heads
            producer(
                Q,
                K,
                V,
                CuQ,
                CuKV,
                Sched,
                Qs,
                Ks,
                Vs,
                item_slot,
                q_bar,
                qfree,
                kready,
                kfree,
                vready,
                vfree,
                total_items,
                tile_cum,
                lo,
                hi,
                request,
                q_row,
                meta,
                tx - consumers,
                order,
                chunk,
                keys,
                tail_base,
                edges,
            )
        args = (
            Qs,
            Ks,
            Vs,
            Os,
            O,
            item_slot,
            q_bar,
            qfree,
            kready,
            kfree,
            vready,
            vfree,
            meta,
            Sinks,
        )
        if rope_cos is not None:
            args = (*args, rope_cos, rope_sin)
        # One consumer body serves every warpgroup: warpgroup wg is threadIdx.y, broadcast
        # from lane 0 so ptxas keeps what derives from it in uniform registers.
        wg = T.shfl_sync(T.get_thread_binding(1), 0)
        if wg < wgs:
            if packs:
                packed_consumer(wg, *args, Part=Part, Stat=Stat, Merge=Merge, anchor=anchor)
            else:
                consumer(wg, *args, edges=edges, Ps=Ps, anchor=anchor)

    if splits:
        part_shape = [T.dynamic("slots"), block_m]
        if fuse_rope:

            @T.prim_func
            def main(
                Q: T.Tensor([total_q, heads, dim], dtype),
                K: T.Tensor([total_kv, heads_kv, dim], dtype),
                V: T.Tensor([total_kv, heads_kv, dim], dtype),
                CuQ: T.Tensor([batch + 1], "int32"),
                CuKV: T.Tensor([batch + 1], "int32"),
                RopeCos: T.Tensor([max_position, rope_half], table_dtype),
                RopeSin: T.Tensor([max_position, rope_half], table_dtype),
                O: T.Tensor([total_q, heads, dim], dtype),
                Sched: T.Tensor([2], "int32"),
                Sinks: T.Tensor([heads], "float32"),
                Part: T.Tensor([*part_shape, dim], accum),
                Stat: T.Tensor([*part_shape, 2], accum),
                Merge: T.Tensor([_merge_counters(batch, heads_kv, tail_n)], "int32"),
                chunk: T.int32,
                tail_base: T.int32,
            ):
                with T.Kernel(num_ctas, threads=[128, wgs + 1]):
                    launch(
                        Q,
                        K,
                        V,
                        CuQ,
                        CuKV,
                        O,
                        Sched,
                        Sinks,
                        RopeCos,
                        RopeSin,
                        Part,
                        Stat,
                        Merge,
                        chunk,
                        tail_base,
                    )

            return main

        @T.prim_func
        def main(
            Q: T.Tensor([total_q, heads, dim], dtype),
            K: T.Tensor([total_kv, heads_kv, dim], dtype),
            V: T.Tensor([total_kv, heads_kv, dim], dtype),
            CuQ: T.Tensor([batch + 1], "int32"),
            CuKV: T.Tensor([batch + 1], "int32"),
            O: T.Tensor([total_q, heads, dim], dtype),
            Sched: T.Tensor([2], "int32"),
            Sinks: T.Tensor([heads], "float32"),
            Part: T.Tensor([*part_shape, dim], accum),
            Stat: T.Tensor([*part_shape, 2], accum),
            Merge: T.Tensor([_merge_counters(batch, heads_kv, tail_n)], "int32"),
            chunk: T.int32,
            tail_base: T.int32,
        ):
            with T.Kernel(num_ctas, threads=[128, wgs + 1]):
                launch(
                    Q,
                    K,
                    V,
                    CuQ,
                    CuKV,
                    O,
                    Sched,
                    Sinks,
                    None,
                    None,
                    Part,
                    Stat,
                    Merge,
                    chunk,
                    tail_base,
                )

        return main

    if fuse_rope:

        @T.prim_func
        def main(
            Q: T.Tensor([total_q, heads, dim], dtype),
            K: T.Tensor([total_kv, heads_kv, dim], dtype),
            V: T.Tensor([total_kv, heads_kv, dim], dtype),
            CuQ: T.Tensor([batch + 1], "int32"),
            CuKV: T.Tensor([batch + 1], "int32"),
            RopeCos: T.Tensor([max_position, rope_half], table_dtype),
            RopeSin: T.Tensor([max_position, rope_half], table_dtype),
            O: T.Tensor([total_q, heads, dim], dtype),
            Sched: T.Tensor([2], "int32"),
            Sinks: T.Tensor([heads], "float32"),
        ):
            with T.Kernel(num_ctas, threads=[128, wgs + 1]):
                launch(Q, K, V, CuQ, CuKV, O, Sched, Sinks, RopeCos, RopeSin)

        return main

    @T.prim_func
    def main(
        Q: T.Tensor([total_q, heads, dim], dtype),
        K: T.Tensor([total_kv, heads_kv, dim], dtype),
        V: T.Tensor([total_kv, heads_kv, dim], dtype),
        CuQ: T.Tensor([batch + 1], "int32"),
        CuKV: T.Tensor([batch + 1], "int32"),
        O: T.Tensor([total_q, heads, dim], dtype),
        Sched: T.Tensor([2], "int32"),
        Sinks: T.Tensor([heads], "float32"),
    ):
        with T.Kernel(num_ctas, threads=[128, wgs + 1]):
            launch(Q, K, V, CuQ, CuKV, O, Sched, Sinks)

    return main


class GQAPrefillVarlenWSFwdKernel(VarlenKernel):
    """SM90 warp-specialized packed prefill for heads of up to 128 channels in 8-channel steps.

    The Q, K, V and O tiles of a 16-bit head take 1792 bytes a channel, so 128 channels fill
    the shared memory of an SM90 block; three consumer warpgroups hold at most 80 channels.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"gqa_varlen_sliding_window"})
    _MAX_DIM: int = 128
    # Query rows a tile of the two-consumer program holds: one m64 WGMMA a warpgroup.
    _BLOCK_M: int = 128
    _BLOCK_N: int = 128
    _STAGES: int = 2
    # Leave room for per-request metadata within SM90's 227 KB shared-memory limit.
    _MAX_BATCH: int = 448
    _PACK: bool = False
    # Up to this many requests a causal, unwindowed call claims in the order a quadratic
    # ranking gives, longest key scans with fewest query tiles first.
    _RANKED_MAX_BATCH: int = 64

    @classmethod
    def refusal(cls, call) -> str | None:
        if call.dtype not in ATTENTION_DTYPES:
            return f"requires float16 or bfloat16, got {call.dtype}"
        if call.dim % 8 or call.dim > cls._MAX_DIM:
            return f"requires a head dim of 8-channel steps up to {cls._MAX_DIM}, got {call.dim}"
        # RoPE rotates channels of one query tile; a head with an edge spans two.
        if call.fuse_rope and _head_parts(call.dim)[1]:
            return f"fuses RoPE only into a head held in one tile, got head dim {call.dim}"
        if call.is_fp8:
            return "does not serve FP8"
        if call.nonpositive_scale_refusal is not None:
            return call.nonpositive_scale_refusal
        if call.empty_kv:
            return "does not serve an empty KV sequence"
        if call.batch > cls._MAX_BATCH:
            return f"serves at most {cls._MAX_BATCH} sequences, got {call.batch}"
        return super().refusal(call)

    def _make_kernel(
        self,
        chunked: bool = False,
        wide: bool = True,
        tail_n: int = 0,
        tail_p: int = 1,
        anchored: bool = False,
    ):
        # Three 64-row consumer warpgroups for a wide call of such a head: a score's exponential
        # takes 64 / W of its two products' tensor time at W channels, so at up to 80 channels
        # one warpgroup's softmax takes as long as the products of one other; the products of a
        # third cover it. A call of short requests keeps two, whose tiles pad it less.
        width, edge = _head_parts(self.dim)
        three = wide and not self._PACK and width == _BOX and edge <= 16
        return _gqa_prefill_varlen_ws_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.dim,
            self.is_causal,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
            self._BLOCK_M // 2 * 3 if three else self._BLOCK_M,
            self._BLOCK_N,
            # At 64 channels four K/V stages fit shared memory; calls of short requests take
            # them: one warpgroup scans a narrow item with no second warpgroup's products
            # hiding its key loads.
            self._STAGES if wide or self.dim > 64 else 4,
            self._RANKED_MAX_BATCH,
            self.build_target.sm_count,
            self.fuse_rope,
            self.max_position,
            self.rotary_dim,
            self.rope_layout,
            self.rope_table_dtype_str,
            self.window_size_left,
            self.window_size_right,
            self.has_sinks,
            self._PACK,
            chunked,
            wide,
            tail_n,
            tail_p,
            anchored,
        )

    def __init__(self, *args, **kwargs) -> None:
        self._counters: dict = {}
        super().__init__(*args, **kwargs)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._require_devices(q=q, k=k, v=v)
        counter = stream_counter(self._counters, q.device)
        out = torch.empty_like(q)
        program = self.program(self._compile, *self._program_facts(q, k))
        if self.key_rope is None:
            program(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_kv,
                out,
                counter,
                sinks if self.has_sinks else self._unused_sinks,
                *self._split_args(q, k),
            )
            return out
        k_rot = self.key_rope(k, cu_seqlens_kv, rope_cos, rope_sin)
        program(
            q,
            k_rot,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            rope_cos,
            rope_sin,
            out,
            counter,
            sinks if self.has_sinks else self._unused_sinks,
            *self._split_args(q, k),
        )
        return out

    def _split_args(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        """Optional split-key workspace arguments."""
        return ()

    def _program_facts(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        """What selects among this geometry's programs on a call: chunking, width, and the
        value-wait anchor.

        A call is wide when its mean request holds two 128-row tiles a KV head or more: its
        work is mostly wide items that every consumer warpgroup scans. Its key steps wait on
        the value product after the softmax, held there by the value-wait anchor, when it is a
        wide call of 128-channel steps whose keys outnumber its queries, unwindowed and without
        fused rope.
        """
        wide = q.shape[0] * (self.heads // self.heads_kv) >= 2 * self._BLOCK_M * self.batch
        anchored = (
            self.dim == 128
            and self._BLOCK_N == 128
            and wide
            and k.shape[0] > q.shape[0]
            and self.window_size_left < 0
            and self.window_size_right < 0
            and not self.fuse_rope
        )
        return (False, wide, anchored)

    def _compile(self, cfg: dict, chunked: bool = False, wide: bool = True, anchored: bool = False):
        """Return the persistent program for this geometry."""
        if not chunked and wide and not anchored:
            return self.kernel
        return self._make_kernel(chunked=chunked, wide=wide, anchored=anchored)


class GQAVarlenPackedWSFwdKernel(GQAPrefillVarlenWSFwdKernel):
    """The warp-specialized program for packings of short requests: a request that needs
    fewer packed tiles than one-head tiles fills each tile with its KV head's group, position
    by position, and reads its keys once a KV head rather than once a query head.

    It serves every call whose group divides a warpgroup's 64 rows and whose head is held in
    one unpadded tile; a request that does not pack runs one-head tiles, so whether requests
    are short need not be known on the host. Other groups and head dims keep the one-head
    program.
    """

    preferred_over = frozenset({"gqa_varlen_ws", "gqa_varlen_sliding_window"})
    _PACK = True
    # A split tail item scans its keys in this many parts; the last arrival merges their partials.
    _TAIL_PARTS: int = 2
    # The packed program ranks with one thread a request, over keys it reads once.
    _RANKED_MAX_BATCH: int = 128

    @classmethod
    def refusal(cls, call) -> str | None:
        if not call.whole_head_groups:
            return "requires heads to be a multiple of heads_kv"
        group = call.heads // call.heads_kv
        if group == 1 or 64 % group != 0:
            return "requires a query group that divides a warpgroup's 64 rows"
        # A packed tile holds a head in one tile: its loads and stores take no edge or padding.
        if _head_parts(call.dim) != (call.dim, 0):
            return f"packs only a head held in one unpadded tile, got head dim {call.dim}"
        return super().refusal(call)

    @property
    def _splits(self) -> bool:
        """Whether the program may split items: causal, unwindowed calls the ranking serves."""
        return (
            self.is_causal
            and self.window_size_left < 0
            and self.window_size_right < 0
            # Ranked calls only: the parts follow the ranking's order of key scans.
            and self.batch <= self._RANKED_MAX_BATCH
        )

    @property
    def _tail_n(self) -> int:
        """How many of a call's last wide claims may split: half the SMs."""
        return self.build_target.sm_count // 2

    def _make_kernel(self, chunked: bool = False, wide: bool = True, anchored: bool = False):
        return super()._make_kernel(chunked, wide, self._tail_n, self._TAIL_PARTS, anchored)

    def _program_facts(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        """Whether the call may split requests by chunk of keys, whether it is wide, and whether
        it takes the value-wait anchor. A tile holds at most ``_BLOCK_M`` query rows, so a call
        has at least ``q.shape[0] * heads / _BLOCK_M`` unsplit items, and it splits only when
        they number fewer than the SMs."""
        sms = self.build_target.sm_count
        _, wide, anchored = super()._program_facts(q, k)
        return (self._splits and q.shape[0] * self.heads < self._BLOCK_M * sms, wide, anchored)

    def _split_args(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        """Allocate partial statistics and stream-local merge counters.

        Splitting requires fewer unsplit items than SMs, bounding split requests by
        SMs // heads_kv. Chunk sizing targets two items per SM; workspace includes
        per-request rounding. Each (request, KV head, warpgroup) counter resets on
        its last arrival.
        """
        if not self._splits:
            return ()
        sms = self.build_target.sm_count
        key_tiles = -(-k.shape[0] // self._BLOCK_N)
        chunk = max(8, -(-key_tiles * self.heads_kv // (2 * sms)))
        # A request of t key tiles splits into ceil(t / chunk) parts, and its tiles count at
        # most one more than its keys fill.
        split = min(self.batch, sms // self.heads_kv)
        slots = self.heads_kv * ((key_tiles + split) // chunk + split)
        # The tail split's slots follow: _TAIL_PARTS a tail item, heads_kv-strided per item block.
        tail_n = self._tail_n
        tail_base = slots
        slots += -(-tail_n // self.heads_kv) * self._TAIL_PARTS * self.heads_kv
        part = torch.empty(slots, self._BLOCK_M, self.dim, dtype=torch.float32, device=q.device)
        stat = torch.empty(slots, self._BLOCK_M, 2, dtype=torch.float32, device=q.device)
        merge = stream_counter(
            self._merges, q.device, _merge_counters(self.batch, self.heads_kv, tail_n)
        )
        return part, stat, merge, chunk, tail_base

    def __init__(self, *args, **kwargs) -> None:
        self._merges: dict = {}
        super().__init__(*args, **kwargs)
