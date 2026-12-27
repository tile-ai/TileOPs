"""The FA3 FP8 attention tile of one compute warpgroup: 64 query rows, 224 keys, a 128-wide head.

The products run as raw WGMMAs and the steps around them read the accumulators register by
register, so a kernel annotates the fragments with the arrangement the PTX produces. Each
fragment function states one of them for the warpgroup whose first thread is
``thread_offset``. The value tile is transposed in shared memory into the K-major operand of
the P V product, with its keys and channels permuted: the probabilities are packed in the
matching key order, and the output store undoes the channel order.
"""

import tilelang
import tilelang.language as T
from tilelang import tvm

__all__ = [
    "fa3_acc_fragment",
    "fa3_pack_p",
    "fa3_pv",
    "fa3_qk",
    "fa3_qk_acc_column",
    "fa3_qk_row_fragment",
    "fa3_row_max",
    "fa3_transpose_v",
    "make_fa3_row_sum",
    "make_fa3_stage_output",
]

# The register maps here are fixed to a 224-key, 128-channel tile; the fa3_* functions take no other.


def fa3_acc_fragment(cols: int, thread_offset: int) -> tilelang.layout.Fragment:
    """The WGMMA accumulator's arrangement for a 64 x *cols* f32 tile.

    The score accumulator (``cols == block_n``) and the value accumulator
    (``cols == dim``) come out of the same PTX shape, so one arrangement states both.
    """
    if cols % 8:
        raise ValueError("an FA3 accumulator fragment annotation requires cols % 8 == 0.")
    col_phase = cols // 8

    def forward_fn(i, j):
        rv = j // 4
        thread = thread_offset + (i // 16) * 32 + (i % 8) * 4 + (j % 4)
        index = (rv % col_phase) * 4 + ((i % 16) // 8) * 2 + rv // col_phase
        return thread, index

    return tilelang.layout.Fragment([64, cols], forward_fn=forward_fn)


def _acc_index(cols: int, thread, reg: int) -> tuple:
    """The (row, column) of :func:`fa3_acc_fragment` that warpgroup thread *thread* holds in
    register *reg*: the PTX register ``4 g + 2 h + x`` of column group g, row half h and pair
    element x."""
    lane = thread % 32
    row = thread // 32 * 16 + reg % 4 // 2 * 8 + lane // 4
    return row, lane % 4 + 4 * (reg // 4 + cols // 8 * (reg % 2))


def fa3_qk_acc_column(j: int) -> int:
    """The key column fragment index *j* of :func:`fa3_acc_fragment` holds.

    The fragment orders a row's registers lane first, then 8-column group, then pair,
    which a row reduction does not see; a column-dependent mask does. The WGMMA
    accumulator puts lane ``j % 4`` of group ``(j // 4) % 28`` on columns
    ``8 * group + 2 * lane``, and the pair ``j // 112`` on the next one.
    """
    return 8 * ((j // 4) % 28) + 2 * (j % 4) + j // 112


def fa3_qk_row_fragment(thread_offset: int) -> tilelang.layout.Fragment:
    """The arrangement of one value per row of the score tile, replicated across the quad."""

    def forward_fn(i, rep):
        thread = thread_offset + (i // 16) * 32 + (i % 8) * 4 + rep
        index = (i % 16) // 8
        return thread, index

    return tilelang.layout.Fragment([64], forward_fn=forward_fn, replicate=4)


@T.macro
def fa3_qk(q_tile, k_tile, acc_s):
    """Issue acc_s = Q K^T as one WGMMA group; Q [64, 128] and K [224, 128] are K-major tiles
    under the 128-byte swizzle."""
    with T.sblock("fa3_qk"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        block_n, dim = int(acc_s.shape[1]), 128
        desc_q = T.alloc_wgmma_desc()
        desc_k = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(desc_q, q_tile, 1, 1, 64)
        T.initialize_wgmma_descriptor(desc_k, k_tile, 1, 1, 64)
        T.warpgroup_fence_operand(acc_s, num_regs=block_n // 2)
        T.warpgroup_arrive()
        for ki in T.unroll(dim // 32):
            T.ptx_wgmma_ss(
                "float32",
                f"m64n{block_n}k32",
                True,
                True,
                "e4m3",
                "e4m3",
                "fp32",
                desc_q.data,
                ki * 2,
                desc_k.data,
                ki * 2,
                acc_s.data,
                0,
                T.Select(ki > 0, 1, 0),
                1,
                1,
            )
        T.warpgroup_commit_batch()


@T.macro
def fa3_pv(p_regs, v_tile, acc_o):
    """Issue acc_o += P V as one WGMMA group: P in the registers :func:`fa3_pack_p` fills,
    V the operand :func:`fa3_transpose_v` writes. The caller keeps P live until the group
    completes."""
    with T.sblock("fa3_pv"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        block_n, dim = int(p_regs.shape[0]) * 2, int(acc_o.shape[1])
        desc_v = T.alloc_wgmma_desc()
        # 8 channel rows of 32 keys are one 32-byte swizzle atom; channel blocks sit 256
        # bytes apart and 32-key steps 16 blocks apart.
        T.initialize_wgmma_descriptor(desc_v, v_tile, 3, 1, 16)
        T.warpgroup_arrive()
        for ki in T.unroll(block_n // 32):
            T.ptx_wgmma_rs(
                "float32",
                f"m64n{dim}k32",
                True,
                "e4m3",
                "e4m3",
                "fp32",
                p_regs.data,
                ki * 16,
                desc_v.data,
                ki * dim * 32 // 16,
                acc_o.data,
                0,
                1,
                1,
                1,
            )
        T.warpgroup_commit_batch()


@T.macro
def fa3_pack_p(acc_s, p_regs, scale: float = 1.0):
    """Pack the probabilities in acc_s (optionally scaled by *scale*) into p_regs [112] FP8,
    the A registers of :func:`fa3_pv`: of each 8 accumulator registers, bytes 0-7 take
    registers 0, 1, 4, 5, 2, 3, 6, 7, the key order of the transposed value tile."""
    thread = T.get_thread_binding() % 128
    block_n = int(acc_s.shape[1])
    pair = T.alloc_local([2], "float32")
    for q in T.unroll(block_n // 16):
        for e in T.unroll(2):
            for h in T.unroll(2):
                for v in T.unroll(2):
                    row, col = _acc_index(block_n, thread, q * 8 + e * 2 + h * 4 + v)
                    if scale != 1.0:
                        pair[v] = acc_s[row, col] * T.cast(scale, "float32")
                    else:
                        pair[v] = acc_s[row, col]
                for v in T.vectorized(2):
                    p_regs[q * 8 + e * 4 + h * 2 + v] = T.cast(pair[v], "float8_e4m3fn")


def make_fa3_row_sum(chains: int = 1):
    """Build ``fa3_row_sum(acc_s, row_sum)``: each thread's partial row sums of the score tile,
    in *chains* (1 or 4) independent chains of adds."""

    @T.macro
    def fa3_row_sum(acc_s, row_sum):
        thread = T.get_thread_binding() % 128
        block_n = int(acc_s.shape[1])
        sums = T.alloc_local([chains], "float32")
        rows = T.alloc_local([2], "float32")
        for h in T.unroll(2):
            for k in T.unroll(chains):
                sums[k] = 0.0
            for rv in T.unroll(block_n // 4):
                row, col = _acc_index(block_n, thread, rv % 28 * 4 + h * 2 + rv // 28)
                sums[rv % chains] += acc_s[row, col]
            if chains == 4:
                for k in T.unroll(2):
                    sums[k] += sums[k + 2]
                sums[0] += sums[1]
            rows[h] = sums[0]
        for i in T.Parallel(64):
            row_sum[i] = T.if_then_else(i % 16 < 8, rows[0], rows[1])

    return fa3_row_sum


@T.macro
def fa3_row_max(acc_s, row_max):
    """Row maxima of the score tile into row_max, reduced across the quad. A thread's 56
    scores of a row run as eight independent chains."""
    thread = T.get_thread_binding() % 128
    block_n = int(acc_s.shape[1])
    part = T.alloc_local([8], "float32")
    rows = T.alloc_local([2], "float32")
    for h in T.unroll(2):
        for rv in T.unroll(block_n // 4):
            row, col = _acc_index(block_n, thread, rv % 28 * 4 + h * 2 + rv // 28)
            if rv < 8:
                part[rv] = acc_s[row, col]
            else:
                part[rv % 8] = T.max(part[rv % 8], acc_s[row, col])
        for k in T.unroll(4):
            part[k] = T.max(part[k], part[k + 4])
        for k in T.unroll(2):
            part[k] = T.max(part[k], part[k + 2])
        part[0] = T.max(part[0], part[1])
        part[0] = T.max(part[0], T.shfl_xor(part[0], 1))
        part[0] = T.max(part[0], T.shfl_xor(part[0], 2))
        rows[h] = part[0]
    for i in T.Parallel(64):
        row_max[i] = T.if_then_else(i % 16 < 8, rows[0], rows[1])


@T.macro
def fa3_transpose_v(src, src_at, dst, dst_at, in_place: bool):
    """Turn the TMA-loaded value tile at ``src[src_at]`` (224 key rows of 128 channels, under
    the 128-byte swizzle) into the K-major operand of :func:`fa3_pv` at ``dst[dst_at]``.

    Run by the 128 threads of one warpgroup. With *in_place* the two tiles alias, and the
    threads sync on named barrier 15 between each read and the write that overwrites it.
    """
    block_n, dim = 224, 128
    thread = T.get_thread_binding() % 128
    warp = thread // 32
    lane = thread % 32
    regs = T.alloc_local([8], "uint32")
    # A lane names key row lane + 32 i of both tiles' channel blocks 64 j onward, 16
    # channels a matrix, and stores its 8 channel rows of 16 keys; i and j add constants.
    src_base = T.alloc_local([2], "int32")
    for j in T.unroll(2):
        src_base[j] = src_at + lane * dim + ((warp + 4 * j) ^ (lane % 8)) * 16
    dst_base = T.alloc_var(
        "int32",
        init=dst_at
        + (lane // 8 % 2 + warp * 2) * 256
        + lane % 8 * 32
        + ((lane // 16) ^ (lane % 8 // 4)) * 16,
    )
    for i in T.unroll(block_n // 32):
        for j in T.unroll(2):
            T.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ptx_ldmatrix"),
                1,
                4,
                src.access_ptr("r", offset=src_base[j] + i * 32 * dim, extent=16),
                T.access_ptr(regs[j * 4], "w", extent=4),
            )
        if in_place:
            T.sync_threads(15, 128)
        # A register holds 2 keys of 2 channels; regroup a pair into 4 keys of one channel.
        for r in T.unroll(4):
            even = T.alloc_var("uint32", init=regs[r * 2])
            odd = T.alloc_var("uint32", init=regs[r * 2 + 1])
            regs[r * 2] = T.call_extern("uint32", "tileops::prmt", even, odd, 0x6420)
            regs[r * 2 + 1] = T.call_extern("uint32", "tileops::prmt", even, odd, 0x7531)
        for j in T.unroll(2):
            T.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ptx_stmatrix"),
                0,
                4,
                dst.access_ptr("w", offset=dst_base + i * 4096 + j * 2048, extent=16),
                regs[j * 4],
                regs[j * 4 + 1],
                regs[j * 4 + 2],
                regs[j * 4 + 3],
            )
        if in_place:
            T.sync_threads(15, 128)
    # The operand is read by WGMMA, through the async proxy.
    T.fence_proxy_async()


def make_fa3_stage_output(out_dtype: str):
    """Build ``fa3_stage_output(acc_o, logsum, scale, o_shared)``: write ``acc_o * scale / logsum``
    in channel order to the flat o_shared [64 * 128] in *out_dtype*: the 64 x 128 tile as two
    64-column halves under the 128-byte swizzle, the box a 128-byte-swizzled tensor map reads."""

    @T.macro
    def fa3_stage_output(acc_o, logsum, scale, o_shared):
        thread = T.get_thread_binding() % 128
        lane = thread % 32
        dim = int(acc_o.shape[1])
        out = T.alloc_local([dim // 2], out_dtype)
        for g in T.unroll(dim // 16):
            for p in T.unroll(8):
                # Registers 1, 4 and 3, 6 of each 8 trade places: bits 0 and 2 swap.
                src_reg = p & 2 | (p & 1) << 2 | p >> 2
                row, col = _acc_index(dim, thread, g * 8 + src_reg)
                out[g * 8 + p] = T.cast(acc_o[row, col] * scale / logsum[row], out_dtype)
        # Lanes 0 and 3 of a quad keep a word pair's order and lanes 1 and 2 swap it; lane q
        # takes the first word from lane (0, 2, 3, 1)[q] of its quad and the second from the
        # lane opposite that one.
        words = T.view(out, (dim // 4,), "uint32")
        quad = lane % 4
        keep = (quad == 0) | (quad == 3)
        src_lane = (0x1320 >> (quad * 4)) & 3
        for i in T.unroll(dim // 16):
            for h in T.unroll(2):
                upper = T.alloc_var("uint32")
                lower = T.alloc_var("uint32")
                upper = T.shfl_sync(
                    T.if_then_else(keep, words[i * 4 + h], words[i * 4 + h + 2]), src_lane, 4
                )
                lower = T.shfl_sync(
                    T.if_then_else(keep, words[i * 4 + h + 2], words[i * 4 + h]), src_lane ^ 2, 4
                )
                words[i * 4 + h] = T.if_then_else(keep, upper, lower)
                words[i * 4 + h + 2] = T.if_then_else(keep, lower, upper)
        # One stmatrix a 16 x 16 block: rows 16 w onward, columns 16 i onward.
        for i in T.unroll(dim // 16):
            T.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ptx_stmatrix"),
                0,
                4,
                o_shared.access_ptr(
                    "w",
                    offset=i // 4 * 4096
                    + (thread // 32 * 16 + lane % 16) * 64
                    + ((i % 4 * 2 + lane // 16) ^ (lane % 8)) * 8,
                    extent=8,
                ),
                words[i * 4],
                words[i * 4 + 1],
                words[i * 4 + 2],
                words[i * 4 + 3],
            )

    return fa3_stage_output
