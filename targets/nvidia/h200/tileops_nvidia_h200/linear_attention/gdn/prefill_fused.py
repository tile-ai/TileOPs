"""Gated DeltaNet (GDN) prefill in one kernel: the chunk inverse, the state walk and the output."""

import tilelang
import tilelang.language as T
import torch
from tilelang import tvm

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    LOG2E,
    NAMED_BARRIERS,
    SETMAXNREG_GRANULARITY,
    SM90_REGISTERS,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.kernel_base import Kernel
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.gemm.wgmma import (
    registers,
    store_trans_64,
    wgmma_64xn_k64_rs,
)
from tileops_nvidia_h200.grouped_tiling import GroupTiling
from tileops_nvidia_h200.linear_attention.prefill_common import (
    L2NORM_EPS,
    locate_chunk,
    softplus,
    step_size,
    token_tensor,
)
from tileops_nvidia_h200.state_pool import state_pool_type, state_row

__all__ = [
    "FUSED_PREFILL_DIM",
    "chunk_products_program",
    "fused_gdr_prefill",
    "fused_gdr_prefill_program",
]

# Key and value width the kernel is written for: the 128-byte swizzle holds 64 of the 128
# columns an atom, and two state warp groups hold 64 value rows each.
FUSED_PREFILL_DIM = 128


def _swizzled(row, group, row8):
    """Element offset of 16-bit element group *group* (eight elements) of row *row* in a 64-wide
    tile in the 128-byte swizzle, *row8* the row's low three bits."""
    return row * 64 + (group ^ row8) * 8


class _ProductTile:
    """The tiles of a chunk's products record, which :func:`chunk_products_program` writes and
    the walk copies in: T, which forms Vn from X, and P, which forms O from Vn; ``COUNT`` of
    them."""

    INVERSE, SCORES, COUNT = range(3)


class _FactorRow:
    """The rows of a chunk's token-factor record, which :func:`chunk_products_program` writes
    and the walk copies in, one value a token: e^gc times the key's reciprocal norm, e^gc times
    the query's, e^(gl - gc) times the key's (each norm 1 unless Q and K are normalized in
    kernel) and e^gl; ``COUNT`` of them."""

    EG, EGQ, GREV, GLAST, COUNT = range(5)


@T.macro
def _mma16(c, c_offset, a, a_offset, b):
    """c[c_offset:] (16 x 16, float32) += a b: *a* a float16 A operand from *a_offset*, *b* the
    four registers of a B operand."""
    for n in T.unroll(2):
        T.ptx_mma(
            "float32",
            "m16n8k16",
            "row",
            "col",
            "fp16",
            "fp16",
            "fp32",
            a.data,
            a_offset,
            b.data,
            n * 2,
            c.data,
            c_offset + n * 4,
            False,
        )


@T.macro
def _pack16(acc, acc_offset, a, a_offset):
    """Eight accumulator floats from *acc_offset* into the float16 A operand at *a_offset*."""
    for i in T.unroll(4):
        for e in T.vectorized(2):
            a[a_offset + i * 2 + e] = T.cast(acc[acc_offset + i * 2 + e], "float16")


@T.macro
def _as_b16(a, a_offset, b):
    """The B operand *b* of a 16 x 16 block held as the A operand at *a_offset*: its 8 x 8 tiles
    transposed."""
    words = T.view(a, (int(a.shape[0]) // 2,), "uint32")
    for i in T.unroll(4):
        b[i] = T.call_extern("uint32", "tileops::gdn_transpose8", words[a_offset // 2 + i])


@T.macro
def _negate16(a, a_offset, z):
    """The float16 A operand at *a_offset* negated into *z*."""
    for i in T.unroll(4):
        for e in T.vectorized(2):
            z[i * 2 + e] = -a[a_offset + i * 2 + e]


@T.macro
def _block_mma(c, c_offset, a, a_offset, tile, rb, cb, lane):
    """c[c_offset:] (16 x 16) += a times block (rb, cb) of a 64 x 64 float16 tile in the 128-byte
    swizzle, read transposed into the B operand."""
    b = T.alloc_local((4,), "uint32")
    lane_group = lane // 8
    T.ptx_ldmatrix(
        True,
        4,
        T.access_ptr(
            tile[
                _swizzled(
                    rb * 16 + lane_group % 2 * 8 + lane % 8, cb * 2 + lane_group // 2, lane % 8
                )
            ],
            "r",
            extent=8,
        ),
        T.access_ptr(b[0], "w", extent=4),
    )
    _mma16(c, c_offset, a, a_offset, b)


@T.macro
def _store_block(tile, rb, cb, a, a_offset, lane):
    """The 16 x 16 block held as the float16 A operand at *a_offset* to block (rb, cb) of a
    64 x 64 tile in the 128-byte swizzle."""
    lane_group = lane // 8
    pack = tvm.ir.Op.get("tl.pack_b16")
    T.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.ptx_stmatrix"),
        0,
        4,
        T.access_ptr(
            tile[
                _swizzled(
                    rb * 16 + lane_group % 2 * 8 + lane % 8, cb * 2 + lane_group // 2, lane % 8
                )
            ],
            "w",
            extent=8,
        ),
        *[
            T.call_intrin("uint32", pack, a[a_offset + i * 2], a[a_offset + i * 2 + 1])
            for i in range(4)
        ],
    )


@T.macro
def _chunk_inverse(l, beta, row, nb, xb, out, stage, t, barrier, dtype):
    """T = (I + L)^-1 diag(beta) into stage *stage* of *out*, for L strictly lower in the 64 x 64
    accumulator *l*, each warp forming its own 16 rows after one exchange through the float16
    tiles *nb* and *xb*; ``beta[row]`` holds the step sizes.

    With Ld the 16 x 16 diagonal blocks of L, Lo the rest, Xd = (I + Ld)^-1 and N = Xd Lo:
    I + L = (I + Ld)(I + N), N is strictly block lower so N^4 = 0, and T = (I - N + N^2 - N^3)
    Xd. Xd is block diagonal, so warp w forms Xd_w and its own row blocks N_wj = Xd_w Lo_wj
    alone. Block (w, j) of T then needs only N_10, N_20, N_21 and Xd_0 to Xd_2 from the other
    warps:

        T_ww = Xd_w;  T_10 = -N_10 Xd_0;
        T_20 = (N_21 N_10 - N_20) Xd_0;  T_21 = -N_21 Xd_1;
        T_30 = ((N_31 - N_32 N_21) N_10 + N_32 N_20 - N_30) Xd_0;
        T_31 = (N_32 N_21 - N_31) Xd_1;  T_32 = -N_32 Xd_2,

    every Xd_j taken as Xd_j diag(beta_j). Every product takes float16 operands and
    accumulates in float32. Block (w, b) of a 64 x 64 accumulator is registers 8 b to 8 b + 7
    of warp w: the eight floats a 16 x 16 mma.sync accumulator holds.
    """
    warp = t // 32
    lane = t % 32
    # Warp w's diagonal block, registers 8 w to 8 w + 7.
    d = T.alloc_local((8,), "float32")
    for i in T.unroll(8):
        d[i] = l[24 + i]
    for w in T.unroll(3):
        for i in T.unroll(8):
            d[i] = T.Select(warp == w, l[w * 8 + i], d[i])
    # Lo_wj for j < w as B operands, each eight-column half's two 8 x 8 tiles transposed, so the
    # accumulator is dead during the diagonal inverse.
    lb = T.alloc_local((12,), "uint32")
    lo = T.alloc_local((4,), "float16")
    for j in T.unroll(3):
        if j < warp:
            for h in T.unroll(2):
                for e in T.vectorized(4):
                    lo[e] = T.cast(l[(j * 2 + h) * 4 + e], "float16")
                words = T.view(lo, (2,), "uint32")
                lb[j * 4 + h * 2] = T.call_extern("uint32", "tileops::gdn_transpose8", words[0])
                lb[j * 4 + h * 2 + 1] = T.call_extern("uint32", "tileops::gdn_transpose8", words[1])
    # Xd = (I + D)^-1 for the diagonal block D, exact since D^16 = 0:
    # Xd = (I - D + D^2 - D^3)(I + D^4)(I + D^8), D^3 and D^4 both from D^2.
    x = T.alloc_local((8,), "float32")
    ad = T.alloc_local((8,), "float16")
    a2 = T.alloc_local((8,), "float16")
    a4 = T.alloc_local((8,), "float16")
    a8 = T.alloc_local((8,), "float16")
    ax = T.alloc_local((8,), "float16")
    bd = T.alloc_local((4,), "uint32")
    b2 = T.alloc_local((4,), "uint32")
    b4 = T.alloc_local((4,), "uint32")
    b8 = T.alloc_local((4,), "uint32")
    p = T.alloc_local((8,), "float32")
    q = T.alloc_local((8,), "float32")
    _pack16(d, 0, ad, 0)
    _as_b16(ad, 0, bd)
    for i in T.unroll(8):
        p[i] = 0.0
        q[i] = 0.0
    _mma16(p, 0, ad, 0, bd)  # D^2
    _pack16(p, 0, a2, 0)
    _as_b16(a2, 0, b2)
    _mma16(q, 0, a2, 0, bd)  # D^3
    for i in T.unroll(8):
        r = lane // 4 + i // 2 % 2 * 8
        c = lane % 4 * 2 + i % 2 + i // 4 * 8
        x[i] = p[i] - d[i] - q[i] + T.if_then_else(r == c, 1.0, 0.0)
        p[i] = 0.0
    _mma16(p, 0, a2, 0, b2)  # D^4
    _pack16(p, 0, a4, 0)
    _as_b16(a4, 0, b4)
    for i in T.unroll(8):
        p[i] = 0.0
    _mma16(p, 0, a4, 0, b4)  # D^8
    _pack16(p, 0, a8, 0)
    _as_b16(a8, 0, b8)
    _pack16(x, 0, ax, 0)
    _mma16(x, 0, ax, 0, b4)
    _pack16(x, 0, ax, 0)
    _mma16(x, 0, ax, 0, b8)
    ax = T.alloc_local((8,), "float16")
    _pack16(x, 0, ax, 0)
    axs = T.alloc_local((8,), "float16")
    for i2 in T.unroll(4):
        for e in T.vectorized(2):
            axs[i2 * 2 + e] = T.cast(
                x[i2 * 2 + e] * beta[row, warp * 16 + lane % 4 * 2 + e + i2 // 2 * 8], "float16"
            )

    # N_wj = Xd_w Lo_wj for j < w.
    n = T.alloc_local((24,), "float32")
    an = T.alloc_local((24,), "float16")
    for j in T.unroll(3):
        for i in T.unroll(8):
            n[j * 8 + i] = 0.0
        if j < warp:
            for h in T.unroll(2):
                T.ptx_mma(
                    "float32",
                    "m16n8k16",
                    "row",
                    "col",
                    "fp16",
                    "fp16",
                    "fp32",
                    ax.data,
                    0,
                    lb.data,
                    j * 4 + h * 2,
                    n.data,
                    j * 8 + h * 4,
                    False,
                )
        _pack16(n, j * 8, an, j * 8)
    if warp < 3:
        _store_block(xb, warp, warp, axs, 0, lane)
        for j in T.unroll(2):
            if j < warp:
                _store_block(nb, warp, j, an, j * 8, lane)
    T.sync_threads(barrier, WARPGROUP_THREADS)

    # Row block w of T, block j in registers 8 j to 8 j + 7.
    tt = T.alloc_local((32,), "float32")
    for i in T.unroll(32):
        tt[i] = 0.0
    az = T.alloc_local((8,), "float16")
    az0 = T.alloc_local((8,), "float16")
    z = T.alloc_local((8,), "float32")
    m = T.alloc_local((8,), "float32")
    if warp == 1:
        _negate16(an, 0, az)
        _block_mma(tt, 0, az, 0, xb, 0, 0, lane)
    elif warp == 2:
        for i in T.unroll(8):
            z[i] = -n[i]
        _block_mma(z, 0, an, 8, nb, 1, 0, lane)
        _pack16(z, 0, az, 0)
        _block_mma(tt, 0, az, 0, xb, 0, 0, lane)
        _negate16(an, 8, az)
        _block_mma(tt, 8, az, 0, xb, 1, 1, lane)
    elif warp == 3:
        # z = N_31 - N_32 N_21, then z = z N_10 + N_32 N_20 - N_30.
        for i in T.unroll(8):
            m[i] = 0.0
        _block_mma(m, 0, an, 16, nb, 2, 1, lane)
        for i in T.unroll(8):
            z[i] = n[8 + i] - m[i]
        _pack16(z, 0, az, 0)
        for i in T.unroll(8):
            z[i] = -n[i]
        _block_mma(z, 0, az, 0, nb, 1, 0, lane)
        _block_mma(z, 0, an, 16, nb, 2, 0, lane)
        _pack16(z, 0, az0, 0)
        _block_mma(tt, 0, az0, 0, xb, 0, 0, lane)
        _negate16(az, 0, az)
        _block_mma(tt, 8, az, 0, xb, 1, 1, lane)
        _negate16(an, 16, az)
        _block_mma(tt, 16, az, 0, xb, 2, 2, lane)
    # Every warp has read the exchange tiles before any warp writes the next chunk's.
    T.sync_threads(barrier, WARPGROUP_THREADS)
    # T_ww = Xd_w, placed with fixed indices so tt stays in registers.
    for w in T.unroll(4):
        for i in T.unroll(8):
            tt[w * 8 + i] = T.Select(warp == w, T.cast(axs[i], "float32"), tt[w * 8 + i])
    # Row block w of T to the 64 x 64 tile in the 128-byte swizzle.
    tile = T.make_tensor_from_addr(
        T.access_ptr(out[stage, 0, 0], "w"),
        (WGMMA_ROWS * WGMMA_ROWS,),
        out[stage, 0, 0].buffer.dtype,
        storage_scope="shared.dyn",
    )
    acc16 = T.alloc_local((32,), dtype)
    for r2 in T.unroll(16):
        for e in T.vectorized(2):
            acc16[r2 * 2 + e] = T.cast(tt[r2 * 2 + e], dtype)
    words = T.view(acc16, (16,), "uint32")
    for j in T.unroll(8):
        T.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ptx_stmatrix"),
            0,
            2,
            T.access_ptr(
                tile[_swizzled(t // 32 * 16 + lane // 8 % 2 * 8 + lane % 8, j, lane % 8)],
                "w",
                extent=8,
            ),
            words[j * 2],
            words[j * 2 + 1],
        )


@T.macro
def _row_rnorm(tile, stage, out, t):
    """The reciprocal L2 norm of each row of a 64 x 128 tile, rsqrt(sum of squares + eps), into
    out[0:64]: thread t sums half t % 2 of row t / 2, its 16-byte groups in swizzled order so a
    warp spreads over the banks."""
    row = t // 2
    v = T.alloc_local((8,), tile.dtype)
    total = T.alloc_var("float32", init=0.0)
    for i in T.unroll(8):
        for e in T.vectorized(8):
            v[e] = tile[stage, row, t % 2 * 64 + i * 8 + e]
        for e in T.unroll(4):
            f0 = T.cast(v[e * 2], "float32")
            f1 = T.cast(v[e * 2 + 1], "float32")
            total += f0 * f0 + f1 * f1
    total += T.shfl_xor(total, 1)
    if t % 2 == 0:
        out[row] = T.rsqrt(total + L2NORM_EPS)


@T.macro
def _chunk_products(
    q, k, stage, gate, beta, row, nb, xb, t_out, p_out, tp, scale, t, barrier, dtype, norm=None
):
    """T and P for one chunk into stage *tp* of *t_out* and *p_out*, by one warp group: Q and
    K are stage *stage* of *q* and *k*, ``gate[row]`` holds the chunk's cumulative gates in log2
    units and ``beta[row]`` its step sizes; rows past a sequence's end carry a zero step size.
    *nb* and *xb* are the inverse's exchange tiles, *barrier* the warp group's named barrier.

    P forms transposed, as K Q^T, so each place of a warp's rows takes one gate factor: Lg's
    below the diagonal, P^T's on and above it. Every exponent is clamped at zero, so a gate
    that rises inside a chunk cannot overflow.

    With *norm*, ``(mode, rq, rk, eg, egq, grev)``, Q and K are normalized row by row: their
    reciprocal norms scale K K^T and K Q^T, and the walk's token factors in ``eg[row]``,
    ``egq[row]`` and ``grev[row]`` are rescaled in place: e^gc becomes e^gc rk, egq receives
    e^gc rq and e^(gl - gc) becomes e^(gl - gc) rk. Mode 1 forms the norms into *rq* and *rk*
    from the tiles the products read, after the products issue; 2 reads them there, formed by
    an earlier call on the same tiles.
    """
    dim = int(k.shape[2])
    kk = T.alloc_local((32,), "float32")
    pt = T.alloc_local((32,), "float32")
    # Both products in one batch, two K atoms each.
    mma = {"bfloat16": "bf16", "float16": "fp16"}[dtype]
    with T.sblock("products"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        desc_k = T.alloc_wgmma_desc()
        desc_q = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(desc_k, T.access_ptr(k[stage, 0, 0], "r"), 1, 1, 64)
        T.initialize_wgmma_descriptor(desc_q, T.access_ptr(q[stage, 0, 0], "r"), 1, 1, 64)
        T.warpgroup_fence_operand(kk, num_regs=32)
        T.warpgroup_fence_operand(pt, num_regs=32)
        T.warpgroup_arrive()
        for acc, desc in ((kk, desc_k), (pt, desc_q)):
            for ki in T.unroll(dim // 16):
                # K step ki in 16-byte units: its 64-column atom of 64 rows of 128 bytes, then
                # 32 bytes a step within it.
                offset = ki // 4 * (WGMMA_ROWS * 128 // 16) + ki % 4 * 2
                T.ptx_wgmma_ss(
                    "float32",
                    "m64n64k16",
                    True,
                    True,
                    mma,
                    mma,
                    "fp32",
                    desc_k.data,
                    offset,
                    desc.data,
                    offset,
                    acc.data,
                    0,
                    T.Select(ki > 0, 1, 0),
                    1,
                    1,
                )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(kk, num_regs=32)
        T.warpgroup_fence_operand(pt, num_regs=32)
    if norm is not None:
        mode, rq, rk, eg, egq, grev = norm
        if mode == 1:
            _row_rnorm(q, stage, rq, t)
            _row_rnorm(k, stage, rk, t)
            T.sync_threads(barrier, WARPGROUP_THREADS)
        if t < WGMMA_ROWS:
            egq[row, t] = eg[row, t] * rq[t]
            eg[row, t] = eg[row, t] * rk[t]
            grev[row, t] = grev[row, t] * rk[t]
    T.wait_wgmma(0)
    T.warpgroup_fence_operand(kk, num_regs=32)
    T.warpgroup_fence_operand(pt, num_regs=32)
    warp = t // 32
    lane = t % 32
    r0 = warp * 16 + lane // 4
    g0 = T.alloc_var("float32", init=gate[row, r0])
    g1 = T.alloc_var("float32", init=gate[row, r0 + 8])
    b0 = T.alloc_var("float32", init=beta[row, r0])
    b1 = T.alloc_var("float32", init=beta[row, r0 + 8])
    k0 = T.alloc_var("float32", init=1.0 if norm is None else norm[2][r0])
    k1 = T.alloc_var("float32", init=1.0 if norm is None else norm[2][r0 + 8])
    gc = T.alloc_local((2,), "float32")
    kc = T.alloc_local((2,), "float32")
    qc = T.alloc_local((2,), "float32")
    decay = T.alloc_local((2,), "float32")
    # P^T's 8 x 8 tile (rows 16 w + 8 m, columns 8 j) lands transposed at P's rows 8 j,
    # columns 16 w + 8 m, as soon as its column block is scaled; w and m come from *t*, the
    # thread's index in its warp group.
    pt16 = T.alloc_local((32,), dtype)
    words = T.view(pt16, (16,), "uint32")
    p_flat = T.make_tensor_from_addr(
        T.access_ptr(p_out[tp, 0, 0], "w"),
        (WGMMA_ROWS * WGMMA_ROWS,),
        p_out[tp, 0, 0].buffer.dtype,
        storage_scope="shared.dyn",
    )
    for j in T.unroll(8):
        col0 = j * 8 + lane % 4 * 2
        for e in T.vectorized(2):
            gc[e] = gate[row, col0 + e]
        if norm is not None:
            for e in T.vectorized(2):
                kc[e] = norm[2][col0 + e]
            for e in T.vectorized(2):
                qc[e] = norm[1][col0 + e]
        for e in T.unroll(2):
            col = col0 + e
            kcol = 1.0 if norm is None else kc[e]
            qcol = 1.0 if norm is None else qc[e]
            decay[0] = T.exp2(T.min(T.Select(r0 > col, g0 - gc[e], gc[e] - g0), 0.0))
            decay[1] = T.exp2(T.min(T.Select(r0 + 8 > col, g1 - gc[e], gc[e] - g1), 0.0))
            kk[j * 4 + e] *= T.Select(r0 > col, b0 * decay[0] * k0 * kcol, 0.0)
            kk[j * 4 + 2 + e] *= T.Select(r0 + 8 > col, b1 * decay[1] * k1 * kcol, 0.0)
            pt[j * 4 + e] *= T.Select(r0 > col, 0.0, scale * decay[0] * k0 * qcol)
            pt[j * 4 + 2 + e] *= T.Select(r0 + 8 > col, 0.0, scale * decay[1] * k1 * qcol)
        for r2 in T.unroll(2):
            for e in T.vectorized(2):
                pt16[j * 4 + r2 * 2 + e] = T.cast(pt[j * 4 + r2 * 2 + e], dtype)
        T.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ptx_stmatrix"),
            1,
            2,
            T.access_ptr(
                p_flat[_swizzled(j * 8 + lane % 8, warp * 2 + lane // 8 % 2, lane % 8)],
                "w",
                extent=8,
            ),
            words[j * 2],
            words[j * 2 + 1],
        )
    _chunk_inverse(kk, beta, row, nb, xb, t_out, tp, t, barrier, dtype)
    # T and P are read by WGMMA, through the async proxy.
    T.fence_proxy_async()


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
    compile_flags=[
        *CUDA_BF16_COMPILE_FLAGS,
        *csrc_include("gdn_inverse_helper.h"),
    ],
)
def _build_fused_prefill_kernel(
    heads: int,
    key_heads: int,
    scale: float,
    dtype: str,
    gate_dtype: str | None,
    beta_dtype: str | None,
    seqlen_dtype: str,
    use_initial_state: bool,
    state_v_first: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    pooled: bool = False,
    l2norm: bool = False,
    q_stride: int | None = None,
    k_stride: int | None = None,
    v_stride: int | None = None,
    b_stride: int | None = None,
    products: bool = False,
    slot_stride: int = 0,
    masked: bool = False,
):
    """One CTA walks one (sequence, value head), its 128 x 128 state value-major in registers,
    or under *products* half of it.

    Per 64-token chunk, with gc the within-chunk cumulative log gate, gl its last entry and
    G[s, t] = e^(gc_s - gc_t):

        T   = (I + strict_lower(diag(beta) (G * K K^T)))^-1 diag(beta)
        P   = scale lower(G * Q K^T)
        X^T = V^T - (S^T K^T) diag(e^gc)                     Vn^T = X^T T^T
        O^T = scale (S^T Q^T) diag(e^gc) + Vn^T P^T
        S^T = e^gl S^T + Vn^T diag(e^(gl - gc)) K

    Two state warp groups hold 64 value rows of S^T each; an auxiliary group forms T and P a
    chunk ahead, and a producer group copies tiles in and the output out. Under *products*,
    :func:`chunk_products_program` has formed T, P and the gate factors, which the producer
    copies in, and two CTAs walk a head: one state group holds the CTA's 64 value rows and
    hands S^T and Vn^T to an output group, which forms O^T.
    """
    num_tokens = T.dynamic("num_tokens")
    batch_size = T.dynamic("batch_size")
    raw_batch_size = T.dynamic("raw_batch_size")
    dim = FUSED_PREFILL_DIM
    # One WGMMA M extent per chunk, the size the chunk inverse inverts.
    chunk = WGMMA_ROWS
    accum_dtype = "float32"
    inv_dtype = "float16"
    group = heads // key_heads
    state_shape = (batch_size, heads, dim, dim)
    final_shape = (raw_batch_size, heads, dim, dim)
    pool_shape = (T.dynamic("pool_size"), heads, dim, dim)
    q_type = token_tensor((1, num_tokens, key_heads, dim), q_stride, dtype)
    k_type = token_tensor((1, num_tokens, key_heads, dim), k_stride, dtype)
    v_type = token_tensor((1, num_tokens, heads, dim), v_stride, dtype)
    if products:
        num_tiles = T.dynamic("num_tiles")
        x1_type = T.Tensor((num_tiles, heads, _ProductTile.COUNT, WGMMA_ROWS, WGMMA_ROWS), dtype)
        x2_type = T.Tensor((num_tiles, heads, _FactorRow.COUNT, WGMMA_ROWS), "float32")
    else:
        x1_type = T.Tensor((1, num_tokens, heads), gate_dtype)
        x2_type = token_tensor((1, num_tokens, heads), b_stride, beta_dtype)

    # Value rows of S^T one state group holds.
    rows = dim // 2
    groups = 1 if products else 2
    value_split = 2 // groups
    width = groups * rows
    stages = 3
    threads = (groups + 2) * WARPGROUP_THREADS
    state_threads = groups * WARPGROUP_THREADS
    aux_threads = WARPGROUP_THREADS
    tp_stages = stages if products else 2
    # Under products one warp issues every copy and alone waits on a stage's release, so no
    # producer thread lags a whole ring behind and waits on a release that never comes.
    producer_lanes = 32 if products else chunk

    # Registers a thread of each group may hold. A state group keeps S^T (64 floats), its
    # bfloat16 copy and three 64 x 64 accumulators live at once; the auxiliary group's inverse
    # fits in 104; the producer only issues copies and scalar work. Under products the lone
    # state group and the output group, which holds one accumulator, share what the second
    # state group and the inverse leave.
    state_regs, aux_regs, producer_regs = 192, 104, 24
    if products:
        state_regs, aux_regs, producer_regs = 232, 160, 40
    for regs in (state_regs, aux_regs, producer_regs):
        assert regs % SETMAXNREG_GRANULARITY == 0, regs
    assert (groups * state_regs + aux_regs + producer_regs) * WARPGROUP_THREADS <= SM90_REGISTERS

    # Named barriers: two that order the state groups' products, one for the inverse's
    # exchange. TileLang's own synchronization takes lower ids.
    order_barrier = 8
    inverse_barrier = 13
    assert order_barrier + 1 < NAMED_BARRIERS and inverse_barrier < NAMED_BARRIERS
    assert inverse_barrier not in (order_barrier, order_barrier + 1)

    @T.macro
    def produce_gates(
        left,
        ds,
        seq_end,
        bh,
        g,
        b,
        g_shared,
        b_shared,
        eg_shared,
        grev_shared,
        glast_shared,
        data_ready,
        producer_tx,
    ):
        gate = T.cast(g[0, T.min(left + producer_tx, seq_end - 1), bh], accum_dtype)
        last = T.cast(g[0, T.min(left + chunk, seq_end) - 1, bh], accum_dtype)
        # A token past the sequence's end takes a zero step size and a zero e^(gl - gc).
        g_shared[ds, producer_tx] = gate * LOG2E
        b_shared[ds, producer_tx] = T.if_then_else(
            left + producer_tx < seq_end,
            T.cast(
                step_size(
                    b[0, T.min(left + producer_tx, seq_end - 1), bh], beta_sigmoid, allow_neg_eigval
                ),
                accum_dtype,
            ),
            0.0,
        )
        eg_shared[ds, producer_tx] = T.exp2(gate * LOG2E)
        grev_shared[ds, producer_tx] = T.if_then_else(
            left + producer_tx < seq_end, T.exp2((last - gate) * LOG2E), 0.0
        )
        if producer_tx == 0:
            glast_shared[ds, 0] = T.exp2(last * LOG2E)
        T.barrier_arrive(data_ready[ds])

    @T.macro
    def produce(
        i_s,
        seq_start,
        seq_end,
        bh,
        bhg,
        col0,
        q,
        k,
        v,
        g,
        b,
        q_shared,
        k_shared,
        v_shared,
        g_shared,
        b_shared,
        eg_shared,
        grev_shared,
        glast_shared,
        data_ready,
        data_free,
        producer_tx,
        tile,
        tp,
        factors,
        t_shared,
        p_shared,
        egq_shared,
    ):
        # Chunk i_s's tiles and gate vectors into stage i_s % stages once every consumer has
        # left the chunk it held, one token a thread. Rows past the sequence's end take a zero
        # step size and repeat its last gate, so they move neither the state nor a valid output.
        left = seq_start + i_s * chunk
        ds = i_s % stages
        T.barrier_wait(data_free[ds], ((i_s // stages) % 2) ^ 1)
        if producer_tx < 32:
            T.tma_copy(
                q[0, left : left + chunk, bhg, 0:dim],
                q_shared[ds, :, :],
                barrier=data_ready[ds],
                leader_scope_threads=32,
            )
            T.tma_copy(
                k[0, left : left + chunk, bhg, 0:dim],
                k_shared[ds, :, :],
                barrier=data_ready[ds],
                leader_scope_threads=32,
            )
            T.tma_copy(
                v[0, left : left + chunk, bh, col0 : col0 + width],
                v_shared[ds, :, :],
                barrier=data_ready[ds],
                leader_scope_threads=32,
            )
            if products:
                T.tma_copy(
                    tp[tile + i_s, bh, _ProductTile.INVERSE, :, :],
                    t_shared[ds, :, :],
                    barrier=data_ready[ds],
                    leader_scope_threads=32,
                )
                T.tma_copy(
                    tp[tile + i_s, bh, _ProductTile.SCORES, :, :],
                    p_shared[ds, :, :],
                    barrier=data_ready[ds],
                    leader_scope_threads=32,
                )
                for row, buf in (
                    (_FactorRow.EG, eg_shared),
                    (_FactorRow.EGQ, egq_shared),
                    (_FactorRow.GREV, grev_shared),
                    (_FactorRow.GLAST, glast_shared),
                ):
                    T.tma_copy(
                        factors[tile + i_s, bh, row, :],
                        buf[ds, :],
                        barrier=data_ready[ds],
                        leader_scope_threads=32,
                    )
                T.barrier_arrive(data_ready[ds])
        if not products:
            produce_gates(
                left,
                ds,
                seq_end,
                bh,
                g,
                b,
                g_shared,
                b_shared,
                eg_shared,
                grev_shared,
                glast_shared,
                data_ready,
                producer_tx,
            )

    @T.macro
    def store_output(i_s, seq_start, seq_end, bh, col0, o, o_shared, o_full, o_empty, half, lane):
        # One state group's 64 output columns of chunk i_s, by one warp: whole chunks by the
        # copy engine, the sequence's last rows by the warp, so no row of the next sequence is
        # written.
        left = seq_start + i_s * chunk
        T.barrier_wait(o_full[half], i_s % 2)
        if left + chunk <= seq_end:
            T.tma_copy(
                o_shared[:, half * rows : half * rows + rows],
                o[0, left : left + chunk, bh, col0 + half * rows : col0 + half * rows + rows],
                leader_scope_threads=32,
            )
            T.tma_store_wait()
        else:
            for i in T.serial(chunk // 4):
                r = i * 4 + lane // 8
                c = half * rows + lane % 8 * 8
                if r < seq_end - left:
                    for e in T.vectorized(8):
                        o[0, left + r, bh, col0 + c + e] = o_shared[r, c + e]
        T.sync_warp()
        if lane == 0:
            T.barrier_arrive(o_empty[half])

    @T.macro
    def state_walk(
        row,
        tile_row,
        bb,
        bh,
        raw_idx,
        num_iters,
        q_shared,
        k_shared,
        v_shared,
        t_shared,
        p_shared,
        eg_shared,
        grev_shared,
        glast_shared,
        egq_shared,
        o_shared,
        h0,
        ht,
        data_ready,
        data_free,
        aux_ready,
        aux_free,
        o_full,
        o_empty,
        store_state,
        handoff,
    ):
        # One state group walks value rows row to row + 63 of S^T.
        group = tile_row // rows
        t = T.get_thread_binding() % WARPGROUP_THREADS
        s_fragment = T.alloc_fragment((rows, dim), accum_dtype)
        s_operand = T.alloc_fragment((rows, dim), dtype)
        sk_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
        # X^T's A operand: 64 x 64 over 128 threads, two values a register.
        x_operand = T.alloc_local((rows * chunk // WARPGROUP_THREADS // 2,), "uint32")
        vn_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
        vd_operand = T.alloc_fragment((rows, chunk), dtype)
        if not products:
            vn_operand = T.alloc_fragment((rows, chunk), dtype)
            o_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
        glast = T.alloc_var(accum_dtype)

        if use_initial_state:
            for i, j in T.Parallel(rows, dim):
                s_fragment[i, j] = (
                    h0[bb, bh, row + i, j] if state_v_first else h0[bb, bh, j, row + i]
                )
        else:
            T.clear(s_fragment)

        # The state groups take the tensor cores in turn, the first group first: each waits on
        # its own barrier before issuing a product and arrives at the other's after.
        own_turn = order_barrier + group
        other_turn = order_barrier + 1 - group
        if groups == 2 and group == 1:
            T.named_barrier_arrive(order_barrier, state_threads)
        for i_s in T.serial(num_iters):
            st = i_s % tp_stages
            phase = (i_s // tp_stages) % 2
            ds = i_s % stages
            T.barrier_wait(data_ready[ds], (i_s // stages) % 2)
            T.copy(s_fragment, s_operand)
            # S^T K^T and S^T Q^T, both done before X^T forms so the state's operand copy is
            # not live beside X^T.
            if groups == 2:
                T.sync_threads(own_turn, state_threads)
            T.wgmma_gemm(
                s_operand, k_shared[ds, :, :], sk_fragment, transpose_B=True, clear_accum=True
            )
            if products:
                # The output group's copy of S^T, stored while S^T K^T runs, from the float state
                # the WGMMA does not read.
                s_shared, vn_shared, s_ready, s_free, vn_ready, vn_free = handoff
                T.barrier_wait(s_free, (i_s % 2) ^ 1)
                T.copy(s_fragment, s_shared)
                T.fence_proxy_async()
                T.barrier_arrive(s_ready)
            T.wait_wgmma(0)
            if not products:
                T.wgmma_gemm(
                    s_operand, q_shared[ds, :, :], o_fragment, transpose_B=True, clear_accum=True
                )
                if groups == 2:
                    T.named_barrier_arrive(other_turn, state_threads)
                T.wait_wgmma(0)
                T.barrier_wait(aux_ready[st], phase)
            # X^T = V^T - SK^T diag(eg) into X^T's A operand in load_a_64x64's order, V^T's
            # 8 x 8 tiles loaded transposed straight into it.
            sk = registers(sk_fragment, rows * chunk // WARPGROUP_THREADS)
            lane = t % 32
            quad = lane // 8
            value = tile_row + t // 32 * 16 + quad % 2 * 8
            vt = T.alloc_local((32,), dtype)
            for ki in T.unroll(4):
                token = ki * 16 + quad // 2 * 8 + lane % 8
                T.ptx_ldmatrix(
                    True,
                    4,
                    T.access_ptr(v_shared[ds, token, value], "r", extent=8),
                    T.access_ptr(vt[ki * 8], "w", extent=8),
                )
            pack = tvm.ir.Op.get("tl.pack_b16")
            pair = T.alloc_local((2,), dtype)
            # Register 2 r2 + e of an accumulator holds column 8 (r2 / 2) + 2 (lane % 4) + e.
            for r2 in T.unroll(16):
                for e in T.vectorized(2):
                    pair[e] = T.cast(
                        T.cast(vt[r2 * 2 + e], "float32")
                        - sk[r2 * 2 + e] * eg_shared[ds, r2 // 2 * 8 + lane % 4 * 2 + e],
                        dtype,
                    )
                x_operand[r2] = T.call_intrin("uint32", pack, pair[0], pair[1])
            if groups == 2:
                T.sync_threads(own_turn, state_threads)
            # The auxiliary group fences T into the async proxy before it signals T ready.
            T.warpgroup_fence_operand(x_operand, num_regs=rows * chunk // WARPGROUP_THREADS // 2)
            wgmma_64xn_k64_rs(
                vn_fragment,
                x_operand,
                T.access_ptr(t_shared[st, 0, 0], "r", chunk * chunk),
                chunk,
                dtype,
            )
            if groups == 2:
                T.named_barrier_arrive(other_turn, state_threads)
            T.wait_wgmma(0)
            glast = glast_shared[ds, 0]
            for i_v, j_s in T.Parallel(rows, chunk):
                vd_operand[i_v, j_s] = T.cast(vn_fragment[i_v, j_s] * grev_shared[ds, j_s], dtype)
            if not products:
                for i_v, j_s in T.Parallel(rows, chunk):
                    vn_operand[i_v, j_s] = T.cast(vn_fragment[i_v, j_s], dtype)
                for i_v, j_s in T.Parallel(rows, chunk):
                    o_fragment[i_v, j_s] *= scale * (egq_shared if l2norm else eg_shared)[ds, j_s]
            for i_v, i_k in T.Parallel(rows, dim):
                s_fragment[i_v, i_k] *= glast
            if groups == 2:
                T.sync_threads(own_turn, state_threads)
            T.wgmma_gemm(vd_operand, k_shared[ds, :, :], s_fragment, clear_accum=False)
            if products:
                T.barrier_wait(vn_free, (i_s % 2) ^ 1)
                T.copy(vn_fragment, vn_shared)
                T.fence_proxy_async()
                T.barrier_arrive(vn_ready)
                T.wait_wgmma(0)
                T.barrier_arrive(data_free[ds])
            else:
                T.wait_wgmma(0)
                T.wgmma_gemm(
                    vn_operand, p_shared[st, :, :], o_fragment, transpose_B=True, clear_accum=False
                )
                if groups == 2:
                    T.named_barrier_arrive(other_turn, state_threads)
                T.wait_wgmma(0)
                T.barrier_arrive(data_free[ds])
                T.barrier_arrive(aux_free[st])
                # This group's 64 output columns, transposed into the tile once the producer has
                # copied out the previous chunk's.
                T.barrier_wait(o_empty[group], (i_s % 2) ^ 1)
                store_trans_64(
                    o_fragment,
                    T.access_ptr(o_shared[0, tile_row], "w", chunk * rows),
                    chunk,
                    chunk,
                    0,
                    dtype,
                )
                T.fence_proxy_async()
                T.barrier_arrive(o_full[group])

        if store_state:
            for i, j in T.Parallel(rows, dim):
                if state_v_first:
                    ht[raw_idx, bh, row + i, j] = s_fragment[i, j]
                else:
                    ht[raw_idx, bh, j, row + i] = s_fragment[i, j]

    @T.macro
    def prefill(q, k, v, g, b, tp, factors, h0, slots, history, cu_seqlens, o, ht):
        with T.Kernel(batch_size * heads * value_split, threads=threads) as (bbhp,):
            bbh, part = bbhp // value_split, bbhp % value_split
            bb, bh = bbh // heads, bbh % heads
            bhg = bh // group
            col0 = part * width

            seq_start = T.alloc_var("int32")
            seq_end = T.alloc_var("int32")
            seq_start = cu_seqlens[bb]
            seq_end = cu_seqlens[bb + 1]
            raw_idx = T.alloc_var("int32")
            raw_idx = bb
            store_state = T.alloc_var("bool")
            store_state = True
            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end - seq_start, chunk)
            tile = None
            if products:
                tile = T.alloc_var("int32")
                tile = 0
                for s in T.serial(bb):
                    tile += T.ceildiv(T.cast(cu_seqlens[s + 1] - cu_seqlens[s], "int32"), chunk)

            q_shared = T.alloc_shared((stages, chunk, dim), dtype)
            k_shared = T.alloc_shared((stages, chunk, dim), dtype)
            v_shared = T.alloc_shared((stages, chunk, width), dtype)
            g_shared = b_shared = egq_shared = None
            if products:
                eg_shared = T.alloc_shared((stages, chunk), accum_dtype)
                egq_shared = T.alloc_shared((stages, chunk), accum_dtype)
                grev_shared = T.alloc_shared((stages, chunk), accum_dtype)
                glast_shared = T.alloc_shared((stages, chunk), accum_dtype)
            else:
                g_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                b_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                eg_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                grev_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
                glast_shared = T.alloc_shared((stages, 1), accum_dtype, scope="shared")
                if l2norm:
                    egq_shared = T.alloc_shared((stages, chunk), accum_dtype, scope="shared")
            t_shared = T.alloc_shared((tp_stages, chunk, chunk), dtype)
            p_shared = T.alloc_shared((tp_stages, chunk, chunk), dtype)
            o_shared = T.alloc_shared((chunk, width), dtype)
            layouts = {
                q_shared: tilelang.layout.make_wgmma_swizzled_layout(q_shared, continuity=64),
                k_shared: tilelang.layout.make_wgmma_swizzled_layout(k_shared, continuity=64),
                v_shared: tilelang.layout.make_wgmma_swizzled_layout(v_shared, continuity=64),
                o_shared: tilelang.layout.make_wgmma_swizzled_layout(o_shared, continuity=64),
                t_shared: tilelang.layout.make_swizzled_layout(t_shared),
                p_shared: tilelang.layout.make_swizzled_layout(p_shared),
            }
            aux_ready = aux_free = rq_shared = rk_shared = n_shared = xd_shared = handoff = None
            if products:
                s_shared = T.alloc_shared((rows, dim), dtype)
                vn_shared = T.alloc_shared((rows, chunk), dtype)
                layouts[s_shared] = tilelang.layout.make_wgmma_swizzled_layout(
                    s_shared, continuity=64
                )
                layouts[vn_shared] = tilelang.layout.make_swizzled_layout(vn_shared)
                handoff = (
                    s_shared,
                    vn_shared,
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                    T.alloc_barrier(arrive_count=WARPGROUP_THREADS),
                )
            else:
                if l2norm:
                    rq_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
                    rk_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
                # The inverse's exchange tiles: 64 x 64 float16, in the 128-byte swizzle.
                n_shared = T.alloc_shared((chunk * chunk,), inv_dtype)
                xd_shared = T.alloc_shared((chunk * chunk,), inv_dtype)

            # Stage i % stages holds chunk i's inputs and buffer i % tp_stages its T and P.
            data_ready = T.alloc_barrier(arrive_count=[(1 if products else 2) * 32] * stages)
            data_free = T.alloc_barrier(arrive_count=[state_threads + aux_threads] * stages)
            if not products:
                aux_ready = T.alloc_barrier(arrive_count=[WARPGROUP_THREADS] * tp_stages)
                aux_free = T.alloc_barrier(arrive_count=[state_threads] * tp_stages)
            # State group h's half of the output tile is written, and copied out.
            o_full = T.alloc_barrier(arrive_count=[WARPGROUP_THREADS] * groups)
            o_empty = T.alloc_barrier(arrive_count=[1] * groups)

            # Tiles the WGMMA descriptors address: the 128-byte swizzle, in 64-column atoms.
            T.annotate_layout(layouts)

            tx = T.get_thread_binding()

            if tx < WARPGROUP_THREADS:
                T.set_max_nreg(state_regs, 1)
                state_walk(
                    col0,
                    0,
                    state_row(slots, bb, history if masked else None),
                    bh,
                    state_row(slots, raw_idx),
                    num_iters,
                    q_shared,
                    k_shared,
                    v_shared,
                    t_shared,
                    p_shared,
                    eg_shared,
                    grev_shared,
                    glast_shared,
                    egq_shared,
                    o_shared,
                    h0,
                    ht,
                    data_ready,
                    data_free,
                    aux_ready,
                    aux_free,
                    o_full,
                    o_empty,
                    store_state,
                    handoff,
                )
            elif groups == 2 and tx < state_threads:
                T.set_max_nreg(state_regs, 1)
                state_walk(
                    rows,
                    rows,
                    state_row(slots, bb, history if masked else None),
                    bh,
                    state_row(slots, raw_idx),
                    num_iters,
                    q_shared,
                    k_shared,
                    v_shared,
                    t_shared,
                    p_shared,
                    eg_shared,
                    grev_shared,
                    glast_shared,
                    egq_shared,
                    o_shared,
                    h0,
                    ht,
                    data_ready,
                    data_free,
                    aux_ready,
                    aux_free,
                    o_full,
                    o_empty,
                    store_state,
                    handoff,
                )
            elif products and tx < state_threads + aux_threads:
                T.set_max_nreg(aux_regs, 0)
                s_shared, vn_shared, s_ready, s_free, vn_ready, vn_free = handoff
                o_fragment = T.alloc_fragment((rows, chunk), accum_dtype)
                for i_s in T.serial(num_iters):
                    ds = i_s % stages
                    T.barrier_wait(data_ready[ds], (i_s // stages) % 2)
                    T.barrier_wait(s_ready, i_s % 2)
                    T.wgmma_gemm(
                        s_shared, q_shared[ds, :, :], o_fragment, transpose_B=True, clear_accum=True
                    )
                    T.wait_wgmma(0)
                    T.barrier_arrive(s_free)
                    T.barrier_wait(vn_ready, i_s % 2)
                    for i_v, j_s in T.Parallel(rows, chunk):
                        o_fragment[i_v, j_s] *= scale * egq_shared[ds, j_s]
                    T.wgmma_gemm(
                        vn_shared,
                        p_shared[ds, :, :],
                        o_fragment,
                        transpose_B=True,
                        clear_accum=False,
                    )
                    T.wait_wgmma(0)
                    T.barrier_arrive(vn_free)
                    T.barrier_arrive(data_free[ds])
                    T.barrier_wait(o_empty[0], (i_s % 2) ^ 1)
                    store_trans_64(
                        o_fragment,
                        T.access_ptr(o_shared[0, 0], "w", chunk * rows),
                        chunk,
                        chunk,
                        0,
                        dtype,
                    )
                    T.fence_proxy_async()
                    T.barrier_arrive(o_full[0])
            elif not products and tx < state_threads + aux_threads:
                # T and P a chunk ahead of the state.
                T.set_max_nreg(aux_regs, 0)
                for i_s in T.serial(num_iters):
                    st = i_s % tp_stages
                    phase = (i_s // tp_stages) % 2
                    ds = i_s % stages
                    T.barrier_wait(aux_free[st], phase ^ 1)
                    T.barrier_wait(data_ready[ds], (i_s // stages) % 2)
                    # The thread's index in its warp group, read through a shuffle each chunk:
                    # the opaque read keeps the addresses derived from it formed per chunk,
                    # not hoisted out of the loop and held, or spilled, under the register cap.
                    aux_t = T.shfl_sync(tx - state_threads, tx % 32)
                    _chunk_products(
                        q_shared,
                        k_shared,
                        ds,
                        g_shared,
                        b_shared,
                        ds,
                        n_shared,
                        xd_shared,
                        t_shared,
                        p_shared,
                        st,
                        scale,
                        aux_t,
                        inverse_barrier,
                        dtype,
                        (1, rq_shared, rk_shared, eg_shared, egq_shared, grev_shared)
                        if l2norm
                        else None,
                    )
                    T.barrier_arrive(aux_ready[st])
                    T.barrier_arrive(data_free[ds])
            else:
                # Copies in by the first two warps, or the first under products, the output's
                # copies out by the next.
                T.set_max_nreg(producer_regs, 0)
                producer_tx = tx - state_threads - aux_threads
                if producer_tx < producer_lanes:
                    for i_s in T.serial(num_iters):
                        produce(
                            i_s,
                            seq_start,
                            seq_end,
                            bh,
                            bhg,
                            col0,
                            q,
                            k,
                            v,
                            g,
                            b,
                            q_shared,
                            k_shared,
                            v_shared,
                            g_shared,
                            b_shared,
                            eg_shared,
                            grev_shared,
                            glast_shared,
                            data_ready,
                            data_free,
                            producer_tx,
                            tile,
                            tp,
                            factors,
                            t_shared,
                            p_shared,
                            egq_shared,
                        )
                elif producer_tx < producer_lanes + 32:
                    for i_s in T.serial(num_iters):
                        store_output(
                            i_s,
                            seq_start,
                            seq_end,
                            bh,
                            col0,
                            o,
                            o_shared,
                            o_full,
                            o_empty,
                            0,
                            producer_tx - producer_lanes,
                        )
                        if groups == 2:
                            store_output(
                                i_s,
                                seq_start,
                                seq_end,
                                bh,
                                col0,
                                o,
                                o_shared,
                                o_full,
                                o_empty,
                                1,
                                producer_tx - producer_lanes,
                            )

    if pooled:
        pool_type = state_pool_type(pool_shape, accum_dtype, slot_stride)
        # Each sequence starts from its slot and writes its final state back to it, through
        # the one buffer.

        @T.prim_func
        def fused_gdr_prefill_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            x1: x1_type,
            x2: x2_type,
            h0: pool_type,
            slots: T.Tensor([batch_size], "int32"),
            history: T.Tensor([batch_size], "uint8" if masked else "int32"),
            cu_seqlens: T.Tensor([batch_size + 1], seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], seqlen_dtype),
            o: T.Tensor((1, num_tokens, heads, dim), dtype),
        ):
            prefill(
                q,
                k,
                v,
                *((None, None, x1, x2) if products else (x1, x2, None, None)),
                h0,
                slots,
                history,
                cu_seqlens,
                o,
                h0,
            )

    else:

        @T.prim_func
        def fused_gdr_prefill_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            x1: x1_type,
            x2: x2_type,
            h0: T.Tensor(state_shape, accum_dtype),
            cu_seqlens: T.Tensor([batch_size + 1], seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], seqlen_dtype),
            o: T.Tensor((1, num_tokens, heads, dim), dtype),
            ht: T.Tensor(final_shape, accum_dtype),
        ):
            prefill(
                q,
                k,
                v,
                *((None, None, x1, x2) if products else (x1, x2, None, None)),
                h0,
                None,
                None,
                cu_seqlens,
                o,
                ht,
            )

    return fused_gdr_prefill_kernel


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    },
    compile_flags=[*CUDA_BF16_COMPILE_FLAGS, *csrc_include("gdn_inverse_helper.h")],
)
def _build_chunk_products_kernel(
    heads: int,
    key_heads: int,
    num_sequences: int,
    scale: float,
    dtype: str,
    gate_dtype: str,
    beta_dtype: str,
    seqlen_dtype: str,
    gate_in_kernel: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    l2norm: bool,
    heads_per_cta: int,
    q_stride: int | None = None,
    k_stride: int | None = None,
    g_stride: int | None = None,
    b_stride: int | None = None,
):
    """One CTA forms one chunk's T and P and the token factors the walk scales by, for
    *heads_per_cta* value heads of one key head, from one copy of the chunk's queries and keys.

    The CTA accumulates the chunk's log-space decays itself, in float32, forming them from the
    raw gate under *gate_in_kernel*. ``tp[c, h]`` holds T and P of chunk ``c`` for value head
    ``h``; ``factors[c, h]`` holds e^gc, e^gc (both times the key's or the query's reciprocal
    norm under *l2norm*), e^(gl - gc) (times the key's reciprocal norm, zero past the sequence's
    end) and e^gl. The chunks are numbered sequence by sequence, each sequence's from its first
    token.
    """
    num_tokens = T.dynamic("num_tokens")
    num_tiles = T.dynamic("num_tiles")
    dim = FUSED_PREFILL_DIM
    chunk = WGMMA_ROWS
    accum_dtype = "float32"
    inv_dtype = "float16"
    group = heads // key_heads
    assert group % heads_per_cta == 0
    tiling = GroupTiling(num_sequences, chunk)
    # The inverse's exchange barrier, above the ids TileLang's own synchronization takes.
    inverse_barrier = 8
    assert inverse_barrier < NAMED_BARRIERS
    q_type = token_tensor((1, num_tokens, key_heads, dim), q_stride, dtype)
    k_type = token_tensor((1, num_tokens, key_heads, dim), k_stride, dtype)
    g_type = token_tensor((1, num_tokens, heads), g_stride, gate_dtype)
    b_type = token_tensor((1, num_tokens, heads), b_stride, beta_dtype)

    @T.macro
    def products(q, k, g, b, a_log, dt_bias, cu_seqlens, tp, factors):
        with T.Kernel(num_tiles, heads // heads_per_cta, threads=WARPGROUP_THREADS) as (cid, hid):
            tile_cum = T.alloc_shared([num_sequences + 1], "int32")
            # One stage of the walk's layout, so the walk's product code reads them.
            q_shared = T.alloc_shared((1, chunk, dim), dtype)
            k_shared = T.alloc_shared((1, chunk, dim), dtype)
            gc_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype)
            g_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            b_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            eg_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            egq_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            grev_shared = T.alloc_shared((heads_per_cta, chunk), accum_dtype, scope="shared")
            if l2norm:
                rq_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
                rk_shared = T.alloc_shared((chunk,), accum_dtype, scope="shared")
            t_shared = T.alloc_shared((1, chunk, chunk), dtype)
            p_shared = T.alloc_shared((1, chunk, chunk), dtype)
            # The inverse's exchange tiles: 64 x 64 float16, in the 128-byte swizzle.
            n_shared = T.alloc_shared((chunk * chunk,), inv_dtype)
            xd_shared = T.alloc_shared((chunk * chunk,), inv_dtype)
            tiles_ready = T.alloc_barrier(arrive_count=32)
            T.annotate_layout(
                {
                    q_shared: tilelang.layout.make_wgmma_swizzled_layout(q_shared, continuity=64),
                    k_shared: tilelang.layout.make_wgmma_swizzled_layout(k_shared, continuity=64),
                    t_shared: tilelang.layout.make_swizzled_layout(t_shared),
                    p_shared: tilelang.layout.make_swizzled_layout(p_shared),
                }
            )
            tx = T.get_thread_binding()
            first_head = hid * heads_per_cta
            bhg = first_head // group
            tiling.cumsum_offsets(cu_seqlens, tile_cum)
            if cid < tile_cum[num_sequences]:
                left, seq_end, seq, first = locate_chunk(tiling, cid, cu_seqlens, tile_cum)
                if tx < 32:
                    T.tma_copy(
                        q[0, left : left + chunk, bhg, 0:dim],
                        q_shared[0, :, :],
                        barrier=tiles_ready,
                        leader_scope_threads=32,
                    )
                    T.tma_copy(
                        k[0, left : left + chunk, bhg, 0:dim],
                        k_shared[0, :, :],
                        barrier=tiles_ready,
                        leader_scope_threads=32,
                    )
                    T.barrier_arrive(tiles_ready)
                for i_h, i in T.Parallel(heads_per_cta, chunk):
                    bh = first_head + i_h
                    raw = T.if_then_else(
                        left + i < seq_end, T.cast(g[0, left + i, bh], accum_dtype), 0.0
                    )
                    if gate_in_kernel:
                        gc_shared[i_h, i] = T.if_then_else(
                            left + i < seq_end,
                            -T.exp(a_log[bh]) * softplus(raw + dt_bias[bh]),
                            0.0,
                        )
                    else:
                        gc_shared[i_h, i] = raw
                T.cumsum(gc_shared, dim=1)
                if tx < chunk:
                    for i_h in T.unroll(heads_per_cta):
                        bh = first_head + i_h
                        # A token past the sequence's end takes a zero step size and a zero
                        # e^(gl - gc).
                        g_shared[i_h, tx] = gc_shared[i_h, tx] * LOG2E
                        b_shared[i_h, tx] = T.if_then_else(
                            left + tx < seq_end,
                            T.cast(
                                step_size(
                                    b[0, T.min(left + tx, seq_end - 1), bh],
                                    beta_sigmoid,
                                    allow_neg_eigval,
                                ),
                                accum_dtype,
                            ),
                            0.0,
                        )
                        eg_shared[i_h, tx] = T.exp2(gc_shared[i_h, tx] * LOG2E)
                        egq_shared[i_h, tx] = T.exp2(gc_shared[i_h, tx] * LOG2E)
                        grev_shared[i_h, tx] = T.if_then_else(
                            left + tx < seq_end,
                            T.exp2((gc_shared[i_h, chunk - 1] - gc_shared[i_h, tx]) * LOG2E),
                            0.0,
                        )
                        factors[cid, bh, _FactorRow.GLAST, tx] = T.exp2(
                            gc_shared[i_h, chunk - 1] * LOG2E
                        )
                T.barrier_wait(tiles_ready, 0)
                T.sync_threads()
                for i_h in T.serial(heads_per_cta):
                    bh = first_head + i_h
                    _chunk_products(
                        q_shared,
                        k_shared,
                        0,
                        g_shared,
                        b_shared,
                        i_h,
                        n_shared,
                        xd_shared,
                        t_shared,
                        p_shared,
                        0,
                        scale,
                        tx,
                        inverse_barrier,
                        dtype,
                        (
                            T.if_then_else(i_h == 0, 1, 2),
                            rq_shared,
                            rk_shared,
                            eg_shared,
                            egq_shared,
                            grev_shared,
                        )
                        if l2norm
                        else None,
                    )
                    T.sync_threads()
                    for i, j in T.Parallel(chunk, chunk):
                        tp[cid, bh, _ProductTile.INVERSE, i, j] = t_shared[0, i, j]
                    for i, j in T.Parallel(chunk, chunk):
                        tp[cid, bh, _ProductTile.SCORES, i, j] = p_shared[0, i, j]
                    T.sync_threads()
                    if tx < chunk:
                        factors[cid, bh, _FactorRow.EG, tx] = eg_shared[i_h, tx]
                        factors[cid, bh, _FactorRow.EGQ, tx] = egq_shared[i_h, tx]
                        factors[cid, bh, _FactorRow.GREV, tx] = grev_shared[i_h, tx]

    tp_type = T.Tensor((num_tiles, heads, _ProductTile.COUNT, chunk, chunk), dtype)
    factors_type = T.Tensor((num_tiles, heads, _FactorRow.COUNT, chunk), accum_dtype)
    offsets_type = T.Tensor([num_sequences + 1], seqlen_dtype)

    if gate_in_kernel:

        @T.prim_func
        def gdn_chunk_products_kernel(
            q: q_type,
            k: k_type,
            g: g_type,
            b: b_type,
            a_log: T.Tensor([heads], accum_dtype),
            dt_bias: T.Tensor([heads], accum_dtype),
            cu_seqlens: offsets_type,
            tp: tp_type,
            factors: factors_type,
        ):
            products(q, k, g, b, a_log, dt_bias, cu_seqlens, tp, factors)

    else:

        @T.prim_func
        def gdn_chunk_products_kernel(
            q: q_type,
            k: k_type,
            g: g_type,
            b: b_type,
            cu_seqlens: offsets_type,
            tp: tp_type,
            factors: factors_type,
        ):
            products(q, k, g, b, None, None, cu_seqlens, tp, factors)

    return gdn_chunk_products_kernel


def _check_inputs(q, k, v, g, b, cu_seqlens, initial_state):
    """Raise ValueError for a call the kernel does not serve."""
    if q.dim() != 4 or k.shape != q.shape or v.dim() != 4 or q.shape[0] != 1:
        raise ValueError(
            "q and k must be [1, num_tokens, key_heads, D] and v [1, num_tokens, "
            f"heads, D]; got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    _, num_tokens, key_heads, dim = q.shape
    heads = v.shape[2]
    if dim != FUSED_PREFILL_DIM or v.shape[3] != FUSED_PREFILL_DIM:
        raise ValueError(f"the fused prefill serves D = {FUSED_PREFILL_DIM}, got {dim}")
    if v.shape[:2] != q.shape[:2] or key_heads < 1 or heads % key_heads != 0:
        raise ValueError(f"value heads {heads} must be a multiple of key heads {key_heads}")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"q, k and v must share bfloat16 or float16, got {q.dtype}")
    if g.shape != (1, num_tokens, heads) or b.shape != (1, num_tokens, heads):
        raise ValueError("g and b must be [1, num_tokens, heads]")
    tensors = [q, k, v, g, b, cu_seqlens]
    for tensor in tensors:
        if not tensor.is_cuda or tensor.device != q.device:
            raise ValueError("every tensor must be on q's CUDA device")
    if cu_seqlens.dtype not in (torch.int32, torch.int64) or cu_seqlens.dim() != 1:
        raise ValueError("cu_seqlens must be a 1-D int32 or int64 tensor")
    if initial_state is not None:
        rows = cu_seqlens.shape[0] - 1
        expected = (rows, heads, FUSED_PREFILL_DIM, FUSED_PREFILL_DIM)
        if tuple(initial_state.shape) != expected or initial_state.dtype != torch.float32:
            raise ValueError(f"initial_state must be float32 {expected}")
        if initial_state.device != q.device:
            raise ValueError("initial_state must be on q's device")


def fused_gdr_prefill_program(
    heads: int,
    key_heads: int,
    scale: float,
    dtype: torch.dtype,
    gate_dtype: torch.dtype | None,
    beta_dtype: torch.dtype | None,
    seqlen_dtype: torch.dtype,
    use_initial_state: bool,
    state_v_first: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    pooled: bool = False,
    l2norm: bool = False,
    strides: tuple = (None, None, None, None),
    products: bool = False,
    slot_stride: int = 0,
    masked: bool = False,
):
    """The program :func:`fused_gdr_prefill` launches for these heads, dtypes and flags;
    under *pooled*, each sequence's state is its slot of a state pool, updated in place.
    Under *products* the walk reads neither the gate nor beta, so their dtypes and beta's
    stride are ``None``."""
    return _build_fused_prefill_kernel(
        heads,
        key_heads,
        float(scale),
        Kernel.dtype_to_str(dtype),
        None if gate_dtype is None else Kernel.dtype_to_str(gate_dtype),
        None if beta_dtype is None else Kernel.dtype_to_str(beta_dtype),
        Kernel.dtype_to_str(seqlen_dtype),
        use_initial_state,
        state_v_first,
        beta_sigmoid,
        allow_neg_eigval,
        pooled,
        l2norm,
        *strides,
        products,
        slot_stride,
        masked,
    )


def chunk_products_program(
    heads: int,
    key_heads: int,
    num_sequences: int,
    scale: float,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
    beta_dtype: torch.dtype,
    seqlen_dtype: torch.dtype,
    gate_in_kernel: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    l2norm: bool = False,
    heads_per_cta: int = 1,
    strides: tuple = (None, None, None, None),
):
    """The program forming every chunk's T, P and token factors for a walk built with
    *products*, over the rows of *num_sequences* offsets; *gate_dtype* is the raw gate's."""
    return _build_chunk_products_kernel(
        heads,
        key_heads,
        num_sequences,
        float(scale),
        Kernel.dtype_to_str(dtype),
        Kernel.dtype_to_str(gate_dtype),
        Kernel.dtype_to_str(beta_dtype),
        Kernel.dtype_to_str(seqlen_dtype),
        gate_in_kernel,
        beta_sigmoid,
        allow_neg_eigval,
        l2norm,
        heads_per_cta,
        *strides,
    )


def fused_gdr_prefill(
    program,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    history: torch.Tensor | None = None,
    products=None,
    gate_parameters: tuple = (),
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed GDN prefill output and final state in one kernel, one CTA a (sequence, value head),
    or under *products* the chunk-products pass and a walk of two CTAs a (sequence, value head).

    Args:
        program: What :func:`fused_gdr_prefill_program` built for these tensors.
        q, k: ``[1, num_tokens, key_heads, 128]`` queries and keys, each token's row packed.
        v: ``[1, num_tokens, heads, 128]`` values, each token's row packed.
        g: ``[1, num_tokens, heads]`` gate, accumulated within each 64-token chunk; under
            *products*, the log-space decay, or the raw gate where *products* forms the decay.
        b: ``[1, num_tokens, heads]`` step sizes, or their logits where the program reading
            them applies the sigmoid.
        cu_seqlens: Offsets of the rows each CTA walks: from 0, non-decreasing, ending at
            ``num_tokens``. Their values stay on the device and are not checked.
        initial_state: ``[rows, heads, 128, 128]`` float32 starting state, or ``None``.
        state_indices: ``int32`` ``[rows]`` slots, where *initial_state* is a state pool: row
            ``r`` starts from ``initial_state[state_indices[r]]`` and ends in it.
        history: Boolean flags for pooled reads. A false entry starts its row from zero.
        products: What :func:`chunk_products_program` built for these tensors, where
            *program* was built with ``products``, else ``None``.
        gate_parameters: ``(A_log, dt_bias)`` where *products* forms the decay from the raw
            gate, else empty.
        out: Optional contiguous output view with the shape and dtype of ``v``.

    Returns:
        The output, like ``v``, and the float32 final state of every sequence: the pool itself,
        updated in place, under *state_indices*.

    Raises:
        ValueError: A shape, dtype, layout or device the kernel does not serve.
    """
    _check_inputs(q, k, v, g, b, cu_seqlens, None if state_indices is not None else initial_state)
    if initial_state is not None and state_indices is None:
        initial_state = initial_state.contiguous()
    dim = k.shape[3]
    heads = v.shape[2]
    rows = cu_seqlens.shape[0] - 1
    # The program takes a row-to-sequence map and the sequences' offsets it does not read;
    # every row is a whole sequence.
    cp_seq_map, raw_cu_seqlens = cu_seqlens[:-1], cu_seqlens
    o = v.new_empty(v.shape) if out is None else out
    if products is not None:
        tiles = GroupTiling(rows, WGMMA_ROWS).tile_upper_bound(q.shape[1])
        tp = torch.empty(
            (tiles, heads, _ProductTile.COUNT, WGMMA_ROWS, WGMMA_ROWS),
            dtype=q.dtype,
            device=q.device,
        )
        factors = torch.empty(
            (tiles, heads, _FactorRow.COUNT, WGMMA_ROWS), dtype=torch.float32, device=q.device
        )
        products(q, k, g, b, *gate_parameters, cu_seqlens, tp, factors)
        g, b = tp, factors
    if state_indices is not None:
        program(
            q,
            k,
            v,
            g,
            b,
            initial_state,
            state_indices,
            state_indices if history is None else history.view(torch.uint8),
            cu_seqlens,
            cp_seq_map,
            raw_cu_seqlens,
            o,
        )
        return o, initial_state
    if initial_state is None:
        initial_state = torch.empty((rows, heads, dim, dim), dtype=torch.float32, device=k.device)
    final_state = torch.empty((rows, heads, dim, dim), dtype=torch.float32, device=k.device)
    program(q, k, v, g, b, initial_state, cu_seqlens, cp_seq_map, raw_cu_seqlens, o, final_state)
    return o, final_state
