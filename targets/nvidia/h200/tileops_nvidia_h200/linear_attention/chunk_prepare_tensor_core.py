"""Fast KDA chunk preparation of bounded raw gates: Gram matrices formed on tensor cores.

The exact preparation (``chunk_prepare_fused``) forms every Gram entry as an exactly rounded FP32
chain of per-pair products. This program forms the same ``(w, u, qg, kg, aqk, dec)`` with
tensor cores instead, and so rounds differently; its error against the FP32 recurrence stays
within the error of comparable tensor-core implementations (FlashKDA) on GLM inputs. As in the
bfloat16 given gates' joint program, a contribution that cancels below bfloat16's precision, or a
factor that underflows, is lost; the split launches and ``chunk_prepare_fused`` keep both.

Every Gram entry of row block ``R`` (16 rows) is ``(x_i 2^(g_i - c_R)) . (k_j 2^(c_R - g_j))``,
with ``c_R`` the midpoint of the block's first and last prefix, both factors in bfloat16 and
the normalization folded into them as an FP32 row scale. The inverse and WY products are the
exact preparation's.

It takes raw gates only: the SM90 joint program already forms a bfloat16 given gate's Gram
products on tensor cores. The gate's lower bound must be at least ``-9`` and the rows normalized:
a 16-row block's log decay then spans at most ``15 * 9`` and every factor stays within FP32 and
bfloat16 range.
"""

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops_nvidia_h200.grouped_tiling import GroupTiling
from tileops_nvidia_h200.linear_attention.channel_gate import (
    chunk_step_sizes,
    invert_coefficients,
    log_decay,
)
from tileops_nvidia_h200.linear_attention.chunk_plan import CHUNK_SIZE
from tileops_nvidia_h200.linear_attention.chunk_prepare_fused import prepare_entry
from tileops_nvidia_h200.linear_attention.chunk_programs import REFERENCE_BLOCK
from tileops_nvidia_h200.linear_attention.prefill_common import (
    L2NORM_EPS,
    key_head,
    locate_live_chunk,
)

__all__ = ["fast_prepare_program", "fast_prepare_serves"]

# The program holds MAX_SEQUENCES + 1 chunk offsets whatever the call's sequence count, and its
# plan with that many offsets must fit half an SM90 SM's shared memory so that two CTAs stay
# resident on each SM.
MAX_SEQUENCES = 255


def fast_prepare_serves(num_seqs, dim_k, dim_v, dtype, scale, l2norm, lower_bound):
    """Whether the fast preparation serves a raw-gate chunk call: 128-wide bfloat16 keys and
    values of up to MAX_SEQUENCES sequences, normalized in the kernel, with log decays bounded in
    [-9, 0] and a query scale within 2^16 of one. The factors need bfloat16's exponent range,
    which unnormalized rows or another scale could leave."""
    # 15 * 9 * log2(e) / 2 < 98, so a block's factors stay within 2^98 of one, the query's within
    # 2^114 once scaled: finite and normal in bfloat16.
    return (
        dim_k == 128
        and dim_v == 128
        and num_seqs <= MAX_SEQUENCES
        and dtype == "bfloat16"
        and 2.0**-16 <= abs(scale) <= 2.0**16
        and l2norm
        and lower_bound is not None
        and -9.0 <= lower_bound <= 0
    )


def _half_off(h, swb, vec):
    """The swizzled place of half *h* of a thread's *vec* FP32 channels."""
    return (vec // 2) * (swb + h - 2 * h * swb)


def _block_offset(b, rows):
    """First right-factor row of row block *b*, whose *rows* (b + 1) columns precede it."""
    return rows * b * (b + 1) // 2


@target_cache(maxsize=64)
def fast_prepare_program(
    total_tokens,
    num_seqs,
    heads,
    key_heads,
    dim_k,
    dim_v,
    dtype,
    scale,
    l2norm,
    raw,
    has_bias,
    bound,
    beta_sigmoid,
    allow_neg_eigval,
    grid_chunks=None,
    strides=(None,) * 5,
):
    """The program forming ``(w, u, qg, kg, aqk, dec)``, as ``fused_prepare_program``'s, for a
    call ``fast_prepare_serves`` accepts."""
    q_stride, k_stride, v_stride, g_stride, beta_stride = strides
    BT, BC, K, V, HV = CHUNK_SIZE, REFERENCE_BLOCK, dim_k, dim_v, heads
    assert raw and fast_prepare_serves(num_seqs, K, V, dtype, scale, l2norm, bound)
    NB = BT // BC
    G = HV // key_heads
    accum = "float32"
    threads = 256
    half = threads // 2
    assert half == K
    HT = BT // 2  # tokens per gate half
    chunks = grid_chunks or GroupTiling(num_seqs, BT).tile_upper_bound(total_tokens)
    # Rows of right factors: row block R holds its 16 (R + 1) columns from _block_offset(R).
    RROWS = _block_offset(NB, BC)
    SROW = RROWS + 8
    # Each thread forms the factors of one row of every row block, VEC channels wide.
    VEC = 8
    CG = K // VEC  # channel groups a row
    assert threads == CG * BC
    lanes = 8
    row_threads = K // lanes

    rows_per_pass = threads // row_threads

    @tilelang.jit(
        out_idx=[-6, -5, -4, -3, -2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS, "--use_fast_math"],
    )
    def build():
        tiling = GroupTiling(num_seqs, BT)

        @T.macro
        def body(q, k, v, g, beta, cu, a, bias, w, u, qg, kg, aqk, dec):
            with T.Kernel(chunks, HV, threads=threads) as (ic, ihv):
                T.annotate_min_blocks_per_sm(2)
                tx = T.get_thread_binding()
                cum = T.alloc_shared([MAX_SEQUENCES + 1], "int32")
                bt_s = T.alloc_shared([BT], accum)
                tot_s = T.alloc_shared([K], accum)
                # Per channel: the block references c_b and 2^(g_last - c_3).
                ref_s = T.alloc_shared([NB, K], accum)
                tail_s = T.alloc_shared([K], accum)
                gc_s = T.alloc_shared([BT, K], accum)
                lf_s = T.alloc_shared([2 * BT, K], dtype)
                rf_s = T.alloc_shared([RROWS, K], dtype)
                # Staging rows padded to SROW, so an accumulator fragment's rows fill all banks.
                sk_s = T.alloc_shared([BT, SROW], dtype)
                sq_s = T.alloc_shared([BT, SROW], dtype)
                m_s = T.alloc_shared([BT, BT], dtype)
                d_s = T.alloc_shared([BT, BC], accum)
                p_s = T.alloc_shared([BT, BT], dtype)
                bk_s = T.alloc_shared([BT, K], dtype)
                bv_s = T.alloc_shared([BT, V], dtype)

                dk = T.alloc_local([HT], accum)
                qr = T.alloc_local([NB * VEC], dtype)
                kr = T.alloc_local([NB * VEC], dtype)
                bkr = T.alloc_local([NB * VEC], dtype)
                kn = T.alloc_local([VEC], accum)
                qn = T.alloc_local([VEC], accum)
                ex = T.alloc_local([VEC], accum)
                rx = T.alloc_local([VEC], accum)
                pv = T.alloc_local([VEC], accum)
                tv = T.alloc_local([VEC], accum)
                ov = T.alloc_local([VEC], dtype)
                sv = T.alloc_local([VEC], dtype)
                x = T.alloc_local([BC], accum)
                acc_g = T.alloc_fragment([BT, RROWS], accum)
                scratch = T.alloc_fragment([BT, BT], accum)
                acc = T.alloc_fragment([BT, K], accum)
                accv = T.alloc_fragment([BT, V], accum)

                if num_seqs == 1:
                    # One sequence of all the tokens: chunk ic starts at token 64 ic.
                    bos = ic * BT
                    rows = T.max(T.min(BT, total_tokens - bos), 0)
                else:
                    tiling.cumsum_offsets(cu, cum)
                    T.sync_threads()
                    live = cum[num_seqs]
                    bos, rows = locate_live_chunk(tiling, BT, ic, cu, cum, live)
                    T.sync_threads()
                kh = key_head(ihv, G)
                # The raw gate is staged in the first half of the prefix tile. Rows past the
                # tensor arrive as zeros; rows past the chunk are masked below.
                g_s = T.view(gc_s, [2 * BT, K], dtype)
                T.async_copy(g[0, bos : bos + BT, ihv, :], g_s[0:BT, :])
                chunk_step_sizes(bt_s, beta, bos, ihv, rows, beta_sigmoid, allow_neg_eigval)
                # Thread tx forms the factors of channel group cg of rows tx // CG + 16 s.
                cg = tx % CG
                c0 = cg * VEC
                swb = (cg >> 2) & 1
                # q and k are staged in the right-factor tile, free until the factors; rows
                # past the tensor arrive as zeros.
                T.async_copy(q[0, bos : bos + BT, kh, :], rf_s[0:BT, :])
                T.async_copy(k[0, bos : bos + BT, kh, :], rf_s[BT : 2 * BT, :])
                T.ptx_wait_group(0)
                T.sync_threads()

                # Gate prefix: channel tx % K, tokens HT * (tx // K) onward. The staged gate
                # goes to registers before any prefix is stored, so the prefix may take its
                # memory.
                chan = tx % K
                hh = tx // K
                # The FP32 per-channel tiles swap the halves of each 32 B channel group in every
                # other 128 B, so the factor pass's 16-lane row reads fill all banks.
                pchan = chan ^ (((chan >> 5) & 1) << 2)
                for t in T.unroll(HT):
                    dk[t] = T.cast(g_s[hh * HT + t, chan], accum)
                T.sync_threads()
                log_rate = T.alloc_var(accum)
                offset = T.alloc_var(accum)
                rate = T.alloc_var(accum)
                running = T.alloc_var(accum)
                log_rate = a[ihv]
                offset = bias[ihv * K + chan] if has_bias else T.float32(0)
                rate = T.exp(log_rate)
                running = T.float32(0)
                for t in T.unroll(HT):
                    token = hh * HT + t
                    decay = T.alloc_var(accum)
                    decay = log_decay(dk[t], log_rate, offset, bound, rate=rate)
                    running = running + T.if_then_else(token < rows, decay, 0.0)
                    dk[t] = running
                if hh == 0:
                    tot_s[chan] = running
                    for t in T.unroll(HT):
                        gc_s[t, pchan] = dk[t] * LOG2E
                    for b in T.unroll(NB // 2):
                        ref_s[b, pchan] = (dk[b * BC] + dk[b * BC + BC - 1]) * (0.5 * LOG2E)
                T.sync_threads()
                if hh == 1:
                    base = T.alloc_var(accum)
                    base = tot_s[chan]
                    for t in T.unroll(HT):
                        gc_s[HT + t, pchan] = (dk[t] + base) * LOG2E
                    cref = T.alloc_var(accum)
                    for b in T.unroll(NB // 2):
                        cref = (dk[b * BC] + dk[b * BC + BC - 1] + 2.0 * base) * (0.5 * LOG2E)
                        ref_s[NB // 2 + b, pchan] = cref
                    # The last row's prefix, padded rows adding nothing; cref is now c_3.
                    last = T.alloc_var(accum)
                    last = (dk[HT - 1] + base) * LOG2E
                    dec[ic, ihv, chan] = T.exp2(last)
                    tail_s[pchan] = T.exp2(last - cref)
                T.sync_threads()
                # The staged rows to registers, rows past the chunk as zeros, before the
                # factors take their memory.
                for s in T.unroll(NB):
                    r = tx // CG + BC * s
                    for e in T.vectorized(VEC):
                        qr[s * VEC + e] = rf_s[r, c0 + e]
                    for e in T.vectorized(VEC):
                        kr[s * VEC + e] = rf_s[BT + r, c0 + e]
                    for e in T.vectorized(VEC):
                        qr[s * VEC + e] = T.if_then_else(
                            r < rows, qr[s * VEC + e], T.cast(0, dtype)
                        )
                    for e in T.vectorized(VEC):
                        kr[s * VEC + e] = T.if_then_else(
                            r < rows, kr[s * VEC + e], T.cast(0, dtype)
                        )
                T.sync_threads()

                # Factors. Thread tx forms row r = tx // CG + 16 s of every row block s: left
                # factors x 2^(g - c_s) and every block b >= s's right factor k 2^(c_b - g), each
                # from its own exponent: c_b - g <= 0 for b > s, while 2^(c_b - c_s) can underflow
                # FP32 where the factor does not. A factor underflows only where its entries,
                # scaled by a left factor of at most 2^98 (times |scale| for the query's), stay
                # below 2^-28 (times |scale|). qg and the step-scaled gated key take 2^g directly,
                # and kg 2^(g_last - c_3) from the last block's right factor.
                for s in T.unroll(NB):
                    r = tx // CG + BC * s
                    nq = T.alloc_var(accum)
                    nk = T.alloc_var(accum)
                    nq = T.float32(0)
                    nk = T.float32(0)
                    for e in T.unroll(VEC):
                        nq = nq + T.cast(qr[s * VEC + e], accum) * T.cast(qr[s * VEC + e], accum)
                        nk = nk + T.cast(kr[s * VEC + e], accum) * T.cast(kr[s * VEC + e], accum)
                    for o in T.unroll(4):
                        nq = nq + T.shfl_xor(nq, 8 >> o)
                        nk = nk + T.shfl_xor(nk, 8 >> o)
                    nq = T.rsqrt(nq + L2NORM_EPS) * scale
                    nk = T.rsqrt(nk + L2NORM_EPS)
                    for h in T.unroll(2):
                        for e in T.vectorized(VEC // 2):
                            tv[h * (VEC // 2) + e] = gc_s[r, c0 + _half_off(h, swb, VEC) + e]
                    for h in T.unroll(2):
                        for e in T.vectorized(VEC // 2):
                            ex[h * (VEC // 2) + e] = ref_s[s, c0 + _half_off(h, swb, VEC) + e]
                    for e in T.unroll(VEC):
                        kn[e] = T.cast(kr[s * VEC + e], accum) * nk
                        qn[e] = T.cast(qr[s * VEC + e], accum) * nq
                        pv[e] = T.exp2(tv[e])
                        bkr[s * VEC + e] = T.cast(kn[e] * pv[e] * bt_s[r], dtype)
                        ov[e] = T.cast(qn[e] * pv[e], dtype)
                        rx[e] = kn[e] * T.exp2(ex[e] - tv[e])
                        pv[e] = T.exp2(tv[e] - ex[e])
                        qn[e] = qn[e] * pv[e]
                    if r < rows:
                        for e in T.vectorized(VEC):
                            qg[0, bos + r, ihv, c0 + e] = ov[e]
                    for e in T.vectorized(VEC):
                        lf_s[BT + r, c0 + e] = T.cast(qn[e], dtype)
                    for e in T.vectorized(VEC):
                        rf_s[_block_offset(s, BC) + r, c0 + e] = T.cast(rx[e], dtype)
                    for b in T.unroll(NB):
                        if b > s:
                            for h in T.unroll(2):
                                for e in T.vectorized(VEC // 2):
                                    ex[h * (VEC // 2) + e] = ref_s[
                                        b, c0 + _half_off(h, swb, VEC) + e
                                    ]
                            for e in T.unroll(VEC):
                                ex[e] = kn[e] * T.exp2(ex[e] - tv[e])
                            for e in T.vectorized(VEC):
                                rf_s[_block_offset(b, BC) + r, c0 + e] = T.cast(ex[e], dtype)
                    # kg = k 2^(g_last - g) = (k 2^(c_3 - g)) 2^(g_last - c_3). 2^(g_last - c_3)
                    # is at most 1. 2^(c_3 - g) is the last block's right factor: at most 1 for
                    # rows of earlier blocks; for its own rows c_3 - g is at most half the block's
                    # 15 decays of at least -9, so the factor is at most 2^(15 * 9 * log2(e) / 2) < 2^98.
                    for h in T.unroll(2):
                        for e in T.vectorized(VEC // 2):
                            tv[h * (VEC // 2) + e] = tail_s[c0 + _half_off(h, swb, VEC) + e]
                    for e in T.unroll(VEC):
                        if s < NB - 1:
                            ov[e] = T.cast(ex[e] * tv[e], dtype)
                        else:
                            ov[e] = T.cast(rx[e] * tv[e], dtype)
                        kn[e] = kn[e] * pv[e]
                    if r < rows:
                        for e in T.vectorized(VEC):
                            kg[0, bos + r, ihv, c0 + e] = ov[e]
                    for e in T.vectorized(VEC):
                        lf_s[r, c0 + e] = T.cast(kn[e], dtype)
                T.sync_threads()

                # Both Gram products, each staged in its fragment's own order in the activation
                # dtype, the key one already scaled to the coefficient -kk * beta.
                T.gemm(lf_s[0:BT, :], rf_s, acc_g, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(BT, RROWS):
                    sk_s[i, j] = T.cast(-acc_g[i, j] * bt_s[i], dtype)
                T.gemm(lf_s[BT : 2 * BT, :], rf_s, acc_g, transpose_B=True, clear_accum=True)
                # The factors' memory may go to the tiles below.
                T.sync_threads()
                T.async_copy(v[0, bos : bos + BT, ihv, :], bv_s)
                for i, j in T.Parallel(BT, RROWS):
                    sq_s[i, j] = T.cast(acc_g[i, j], dtype)
                for s in T.unroll(NB):
                    r = tx // CG + BC * s
                    for e in T.vectorized(VEC):
                        bk_s[r, c0 + e] = bkr[s * VEC + e]
                T.sync_threads()
                # Row block R's columns sit at 16 R (R + 1) / 2 of the products: the strictly lower
                # coefficient blocks, the diagonal blocks and the causal attention rows out.
                ac0 = (tx % (BT // lanes)) * lanes
                for step in T.unroll(BT // (threads // (BT // lanes))):
                    i = step * (threads // (BT // lanes)) + tx // (BT // lanes)
                    R = i // BC
                    src = _block_offset(R, BC) + ac0
                    inside = ac0 < BC * R + BC
                    for e in T.vectorized(lanes):
                        sv[e] = T.if_then_else(inside, sk_s[i, src + e], T.cast(0, dtype))
                    for e in T.vectorized(lanes):
                        m_s[i, ac0 + e] = T.if_then_else(ac0 < BC * R, sv[e], T.cast(0, dtype))
                    if ac0 // BC == R:
                        for e in T.unroll(lanes):
                            d_s[i, ac0 % BC + e] = T.if_then_else(
                                ac0 + e < i, T.cast(sv[e], accum), 0.0
                            )
                    for e in T.vectorized(lanes):
                        sv[e] = T.if_then_else(inside, sq_s[i, src + e], T.cast(0, dtype))
                    for e in T.unroll(lanes):
                        ov[e] = T.if_then_else(ac0 + e <= i, sv[e], T.cast(0, dtype))
                    if i < rows:
                        for e in T.vectorized(lanes):
                            aqk[0, bos + i, ihv, ac0 + e] = ov[e]
                T.ptx_wait_group(0)
                T.sync_threads()

                # The exact preparation's inverse, ``invert_coefficients``.
                # Thread tx < 64 forms column tx of the diagonal blocks' inverse and zeroes the
                # column's other blocks; the other warps scale the values meanwhile.
                if tx < BT:
                    for row in T.unroll(BT):
                        if row // BC != tx // BC:
                            p_s[row, tx] = T.cast(0, dtype)
                else:
                    for step in T.unroll(-(-BT * V // lanes // (threads - BT))):
                        idx = step * (threads - BT) + tx - BT
                        i = idx // (V // lanes)
                        j0v = idx % (V // lanes) * lanes
                        if idx < BT * V // lanes:
                            for e in T.vectorized(lanes):
                                sv[e] = bv_s[i, j0v + e]
                            for e in T.vectorized(lanes):
                                bv_s[i, j0v + e] = T.cast(
                                    T.if_then_else(i < rows, T.cast(sv[e], accum), 0.0) * bt_s[i],
                                    dtype,
                                )
                # Substitution writes each row of x before a later row reads it; the clear only
                # satisfies TileLang's buffer-initialization check.
                T.clear(x)
                invert_coefficients(tx, BC, BT, x, scratch, m_s, p_s, d_s, dtype)
                T.sync_threads()

                # WY products, staged back through their operand tiles for 16 B stores.
                T.clear(acc)
                T.gemm(p_s, bk_s, acc)
                T.clear(accv)
                T.gemm(p_s, bv_s, accv)
                T.sync_threads()
                T.copy(acc, bk_s)
                T.copy(accv, bv_s)
                T.sync_threads()
                j0 = (tx % row_threads) * lanes
                for step in T.unroll(BT // rows_per_pass):
                    i = step * rows_per_pass + tx // row_threads
                    if i < rows:
                        for e in T.vectorized(lanes):
                            w[0, bos + i, ihv, j0 + e] = bk_s[i, j0 + e]
                        for e in T.vectorized(lanes):
                            u[0, bos + i, ihv, j0 + e] = bv_s[i, j0 + e]

        return prepare_entry(
            body,
            total_tokens,
            num_seqs,
            heads,
            key_heads,
            K,
            V,
            dtype,
            raw,
            has_bias,
            q_stride,
            k_stride,
            v_stride,
            g_stride,
            beta_stride,
        )

    return build()
