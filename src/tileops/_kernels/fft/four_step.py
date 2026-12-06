"""The four-step FFT builders: one launch per factor of a decomposed transform."""

import math
from typing import Any

import tilelang
import tilelang.language as T

from tileops._kernels.fft._passes import (
    _JIT_OPTIONS,
    _dft,
    _dft_group,
    _each,
    _factor_passes,
    _factor_radix,
    _four_step_smem,
    _fs_slot,
    _fs_store,
    _gather16,
    _lane_split,
    _read_pairs,
    _read_scratch,
    _twiddle_exps,
    _twiddle_rotor,
    _write_perm16,
)

__all__: list[str] = []


@T.macro
def _four_step_middle(s_re, s_im, reg, cw, s_w2, lane, col, tw: int, row: int, grp: int, nf: int):
    """Pass 2 of a three-pass four-step factor; k1 = lane % 16, so a warp reads consecutive k1."""
    k1 = lane % 16
    m2 = lane // 16
    _read_scratch(s_re, s_im, reg, (k1 * row + m2) * tw + col, _factor_radix(nf) * tw, 16)
    T.sync_threads()  # every read of S1 is done before S2 overwrites it
    _dft(reg, 0, 16)
    _twiddle_rotor(reg, cw, 0, 16, s_w2[m2, 0], s_w2[m2, 1])
    _write_perm16(s_re, s_im, reg, (k1 * grp + m2) * tw + col, 16 * grp * tw)
    T.sync_threads()


@T.macro
def _four_step_last(s_re, s_im, reg, lane, col, tw: int, row: int, grp: int, nf: int):
    """The last pass's 16 // r radix-r transforms of a factor, read from S1, or S2 at three passes."""
    if _factor_passes(nf) == 2:
        base = lane * row * tw + col
        gstep = (nf // 16) * row * tw
    else:
        base = ((lane // 16) * (16 * grp) + (lane % 16) * grp) * tw + col
        gstep = _factor_radix(nf) * 16 * grp * tw
    _gather16(s_re, s_im, reg, base, gstep, tw, _factor_radix(nf))
    _dft_group(reg, _factor_radix(nf), 0)


def _split_block(bi, nx: int, ny: int) -> tuple:
    """grid.y and grid.z stop at 65535 blocks, so the batch shares grid.x with the tiles."""
    return bi % nx, bi // nx % ny, bi // (nx * ny)


def _build_four_step_a(factors: tuple, level: int, real_dtype: str) -> Any:
    """Column kernel *level* of a four-step plan: length-n1 transforms, twiddle, T[k_b][j_a]."""
    total = math.prod(factors)
    # n2: the stride (grid.x before tiling); outer: rows of n1 * n2 per batch element.
    n1 = factors[level - 1]
    n2 = math.prod(factors[level:])
    outer = math.prod(factors[: level - 1])
    rowlen = n1 * n2
    lanes = n1 // 16
    passes = _factor_passes(n1)
    twrows = len(_twiddle_exps(n1))
    if twrows > 2 * lanes:
        raise ValueError(
            f"factor {n1} needs {-(-twrows // lanes)} passes to stage {twrows} twiddle rows "
            f"over {lanes} lanes; the staging in _four_step_a_body writes out two"
        )

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(tw: int, row: int, grp: int = 0):
        """Build for *tw* columns per CTA and strides *row*, *grp*; two passes ignore grp."""

        @T.macro
        def _fs_power(dst, src, tmp, s_tw, col, base: int, e: int):
            """dst = src times the e'th tabulated power of one half of u; e = 0 is a copy."""
            if e == 0:
                dst[0] = src[0]
                dst[1] = src[1]
            else:
                for v in T.vectorized(2):
                    tmp[v] = s_tw[base + e - 1, col, v]
                dst[0] = src[0] * tmp[0] - src[1] * tmp[1]
                dst[1] = src[0] * tmp[1] + src[1] * tmp[0]

        @T.macro
        def _four_step_a_out(
            out_pair,
            s_tw,
            col,
            reg,
            st,
            tmp,
            twb,
            twg,
            twk,
            bb,
            out0,
            ogstep,
            okstep,
            r: int,
            pbase: int,
            i: int,
        ):
            """Output u = p + 4q of kernel A's last pass, twiddled by ``twb * P_p * Q_q``; p = i // 4."""
            pw = i // 4
            qw = i % 4
            if qw == 0:
                _fs_power(twg, twb, tmp, s_tw, col, pbase, pw)
            _fs_power(twk, twg, tmp, s_tw, col, pbase + 3, qw)
            st[0] = reg[_fs_slot(pw, qw, r), 0] * twk[0] - reg[_fs_slot(pw, qw, r), 1] * twk[1]
            st[1] = reg[_fs_slot(pw, qw, r), 0] * twk[1] + reg[_fs_slot(pw, qw, r), 1] * twk[0]
            _fs_store(out_pair, st, bb, out0, ogstep, okstep, r, pw, qw)

        @T.macro
        def _four_step_a_body(
            x_pair,
            w1lut,
            w2lut,
            twlut,
            t_pair,
            bx,
            by,
            bb,
            tw: int,
            row: int,
            grp: int,
            rowlen: int,
            n1: int,
            n2: int,
            real_dtype: str,
        ):
            """Kernel A: the column pass, the four-step twiddle, and the store to T.

            A CTA runs ``tw`` columns; with ``col = t % tw`` fastest, both global accesses coalesce.
            """
            t = T.get_thread_binding()
            col = t % tw
            lane = t // tw
            ja = bx * tw + col
            reg = T.alloc_local((16, 2), real_dtype)
            st = T.alloc_local((2,), real_dtype)
            tmp = T.alloc_local((2,), real_dtype)
            # twb: per-lane four-step base; twg = twb * P_p; twk = twg * Q_q.
            cw = T.alloc_local((2,), real_dtype)
            twb = T.alloc_local((2,), real_dtype)
            twg = T.alloc_local((2,), real_dtype)
            twk = T.alloc_local((2,), real_dtype)
            pq = T.alloc_local((2,), real_dtype)
            s_re = T.alloc_shared((_four_step_smem(n1, tw, row, grp),), real_dtype)
            s_im = T.alloc_shared((_four_step_smem(n1, tw, row, grp),), real_dtype)
            s_w1 = T.alloc_shared((n1 // 16, 2), real_dtype)
            if _factor_passes(n1) == 3:
                s_w2 = T.alloc_shared((_factor_radix(n1), 2), real_dtype)
            s_tw = T.alloc_shared((len(_twiddle_exps(n1)), tw, 2), real_dtype)
            if t < n1 // 16:
                for v in T.vectorized(2):
                    s_w1[t, v] = w1lut[t, v]
            if _factor_passes(n1) == 3:  # noqa: SIM102
                if t < _factor_radix(n1):
                    for v in T.vectorized(2):
                        s_w2[t, v] = w2lut[t, v]
            # A factor below 256 has fewer lanes than table rows and needs a second pass.
            if t < len(_twiddle_exps(n1)) * tw:
                for v in T.vectorized(2):
                    s_tw[lane, col, v] = twlut[lane, bx * tw + col, v]
            if len(_twiddle_exps(n1)) > n1 // 16:  # noqa: SIM102
                if lane + n1 // 16 < len(_twiddle_exps(n1)):
                    for v in T.vectorized(2):
                        s_tw[lane + n1 // 16, col, v] = twlut[lane + n1 // 16, bx * tw + col, v]
            T.sync_threads()

            # pass 1: read x[(j*lanes + lane)*n2 + j_a], DFT16, twiddle W_n1^(lane*k1)
            _read_pairs(x_pair, reg, bb, by * rowlen + lane * n2 + ja, (n1 // 16) * n2, 16)
            _dft(reg, 0, 16)
            for v in T.vectorized(2):
                st[v] = s_w1[lane, v]
            _twiddle_rotor(reg, cw, 0, 16, st[0], st[1])
            _write_perm16(s_re, s_im, reg, lane * tw + col, row * tw)
            T.sync_threads()

            if _factor_passes(n1) == 3:
                _four_step_middle(s_re, s_im, reg, cw, s_w2, lane, col, tw, row, grp, n1)

            # twb = W_rowlen^(j_a*lane) = W^(j_a*l) * W^(s*j_a*h), lane = l + s*h.
            for v in T.vectorized(2):
                pq[v] = s_tw[lane % _lane_split(n1), col, v]
            for v in T.vectorized(2):
                st[v] = s_tw[_lane_split(n1) + lane // _lane_split(n1), col, v]
            twb[0] = pq[0] * st[0] - pq[1] * st[1]
            twb[1] = pq[0] * st[1] + pq[1] * st[0]

            # Last pass, twiddle, and the store to T[k_b][j_a].
            _four_step_last(s_re, s_im, reg, lane, col, tw, row, grp, n1)
            _each(
                _four_step_a_out,
                (
                    t_pair,
                    s_tw,
                    col,
                    reg,
                    st,
                    tmp,
                    twb,
                    twg,
                    twk,
                    bb,
                    by * rowlen + lane * n2 + ja,
                    (n1 // 16) * n2,
                    (n1 // 16) * 16 // _factor_radix(n1) * n2,
                    _factor_radix(n1),
                    _lane_split(n1) + (n1 // 16) // _lane_split(n1),
                ),
                0,
                16,
            )

        batch = T.dynamic("batch")
        geom = (tw, row, grp, rowlen, n1, n2, real_dtype)
        nx = n2 // tw

        if passes == 2:

            @T.prim_func
            def main(
                x_pair: T.Tensor((batch, total, 2), real_dtype),
                w1lut: T.Tensor((n1, 2), real_dtype),
                twlut: T.Tensor((twrows, n2, 2), real_dtype),
                t_pair: T.Tensor((batch, total, 2), real_dtype),
            ):
                with T.Kernel(nx * outer * batch, threads=tw * lanes) as bi:
                    bx, by, bb = _split_block(bi, nx, outer)
                    _four_step_a_body(x_pair, w1lut, w1lut, twlut, t_pair, bx, by, bb, *geom)

        else:

            @T.prim_func
            def main(
                x_pair: T.Tensor((batch, total, 2), real_dtype),
                w1lut: T.Tensor((n1, 2), real_dtype),
                w2lut: T.Tensor((_factor_radix(n1), 2), real_dtype),
                twlut: T.Tensor((twrows, n2, 2), real_dtype),
                t_pair: T.Tensor((batch, total, 2), real_dtype),
            ):
                with T.Kernel(nx * outer * batch, threads=tw * lanes) as bi:
                    bx, by, bb = _split_block(bi, nx, outer)
                    _four_step_a_body(x_pair, w1lut, w2lut, twlut, t_pair, bx, by, bb, *geom)

        return main

    return _func


def _build_four_step_b(factors: tuple, real_dtype: str) -> Any:
    """The row kernel of a four-step plan: row transforms stored to X[k_a*out_stride + k_b]."""
    total = math.prod(factors)
    # The first factor is tiled: its output digit has stride 1.
    nf = factors[-1]
    tiled = factors[0]
    mid = math.prod(factors[1:-1])
    row_stride = math.prod(factors[1:])
    out_stride = math.prod(factors[:-1])
    lanes = nf // 16
    passes = _factor_passes(nf)

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(tw: int, row: int, grp: int = 0):
        """Build for *tw* transforms per CTA and strides *row*, *grp*; two passes ignore grp."""

        @T.macro
        def _four_step_b_out(out_pair, reg, st, bb, out0, ogstep, okstep, r: int, i: int):
            """Output u = p + 4q of kernel B's last pass, p = i // 4 and q = i % 4; no twiddle."""
            st[0] = reg[_fs_slot(i // 4, i % 4, r), 0]
            st[1] = reg[_fs_slot(i // 4, i % 4, r), 1]
            _fs_store(out_pair, st, bb, out0, ogstep, okstep, r, i // 4, i % 4)

        @T.macro
        def _four_step_b_body(
            t_pair,
            w1lut,
            w2lut,
            y_pair,
            bx,
            by,
            bb,
            tw: int,
            row: int,
            grp: int,
            nf: int,
            tiled: int,
            row_stride: int,
            out_stride: int,
            real_dtype: str,
        ):
            """Kernel B: the row pass over T[k_b][:] and the store to natural order; no twiddle."""
            t = T.get_thread_binding()
            col = t % tw
            lane = t // tw
            kb = bx * tw + col
            reg = T.alloc_local((16, 2), real_dtype)
            st = T.alloc_local((2,), real_dtype)
            cw = T.alloc_local((2,), real_dtype)
            s_re = T.alloc_shared((_four_step_smem(nf, tw, row, grp),), real_dtype)
            s_im = T.alloc_shared((_four_step_smem(nf, tw, row, grp),), real_dtype)
            s_w1 = T.alloc_shared((nf // 16, 2), real_dtype)
            if _factor_passes(nf) == 3:
                s_w2 = T.alloc_shared((_factor_radix(nf), 2), real_dtype)
            if t < nf // 16:
                for v in T.vectorized(2):
                    s_w1[t, v] = w1lut[t, v]
            if _factor_passes(nf) == 3:  # noqa: SIM102
                if t < _factor_radix(nf):
                    for v in T.vectorized(2):
                        s_w2[t, v] = w2lut[t, v]
            T.sync_threads()

            # pass 1: read T[k_b][j*lanes + lane], DFT16, twiddle W_nf^(lane*k1)
            _read_pairs(t_pair, reg, bb, kb * row_stride + by * nf + lane, nf // 16, 16)
            _dft(reg, 0, 16)
            for v in T.vectorized(2):
                st[v] = s_w1[lane, v]
            _twiddle_rotor(reg, cw, 0, 16, st[0], st[1])
            _write_perm16(s_re, s_im, reg, lane * tw + col, row * tw)
            T.sync_threads()

            if _factor_passes(nf) == 3:
                _four_step_middle(s_re, s_im, reg, cw, s_w2, lane, col, tw, row, grp, nf)

            # Last pass and the store to X[k_a*out_stride + k_b].
            _four_step_last(s_re, s_im, reg, lane, col, tw, row, grp, nf)
            _each(
                _four_step_b_out,
                (
                    y_pair,
                    reg,
                    st,
                    bb,
                    lane * out_stride + by * tiled + kb,
                    (nf // 16) * out_stride,
                    (nf // 16) * 16 // _factor_radix(nf) * out_stride,
                    _factor_radix(nf),
                ),
                0,
                16,
            )

        batch = T.dynamic("batch")
        geom = (tw, row, grp, nf, tiled, row_stride, out_stride, real_dtype)
        nx = tiled // tw

        if passes == 2:

            @T.prim_func
            def main(
                t_pair: T.Tensor((batch, total, 2), real_dtype),
                w1lut: T.Tensor((nf, 2), real_dtype),
                y_pair: T.Tensor((batch, total, 2), real_dtype),
            ):
                with T.Kernel(nx * mid * batch, threads=tw * lanes) as bi:
                    bx, by, bb = _split_block(bi, nx, mid)
                    _four_step_b_body(t_pair, w1lut, w1lut, y_pair, bx, by, bb, *geom)

        else:

            @T.prim_func
            def main(
                t_pair: T.Tensor((batch, total, 2), real_dtype),
                w1lut: T.Tensor((nf, 2), real_dtype),
                w2lut: T.Tensor((_factor_radix(nf), 2), real_dtype),
                y_pair: T.Tensor((batch, total, 2), real_dtype),
            ):
                with T.Kernel(nx * mid * batch, threads=tw * lanes) as bi:
                    bx, by, bb = _split_block(bi, nx, mid)
                    _four_step_b_body(t_pair, w1lut, w2lut, y_pair, bx, by, bb, *geom)

        return main

    return _func
