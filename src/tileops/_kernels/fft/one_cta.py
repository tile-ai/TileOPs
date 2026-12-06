"""The one-CTA FFT builders: a whole transform per thread block."""

from typing import Any

import tilelang
import tilelang.language as T

from tileops._kernels.fft._passes import (
    _JIT_OPTIONS,
    _dft,
    _dft_group,
    _each,
    _four_pass_rows,
    _gather16,
    _perm,
    _read_lane,
    _read_pairs,
    _read_scratch,
    _root,
    _twiddle_rotor,
    _write_lane,
    _write_out,
    _write_perm16,
)

__all__: list[str] = []


def _build_tiny(n: int, ept: int, real_dtype: str) -> Any:
    """The shuffle-only kernel for n <= 32, *ept* values per thread."""
    lanes = n // ept

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(row: int, grp: int):
        def _bit_reverse(position, bits: int):
            """*position* with its *bits* low bits reversed, as a straight-line expression."""
            total = ((position // 1) % 2) * (1 << (bits - 1))
            for bit in range(1, bits):
                total = total + ((position // (1 << bit)) % 2) * (1 << (bits - 1 - bit))
            return total

        @T.macro
        def _tiny_twiddle(w, index, size: int, e: int):
            """Select a stage twiddle into a buffer that survives the macro boundary."""
            if e < size // 2:
                if index % (size // 2) == e:
                    w[0] = _root(e, size)[0]
                    w[1] = _root(e, size)[1]
                _tiny_twiddle(w, index, size, e + 1)

        @T.macro
        def _tiny_butterfly(reg, tmp, pair, diff, lane, size: int, lanes: int, q: int):
            """One DIF butterfly of slot q against its partner *size* / 2 away, by shuffle or register.

            ``pair`` is dead once ``diff`` is formed, so it then carries the twiddle.
            """
            if size // 2 < lanes:
                pair[0] = T.shfl_xor(tmp[q, 0], size // 2, width=lanes)
                pair[1] = T.shfl_xor(tmp[q, 1], size // 2, width=lanes)
            else:
                pair[0] = tmp[q ^ (size // 2 // lanes), 0]
                pair[1] = tmp[q ^ (size // 2 // lanes), 1]
            if (q * lanes + lane) % size < size // 2:
                reg[q, 0] = tmp[q, 0] + pair[0]
                reg[q, 1] = tmp[q, 1] + pair[1]
            else:
                diff[0] = pair[0] - tmp[q, 0]
                diff[1] = pair[1] - tmp[q, 1]
                pair[0] = 1.0
                pair[1] = 0.0
                _tiny_twiddle(pair, q * lanes + lane, size, 1)
                reg[q, 0] = diff[0] * pair[0] - diff[1] * pair[1]
                reg[q, 1] = diff[0] * pair[1] + diff[1] * pair[0]

        @T.macro
        def _tiny_network(reg, tmp, pair, diff, lane, n: int, lanes: int, ept: int):
            """Apply the DIF stages recursively, each over a copy of the register file."""
            if n >= 2:
                for k in T.unroll(ept):
                    tmp[k, 0] = reg[k, 0]
                    tmp[k, 1] = reg[k, 1]
                _each(_tiny_butterfly, (reg, tmp, pair, diff, lane, n, lanes), 0, ept)
                _tiny_network(reg, tmp, pair, diff, lane, n // 2, lanes, ept)

        @T.macro
        def _tiny_reverse_one(reg, tmp, io, pair, lane, lanes: int, ept: int, bits: int, q: int):
            """Gather slot q's bit-reversed output; both halves are shuffled and picked by an ``if``."""
            for j in T.unroll(2 * ept):
                io[j] = T.tvm_warp_shuffle(
                    T.uint32(0xFFFFFFFF),
                    tmp[j // 2, j % 2],
                    _bit_reverse(q * lanes + lane, bits) % lanes,
                    lanes,
                    32,
                )
            pair[0] = io[0]
            pair[1] = io[1]
            # Nested: `and` would build a runtime T.And instead of folding the ept test.
            if ept == 2:  # noqa: SIM102
                if _bit_reverse(q * lanes + lane, bits) // lanes == 1:
                    pair[0] = io[2]
                    pair[1] = io[3]
            reg[q, 0] = pair[0]
            reg[q, 1] = pair[1]

        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            x_pair: T.Tensor((batch, n, 2), real_dtype),
            wlut: T.Tensor((n, 2), real_dtype),
            w2lut: T.Tensor((1, 2), real_dtype),
            y_pair: T.Tensor((batch, n, 2), real_dtype),
        ):
            with T.Kernel(T.ceildiv(batch * n, 256 * ept), threads=256) as bx:
                tx = T.get_thread_binding()
                reg = T.alloc_local((ept, 2), real_dtype)
                tmp = T.alloc_local((ept, 2), real_dtype)
                io = T.alloc_local((ept * 2,), real_dtype)
                pair = T.alloc_local((2,), real_dtype)
                diff = T.alloc_local((2,), real_dtype)

                global_lane = bx * 256 + tx
                bb = global_lane // lanes
                lane = global_lane % lanes
                if bb < batch:
                    for v in T.vectorized(2):
                        reg[0, v] = x_pair[bb, 0 * lanes + lane, v]
                    if ept == 2:
                        for v in T.vectorized(2):
                            reg[1, v] = x_pair[bb, 1 * lanes + lane, v]
                    _tiny_network(reg, tmp, pair, diff, lane, n, lanes, ept)
                    for k in T.unroll(ept):
                        tmp[k, 0] = reg[k, 0]
                        tmp[k, 1] = reg[k, 1]
                    _each(
                        _tiny_reverse_one,
                        (reg, tmp, io, pair, lane, lanes, ept, n.bit_length() - 1),
                        0,
                        ept,
                    )
                    for v in T.vectorized(2):
                        y_pair[bb, 0 * lanes + lane, v] = reg[0, v]
                    if ept == 2:
                        for v in T.vectorized(2):
                            y_pair[bb, 1 * lanes + lane, v] = reg[1, v]

        return main

    return _func


def _build_warp8(n: int, real_dtype: str) -> Any:
    """The register-DFT8 kernel for n = 64 or 128; a transform's lanes stay in one warp."""
    lanes = n // 8
    transforms = 64 // lanes
    # The added lane clears the transpose's bank conflict.
    stride = lanes + 1

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(row: int, grp: int):
        @T.macro
        def _warp8_last_128(y_pair, reg, pair, bb, k1, half, real_dtype: str, q: int):
            """One output pair of n = 128's final radix-2 combine, by warp shuffle."""
            pair[0] = T.shfl_xor(reg[_perm(q, 8), 0], 1)
            pair[1] = T.shfl_xor(reg[_perm(q, 8), 1], 1)
            er = T.alloc_var(real_dtype)
            ei = T.alloc_var(real_dtype)
            orr = T.alloc_var(real_dtype)
            oi = T.alloc_var(real_dtype)
            if half == 0:
                er = reg[_perm(q, 8), 0]
                ei = reg[_perm(q, 8), 1]
                orr = pair[0]
                oi = pair[1]
            else:
                er = pair[0]
                ei = pair[1]
                orr = reg[_perm(q, 8), 0]
                oi = reg[_perm(q, 8), 1]
            tr = orr * _root(q, 16)[0] - oi * _root(q, 16)[1]
            ti = orr * _root(q, 16)[1] + oi * _root(q, 16)[0]
            if half == 0:
                pair[0] = er + tr
                pair[1] = ei + ti
            else:
                pair[0] = er - tr
                pair[1] = ei - ti
            for v in T.vectorized(2):
                y_pair[bb, k1 + 8 * q + half * 64, v] = pair[v]

        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            x_pair: T.Tensor((batch, n, 2), real_dtype),
            wlut: T.Tensor((n, 2), real_dtype),
            w2lut: T.Tensor((1, 2), real_dtype),
            y_pair: T.Tensor((batch, n, 2), real_dtype),
        ):
            with T.Kernel(T.ceildiv(batch, transforms), threads=64) as bx:
                tx = T.get_thread_binding()
                reg = T.alloc_local((8, 2), real_dtype)
                cw = T.alloc_local((2,), real_dtype)
                pair = T.alloc_local((2,), real_dtype)
                s_re = T.alloc_shared((transforms * 8 * stride,), real_dtype)
                s_im = T.alloc_shared((transforms * 8 * stride,), real_dtype)
                s_tw = T.alloc_shared((lanes, 2), real_dtype)

                if tx < lanes:
                    for v in T.vectorized(2):
                        s_tw[tx, v] = wlut[tx, v]
                T.sync_threads()
                group = tx // lanes
                lane = tx % lanes
                bb = bx * transforms + group
                group_base = group * (8 * stride)
                if n == 128:
                    k1 = lane // 2
                    half = lane % 2
                # pass 1: DFT8, twiddle, transpose into shared memory
                if bb < batch:
                    _read_pairs(x_pair, reg, bb, lane, lanes, 8)
                    _dft(reg, 0, 8)
                    w1r = s_tw[lane, 0]
                    w1i = s_tw[lane, 1]
                    _twiddle_rotor(reg, cw, 0, 8, w1r, w1i)
                    _write_lane(s_re, s_im, reg, group_base, stride, lane, 8, 8)
                T.sync_warp()
                # pass 2: DFT8; n = 128 then combines its two halves by radix 2
                if bb < batch:
                    if n == 64:
                        _read_lane(s_re, s_im, reg, group_base, lane, stride, 8)
                        _dft(reg, 0, 8)
                        _write_out(y_pair, reg, pair, bb, lane, 8, 8, 8)
                    else:
                        for k in T.unroll(8):
                            reg[k, 0] = s_re[group_base + k1 * stride + 2 * k + half]
                            reg[k, 1] = s_im[group_base + k1 * stride + 2 * k + half]
                        _dft(reg, 0, 8)
                        _each(_warp8_last_128, (y_pair, reg, pair, bb, k1, half, real_dtype), 0, 8)

        return main

    return _func


def _build_packed_256(real_dtype: str) -> Any:
    """The packed n=256 kernel: two 16x16 transforms per 32-thread CTA."""

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(row: int, grp: int):
        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            x_pair: T.Tensor((batch, 256, 2), real_dtype),
            wlut: T.Tensor((256, 2), real_dtype),
            w2lut: T.Tensor((1, 2), real_dtype),
            y_pair: T.Tensor((batch, 256, 2), real_dtype),
        ):
            with T.Kernel(T.ceildiv(batch, 2), threads=32) as bx:
                tx = T.get_thread_binding()
                reg = T.alloc_local((16, 2), real_dtype)
                st = T.alloc_local((2,), real_dtype)
                cw = T.alloc_local((2,), real_dtype)
                s_re = T.alloc_shared((544,), real_dtype)
                s_im = T.alloc_shared((544,), real_dtype)

                tid = tx // 16
                lane = tx % 16
                bb = bx * 2 + tid
                xbase = tid * 272
                # pass 1: DFT16 down the columns into shared memory
                if bb < batch:
                    _read_pairs(x_pair, reg, bb, lane, 16, 16)
                    _dft(reg, 0, 16)
                    for v in T.vectorized(2):
                        st[v] = wlut[lane, v]
                    _twiddle_rotor(reg, cw, 0, 16, st[0], st[1])
                    _write_lane(s_re, s_im, reg, xbase, 17, lane, 16, 16)
                T.sync_threads()
                # pass 2: DFT16 along the rows, stored in order
                if bb < batch:
                    _read_lane(s_re, s_im, reg, xbase, lane, 17, 16)
                    _dft(reg, 0, 16)
                    _write_out(y_pair, reg, st, bb, lane, 16, 16, 16)

        return main

    return _func


def _build_packed_512(table_limit: int, real_dtype: str) -> Any:
    """The packed n=512 kernel: three radix-8 passes; *table_limit* primitives are read directly."""
    pack = 2 if table_limit == 64 else 1

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(row: int, grp: int):
        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            x_pair: T.Tensor((batch, 512, 2), real_dtype),
            wlut: T.Tensor((512, 2), real_dtype),
            w2lut: T.Tensor((2, 2), real_dtype),
            y_pair: T.Tensor((batch, 512, 2), real_dtype),
        ):
            with T.Kernel(T.ceildiv(batch, pack), threads=64 * pack) as bx:
                tx = T.get_thread_binding()
                reg = T.alloc_local((16, 2), real_dtype)
                st = T.alloc_local((2,), real_dtype)
                cw = T.alloc_local((2,), real_dtype)
                s_re = T.alloc_shared((576 * pack,), real_dtype)
                s_im = T.alloc_shared((576 * pack,), real_dtype)
                tw_r = T.alloc_shared((72,), real_dtype)
                tw_i = T.alloc_shared((72,), real_dtype)

                # Rows 0..63: W_512^k for pass 1; 64..71: the stride-8 subsample for
                # pass 2. A 64-thread block derives rows 48..63 by one multiplication.
                if tx < table_limit:
                    for v in T.vectorized(2):
                        st[v] = wlut[tx, v]
                    tw_r[tx] = st[0]
                    tw_i[tx] = st[1]
                    if tx % 8 == 0:
                        tw_r[64 + tx // 8] = st[0]
                        tw_i[64 + tx // 8] = st[1]
                T.sync_threads()
                if table_limit == 48:
                    if tx >= 48 and tx < 64:
                        st[0] = (
                            tw_r[tx - 48] * _root(48, 512)[0] - tw_i[tx - 48] * _root(48, 512)[1]
                        )
                        st[1] = (
                            tw_r[tx - 48] * _root(48, 512)[1] + tw_i[tx - 48] * _root(48, 512)[0]
                        )
                        tw_r[tx] = st[0]
                        tw_i[tx] = st[1]
                        if tx % 8 == 0:
                            tw_r[64 + tx // 8] = st[0]
                            tw_i[64 + tx // 8] = st[1]
                    T.sync_threads()
                tid = tx // 64
                lane = tx % 64
                bb = bx * pack + tid
                xbase = tid * 576
                # pass 1
                if bb < batch:
                    _read_pairs(x_pair, reg, bb, lane, 64, 8)
                    _dft(reg, 0, 8)
                    _twiddle_rotor(reg, cw, 0, 8, tw_r[lane], tw_i[lane])
                    _write_lane(s_re, s_im, reg, xbase, 72, lane, 8, 8)
                T.sync_threads()
                k1 = lane // 8
                q = lane % 8
                # pass 2, stored as the 9-wide runs pass 3 reads
                if bb < batch:
                    for k in T.unroll(8):
                        reg[k, 0] = s_re[xbase + k1 * 72 + q + k * 8]
                        reg[k, 1] = s_im[xbase + k1 * 72 + q + k * 8]
                    _dft(reg, 0, 8)
                    _twiddle_rotor(reg, cw, 0, 8, tw_r[64 + q], tw_i[64 + q])
                    for k in T.unroll(8):
                        s_re[xbase + k * 72 + k1 * 9 + q] = reg[_perm(k, 8), 0]
                        s_im[xbase + k * 72 + k1 * 9 + q] = reg[_perm(k, 8), 1]
                T.sync_threads()
                # pass 3, stored in natural order
                if bb < batch:
                    base3 = xbase + (lane // 8) * 72 + (lane % 8) * 9
                    _read_scratch(s_re, s_im, reg, base3, 1, 8)
                    _dft(reg, 0, 8)
                    _write_out(y_pair, reg, st, bb, lane, 64, 8, 8)

        return main

    return _func


def _build_three_pass(n: int, real_dtype: str) -> Any:
    """The n = 1024-4096 kernel: two radix-16 passes, then 16 // r3 radix-r3 ones."""
    r3 = n // 256

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(row: int, grp: int):
        """Build for S1 row stride *row* and S2 group stride *grp*, in reals."""
        smem_floats = max(16 * row, 16 * 16 * grp)
        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            x_pair: T.Tensor((batch, n, 2), real_dtype),
            wlut: T.Tensor((n, 2), real_dtype),
            w2lut: T.Tensor((r3, 2), real_dtype),
            y_pair: T.Tensor((batch, n, 2), real_dtype),
        ):
            with T.Kernel(batch, threads=n // 16) as bb:
                tx = T.get_thread_binding()
                reg = T.alloc_local((16, 2), real_dtype)
                st = T.alloc_local((2,), real_dtype)
                cw = T.alloc_local((2,), real_dtype)
                s_re = T.alloc_shared((smem_floats,), real_dtype)
                s_im = T.alloc_shared((smem_floats,), real_dtype)
                # Staged once per block; read from global they are r3 apart.
                s_w2 = T.alloc_shared((r3, 2), real_dtype)
                if tx < r3:
                    for v in T.vectorized(2):
                        s_w2[tx, v] = w2lut[tx, v]
                T.sync_threads()

                # pass 1: read x[n1*(n/16) + tx], DFT16 over n1, twiddle W_n^(tx*k1), to S1[k1][tx]
                _read_pairs(x_pair, reg, bb, tx, n // 16, 16)
                _dft(reg, 0, 16)
                for v in T.vectorized(2):
                    st[v] = wlut[tx, v]
                _twiddle_rotor(reg, cw, 0, 16, st[0], st[1])
                _write_perm16(s_re, s_im, reg, tx, row)
                T.sync_threads()

                # pass 2: k1 = tx // r3, m2 = tx % r3; DFT16 over m1; twiddle W_(n/16)^(m2*k1')
                k1 = tx // r3
                m2 = tx % r3
                _read_scratch(s_re, s_im, reg, k1 * row + m2, r3, 16)
                T.sync_threads()  # every read of S1 is done before S2 overwrites it
                _dft(reg, 0, 16)
                _twiddle_rotor(reg, cw, 0, 16, s_w2[m2, 0], s_w2[m2, 1])
                _write_perm16(s_re, s_im, reg, k1 * grp + m2, 16 * grp)
                T.sync_threads()

                # pass 3: k1' = tx // 16 plus r3 per group, k1 = tx % 16; 16 // r3
                # DFTs of r3 over m2, stored to (tx + g*n/16) + 256*k.
                _gather16(
                    s_re, s_im, reg, (tx // 16) * (16 * grp) + (tx % 16) * grp, r3 * 16 * grp, 1, r3
                )
                _dft_group(reg, r3, 0)
                for k in T.unroll(16):
                    st[0] = reg[(k // r3) * r3 + _perm(k % r3, r3), 0]
                    st[1] = reg[(k // r3) * r3 + _perm(k % r3, r3), 1]
                    for v in T.vectorized(2):
                        y_pair[bb, tx + (k // r3) * (n // 16) + 256 * (k % r3), v] = st[v]

        return main

    return _func


def _build_four_pass(n: int, real_dtype: str) -> Any:
    """The n = 8192 or 16384 kernel: three radix-16 passes, then a combine by warp shuffle."""
    a2 = n // 256
    a3 = n // 4096
    row1, row2 = _four_pass_rows(n)

    @tilelang.jit(**_JIT_OPTIONS)
    def _func(row: int, grp: int):
        @T.macro
        def _pass4_gathers(vals, reg, tx, m3, r: int, k: int, j: int):
            """Lane j onward of the r values a k2-group needs, each out of its own lane."""
            if j < r:
                vals[j, 0] = T.tvm_warp_shuffle(
                    T.uint32(0xFFFFFFFF), reg[_perm(k, 16), 0], tx - m3 + j, r, 32
                )
                vals[j, 1] = T.tvm_warp_shuffle(
                    T.uint32(0xFFFFFFFF), reg[_perm(k, 16), 1], tx - m3 + j, r, 32
                )
                _pass4_gathers(vals, reg, tx, m3, r, k, j + 1)

        @T.macro
        def _pass4_pick(st, vals, m3, r: int, j: int):
            """Slot j onward of the runtime pick; m3 is a scalar, so this is an if chain."""
            if j < r:
                if m3 == j:
                    st[0] = vals[j, 0]
                    st[1] = vals[j, 1]
                _pass4_pick(st, vals, m3, r, j + 1)

        @T.macro
        def _pass4_shuffle_one(y_pair, reg, vals, st, bb, tx, k2, m3, r: int, k: int):
            """Gather and combine one final-pass output without a dynamic register index."""
            _pass4_gathers(vals, reg, tx, m3, r, k, 0)
            _dft(vals, 0, r)
            st[0] = vals[0, 0]
            st[1] = vals[0, 1]
            _pass4_pick(st, vals, m3, r, 1)
            idx = k2 + 256 * k + 4096 * m3
            for v in T.vectorized(2):
                y_pair[bb, idx, v] = st[v]

        batch = T.dynamic("batch")

        @T.prim_func
        def main(
            x_pair: T.Tensor((batch, n, 2), real_dtype),
            wlut: T.Tensor((n, 2), real_dtype),
            w2lut: T.Tensor((a2, 2), real_dtype),
            y_pair: T.Tensor((batch, n, 2), real_dtype),
        ):
            with T.Kernel(batch, threads=n // 16) as bb:
                tx = T.get_thread_binding()
                reg = T.alloc_local((16, 2), real_dtype)
                st = T.alloc_local((2,), real_dtype)
                cw = T.alloc_local((2,), real_dtype)
                # Scratch for the final radix-2 or radix-4 shuffle gather.
                vals = T.alloc_local((4, 2), real_dtype)
                s_re = T.alloc_shared((max(16 * row1, 256 * row2),), real_dtype)
                s_im = T.alloc_shared((max(16 * row1, 256 * row2),), real_dtype)
                # s_w3 is the stride-16 subsample of the pass-2 table. Split re/im:
                # an interleaved (32, 2) read puts a warp's 32 addresses in 16 banks.
                s_w2_re = T.alloc_shared((a2,), real_dtype)
                s_w2_im = T.alloc_shared((a2,), real_dtype)
                s_w3_re = T.alloc_shared((a3,), real_dtype)
                s_w3_im = T.alloc_shared((a3,), real_dtype)
                if tx < a2:
                    s_w2_re[tx] = w2lut[tx, 0]
                    s_w2_im[tx] = w2lut[tx, 1]
                if tx < a3:
                    s_w3_re[tx] = w2lut[16 * tx, 0]
                    s_w3_im[tx] = w2lut[16 * tx, 1]
                T.sync_threads()

                # pass 1: read x[k*(n/16) + tx], DFT16 over n1, twiddle W_n^(tx*k1), to S1[k1][tx]
                _read_pairs(x_pair, reg, bb, tx, n // 16, 16)
                _dft(reg, 0, 16)
                for v in T.vectorized(2):
                    st[v] = wlut[tx, v]
                _twiddle_rotor(reg, cw, 0, 16, st[0], st[1])
                _write_perm16(s_re, s_im, reg, tx, row1)
                T.sync_threads()

                # pass 2: k1 = tx // a2, m2 = tx % a2; DFT16 over m1; twiddle W_(n/16)^(m2*k1)
                k1 = tx // a2
                m2 = tx % a2
                _read_scratch(s_re, s_im, reg, k1 * row1 + m2, a2, 16)
                T.sync_threads()  # every read of S1 is done before S2 overwrites it
                _dft(reg, 0, 16)
                _twiddle_rotor(reg, cw, 0, 16, s_w2_re[m2], s_w2_im[m2])
                _write_perm16(s_re, s_im, reg, k1 * row2 + m2, 16 * row2)
                T.sync_threads()

                # pass 3: k2 = tx // a3, m3 = tx % a3; DFT16 over m2; twiddle W_a2^(m3*k2)
                k2 = tx // a3
                m3 = tx % a3
                _read_scratch(s_re, s_im, reg, k2 * row2 + m3, a3, 16)
                T.sync_threads()  # every read of S2 is done before this warp's shuffles start
                _dft(reg, 0, 16)
                _twiddle_rotor(reg, cw, 0, 16, s_w3_re[m3], s_w3_im[m3])

                # pass 4: radix-(n // 4096) combine by warp shuffle, no shared memory
                _each(_pass4_shuffle_one, (y_pair, reg, vals, st, bb, tx, k2, m3, n // 4096), 0, 16)

        return main

    return _func
