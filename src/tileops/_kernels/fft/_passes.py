"""The radix passes, twiddles and register moves every FFT kernel builds from.

Code that needs a distinct Python constant per register slot is macro recursion
(``_each``): a traced ``for`` is a runtime loop, and a runtime register index spills.
"""

import functools
import math

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS

__all__: list[str] = []

# No out_idx on any builder: a symbolic output shape would resolve on every call.
_JIT_OPTIONS = {
    "pass_configs": {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    "compile_flags": [*CUDA_COMPILE_FLAGS],
}


def _perm(k, r: int):
    """The register slot of output *k* of a radix-*r* pass; *k* may be a traced loop variable."""
    return k if r == 2 else (r // 4) * (k % 4) + k // 4


def _root(e: int, size: int) -> tuple:
    """``W_size^e`` as a (cos, sin) pair of Python floats, with the axis roots exact."""
    angle = -2.0 * math.pi * e / size
    out = []
    for value in (math.cos(angle), math.sin(angle)):
        if abs(value) < 1e-15:
            value = 0.0
        elif abs(abs(value) - 1.0) < 1e-15:
            value = math.copysign(1.0, value)
        out.append(value)
    return tuple(out)


def _factor_passes(nf: int) -> int:
    """In-CTA passes one four-step factor runs: one exchange up to 256, two above."""
    return 2 if nf <= 256 else 3


def _factor_radix(nf: int) -> int:
    """The last-pass radix of a four-step factor, which need not match its one-CTA plan."""
    return nf // 16 if nf <= 256 else nf // 256


def _lane_split(nf: int) -> int:
    """s in ``lane = lane % s + s * (lane // s)``, minimizing the ``s + lanes // s`` table rows."""
    lanes = nf // 16
    s = 1
    while s * s * 4 <= lanes:
        s *= 2
    return s


@functools.lru_cache(maxsize=32)  # lint: target-cache allow: integer twiddle exponents
def _twiddle_exps(nf: int) -> tuple:
    """The j_a multiplier of each twiddle-table row: lane base, then the p and q powers."""
    lanes = nf // 16
    s = _lane_split(nf)
    rows = list(range(s)) + [s * h for h in range(lanes // s)]
    rows += [lanes * p for p in (1, 2, 3)]
    rows += [4 * lanes * q for q in (1, 2, 3)]
    return tuple(rows)


def _four_step_smem(nf: int, tw: int, row: int, grp: int) -> int:
    """The reals one four-step kernel's two interleaved value arrays span."""
    stride = 16 * row if _factor_passes(nf) == 2 else max(16 * row, 16 * 16 * grp)
    return stride * tw


def _four_pass_rows(n: int) -> tuple:
    """The (row1, row2) strides of a four-pass kernel, by the ``_smem_pad`` row rule."""
    return n // 16 + (n // 256 - n // 16) % 32, n // 256 + (n // 4096 - n // 256) % 32


@T.macro
def _radix4(reg, off: int, step: int):
    """Radix-4 DIF butterfly in place over slots off + k*step; -i folds into the adds."""
    t0r = reg[off, 0] + reg[off + 2 * step, 0]
    t0i = reg[off, 1] + reg[off + 2 * step, 1]
    t1r = reg[off + step, 0] + reg[off + 3 * step, 0]
    t1i = reg[off + step, 1] + reg[off + 3 * step, 1]
    t2r = reg[off, 0] - reg[off + 2 * step, 0]
    t2i = reg[off, 1] - reg[off + 2 * step, 1]
    t3r = reg[off + step, 0] - reg[off + 3 * step, 0]
    t3i = reg[off + step, 1] - reg[off + 3 * step, 1]
    reg[off, 0] = t0r + t1r
    reg[off, 1] = t0i + t1i
    reg[off + step, 0] = t2r + t3i
    reg[off + step, 1] = t2i - t3r
    reg[off + 2 * step, 0] = t0r - t1r
    reg[off + 2 * step, 1] = t0i - t1i
    reg[off + 3 * step, 0] = t2r - t3i
    reg[off + 3 * step, 1] = t2i + t3r


@T.macro
def _radix2(reg, off: int, step: int):
    """Radix-2 butterfly in place over the two slots off and off+step."""
    u0r = reg[off, 0] + reg[off + step, 0]
    u0i = reg[off, 1] + reg[off + step, 1]
    u1r = reg[off, 0] - reg[off + step, 0]
    u1i = reg[off, 1] - reg[off + step, 1]
    reg[off, 0] = u0r
    reg[off, 1] = u0i
    reg[off + step, 0] = u1r
    reg[off + step, 1] = u1i


@T.macro
def _dft_pass1(reg, off: int, span: int, j: int):
    """Stage 1: one radix-4 butterfly over each of the *span* stride-*span* groups."""
    if j < span:
        _radix4(reg, off + j, span)
        _dft_pass1(reg, off, span, j + 1)


@T.macro
def _twiddle_slot(reg, slot: int, e: int, size: int):
    """Scale one slot by the constant W_size**e; a macro so each step binds its temporaries once."""
    wr, wi = _root(e, size)
    if wr == 0.0 and wi == -1.0:
        sw = reg[slot, 0]
        reg[slot, 0] = reg[slot, 1]
        reg[slot, 1] = -sw
    else:
        cr = reg[slot, 0] * wr - reg[slot, 1] * wi
        ci = reg[slot, 0] * wi + reg[slot, 1] * wr
        reg[slot, 0] = cr
        reg[slot, 1] = ci


@T.macro
def _dft_twiddles(reg, off: int, r: int, k: int):
    """The inter-stage twiddles W_r^(b*c), with b = k % (r//4) and c = k // (r//4)."""
    if k < r:
        if (k % (r // 4)) * (k // (r // 4)):
            _twiddle_slot(reg, off + k, (k % (r // 4)) * (k // (r // 4)), r)
        _dft_twiddles(reg, off, r, k + 1)


@T.macro
def _dft_pass2(reg, off: int, span: int, g: int):
    """Stage 2: one radix-*span* butterfly within each of the four groups of *span*."""
    if g < 4:
        if span == 4:
            _radix4(reg, off + g * span, 1)
        else:
            _radix2(reg, off + g * span, 1)
        _dft_pass2(reg, off, span, g + 1)


@T.macro
def _dft(reg, off: int, r: int):
    """*r*-point DFT in place on the slots from *off*, outputs left in ``_perm`` order."""
    if r == 2:
        _radix2(reg, off, 1)
    elif r == 4:
        _radix4(reg, off, 1)
    else:
        _dft_pass1(reg, off, r // 4, 0)
        _dft_twiddles(reg, off, r, 1)
        _dft_pass2(reg, off, r // 4, 0)


@T.macro
def _twiddle_apply(reg, cw, slot: int, w1r, w1i, advance: bool):
    """Scale one slot by the running power of w1 in cw, advancing it first if asked."""
    if advance:
        nr = cw[0] * w1r - cw[1] * w1i
        ni = cw[0] * w1i + cw[1] * w1r
        cw[0] = nr
        cw[1] = ni
    ar = reg[slot, 0] * cw[0] - reg[slot, 1] * cw[1]
    ai = reg[slot, 0] * cw[1] + reg[slot, 1] * cw[0]
    reg[slot, 0] = ar
    reg[slot, 1] = ai


@T.macro
def _twiddle_step(reg, cw, off: int, r: int, w1r, w1i, k: int):
    """Slot ``off + _perm(k, r)`` onward, each one power of w1 past the last."""
    if k < r:
        _twiddle_apply(reg, cw, off + _perm(k, r), w1r, w1i, k > 1)
        _twiddle_step(reg, cw, off, r, w1r, w1i, k + 1)


@T.macro
def _twiddle_rotor(reg, cw, off: int, r: int, w1r, w1i):
    """Multiply the permuted radix-r result by successive powers of ``w1``."""
    cw[0] = w1r
    cw[1] = w1i
    _twiddle_step(reg, cw, off, r, w1r, w1i, 1)


@T.macro
def _each(op, args, k: int, n: int):
    """Apply a macro recursively where each slot needs a distinct Python constant."""
    if k < n:
        op(*args, k)
        _each(op, args, k + 1, n)


@T.macro
def _read_pairs(x_pair, reg, bb, tx, stride, n: int):
    """Read *n* inputs *stride* apart as vectorized complex pairs."""
    for k in T.unroll(n):
        for v in T.vectorized(2):
            reg[k, v] = x_pair[bb, k * stride + tx, v]


@T.macro
def _read_scratch(s_re, s_im, reg, base, step, n: int):
    """Read *n* values down one scratch row: slot k is s[base + k*step]."""
    for k in T.unroll(n):
        reg[k, 0] = s_re[base + k * step]
        reg[k, 1] = s_im[base + k * step]


@T.macro
def _read_lane(s_re, s_im, reg, base, lane, step: int, n: int):
    """Read the run of *n* one lane owns after a transpose: s[base + lane*step + k]."""
    for k in T.unroll(n):
        reg[k, 0] = s_re[base + lane * step + k]
        reg[k, 1] = s_im[base + lane * step + k]


@T.macro
def _write_perm16(s_re, s_im, reg, base, step):
    """Write the 16 outputs of a pass to base + k*step in natural order."""
    for k in T.unroll(16):
        s_re[k * step + base] = reg[_perm(k, 16), 0]
        s_im[k * step + base] = reg[_perm(k, 16), 1]


@T.macro
def _first_pass16(x_pair, reg, st, cw, s_re, s_im, bb, at, stride, w, k, base, step):
    """The first radix-16 pass into scratch, then a block sync."""
    _read_pairs(x_pair, reg, bb, at, stride, 16)
    _dft(reg, 0, 16)
    for v in T.vectorized(2):
        st[v] = w[k, v]
    _twiddle_rotor(reg, cw, 0, 16, st[0], st[1])
    _write_perm16(s_re, s_im, reg, base, step)
    T.sync_threads()


@T.macro
def _stage_factor_tables(s_w1, s_w2, w1lut, w2lut, t, nf: int):
    """Copy a four-step factor's pass-1 rotors, and at three passes its pass-2 ones, to shared
    memory; *s_w2* is unused at two passes."""
    if t < nf // 16:
        for v in T.vectorized(2):
            s_w1[t, v] = w1lut[t, v]
    if _factor_passes(nf) == 3:  # noqa: SIM102
        if t < _factor_radix(nf):
            for v in T.vectorized(2):
                s_w2[t, v] = w2lut[t, v]


@T.macro
def _write_lane(s_re, s_im, reg, base, step: int, lane, r: int, n: int):
    """The n outputs of a radix-r pass, transposed into scratch at base + k*step + lane."""
    for k in T.unroll(n):
        s_re[base + k * step + lane] = reg[_perm(k, r), 0]
        s_im[base + k * step + lane] = reg[_perm(k, r), 1]


@T.macro
def _write_out(y_pair, reg, st, bb, lane, span: int, r: int, n: int):
    """The n outputs of a radix-r last pass, to y[bb, lane + span*k] in order."""
    for k in T.unroll(n):
        st[0] = reg[_perm(k, r), 0]
        st[1] = reg[_perm(k, r), 1]
        for v in T.vectorized(2):
            y_pair[bb, lane + span * k, v] = st[v]


@T.macro
def _gather16(s_re, s_im, reg, base, gstep, tw: int, r: int):
    """Read a last pass's 16 values, slot ``g*r + m`` from group g; *tw* interleaves transforms."""
    for k in T.unroll(16):
        reg[k, 0] = s_re[base + (k // r) * gstep + (k % r) * tw]
        reg[k, 1] = s_im[base + (k // r) * gstep + (k % r) * tw]


@T.macro
def _dft_group(reg, r: int, g: int):
    """Group g onward of a last pass's 16 // r independent radix-r transforms."""
    if g * r < 16:
        _dft(reg, g * r, r)
        _dft_group(reg, r, g + 1)


def _fs_group(pw: int, qw: int, r: int) -> int:
    """Which shared-memory group the u = p + 4q'th output of a radix-r pass sits in."""
    return (pw + 4 * qw) % (16 // r)


def _fs_digit(pw: int, qw: int, r: int) -> int:
    """Which output digit of that group the u = p + 4q'th output is."""
    return (pw + 4 * qw) // (16 // r)


def _fs_slot(pw: int, qw: int, r: int) -> int:
    """Which register slot holds the u = p + 4q'th output of a radix-r last pass."""
    return _fs_group(pw, qw, r) * r + _perm(_fs_digit(pw, qw, r), r)


@T.macro
def _fs_store(out_pair, st, bb, out0, ogstep, okstep, r: int, pw: int, qw: int):
    """The corner-turned store both last passes share: out0 + g*ogstep + k*okstep."""
    for v in T.vectorized(2):
        out_pair[bb, out0 + _fs_group(pw, qw, r) * ogstep + _fs_digit(pw, qw, r) * okstep, v] = st[
            v
        ]
