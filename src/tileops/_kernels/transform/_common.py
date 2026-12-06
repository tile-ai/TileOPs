"""What the register and the shared-memory Hadamard kernels share: the kernel base, the pass
configs, the MMA and butterfly macros and the base-order product."""

import itertools
from collections.abc import Callable
from typing import Any

import tilelang
import tilelang.language as T
from tvm import DataType

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.transform.call_spec import (
    HADAMARD_BASES,
    HadamardTransformCall,
    HadamardTransformFwdInterface,
)

# The pass configs every Hadamard program builds with.
PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    # Every shared-memory hazard is fenced by hand: the inferred fences land inside branches
    # one warp of a pair takes.
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}


class HadamardKernel(Kernel, HadamardTransformFwdInterface):
    """The architectures, the call's facts and the config-built program every Hadamard kernel
    shares."""

    # mma.m16n8k16 on 16-bit operands.
    supported_archs: list[int] = [80, 86, 89, 90]

    def __init__(self, call: HadamardTransformCall) -> None:
        super().__init__(device_index=call.device_index)
        self.n = call.n
        self.base_order = call.base_order
        self.dtype = call.dtype

    def _compile(self, cfg: dict[str, Any]) -> Callable:
        """The program ``forward`` launches, compiled from *cfg*."""
        return self.kernel(**cfg)()


def _bit(x, b: int):
    return (x >> b) & 1


@T.macro
def sylvester_fragment(hb, lane, scale: float):
    """The B fragment of the order-16 Sylvester matrix times *scale*.

    MMA k and n index element bits (0, 3, 4, 2) of a slot, so entry (k, n) is the sign of
    popcount(k & n).
    """
    g = lane // 4
    q = lane % 4
    for j in T.unroll(8):
        k = 2 * q + j % 2 + 8 * ((j // 2) % 2)
        c = g + 8 * (j // 4)
        odd = (_bit(k & c, 0) + _bit(k & c, 1) + _bit(k & c, 2) + _bit(k & c, 3)) % 2
        hb[j] = T.if_then_else(odd == 1, -scale, scale)


@T.macro
def first_bits(xa, hb, acc, slots: int, mma_dtype: str):
    """acc slot s = xa slot s transformed over element bits {0, 2, 3, 4}; xa holds a slot's
    16 bytes as 32-bit words or as its eight 16-bit elements."""
    slot_size = 128 // DataType(xa.dtype).bits
    for i in T.unroll(slots * 8):
        acc[i] = 0.0
    for s in T.unroll(slots):
        for half in T.unroll(2):
            T.evaluate(
                T.ptx_mma(
                    "float32",
                    "m16n8k16",
                    "row",
                    "col",
                    mma_dtype,
                    mma_dtype,
                    "fp32",
                    xa.data,
                    s * slot_size,
                    hb.data,
                    half * 4,
                    acc.data,
                    s * 8 + half * 4,
                    False,
                )
            )


@T.macro
def butterflies(acc, strides: tuple, k: int, size: int):
    """Add/subtract butterflies between registers *stride* apart, for each stride in turn."""
    if k < len(strides):
        d = strides[k]
        for i in T.unroll(size // 2):
            lo = (i // d) * (2 * d) + i % d
            u = acc[lo]
            w = acc[lo + d]
            acc[lo] = u + w
            acc[lo + d] = u - w
        butterflies(acc, strides, k + 1, size)


def mma_operand_dtype(dtype: str) -> str:
    return "bf16" if dtype == "bfloat16" else "fp16"


@target_cache(maxsize=8)
def base_program(base: int) -> tuple:
    """A straight-line add/subtract program for y[c] = sum over a of B[a][c] * v[a].

    Greedy common-pair elimination over the sign table: while some signed pair of operands
    recurs in two or more outputs, it becomes one temporary. Returns ``(temps, outputs)``:
    temps[k] = (u, v, s) means operand ``base + k`` is u + s * v; outputs[c] is a tuple of
    (operand, sign) to sum. B20 takes 150 adds this way against 380 term by term.
    """
    rows = HADAMARD_BASES[base]
    exprs = [{(a, 1 if rows[a][c] == "+" else -1) for a in range(base)} for c in range(base)]
    temps = []
    while True:
        count: dict[tuple, int] = {}
        for e in exprs:
            for (u, su), (v, sv) in itertools.combinations(sorted(e), 2):
                count[(u, v, su * sv)] = count.get((u, v, su * sv), 0) + 1
        if not count or max(count.values()) < 2:
            break
        (u, v, rel), _ = max(count.items(), key=lambda kv: kv[1])
        new = base + len(temps)
        temps.append((u, v, rel))
        for e in exprs:
            for su in (1, -1):
                if (u, su) in e and (v, su * rel) in e:
                    e -= {(u, su), (v, su * rel)}
                    e.add((new, su))
                    break
    return tuple(temps), tuple(tuple(sorted(e)) for e in exprs)


# Module level: TileLang rewrites every function defined inside a jit builder.
def _operand(vals, tmp, base: int, cols: int, k: int, j: int):
    """Operand k of the base program at segment position j: an input below base, else a temp."""
    return vals[k * cols + j] if k < base else tmp[k - base]


def _temp_value(vals, tmp, base: int, cols: int, temps: tuple, k: int, j: int):
    u, v, s = temps[k]
    a, b = _operand(vals, tmp, base, cols, u, j), _operand(vals, tmp, base, cols, v, j)
    return a + b if s > 0 else a - b


def _result_value(vals, tmp, base: int, cols: int, terms: tuple, j: int):
    first, sign = terms[0]
    total = _operand(vals, tmp, base, cols, first, j)
    total = total if sign > 0 else -total
    for op, sign in terms[1:]:
        value = _operand(vals, tmp, base, cols, op, j)
        total = total + value if sign > 0 else total - value
    return total


@T.macro
def base_temps(vals, tmp, base: int, cols: int, temps: tuple, j: int, k: int):
    """tmp[k ..] of the base program at segment position j; four a level keep the recursion
    shallow for the 148 temporaries of base 40."""
    if k < len(temps):
        tmp[k] = _temp_value(vals, tmp, base, cols, temps, k, j)
        if k + 1 < len(temps):
            tmp[k + 1] = _temp_value(vals, tmp, base, cols, temps, k + 1, j)
        if k + 2 < len(temps):
            tmp[k + 2] = _temp_value(vals, tmp, base, cols, temps, k + 2, j)
        if k + 3 < len(temps):
            tmp[k + 3] = _temp_value(vals, tmp, base, cols, temps, k + 3, j)
        base_temps(vals, tmp, base, cols, temps, j, k + 4)


@T.macro
def base_outputs(vals, tmp, out, base: int, cols: int, outputs: tuple, j: int, c: int):
    """out[c ..] of the base program at segment position j, once its temporaries are in tmp."""
    if c < base:
        out[c] = _result_value(vals, tmp, base, cols, outputs[c], j)
        base_outputs(vals, tmp, out, base, cols, outputs, j, c + 1)
