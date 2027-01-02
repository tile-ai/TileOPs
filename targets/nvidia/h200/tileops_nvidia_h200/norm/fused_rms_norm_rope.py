"""RMSNorm of each row, RoPE of its trailing columns and, optionally, FP8 fake quantization of the
columns before them, from one load to one store.

A row is held as ``RMSNormKernel``'s warp row holds it, its squares summed in the same order, and
each stage rounds to bfloat16 before the next, as the separate ops' stores do: the rotation as
``RoPECosSinKernel``'s compiled code evaluates it, then ``FP8QuantKernel``'s power-of-two scales.
"""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.norm import FusedRMSNormRoPECall, FusedRMSNormRoPEFwdInterface
from tileops_nvidia_h200.constants import SM_RESIDENT_BLOCKS
from tileops_nvidia_h200.norm.rms_norm import (
    load_warp_rows,
    normalize_warp_rows,
    store_warp_rows,
    warp_row_shape,
)
from tileops_nvidia_h200.quantization.group_quant import exponent_scale, ue8m0_scale_exponent
from tileops_nvidia_h200.rope.positions import rotate_adjacent_pair
from tileops_nvidia_h200.streaming_load import load16
from tileops_nvidia_h200.warp_reduce import warp_reduce

__all__ = ["FusedRMSNormRoPEKernel"]

_VEC = VECTOR_ACCESS_BYTES // torch.bfloat16.itemsize


@target_cache(maxsize=32)
def _fused_rms_norm_rope_kernel(
    dim: int, heads: int, rotary_half: int, eps: float, has_weight: bool, group: int, floor: float
):
    """Rows of ``dim`` bfloat16 columns, ``heads`` a token, as ``_warp_rows`` lays them out; the
    columns before the trailing ``2 * rotary_half`` are fake-quantized ``group`` at a time where
    ``group`` is positive. The rotated vectors, from ``rope_vector`` on, lie in the lanes' last
    step."""
    shape = lanes, per_lane, rows = warp_row_shape(dim, torch.bfloat16.itemsize)
    held_n = per_lane * _VEC
    rope_vector = (dim - 2 * rotary_half) // _VEC
    last = per_lane - 1

    @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True})
    def _func(threads):
        groups = threads // lanes
        total = T.dynamic("total")
        table = T.dynamic("table")

        @T.macro
        def fake_quant(out, amax, lane):
            """Fake-quantize each held vector before the rotated ones, its group's maximum
            reduced across the lanes that hold the group."""
            for i in T.unroll(rows * per_lane):
                amax[i] = T.float32(0)
                for v in T.unroll(_VEC):
                    amax[i] = T.max(amax[i], T.abs(T.cast(out[i * _VEC + v], "float32")))
            warp_reduce(amax, T.max, rows * per_lane, lanes=group // _VEC)
            for i in T.unroll(rows * per_lane):
                if i % per_lane * lanes + lane < rope_vector:
                    biased = ue8m0_scale_exponent(T.max(amax[i], floor))
                    recip = T.cast(exponent_scale(T.uint32(254) - biased), "bfloat16")
                    scale = exponent_scale(biased)
                    for v in T.unroll(_VEC):
                        code = T.cast(out[i * _VEC + v] * recip, "float8_e4m3fn")
                        out[i * _VEC + v] = T.cast(T.cast(code, "float32") * scale, "bfloat16")

        @T.prim_func
        def main(
            x: T.Tensor((total, dim), "bfloat16"),
            weight: T.Tensor((dim if has_weight else 1,), "bfloat16"),
            cos: T.Tensor((table, rotary_half), "float32"),
            sin: T.Tensor((table, rotary_half), "float32"),
            offset: T.Tensor((1,), "int32"),
            y: T.Tensor((total, dim), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(total, groups * rows), threads=threads) as bx:
                tx = T.get_thread_binding()
                lane = tx % lanes
                first = bx * groups * rows + tx // lanes
                held = T.alloc_local((rows * held_n,), "bfloat16")
                scale = T.alloc_local((held_n,), "bfloat16")
                out = T.alloc_local((rows * held_n,), "bfloat16")
                part = T.alloc_local((rows,), "float32")
                amax = T.alloc_local((rows * per_lane,), "float32")
                c = T.alloc_local((rows * _VEC // 2,), "float32")
                sn = T.alloc_local((rows * _VEC // 2,), "float32")
                rotates = last * lanes + lane >= rope_vector
                load_warp_rows(
                    held, scale, x, weight, first, groups, total, lane, shape, _VEC, has_weight
                )
                if rotates:
                    for r in T.unroll(rows):
                        token = (first + r * groups) // heads
                        at = T.max(0, T.min(token + T.min(offset[0], table - 1), table - 1))
                        col = (last * lanes + lane - rope_vector) * (_VEC // 2)
                        load16(c, r * (_VEC // 2), cos, (at, col))
                        load16(sn, r * (_VEC // 2), sin, (at, col))
                normalize_warp_rows(
                    held, scale, out, part, shape, _VEC, dim, eps, "bfloat16", has_weight
                )
                if rotates:
                    for r in T.unroll(rows):
                        for p in T.unroll(_VEC // 2):
                            rotate_adjacent_pair(
                                out,
                                r * held_n + last * _VEC + 2 * p,
                                c[r * (_VEC // 2) + p],
                                sn[r * (_VEC // 2) + p],
                            )
                if group:
                    fake_quant(out, amax, lane)
                store_warp_rows(y, out, first, groups, total, lane, shape, _VEC)

        return main

    return _func


class FusedRMSNormRoPEKernel(Kernel, FusedRMSNormRoPEFwdInterface):
    """Rows of 256 to 2048 bfloat16 columns, a power of two, each in one warp's registers from
    load to store."""

    supported_archs: list[int] = [89, 90]

    @classmethod
    def refusal(cls, call: FusedRMSNormRoPECall) -> str | None:
        dim, rotary = call.dim, 2 * call.rotary_half
        if not 256 <= dim <= 2048 or dim & (dim - 1):
            return f"a warp holds a row of 256 to 2048 columns, a power of two, not {dim}"
        lanes, _, _ = warp_row_shape(dim, torch.bfloat16.itemsize)
        if rotary % _VEC or rotary > lanes * _VEC:
            return f"{rotary} rotated columns are not whole vectors of a warp's last step"
        group = call.quant_group_size
        if group is not None and (group & (group - 1) or not _VEC <= group <= lanes * _VEC):
            return (
                f"quant_group_size = {group}: a group is a power of two of whole vectors, at most "
                "one a lane"
            )
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: FusedRMSNormRoPECall) -> Entry:
        index = call.device_index
        return (call, index), lambda: cls(call)

    def __init__(self, call: FusedRMSNormRoPECall) -> None:
        super().__init__(device_index=call.device_index)
        self.call = call
        self.init_config()

    @property
    def default_config(self) -> dict:
        target = self.build_target
        return {"threads": target.threads_per_sm // SM_RESIDENT_BLOCKS[target.arch]}

    def _compile(self, cfg: dict):
        """The program ``forward`` launches, compiled from *cfg*."""
        call = self.call
        return _fused_rms_norm_rope_kernel(
            call.dim,
            call.heads,
            call.rotary_half,
            call.eps,
            call.has_weight,
            call.quant_group_size or 0,
            call.quant_eps,
        )(cfg["threads"])

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seqlen_offsets: torch.Tensor,
    ) -> torch.Tensor:
        y = torch.empty_like(x)
        rows = x.view(-1, self.call.dim)
        if weight is None:
            weight = rows.new_empty(1)
        self.program(self._compile)(
            rows, weight, cos, sin, seqlen_offsets, y.view(-1, self.call.dim)
        )
        return y
