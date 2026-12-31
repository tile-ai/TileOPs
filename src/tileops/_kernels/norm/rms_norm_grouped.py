"""Independent RMS reductions over groups, with an affine weight over the full row."""

import math
import operator

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.kernel_base import Entry, Kernel, dynamic_extent_supply
from tileops._kernels.norm._config import rms_scale
from tileops._kernels.norm.call_spec import RMSNormCall, RMSNormFwdInterface
from tileops._kernels.tiling import align_up
from tileops._kernels.warp_reduce import warp_reduce

__all__ = ["RMSNormGroupedKernel"]


def _group_lanes(group: int, itemsize: int) -> tuple[int, int, int]:
    """Return ``(vec, lanes, steps)`` for one group of *group* elements."""
    vec = math.gcd(group, VECTOR_ACCESS_BYTES // itemsize)
    accesses = group // vec
    lanes = min(1 << (-(-accesses // 2) - 1).bit_length(), WARP_LANES)
    while -(-accesses // lanes) > 4 and lanes < 1024:
        lanes *= 2
    steps = -(-accesses // lanes)
    return vec, lanes, steps


@target_cache(maxsize=32)
def _rms_norm_grouped_kernel(n, group, eps, dtype, zero_centered, has_weight):
    groups = n // group
    itemsize = getattr(torch, dtype).itemsize
    vec, lanes, steps = _group_lanes(group, itemsize)
    whole = lanes * steps * vec == group
    warp_lanes = min(lanes, WARP_LANES)
    group_warps = lanes // warp_lanes

    @tilelang.jit(out_idx=[2])
    def build(threads):
        rows = T.dynamic("rows", "int64")
        cta_threads = align_up(max(threads, lanes), lanes)
        per_cta = cta_threads // lanes
        held_len = steps * vec

        @T.prim_func
        def main(
            x: T.Tensor((rows, n), dtype),
            weight: T.Tensor((n if has_weight else 1,), dtype),
            y: T.Tensor((rows, n), dtype),
        ):
            with T.Kernel(T.ceildiv(rows * groups, per_cta), threads=cta_threads) as block:
                tx = T.get_thread_binding()
                lane = tx % lanes
                slot = tx // lanes
                group_idx = T.cast(block, "int64") * per_cta + slot
                live = group_idx < rows * groups
                row = group_idx // groups
                start = group_idx % groups * group
                held = T.alloc_local((held_len,), dtype)
                scale = T.alloc_local((held_len,), dtype)
                total = T.alloc_local((1,), "float32")
                partial = T.alloc_shared((max(cta_threads // WARP_LANES, 1),), "float32")
                for k in T.unroll(steps):
                    col = (k * lanes + lane) * vec
                    for i in T.unroll(vec):
                        held[k * vec + i] = T.cast(0, dtype)
                    if live and (whole or col < group):
                        for i in T.vectorized(vec):
                            held[k * vec + i] = x[row, start + col + i]
                        if has_weight:
                            for i in T.vectorized(vec):
                                scale[k * vec + i] = weight[start + col + i]
                total[0] = T.float32(0)
                for i in T.unroll(held_len):
                    value = T.cast(held[i], "float32")
                    total[0] += value * value
                warp_reduce(total, operator.add, lanes=warp_lanes)
                if group_warps > 1:
                    if tx % WARP_LANES == 0:
                        partial[tx // WARP_LANES] = total[0]
                    T.sync_threads()
                    total[0] = T.float32(0)
                    for w in T.unroll(group_warps):
                        total[0] += partial[slot * group_warps + w]
                inv = T.rsqrt(total[0] / T.float32(group) + T.float32(eps))
                for k in T.unroll(steps):
                    col = (k * lanes + lane) * vec
                    if live and (whole or col < group):
                        for i in T.unroll(vec):
                            value = T.cast(held[k * vec + i], "float32") * inv
                            if has_weight:
                                value = value * rms_scale(
                                    T.cast(scale[k * vec + i], "float32"), zero_centered
                                )
                            held[k * vec + i] = T.cast(value, dtype)
                        for i in T.vectorized(vec):
                            y[row, start + col + i] = held[k * vec + i]

        return main

    return build


class RMSNormGroupedKernel(Kernel, RMSNormFwdInterface):
    """Pack multiple short groups per CTA with sub-warp or multi-warp reductions."""

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def refusal(cls, call: RMSNormCall) -> str | None:
        if call.group_size in (None, call.n):
            return "serves only group_size shorter than the row"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: RMSNormCall) -> Entry:
        identity = (call.n, call.group_size, call.eps, call.dtype, call.zero_centered)
        return identity, lambda: cls(*identity)

    def __init__(self, n, group, eps, dtype, zero_centered):
        super().__init__()
        self.n, self.group, self.eps = n, group, eps
        self.dtype, self.zero_centered = dtype, zero_centered
        self._vec, self._lanes, self._steps = _group_lanes(group, dtype.itemsize)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"threads": align_up(max(128, self._lanes), self._lanes)}

    @property
    def autotune_configs(self) -> list[dict]:
        seen = []
        for t in (64, 128, 256):
            ct = align_up(max(t, self._lanes), self._lanes)
            if ct not in seen:
                seen.append(ct)
        return [{"threads": t} for t in seen]

    @property
    def autotune_supply_prog(self):
        # Tune on at least two CTAs per SM.
        per_cta = max(1, align_up(max(256, self._lanes), self._lanes) // self._lanes)
        return dynamic_extent_supply(
            max(1, -(-2 * self.build_target.sm_count * per_cta // (self.n // self.group)))
        )

    def forward(self, x: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        self._require_devices(x=x, weight=weight)
        rows = x.reshape(-1, self.n)
        has_weight = weight is not None
        scale = weight.reshape(self.n) if has_weight else rows.new_empty(1)
        program = self.program(self._compile, has_weight)
        return program(rows, scale).reshape(x.shape)

    def _compile(self, cfg: dict, has_weight: bool):
        self.kernel = kernel = _rms_norm_grouped_kernel(
            self.n, self.group, self.eps, self.dtype_str, self.zero_centered, has_weight
        )
        return kernel(**cfg)
