"""RMS normalization for rows exceeding shared memory: a pass to reduce, a pass to write.

A resident CTA walks rows in turn. It reads its row once to sum the squares, then again
to normalize and write it, the second time from the far end: the tiles it read last are
the likeliest still in L2.
"""

import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import dynamic_extent_supply
from tileops.contracts.norm import RMSNormCall
from tileops_nvidia_h200.constants import WARP_LANES
from tileops_nvidia_h200.norm._config import block_sum
from tileops_nvidia_h200.norm.rms_norm import _RMSNormRowsKernel
from tileops_nvidia_h200.tiling import ALIGNMENT, align_up

__all__ = ["RMSNormStreamingKernel"]


@target_cache(maxsize=32)
def _rms_norm_streaming_kernel(N, eps, dtype, has_weight, index, max_ctas):
    # The widest access that divides the row, so every row starts on one.
    vec = math.gcd(N, VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize)

    @tilelang.jit(out_idx=[2])
    def build(threads, accesses):
        tile = threads * accesses * vec  # elements one pass reads at a time
        tiles = -(-N // tile)
        warps = threads // WARP_LANES
        M = T.dynamic("m", index)
        ctas = T.min(M, max_ctas)

        def normalize(value, rrms, scale):
            """*value* scaled by the row's reciprocal RMS and, where there is one, the weight."""
            normed = T.cast(value, "float32") * rrms
            return normed * T.cast(scale, "float32") if has_weight else normed

        @T.prim_func
        def main(
            x: T.Tensor((M, N), dtype),
            weight: T.Tensor((N if has_weight else 1,), dtype),
            y: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(ctas, threads=threads) as cta:
                tx = T.get_thread_binding()
                held = T.alloc_local([accesses * vec], dtype)
                scale = T.alloc_local([vec], dtype)
                acc = T.alloc_local([1], "float32")
                total = T.alloc_local([1], "float32")
                # Two slots, so a row's partials never overwrite the ones still being read.
                warp_sums = T.alloc_shared([2, warps], "float32")

                for step in T.serial(T.ceildiv(M - cta, ctas)):
                    row = cta + step * ctas
                    acc[0] = T.cast(0, "float32")
                    for t in T.serial(tiles):
                        for a in T.unroll(accesses):
                            col = t * tile + (a * threads + tx) * vec
                            if col < N:
                                for i in T.vectorized(vec):
                                    held[a * vec + i] = x[row, col + i]
                            else:
                                for i in T.vectorized(vec):
                                    held[a * vec + i] = T.cast(0, dtype)
                        for j in T.unroll(accesses * vec):
                            v = T.cast(held[j], "float32")
                            acc[0] += v * v
                    block_sum(acc, total, warp_sums, tx, warps, row=step % 2)
                    rrms = T.rsqrt(total[0] / float(N) + eps)

                    for t_back in T.serial(tiles):
                        t = tiles - 1 - t_back
                        for a in T.unroll(accesses):
                            col = t * tile + (a * threads + tx) * vec
                            if col < N:
                                for i in T.vectorized(vec):
                                    held[a * vec + i] = x[row, col + i]
                                if has_weight:
                                    for i in T.vectorized(vec):
                                        scale[i] = weight[col + i]
                                for i in T.unroll(vec):
                                    held[a * vec + i] = T.cast(
                                        normalize(held[a * vec + i], rrms, scale[i]), dtype
                                    )
                                for i in T.vectorized(vec):
                                    y[row, col + i] = held[a * vec + i]

        return main

    return build


class RMSNormStreamingKernel(_RMSNormRowsKernel):
    """Reduce a row in tiles, then reread it from the far end to normalize it."""

    preferred_over = frozenset({"rms_norm", "rms_norm_two_pass"})
    _per_device = True

    @classmethod
    def refusal(cls, call: RMSNormCall) -> str | None:
        element_bytes = call.dtype.itemsize
        budget = call.smem_budget
        if align_up(call.n, ALIGNMENT) * element_bytes <= budget:
            return f"a row of {call.n} elements fits the {budget}-byte shared memory of a block"
        return super().refusal(call)

    @property
    def default_config(self) -> dict:
        return {"threads": 512, "accesses": 8}

    @property
    def autotune_supply_prog(self):
        # Two rows an SM fill the grid as a filled launch does; a wide row takes fewer, so the
        # input stays within two shared-memory rows an SM, and at least one row.
        sm_count, budget = self.build_target.sm_count, self.build_target.smem_budget
        rows = 2 * sm_count * budget // (self.N * self.dtype.itemsize)
        return dynamic_extent_supply(max(1, min(2 * sm_count, rows)))

    def _compile(self, cfg: dict, index: str, has_weight: bool, device_index: int):
        """The program with *index* offsets, with or without a weight, on device
        *device_index*."""
        # At most two CTAs an SM, each walking its share of the rows.
        self.kernel = kernel = _rms_norm_streaming_kernel(
            self.N, self.eps, self.dtype_str, has_weight, index, 2 * self.build_target.sm_count
        )
        return kernel(**cfg)
