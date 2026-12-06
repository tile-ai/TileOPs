"""The where kernel."""

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.elementwise._base import MultiInputElementwiseKernel
from tileops._kernels.elementwise.call_spec import WhereFwdInterface

__all__ = [
    "WhereFwdKernel",
]


def select(cond, x, y):
    """``x`` where the uint8 *cond* is nonzero, else ``y``."""
    return T.if_then_else(cond != T.cast(0, "uint8"), x, y)


@target_cache(maxsize=32)
def _make_where_kernel(N, dtype):
    """Build where kernel: out = cond ? x : y, the bool condition passed as uint8 (TileLang
    does not vectorize bool tensors); the result is written back into ``x``'s fragment."""

    @tilelang.jit(out_idx=[3])
    def kernel(threads, num_per_thread):
        block_size = threads * num_per_thread

        @T.prim_func
        def main(
            cond: T.Tensor((N,), "uint8"),
            x: T.Tensor((N,), dtype),
            y_in: T.Tensor((N,), dtype),
            out: T.Tensor((N,), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_size), threads=threads) as bx:
                c_reg = T.alloc_fragment((block_size,), "uint8")
                x_reg = T.alloc_fragment((block_size,), dtype)
                y_reg = T.alloc_fragment((block_size,), dtype)
                T.copy(cond[bx * block_size : (bx + 1) * block_size], c_reg)
                T.copy(x[bx * block_size : (bx + 1) * block_size], x_reg)
                T.copy(y_in[bx * block_size : (bx + 1) * block_size], y_reg)
                for i, j in T.Parallel(threads, num_per_thread):
                    k = i * num_per_thread + j
                    x_reg[k] = select(c_reg[k], x_reg[k], y_reg[k])
                T.copy(x_reg, out[bx * block_size : (bx + 1) * block_size])

        return main

    return kernel


class WhereFwdKernel(MultiInputElementwiseKernel, WhereFwdInterface):
    """Where: out = cond ? x : y."""

    INPUTS = (("cond", "mask"), ("x", "tile"), ("y", "tile"))

    _builder = staticmethod(_make_where_kernel)

    def _element(self, cond, x, y):
        return select(cond, x, y)

    def forward(self, cond, x, y):
        return self._run(cond=cond, x=x, y=y)
