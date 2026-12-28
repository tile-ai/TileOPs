"""Weighted branch injection into residual streams."""

from abc import abstractmethod
from dataclasses import dataclass, replace

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import Entry, Kernel, KernelInterface
from tileops._kernels.tiling import ceil_div

__all__ = [
    "ResidualStreamInjectCall",
    "ResidualStreamInjectFwdInterface",
    "ResidualStreamInjectKernel",
]


@dataclass(frozen=True)
class ResidualStreamInjectCall(CallSpec):
    """Token count, number of residual streams and per-stream width."""

    tokens: int = 0
    streams: int = 0
    hidden: int = 0


class ResidualStreamInjectFwdInterface(KernelInterface):
    """Add a branch scaled by a distinct weight for each token and stream."""

    request = ResidualStreamInjectCall

    @abstractmethod
    def forward(self, residual, branch, injection):
        """Return a fresh [T,S,D] tensor, rounding the product before addition."""


@target_cache(maxsize=32)
def _residual_stream_inject_kernel(hidden, width):
    # At four columns per thread, 128 threads cover 2560 columns in five full
    # blocks. A 256-thread block would leave half the last block idle.
    threads = 128
    tiles = ceil_div(hidden, threads * width)
    bf = "bfloat16"

    @tilelang.jit(out_idx=[3])
    def build():
        tokens = T.dynamic("tokens", "int64")

        @T.prim_func
        def main(
            residual: T.Tensor((tokens, 4, hidden), bf),
            branch: T.Tensor((tokens, hidden), bf),
            injection: T.Tensor((tokens, 4, 1), bf),
            output: T.Tensor((tokens, 4, hidden), bf),
        ):
            with T.Kernel(tokens * tiles, threads=threads) as pid:
                token = T.cast(pid, "int64") // tiles
                col = ((pid % tiles) * threads + T.get_thread_binding()) * width
                x = T.alloc_local((4, width), bf)
                y = T.alloc_local((width,), bf)
                if col < hidden:
                    for j in T.vectorized(width):
                        y[j] = branch[token, col + j]
                    for s in T.unroll(4):
                        for j in T.vectorized(width):
                            x[s, j] = residual[token, s, col + j]
                    for s in T.unroll(4):
                        alpha = T.cast(injection[token, s, 0], "float32")
                        for j in T.unroll(width):
                            # Match the BF16 intermediate of MulFwdOp before AddFwdOp.
                            update = T.cast(T.cast(y[j], "float32") * alpha, bf)
                            x[s, j] = T.cast(x[s, j], "float32") + T.cast(update, "float32")
                        for j in T.vectorized(width):
                            output[token, s, col + j] = x[s, j]

        return main

    return build


class ResidualStreamInjectKernel(Kernel, ResidualStreamInjectFwdInterface):
    """Broadcast one branch across four weighted residual streams."""

    # Four BF16 lanes give 64-bit loads and keep the branch and four streams
    # to 20 live BF16 values per thread. Eight lanes would double that footprint.
    _VECTOR_WIDTH = 4

    @classmethod
    def refusal(cls, call):
        if call.streams != 4 or call.hidden % cls._VECTOR_WIDTH:
            return f"requires four streams and hidden width divisible by {cls._VECTOR_WIDTH}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: ResidualStreamInjectCall) -> Entry:
        """Share one program across token counts."""
        return replace(call, tokens=0), lambda: cls(call)

    def _compile(self, cfg):
        return self.kernel()

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.kernel = _residual_stream_inject_kernel(call.hidden, self._VECTOR_WIDTH)
        self.init_config()

    def forward(self, residual, branch, injection):
        return self.program(self._compile)(residual, branch, injection)
