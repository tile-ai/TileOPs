"""Sigmoid-gated mean across residual streams."""

from dataclasses import replace

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.sequence_modeling import (
    GatedStreamMeanCall,
    GatedStreamMeanFwdInterface,
)
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.elementwise.activations import SigmoidFwdKernel
from tileops_nvidia_h200.tiling import ceil_div

__all__ = [
    "GatedStreamMeanKernel",
]


@target_cache(maxsize=32)
def _gated_stream_mean_kernel(hidden, width):
    # Five full blocks cover the 2560 columns of Flash-Next at four columns per thread.
    threads = 128
    tiles = ceil_div(hidden, threads * width)
    bf = "bfloat16"
    sigmoid = SigmoidFwdKernel.op_func

    @tilelang.jit(out_idx=[2], compile_flags=csrc_include("approx_math.h"))
    def build():
        tokens = T.dynamic("tokens", "int64")

        @T.prim_func
        def main(
            logits: T.Tensor((tokens, 4, hidden), bf),
            values: T.Tensor((tokens, 4, hidden), bf),
            output: T.Tensor((tokens, hidden), bf),
        ):
            with T.Kernel(tokens * tiles, threads=threads) as pid:
                token = T.cast(pid, "int64") // tiles
                col = ((pid % tiles) * threads + T.get_thread_binding()) * width
                gates = T.alloc_local((4, width), bf)
                x = T.alloc_local((4, width), bf)
                products = T.alloc_local((4, width), bf)
                result = T.alloc_local((width,), bf)
                if col < hidden:
                    for s in T.unroll(4):
                        for j in T.vectorized(width):
                            gates[s, j] = logits[token, s, col + j]
                        for j in T.vectorized(width):
                            x[s, j] = values[token, s, col + j]
                    for s in T.unroll(4):
                        for j in T.unroll(width):
                            gate = T.cast(sigmoid(gates[s, j]), bf)
                            products[s, j] = T.cast(gate, "float32") * T.cast(x[s, j], "float32")
                    # Match MeanFwdOp's FP32 order at BF16 rounding midpoints.
                    for j in T.unroll(width):
                        even = T.cast(products[0, j], "float32") + T.cast(products[2, j], "float32")
                        odd = T.cast(products[1, j], "float32") + T.cast(products[3, j], "float32")
                        result[j] = (even + odd) * 0.25
                    for j in T.vectorized(width):
                        output[token, col + j] = result[j]

        return main

    return build


class GatedStreamMeanKernel(Kernel, GatedStreamMeanFwdInterface):
    """Four-stream BF16 reduction with a dynamic token count."""

    # Four columns keep the two sets of four input vectors at 32 BF16 values per thread.
    _VECTOR_WIDTH = 4

    @classmethod
    def refusal(cls, call):
        if call.streams != 4 or call.hidden % cls._VECTOR_WIDTH:
            return f"requires four streams and hidden width divisible by {cls._VECTOR_WIDTH}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GatedStreamMeanCall) -> Entry:
        """Share one program across token counts."""
        return replace(call, tokens=0), lambda: cls(call)

    def _compile(self, cfg):
        return self.kernel()

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.kernel = _gated_stream_mean_kernel(call.hidden, self._VECTOR_WIDTH)
        self.init_config()

    def forward(self, logits, values):
        return self.program(self._compile)(logits, values)
