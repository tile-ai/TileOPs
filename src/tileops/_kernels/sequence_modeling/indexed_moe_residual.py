"""Indexed single-token projections for routed and shared experts of equal width."""

from abc import abstractmethod
from dataclasses import dataclass

import tilelang
import tilelang.language as T
from tilelang.transform import PassConfigKey

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.constants import LOG2E
from tileops._kernels.elementwise._division import approx_fdiv
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.gated_decode import merge_column

__all__ = ["IndexedMoEResidualCall", "IndexedMoEResidualFwdInterface", "IndexedMoEResidualKernel"]


@dataclass(frozen=True)
class IndexedMoEResidualCall(CallSpec):
    """One shared expert follows the routed experts in both weight tensors."""

    batch: int = 0
    hidden: int = 0
    ffn: int = 0
    experts: int = 0
    top_k: int = 0
    streams: int = 0


class IndexedMoEResidualFwdInterface(KernelInterface):
    """Apply selected SwiGLU experts, gate the shared expert and update residuals."""

    request = IndexedMoEResidualCall

    @abstractmethod
    def forward(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
        """Return BF16 residual streams [1,S*D] using the supplied route weights and IDs."""


@target_cache(maxsize=16)
def _gate_up(hidden, ffn, experts, top_k):
    # A single token occupies row zero of a 16-row MMA tile. Each warp
    # receives matching 16-column gate and up fragments in adjacent halves.
    blocks = ffn // 64

    @tilelang.jit(
        out_idx=[],
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((1, hidden), "bfloat16"),
            weight: T.Tensor((experts, 2 * ffn, hidden), "bfloat16"),
            ids: T.Tensor((1, top_k), "int32"),
            out: T.Tensor((1, top_k + 1, ffn), "bfloat16"),
        ):
            with T.Kernel((top_k + 1) * blocks, threads=128) as pid:
                slot = pid // blocks
                expert = T.if_then_else(slot == top_k, experts - 1, ids[0, slot % top_k])
                base = pid % blocks * 64
                a = T.alloc_shared((16, 256), "bfloat16")
                w = T.alloc_shared((128, 256), "bfloat16")
                acc = T.alloc_fragment((16, 128), "float32")
                T.clear(acc)
                for k in T.Pipelined(hidden // 256, num_stages=2):
                    for j in T.Parallel(256):
                        a[0, j] = x[0, k * 256 + j]
                    for part in T.unroll(8):
                        row = base + (part // 4) * ffn + (part % 4) * 16
                        dest = (part % 4) * 32 + (part // 4) * 16
                        T.copy(
                            weight[expert, row : row + 16, k * 256 : k * 256 + 256],
                            w[dest : dest + 16, :],
                            eviction_policy="evict_first",
                        )
                    T.sync_threads()
                    T.gemm(a, w, acc, transpose_B=True)

                # Each active lane holds two adjacent pairs per half. Keep
                # the up values local across the two fragment traversals.
                u0 = T.alloc_var("float32", init=0.0)
                u1 = T.alloc_var("float32", init=0.0)
                u2 = T.alloc_var("float32", init=0.0)
                u3 = T.alloc_var("float32", init=0.0)
                for i, j in T.Parallel(16, 128):
                    if i == 0 and j % 32 >= 16:
                        idx = j % 16 // 8 * 2 + j % 2
                        if idx == 0:
                            u0 = acc[i, j]
                        if idx == 1:
                            u1 = acc[i, j]
                        if idx == 2:
                            u2 = acc[i, j]
                        if idx == 3:
                            u3 = acc[i, j]
                for i, j in T.Parallel(16, 128):
                    if i == 0 and j % 32 < 16:
                        gate = acc[i, j]
                        up = T.if_then_else(
                            j % 16 // 8 == 0,
                            T.if_then_else(j % 2 == 0, u0, u1),
                            T.if_then_else(j % 2 == 0, u2, u3),
                        )
                        value = T.alloc_var("float32")
                        # The shared MLP rounds both linear outputs before SiLU.
                        if slot == top_k:
                            g32 = T.cast(T.cast(gate, "bfloat16"), "float32")
                            u32 = T.cast(T.cast(up, "bfloat16"), "float32")
                            # Match the shared MLP's fast-math sigmoid without changing routed tanh.
                            den = 1.0 + T.exp2(-g32 * T.float32(LOG2E))
                            value = g32 * approx_fdiv(T.float32(1), den) * u32
                        else:
                            value = gate * (0.5 + 0.5 * T.tanh(0.5 * gate)) * up
                        out[0, slot, base + j // 32 * 16 + j % 16] = T.cast(value, "bfloat16")

        return main

    return build


@target_cache(maxsize=16)
def _down(hidden, ffn, experts, top_k):
    blocks = hidden // 64

    @tilelang.jit(
        out_idx=[],
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((1, top_k + 1, ffn), "bfloat16"),
            weight: T.Tensor((experts, hidden, ffn), "bfloat16"),
            ids: T.Tensor((1, top_k), "int32"),
            out: T.Tensor((1, top_k + 1, hidden), "bfloat16"),
        ):
            with T.Kernel((top_k + 1) * blocks, threads=128) as pid:
                slot = pid // blocks
                base = pid % blocks * 64
                expert = T.if_then_else(slot == top_k, experts - 1, ids[0, slot % top_k])
                a = T.alloc_shared((16, 128), "bfloat16")
                w = T.alloc_shared((64, 128), "bfloat16")
                acc = T.alloc_fragment((16, 64), "float32")
                T.clear(acc)
                for k in T.Pipelined(ffn // 128, num_stages=2):
                    for j in T.Parallel(128):
                        a[0, j] = x[0, slot, k * 128 + j]
                    T.copy(
                        weight[expert, base : base + 64, k * 128 : k * 128 + 128],
                        w,
                        eviction_policy="evict_first",
                    )
                    T.sync_threads()
                    T.gemm(a, w, acc, transpose_B=True)
                for i, j in T.Parallel(16, 64):
                    if i == 0:
                        out[0, slot, base + j] = T.cast(acc[i, j], "bfloat16")

        return main

    return build


@target_cache(maxsize=16)
def _reduce(hidden, top_k, streams):
    flags = [*CUDA_BF16_COMPILE_FLAGS, *csrc_include("approx_math.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            outputs: T.Tensor((1, top_k + 1, hidden), "bfloat16"),
            weights: T.Tensor((1, top_k), "float32"),
            shared_logit: T.Tensor((1, 1), "bfloat16"),
            logits: T.Tensor((1, streams), "bfloat16"),
            residual: T.Tensor((1, streams * hidden), "bfloat16"),
            out: T.Tensor((1, streams * hidden), "bfloat16"),
        ):
            with T.Kernel(hidden // 256, threads=256) as bid:
                col = bid * 256 + T.get_thread_binding()
                acc = T.alloc_var("float32", init=0.0)
                for slot in T.unroll(top_k):
                    acc += T.cast(outputs[0, slot, col], "float32") * weights[0, slot]
                merge_column(
                    outputs[0, top_k, col],
                    T.cast(acc, "bfloat16"),
                    shared_logit,
                    logits,
                    residual,
                    out,
                    col,
                    hidden,
                    streams,
                )

        return main

    return build


class IndexedMoEResidualKernel(Kernel, IndexedMoEResidualFwdInterface):
    """Joint routed and shared projections with an in-order FP32 route reduction."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: IndexedMoEResidualCall) -> str | None:
        if call.batch != 1 or call.hidden % 256 or call.ffn % 128:
            return "requires single-token decode with D divisible by 256 and F divisible by 128"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.top_k, self.ffn, self.hidden = call.top_k, call.ffn, call.hidden
        self.kernel = _gate_up(call.hidden, call.ffn, call.experts, call.top_k)
        self.down_kernel = _down(call.hidden, call.ffn, call.experts, call.top_k)
        self.reduce_kernel = _reduce(call.hidden, call.top_k, call.streams)
        self.init_config()

    def _compile(self, cfg):
        return self.kernel()

    def _compile_down(self, cfg):
        return self.down_kernel()

    def _compile_reduce(self, cfg):
        return self.reduce_kernel()

    def forward(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
        mid = x.new_empty(1, self.top_k + 1, self.ffn)
        outputs = x.new_empty(1, self.top_k + 1, self.hidden)
        out = residual.new_empty(residual.shape)
        self.program(self._compile)(x, gate_up, ids, mid)
        self.program(self._compile_down)(mid, down, ids, outputs)
        self.program(self._compile_reduce)(outputs, weights, shared_logit, logits, residual, out)
        return out
