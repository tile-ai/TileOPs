"""Block-scaled FP8 expert projections of one token, its experts read by id, on SM90."""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import QUANT_SCALE_BLOCK
from tileops._kernels.elementwise.activations import silu_and_mul
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.call_spec import (
    IndexedExpertDownFP8FwdInterface,
    IndexedExpertFP8Call,
    IndexedExpertGateUpFP8FwdInterface,
)
from tileops._kernels.moe.moe_grouped_gemm_fp8_decode import FP8_ROW_TILE, scaled_step
from tileops._kernels.quantization.fp8_quant import fp8_group_scales

__all__ = ["IndexedExpertDownFP8Kernel", "IndexedExpertGateUpFP8Kernel"]

# A tile's token row, then rows whose products nothing reads.
_ROW_TILE = FP8_ROW_TILE


def _smem_bytes(weight_rows: int, weight_tiles: int, num_stages: int) -> int:
    """Bytes of the ring: each stage's weight tiles, token tile and their scales."""
    tiles = (weight_tiles * weight_rows + _ROW_TILE) * QUANT_SCALE_BLOCK
    return num_stages * (tiles + (weight_tiles + 1) * 4)


@T.macro
def _accumulate(weight, row, weight_scale, row_scale, step, acc, block_n: int):
    """``acc += (weight @ row^T)`` under the row's and the weight's scales, as the decode grouped
    FP8 GEMM accumulates."""
    T.gemm(weight, row, step, transpose_B=True, clear_accum=True)
    for i, j in T.Parallel(block_n, _ROW_TILE):
        acc[i, j] += scaled_step(step[i, j], row_scale[0, 0], weight_scale[0, 0])


@target_cache(maxsize=32)
def _gate_up_kernel(experts: int, top_k: int, ffn: int, k: int, limit: float, eps: float):
    """One CTA per route and 128-column quantization group: the group's gate and up rows, so
    that its SwiGLU, its absolute maximum and its codes need no other CTA."""
    block = QUANT_SCALE_BLOCK
    groups, scale_k = ffn // block, k // block

    # Every thread issues its share of the stages' asynchronous copies; a producer warp-group's
    # hand-off would add a latency to each of a decode call's few K steps.
    @tilelang.jit(
        out_idx=[],
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS, *csrc_include("approx_math.h")],
    )
    def _indexed_gate_up_fp8(num_stages: int):
        group_scales = fp8_group_scales(1, eps, False, "bfloat16")

        @T.prim_func
        def _indexed_gate_up_fp8_main(
            x: T.Tensor((1, k), "float8_e4m3fn"),
            x_scale: T.Tensor((1, scale_k), "float32"),
            weight: T.Tensor((experts, 2 * ffn, k), "float8_e4m3fn"),
            weight_scale: T.Tensor((experts, 2 * groups, scale_k), "float32"),
            ids: T.Tensor((1, top_k), "int32"),
            codes: T.Tensor((1, top_k, ffn), "float8_e4m3fn"),
            scales: T.Tensor((1, top_k, groups), "float32"),
        ):
            with T.Kernel(groups, top_k, threads=256) as (group, slot):
                expert = ids[0, slot]
                n0 = group * block
                row = T.alloc_shared((_ROW_TILE, block), "float8_e4m3fn")
                gate_w = T.alloc_shared((block, block), "float8_e4m3fn")
                up_w = T.alloc_shared((block, block), "float8_e4m3fn")
                row_s = T.alloc_shared((1, 1), "float32")
                gate_s = T.alloc_shared((1, 1), "float32")
                up_s = T.alloc_shared((1, 1), "float32")
                step = T.alloc_fragment((block, _ROW_TILE), "float32")
                gate = T.alloc_fragment((block, _ROW_TILE), "float32")
                up = T.alloc_fragment((block, _ROW_TILE), "float32")
                T.clear(gate)
                T.clear(up)
                for kk in T.Pipelined(scale_k, num_stages=num_stages):
                    k0 = kk * block
                    # The whole tile, so that the row rides the ring's asynchronous copies as
                    # the weights do: the rows past the token's are outside ``x`` and load zeros.
                    T.copy(x[0:_ROW_TILE, k0 : k0 + block], row)
                    T.copy(weight[expert, n0 : n0 + block, k0 : k0 + block], gate_w)
                    T.copy(weight[expert, ffn + n0 : ffn + n0 + block, k0 : k0 + block], up_w)
                    T.copy(x_scale[0:1, kk : kk + 1], row_s)
                    T.copy(weight_scale[expert, group : group + 1, kk : kk + 1], gate_s)
                    T.copy(
                        weight_scale[expert, groups + group : groups + group + 1, kk : kk + 1],
                        up_s,
                    )
                    _accumulate(gate_w, row, gate_s, row_s, step, gate, block)
                    _accumulate(up_w, row, up_s, row_s, step, up, block)
                # The group crosses from the WGMMA's rows to one row a thread holds a piece of.
                hidden_s = T.alloc_shared((1, block), "bfloat16")
                for i, j in T.Parallel(block, _ROW_TILE):
                    if j == 0:
                        hidden_s[0, i] = T.cast(
                            silu_and_mul(
                                T.cast(gate[i, j], "bfloat16"),
                                T.cast(up[i, j], "bfloat16"),
                                "bfloat16",
                                limit,
                            ),
                            "bfloat16",
                        )
                hidden = T.alloc_fragment((1, block), "bfloat16")
                quantized = T.alloc_fragment((1, block), "float8_e4m3fn")
                scale = T.alloc_fragment((1,), "float32")
                recip = T.alloc_fragment((1,), "float32")
                T.copy(hidden_s, hidden)
                group_scales(hidden, scale, recip)
                for i, j in T.Parallel(1, block):
                    quantized[i, j] = hidden[i, j] * recip[i]
                for i in T.Parallel(1):
                    scales[0, slot, group] = scale[i]
                T.copy(quantized, codes[0, slot : slot + 1, n0 : n0 + block])

        return _indexed_gate_up_fp8_main

    return _indexed_gate_up_fp8


@target_cache(maxsize=32)
def _down_kernel(experts: int, top_k: int, n: int, k: int):
    """One CTA per route and ``block_n``-row weight tile."""
    block_k = QUANT_SCALE_BLOCK
    scale_k = k // block_k

    @tilelang.jit(
        out_idx=[],
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _indexed_down_fp8(block_n: int, num_stages: int):
        @T.prim_func
        def _indexed_down_fp8_main(
            rows: T.Tensor((1, top_k, k), "float8_e4m3fn"),
            rows_scale: T.Tensor((1, top_k, scale_k), "float32"),
            weight: T.Tensor((experts, n, k), "float8_e4m3fn"),
            weight_scale: T.Tensor((experts, n // block_k, scale_k), "float32"),
            ids: T.Tensor((1, top_k), "int32"),
            out: T.Tensor((1, top_k, n), "bfloat16"),
        ):
            with T.Kernel(n // block_n, top_k, threads=128) as (tile, slot):
                expert = ids[0, slot]
                n0 = tile * block_n
                group = n0 // block_k
                row = T.alloc_shared((_ROW_TILE, block_k), "float8_e4m3fn")
                w = T.alloc_shared((block_n, block_k), "float8_e4m3fn")
                row_s = T.alloc_shared((1, 1), "float32")
                w_s = T.alloc_shared((1, 1), "float32")
                step = T.alloc_fragment((block_n, _ROW_TILE), "float32")
                acc = T.alloc_fragment((block_n, _ROW_TILE), "float32")
                T.clear(acc)
                for kk in T.Pipelined(scale_k, num_stages=num_stages):
                    k0 = kk * block_k
                    T.copy(rows[0, slot : slot + 1, k0 : k0 + block_k], row[0:1, :])
                    T.copy(weight[expert, n0 : n0 + block_n, k0 : k0 + block_k], w)
                    T.copy(rows_scale[0, slot : slot + 1, kk : kk + 1], row_s)
                    T.copy(weight_scale[expert, group : group + 1, kk : kk + 1], w_s)
                    _accumulate(w, row, w_s, row_s, step, acc, block_n)
                for i, j in T.Parallel(block_n, _ROW_TILE):
                    if j == 0:
                        out[0, slot, n0 + i] = acc[i, j]

        return _indexed_down_fp8_main

    return _indexed_down_fp8


class _IndexedExpertFP8Kernel(Kernel):
    """One token's FP8 projection through its routed experts."""

    supported_archs: list[int] = [90]
    # The weight tiles one ring stage holds, the rows of one, and the stages.
    _WEIGHT_TILES: int
    _BLOCK_N: int
    _NUM_STAGES: int
    # Shared memory past the ring.
    _EPILOGUE_BYTES = 0

    @classmethod
    def refusal(cls, call: IndexedExpertFP8Call) -> str | None:
        """One token, hidden and intermediate widths of whole 128-wide scale blocks, and a ring
        that fits in shared memory."""
        if call.num_tokens != 1:
            return f"serves one token, got {call.num_tokens}"
        if call.hidden_size % QUANT_SCALE_BLOCK or call.ffn_size % QUANT_SCALE_BLOCK:
            return (
                f"needs H and F multiples of {QUANT_SCALE_BLOCK}, got H = {call.hidden_size}, "
                f"F = {call.ffn_size}"
            )
        need = _smem_bytes(cls._BLOCK_N, cls._WEIGHT_TILES, cls._NUM_STAGES) + cls._EPILOGUE_BYTES
        if need > call.smem_budget:
            return f"takes {need} bytes of shared memory, past {call.smem_budget}"
        return super().refusal(call)

    def __init__(self, call: IndexedExpertFP8Call, kernel: Callable) -> None:
        super().__init__(device_index=call.device_index)
        self.call = call
        self.kernel = kernel
        self.init_config()


class IndexedExpertGateUpFP8Kernel(_IndexedExpertFP8Kernel, IndexedExpertGateUpFP8FwdInterface):
    """Gate and up WGMMA chains of one quantization group, then its SwiGLU and its codes."""

    _WEIGHT_TILES = 2
    _BLOCK_N = QUANT_SCALE_BLOCK
    # A CTA holds its SM alone, so its ring alone keeps the weight loads in flight: two stages
    # leave the reads exposed, and past four the ring outgrows what a short K loop refills.
    _NUM_STAGES = 4
    # The group in bfloat16 between the activation and the quantization.
    _EPILOGUE_BYTES = 2 * QUANT_SCALE_BLOCK

    def __init__(self, call: IndexedExpertFP8Call) -> None:
        kernel = _gate_up_kernel(
            call.num_experts,
            call.top_k,
            call.ffn_size,
            call.hidden_size,
            call.swiglu_limit,
            call.quant_eps,
        )
        super().__init__(call, kernel)

    @property
    def default_config(self) -> dict:
        return {"num_stages": self._NUM_STAGES}

    def forward(self, x, x_scale, weight, weight_scale, expert_ids):
        c = self.call
        codes = x.new_empty(1, c.top_k, c.ffn_size)
        scales = x_scale.new_empty(1, c.top_k, c.ffn_size // QUANT_SCALE_BLOCK)
        self.program(self._compile)(x, x_scale, weight, weight_scale, expert_ids, codes, scales)
        return codes, scales


class IndexedExpertDownFP8Kernel(_IndexedExpertFP8Kernel, IndexedExpertDownFP8FwdInterface):
    """One WGMMA chain per route and 64-row weight tile."""

    # A 64-row tile leaves room for twice the CTAs a SM of a 128-row one, whose rings keep more
    # weight loads in flight.
    _BLOCK_N = 64
    _WEIGHT_TILES = 1
    # Several CTAs share a SM, so a shallower ring than the gate/up one keeps more of them
    # resident.
    _NUM_STAGES = 3

    def __init__(self, call: IndexedExpertFP8Call) -> None:
        kernel = _down_kernel(call.num_experts, call.top_k, call.hidden_size, call.ffn_size)
        super().__init__(call, kernel)

    @property
    def default_config(self) -> dict:
        return {"block_n": self._BLOCK_N, "num_stages": self._NUM_STAGES}

    def forward(self, rows, rows_scale, weight, weight_scale, expert_ids):
        out = torch.empty(
            (1, self.call.top_k, self.call.hidden_size), dtype=torch.bfloat16, device=rows.device
        )
        self.program(self._compile)(rows, rows_scale, weight, weight_scale, expert_ids, out)
        return out
