"""The lightning indexer's FP8 queries: each head row rotated, Hadamard-transformed and
quantized in registers, its row scale folded into its head weight.

A row's stages are the ops DeepSeek-V4-Flash's indexer runs one after another, with their
arithmetic and their roundings to bfloat16 between them: the rotation as
``RoPECosSinKernel``'s compiled code evaluates it, ``HadamardWarpRowsKernel``'s MMA pair,
butterflies and scaling, ``FP4QuantKernel``'s block scales and e2m1 rounding, and
``FP8QuantKernel``'s power-of-two scales.
"""

import dataclasses
import functools
from abc import abstractmethod
from typing import Any

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import Entry, Kernel, KernelInterface
from tileops._kernels.quantization.fp4_quant import e2m1_scale_exponent, e2m1_value
from tileops._kernels.quantization.fp8_quant import ue8m0_scale_exponent
from tileops._kernels.quantization.group_quant import exponent_scale
from tileops._kernels.transform.hadamard_register import (
    butterflies,
    first_bits,
    mma_operand_dtype,
    pow2_scale,
    scaled_output,
    sylvester_fragment,
    warp_rows_strides,
)

__all__ = [
    "FP8LightningIndexQueryCall",
    "FP8LightningIndexQueryFwdInterface",
    "FP8LightningIndexQueryKernel",
]


@dataclasses.dataclass(frozen=True)
class FP8LightningIndexQueryCall(CallSpec):
    """Heads, head width, rotary half width, the weights' dtype and whether the table offset
    is a tensor; the token count and the table's rows are dynamic in every kernel."""

    heads: int = 0
    head_dim: int = 0
    rotary_half: int = 0
    weights_dtype: torch.dtype = torch.bfloat16
    offset_tensor: bool = False


class FP8LightningIndexQueryFwdInterface(KernelInterface):
    """The FP8 queries and folded head weights of the lightning indexer."""

    request = FP8LightningIndexQueryCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seqlen_offsets: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize each head row of *q*; nothing is written in place.

        Token ``s`` reads table row ``s + seqlen_offsets``. A head row rotates its trailing
        ``2 * call.rotary_half`` columns by adjacent pairs, takes the Hadamard transform scaled
        by ``1 / sqrt(call.head_dim)``, is fake-quantized to e2m1 per 32 columns under
        power-of-two scales, and is quantized to e4m3 under its power-of-two scale, whose
        product with the row's weight is its folded weight.

        Args:
            q: bfloat16 ``(S, call.heads, call.head_dim)``, contiguous.
            weights: ``call.weights_dtype`` ``(S, call.heads)``, contiguous.
            cos: float32 ``(P, call.rotary_half)``, contiguous.
            sin: float32 ``(P, call.rotary_half)``, contiguous.
            seqlen_offsets: An int from 0 to ``P - S``, or int32 ``(1,)`` where
                ``call.offset_tensor``, a token whose row falls outside the tables reading
                its nearest row.

        Returns:
            New contiguous ``(index_q, index_weights)``: float8_e4m3fn shaped as *q* and
            float32 shaped as *weights*.
        """


@target_cache(maxsize=32)
def _index_query_kernel(
    heads: int,
    log_d: int,
    rotary_half: int,
    weights_dtype: str,
    offset_tensor: bool,
    slots: int,
    ctas: int,
):
    """Head rows of 2**log_d, 32 to 512 elements, each owned by four lanes of one warp, as
    ``_hadamard_warp_rows_kernel`` holds them: slot ``s`` of lane ``(g, quad)`` holds columns
    ``s % (d / 32) * 32 + quad * 8`` on of row ``s // (d / 32) * 8 + g`` of the warp's block,
    so a 32-column FP4 block is one slot of a lane quad.
    """

    @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True})
    def _func():
        d = 1 << log_d
        slots_per_row = d // 32
        rows_per_thread = slots // slots_per_row
        rows_per_warp = 8 * rows_per_thread
        rope_start = d - 2 * rotary_half
        fp8_floor = 1e-4
        rows = T.dynamic("rows", "int64")
        table = T.dynamic("table")

        @T.macro
        def load(q, xa, block, g, quad):
            """The slots of block *block*'s rows, those past ``rows`` left as they are."""
            for s in T.unroll(slots):
                row = block * rows_per_warp + s // slots_per_row * 8 + g
                if row < rows:
                    for v in T.vectorized(8):
                        xa[s * 8 + v] = q[row, s % slots_per_row * 32 + quad * 8 + v]

        @T.macro
        def rotate(cos, sin, xa, offset, block, g, quad):
            """Each pair of the rotated columns as ``RoPECosSinKernel``'s compiled rotation
            evaluates it: one product rounded, the other fused into its add."""
            for s in T.unroll(slots):
                row = block * rows_per_warp + s // slots_per_row * 8 + g
                at = T.max(
                    T.int64(0),
                    T.min(row // heads + T.Cast("int64", offset), T.Cast("int64", table) - 1),
                )
                for p in T.unroll(4):
                    col = s % slots_per_row * 32 + quad * 8 + 2 * p
                    if col >= rope_start:
                        f = (col - rope_start) // 2
                        c = cos[at, f]
                        sn = sin[at, f]
                        lo = T.cast(xa[s * 8 + 2 * p], "float32")
                        hi = T.cast(xa[s * 8 + 2 * p + 1], "float32")
                        xa[s * 8 + 2 * p] = T.cast(
                            T.ieee_fmaf(lo, c, -T.ieee_mul(hi, sn)), "bfloat16"
                        )
                        xa[s * 8 + 2 * p + 1] = T.cast(
                            T.ieee_fmaf(lo, sn, T.ieee_mul(hi, c)), "bfloat16"
                        )

        @T.macro
        def quad_max(amax):
            """``amax[0]``, a lane's maximum, the maximum over its row's lane quad."""
            amax[0] = T.max(amax[0], T.shfl_xor(amax[0], 1))
            amax[0] = T.max(amax[0], T.shfl_xor(amax[0], 2))

        @T.macro
        def fp4_fake_quant(acc, fq, amax):
            """*fq* the transform *acc*, rounded to bfloat16, fake-quantized to e2m1 a slot at a
            time as ``FP4QuantKernel`` quantizes a block."""
            for s in T.unroll(slots):
                amax[0] = T.float32(0)
                for v in T.unroll(8):
                    acc[s * 8 + v] = T.cast(
                        scaled_output(acc[s * 8 + v], log_d, "bfloat16"), "float32"
                    )
                    amax[0] = T.max(amax[0], T.abs(acc[s * 8 + v]))
                quad_max(amax)
                exponent = e2m1_scale_exponent(amax[0])
                recip = exponent_scale(T.uint32(254) - exponent)
                for v in T.unroll(8):
                    fq[s * 8 + v] = T.cast(
                        e2m1_value(acc[s * 8 + v] * recip) * exponent_scale(exponent), "bfloat16"
                    )

        @T.macro
        def fp8_quant(fq, amax, amax16, codes, weights, index_q, index_weights, block, g, quad):
            """Each row of *fq* as e4m3 codes under its power-of-two scale, as ``FP8QuantKernel``
            quantizes a group, and the scale times the row's weight."""
            for r in T.unroll(rows_per_thread):
                amax16[0] = T.bfloat16(0)
                for s in T.unroll(slots_per_row):
                    for v in T.unroll(8):
                        amax16[0] = T.max(amax16[0], T.abs(fq[(r * slots_per_row + s) * 8 + v]))
                amax[0] = T.cast(amax16[0], "float32")
                quad_max(amax)
                biased = ue8m0_scale_exponent(T.max(amax[0], fp8_floor))
                recip = T.cast(exponent_scale(T.uint32(254) - biased), "bfloat16")
                row = block * rows_per_warp + r * 8 + g
                for s in T.unroll(slots_per_row):
                    for v in T.unroll(8):
                        codes[v] = T.cast(
                            fq[(r * slots_per_row + s) * 8 + v] * recip, "float8_e4m3fn"
                        )
                    if row < rows:
                        for v in T.vectorized(8):
                            index_q[row, s * 32 + quad * 8 + v] = codes[v]
                if row < rows and quad == 0:
                    index_weights[row] = T.cast(weights[row], "float32") * exponent_scale(biased)

        @T.macro
        def body(q, weights, cos, sin, offsets, index_q, index_weights):
            blocks = T.ceildiv(rows, rows_per_warp)
            with T.Kernel(T.Cast("int32", T.min(blocks, T.int64(ctas))), threads=32) as bx:
                offset = offsets[0] if offset_tensor else offsets
                lane = T.get_thread_binding()
                g = lane // 4
                quad = lane % 4
                xa = T.alloc_local((slots * 8,), "bfloat16")
                hb = T.alloc_local((8,), "bfloat16")
                acc = T.alloc_local((slots * 8,), "float32")
                fq = T.alloc_local((slots * 8,), "bfloat16")
                amax = T.alloc_local((1,), "float32")
                amax16 = T.alloc_local((1,), "bfloat16")
                codes = T.alloc_local((8,), "float8_e4m3fn")
                first = T.Cast("int64", bx)
                grid = T.min(blocks, T.int64(ctas))
                load(q, xa, first, g, quad)
                sylvester_fragment(hb, lane, pow2_scale(log_d))
                for it in T.serial(T.ceildiv(blocks - first, grid)):
                    b = first + it * grid
                    rotate(cos, sin, xa, offset, b, g, quad)
                    first_bits(xa, hb, acc, slots, mma_operand_dtype("bfloat16"))
                    load(q, xa, b + grid, g, quad)
                    butterflies(acc, warp_rows_strides(log_d), 0, slots * 8)
                    fp4_fake_quant(acc, fq, amax)
                    fp8_quant(fq, amax, amax16, codes, weights, index_q, index_weights, b, g, quad)

        if offset_tensor:

            @T.prim_func
            def main(
                q: T.Tensor((rows, d), "bfloat16"),
                weights: T.Tensor((rows,), weights_dtype),
                cos: T.Tensor((table, rotary_half), "float32"),
                sin: T.Tensor((table, rotary_half), "float32"),
                offsets: T.Tensor((1,), "int32"),
                index_q: T.Tensor((rows, d), "float8_e4m3fn"),
                index_weights: T.Tensor((rows,), "float32"),
            ):
                body(q, weights, cos, sin, offsets, index_q, index_weights)

        else:

            @T.prim_func
            def main(
                q: T.Tensor((rows, d), "bfloat16"),
                weights: T.Tensor((rows,), weights_dtype),
                cos: T.Tensor((table, rotary_half), "float32"),
                sin: T.Tensor((table, rotary_half), "float32"),
                index_q: T.Tensor((rows, d), "float8_e4m3fn"),
                index_weights: T.Tensor((rows,), "float32"),
                offset: T.int32,
            ):
                body(q, weights, cos, sin, offset, index_q, index_weights)

        return main

    return _func


class FP8LightningIndexQueryKernel(Kernel, FP8LightningIndexQueryFwdInterface):
    """Head rows of 32 to 512 columns, each in four lanes' registers from load to store.

    Args:
        heads: Heads a token.
        head_dim: Columns of a head row, a power of two from 32 to 512.
        rotary_half: Half the rotated trailing columns of a row.
        weights_dtype: bfloat16 or float32.
        offset_tensor: Whether the table offset is an int32 tensor rather than an int.
        config: Optional ``{"slots", "ctas_per_sm"}`` override.
        sm_count: SMs of the device; the grid is that many times ``ctas_per_sm``.
        device_index: The device the kernel runs on.
    """

    supported_archs: list[int] = [89, 90]

    @classmethod
    def refusal(cls, call: FP8LightningIndexQueryCall) -> str | None:
        if not 32 <= call.head_dim <= 512:
            return f"head_dim = {call.head_dim}: a lane quad's slots hold a row of 32 to 512"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: FP8LightningIndexQueryCall) -> Entry:
        index = call.device_index
        sms = call.sm_count
        return (call, index), lambda: cls(
            call.heads,
            call.head_dim,
            call.rotary_half,
            call.weights_dtype,
            call.offset_tensor,
            sm_count=sms,
            device_index=index,
        )

    def __init__(
        self,
        heads: int,
        head_dim: int,
        rotary_half: int,
        weights_dtype: torch.dtype,
        offset_tensor: bool,
        config: dict[str, Any] | None = None,
        *,
        sm_count: int,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.heads = heads
        self.head_dim = head_dim
        self.rotary_half = rotary_half
        self.weights_dtype = weights_dtype
        self.offset_tensor = offset_tensor
        self.sm_count = sm_count
        self.kernel = functools.partial(
            self._program,
            heads,
            head_dim.bit_length() - 1,
            rotary_half,
            self.dtype_to_str(weights_dtype),
            offset_tensor,
        )
        self.init_config(config)

    def _program(
        self,
        heads: int,
        log_d: int,
        rotary_half: int,
        weights_dtype: str,
        offset_tensor: bool,
        slots: int,
        ctas_per_sm: int,
    ):
        ctas = ctas_per_sm * self.sm_count
        return _index_query_kernel(
            heads, log_d, rotary_half, weights_dtype, offset_tensor, slots, ctas
        )

    def _compile(self, cfg: dict[str, Any]):
        """The program ``forward`` launches, compiled from *cfg*."""
        return self.kernel(**cfg)()

    @property
    def default_config(self) -> dict[str, Any]:
        return {"slots": max(4, self.head_dim // 32), "ctas_per_sm": 64}

    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seqlen_offsets: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        index_q = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
        index_weights = torch.empty(weights.shape, dtype=torch.float32, device=q.device)
        rows = weights.numel()
        tensors = [q.view(rows, self.head_dim), weights.view(rows), cos, sin]
        if self.offset_tensor:
            tensors.append(seqlen_offsets)
        tensors += [index_q.view(rows, self.head_dim), index_weights.view(rows)]
        if not self.offset_tensor:
            tensors.append(seqlen_offsets)
        self.program(self._compile)(*tensors)
        return index_q, index_weights
