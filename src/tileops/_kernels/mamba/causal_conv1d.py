"""Depthwise causal short convolution of a Mamba-2 block: prefill over packed sequences, the
one-token decode step and draft verification, all with fused SiLU and a per-sequence
convolution state.

For a sequence occupying packed tokens ``[a, e)``, with ``d`` the dilation and ``span`` the
``(W - 1) * d`` tokens a filter covers, its ``span`` preceding tokens ``h``
(``conv_state[s]`` where ``has_initial_state[s]``, zeros otherwise)::

    xp[c, :]       = concat(h[c, :], x[a:e, c])
    y[a + i, c]    = act(bias[c] + sum_k weight[c, k] * xp[c, i + k * d])
    conv_state[s] <- xp[c, e - a : e - a + span]       (its last span tokens)

An empty sequence (``e == a``) keeps its state. A state has ``L >= span`` token columns.
Prefill and ordinary decode use the first ``span`` columns. Draft verification reads its
history from column ``num_accepted_tokens[s] - 1`` and keeps the last ``span + q - 1`` tokens
of history and its ``q`` tokens in the state's first columns.

Products accumulate in float32 and the output rounds to the input dtype. For decode and
draft verification, ``round_products=True`` also rounds each tap product to the weight
dtype before accumulation.
"""

import math
from typing import ClassVar

import tilelang
import tilelang.language as T
import torch
from tvm import DataType

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E, MAX_GRID_YZ_BLOCKS, WARP_LANES
from tileops._kernels.elementwise._division import approx_fdiv
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.mamba.call_spec import (
    CausalConv1dCall,
    CausalConv1dFwdInterface,
    CausalConv1dUpdateCall,
    CausalConv1dUpdateFwdInterface,
)
from tileops._kernels.state_pool import state_row

__all__ = ["CausalConv1dKernel", "CausalConv1dUpdateKernel", "CausalConv1dUpdateRegisterKernel"]


def _activate(acc, silu: bool):
    """``acc / (1 + 2^(-acc log2 e))`` in float32 when *silu*.

    The divisor is at least one, inside ``approx_fdiv``'s range; past ``2**126`` its zero
    quotient is SiLU's limit.
    """
    if not silu:
        return acc
    return approx_fdiv(acc, T.float32(1.0) + T.exp2(-acc * T.float32(LOG2E)))


def _state_refusal(call: "CausalConv1dCall | CausalConv1dUpdateCall") -> str | None:
    """Why a state of fewer than ``(W - 1) * dilation`` token columns does not serve *call*,
    or ``None`` when it does."""
    span = (call.width - 1) * call.dilation
    if call.state_len < span:
        return f"the filters span {span} tokens; a state of {call.state_len} columns is shorter"
    return None


def _vector(dim: int, dtype: torch.dtype) -> int:
    """Channels a thread holds: the widest of one 16-byte vector, 4, 2 or 1 that divides *dim*."""
    widest = 16 // torch.empty((), dtype=dtype).element_size()
    return next(v for v in (widest, 4, 2, 1) if v <= widest and dim % v == 0)


def _prefill_config(dim: int, width: int, dtype: torch.dtype, dilation: int, x_stride: int) -> dict:
    """Default launch geometry, shared by dispatch's memory check and the kernel build.

    A vector also divides *x_stride*, the elements between two tokens of ``x``, so each
    row's vectors stay aligned to their width. A block is one warp. An undilated warp walks
    two ring slots of tokens: short chunks keep the grid wide at a few hundred tokens and
    give each SM many warps at thousands. A dilated thread holds ``vec * (2 * sums - 1)``
    running sums and tokens, so it keeps at most four channels, and walks eight slots.
    """
    sums = (width - 1) * dilation + 1
    vec = _vector(math.gcd(dim, x_stride), dtype)
    seg = sums * max(1, 8 // sums)
    if dilation > 1:
        return {"vec": min(vec, 4), "warps": 1, "seg": seg, "steps": 8, "stages": 2}
    return {"vec": vec, "warps": 1, "seg": seg, "steps": 2, "stages": 2}


def _ring_bytes(cfg: dict, itemsize: int) -> int:
    """Shared memory a block's token ring takes under *cfg*."""
    return cfg["warps"] * cfg["stages"] * cfg["seg"] * WARP_LANES * cfg["vec"] * itemsize


def _resident(cfg: dict, dilation: int, itemsize: int, target) -> int:
    """Blocks an SM a build of *cfg* asks ptxas to hold (``__launch_bounds__``), or 0 for none.

    An undilated build asks for the blocks whose threads keep 128 registers each, as many as
    their rings fit in an SM's shared memory: a thread of the widest undilated build (8
    channels, 4 taps, float32 filters) fits in 128 registers without spilling, and an unbounded
    one takes more and leaves an SM fewer warps. A dilated thread holds more, and asks for none.
    """
    if dilation > 1:
        return 0
    blocks = target.regs_per_sm // (WARP_LANES * cfg["warps"] * 128)
    return min(blocks, target.smem_per_sm // _ring_bytes(cfg, itemsize))


@target_cache(maxsize=64)
def _causal_conv1d_kernel(
    dim: int,
    width: int,
    dtype: str,
    weight_dtype: str,
    dilation: int,
    state_len: int,
    has_bias: bool,
    has_init: bool,
    silu: bool,
    pooled: bool,
    x_stride: int,
):
    span = (width - 1) * dilation
    # One running sum per output a token can still feed: outputs n .. n + span.
    sums = span + 1

    # exp2 as one MUFU op, denormals flushed.
    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS, "--use_fast_math"])
    def _func(vec: int, warps: int, seg: int, steps: int, stages: int, resident: int):
        total = T.dynamic("total")
        batch = T.dynamic("batch")
        pool = T.dynamic("pool")
        block_d = WARP_LANES * vec
        # Keep each filter/bias load within 16 bytes even when it is wider than x.
        weight_vec = min(vec, 128 // DataType(weight_dtype).bits)
        chunk = seg * steps
        # Keeps every index into part a constant of the unrolled step.
        if seg % sums:
            raise ValueError(f"seg {seg} is not a multiple of the running sums {sums}")
        # cp.async moves 4, 8 or 16 bytes.
        async_copy = vec * DataType(dtype).bits >= 32

        @T.macro
        def stage(x, ring, w, buf, t0, lane, c0, ce):
            """Issue the copies of this lane's channels of tokens [t0, t0 + seg) into ring slot buf."""
            for i in T.unroll(seg):
                j = t0 + i
                live = T.And(c0 < dim, j < ce)
                if async_copy:
                    # A slot past the chunk zero-fills; its address stays in bounds.
                    T.ptx_cp_async(
                        T.access_ptr(ring[w, buf, i, lane * vec], "w", vec),
                        T.access_ptr(
                            x[T.if_then_else(live, j, 0), T.if_then_else(live, c0, 0)], "r", vec
                        ),
                        vec,
                        live,
                    )
                else:
                    for v in T.unroll(vec):
                        ring[w, buf, i, lane * vec + v] = T.if_then_else(
                            live,
                            x[T.if_then_else(live, j, 0), T.if_then_else(live, c0, 0) + v],
                            T.cast(0, dtype),
                        )
            if async_copy:
                T.ptx_commit_group()

        @T.macro
        def restart(part, hold, wf, bf, n):
            """Restart the sums of outputs n .. n + span - 1 from the span tokens before n in hold.

            Output n + d reads hold[d + k * dilation] through tap k, for every tap whose token
            lies before n; the taps on token n and later arrive with those tokens.
            """
            for d in T.unroll(span):
                for v in T.unroll(vec):
                    part[((n + d) % sums) * vec + v] = bf[v]
            for k in T.unroll(width):
                for d in T.unroll(span - k * dilation):
                    for v in T.unroll(vec):
                        part[((n + d) % sums) * vec + v] += wf[v * width + k] * T.cast(
                            hold[(d + k * dilation) * vec + v], "float32"
                        )

        @T.macro
        def arrive(part, prev, wf, bf, out, n):
            """Add the n-th token to the W outputs it feeds, then finish output n into out.

            Output n + m * dilation takes the token through tap W - 1 - m.
            """
            for v in T.unroll(vec):
                xv = T.cast(prev[v], "float32")
                for m in T.unroll(width):
                    part[((n + m * dilation) % sums) * vec + v] += (
                        wf[v * width + width - 1 - m] * xv
                    )
            for v in T.unroll(vec):
                out[v] = T.cast(_activate(part[(n % sums) * vec + v], silu), dtype)
            for v in T.unroll(vec):
                part[(n % sums) * vec + v] = bf[v]

        @T.macro
        def walk(x, weight, bias, conv_state, cu_seqlens, has_initial_state, slots, y):
            # A warp walks `chunk` packed tokens of block_d channels; each lane reads only the
            # ring slots it copied, so warps need no barrier.
            #
            # Only the warp whose chunk holds a sequence's first token reads or writes that
            # sequence's state: it computes the sequence's first span outputs, even past its
            # chunk's end, and writes the final state last.
            ys = T.min(T.ceildiv(T.ceildiv(total, chunk), warps), MAX_GRID_YZ_BLOCKS)
            with T.Kernel(
                T.ceildiv(dim, block_d),
                ys,
                T.ceildiv(T.ceildiv(T.ceildiv(total, chunk), warps), ys),
                threads=WARP_LANES * warps,
            ) as (bd, by, bz):
                if resident:
                    T.annotate_min_blocks_per_sm(resident)
                ring = T.alloc_shared((warps, stages, seg, block_d), dtype)
                tx = T.get_thread_binding()
                lane = tx % WARP_LANES
                w = tx // WARP_LANES
                c0 = bd * block_d + lane * vec
                cs = ((bz * ys + by) * warps + w) * chunk
                ce = T.min(cs + chunk, total)
                prev = T.alloc_local((vec,), dtype)
                # part[(n % sums) * vec + v]: the running sum of the chunk's n-th output.
                part = T.alloc_local((sums * vec,), "float32")
                hold = T.alloc_local((span * vec,), dtype)
                wgt = T.alloc_local((vec * width,), weight_dtype)
                wf = T.alloc_local((vec * width,), "float32")
                bia = T.alloc_local((vec,), weight_dtype)
                bf = T.alloc_local((vec,), "float32")
                out = T.alloc_local((vec,), dtype)
                lo = T.alloc_var("int32")
                hi = T.alloc_var("int32")
                seq = T.alloc_var("int32")
                start = T.alloc_var("int32")
                end = T.alloc_var("int32")
                skip = T.alloc_var("int32")
                first = T.alloc_var("int32")
                inner = T.alloc_var("bool")
                if cs < total:
                    for q in T.unroll(stages - 1):
                        if q < steps:
                            stage(x, ring, w, q, cs + q * seg, lane, c0, ce)
                        elif async_copy:
                            T.ptx_commit_group()
                    if c0 < dim:
                        # The thread's vec x W weights are contiguous: wgt[v * width + k].
                        for q in T.unroll(vec * width // weight_vec):
                            for v in T.vectorized(weight_vec):
                                wgt[q * weight_vec + v] = weight[c0 * width + q * weight_vec + v]
                        for e in T.unroll(vec * width):
                            wf[e] = T.cast(wgt[e], "float32")
                        for v in T.unroll(vec):
                            bf[v] = T.float32(0)
                        if has_bias:
                            for q in T.unroll(vec // weight_vec):
                                for v in T.vectorized(weight_vec):
                                    bia[q * weight_vec + v] = bias[c0 + q * weight_vec + v]
                            for v in T.unroll(vec):
                                bf[v] = T.cast(bia[v], "float32")
                    # The span tokens before cs, read before the search to overlap the two.
                    if c0 < dim:
                        for k in T.unroll(span):
                            j = cs - span + k
                            for v in T.unroll(vec):
                                hold[k * vec + v] = T.cast(0, dtype)
                            if j >= 0:
                                for v in T.vectorized(vec):
                                    hold[k * vec + v] = x[j, c0 + v]
                    # The sequence holding cs: the last one starting at or before it.
                    lo = 0
                    hi = batch - 1
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if cu_seqlens[mid] <= cs:
                            lo = mid
                        else:
                            hi = mid - 1
                    seq = lo
                    start = cu_seqlens[seq]
                    end = cu_seqlens[seq + 1]
                    # The first span outputs of a sequence starting in the chunk before are that
                    # chunk's.
                    skip = T.if_then_else(T.And(start < cs, cs - start < span), start + span, cs)
                    # The first sequence starting in [cs, ce), if any.
                    first = T.if_then_else(start == cs, seq, seq + 1)
                    # The chunk lies inside one sequence and writes every output it walks.
                    inner = T.And(T.And(cs + chunk <= total, end >= cs + chunk), skip <= cs)
                    # Tokens before the sequence's start are its state if it starts on cs, and
                    # otherwise feed only outputs the chunk before computes.
                    if c0 < dim:
                        for k in T.unroll(span):
                            if cs - span + k < start:
                                for v in T.unroll(vec):
                                    hold[k * vec + v] = T.cast(0, dtype)
                                if has_init and start == cs and has_initial_state[seq] != 0:
                                    for v in T.unroll(vec):
                                        hold[k * vec + v] = conv_state[
                                            state_row(slots, seq), c0 + v, k
                                        ]
                        restart(part, hold, wf, bf, 0)
                        for v in T.unroll(vec):
                            part[span * vec + v] = bf[v]
                    for st in T.serial(steps):
                        t0 = cs + st * seg
                        buf = st % stages
                        if st + stages - 1 < steps:
                            stage(
                                x,
                                ring,
                                w,
                                (st + stages - 1) % stages,
                                t0 + (stages - 1) * seg,
                                lane,
                                c0,
                                ce,
                            )
                        elif async_copy:
                            T.ptx_commit_group()
                        if async_copy:
                            T.ptx_wait_group(stages - 1)
                        if T.And(c0 < dim, inner):
                            for i in T.unroll(seg):
                                for v in T.vectorized(vec):
                                    prev[v] = ring[w, buf, i, lane * vec + v]
                                arrive(part, prev, wf, bf, out, i)
                                for v in T.vectorized(vec):
                                    y[t0 + i, c0 + v] = out[v]
                        elif c0 < dim:
                            for i in T.unroll(seg):
                                t = t0 + i
                                if t < ce:
                                    # A sequence starts at t; empty ones are skipped.
                                    if t >= end:
                                        # Only the sequence crossing cs has outputs the chunk
                                        # before computes.
                                        skip = t
                                        while end <= t:
                                            seq = seq + 1
                                            start = cu_seqlens[seq]
                                            end = cu_seqlens[seq + 1]
                                        for e in T.unroll(span * vec):
                                            hold[e] = T.cast(0, dtype)
                                        if has_init and has_initial_state[seq] != 0:
                                            for k in T.unroll(span):
                                                for v in T.unroll(vec):
                                                    hold[k * vec + v] = conv_state[
                                                        state_row(slots, seq), c0 + v, k
                                                    ]
                                        restart(part, hold, wf, bf, i)
                                    for v in T.vectorized(vec):
                                        prev[v] = ring[w, buf, i, lane * vec + v]
                                    arrive(part, prev, wf, bf, out, i)
                                    if t >= skip:
                                        for v in T.vectorized(vec):
                                            y[t, c0 + v] = out[v]
                    if c0 < dim:
                        # The first span outputs of a sequence starting in the chunk that run
                        # past its end.
                        if T.And(start >= cs, start + span > ce):
                            for e in T.unroll(span - 1):
                                t = ce + e
                                if T.And(t < start + span, t < end):
                                    for v in T.vectorized(vec):
                                        prev[v] = x[t, c0 + v]
                                    arrive(part, prev, wf, bf, out, chunk + e)
                                    for v in T.vectorized(vec):
                                        y[t, c0 + v] = out[v]
                        # Final states of the sequences starting in [cs, ce). An empty sequence
                        # keeps its state.
                        seq = first
                        while seq < batch and cu_seqlens[seq] < ce:
                            start = cu_seqlens[seq]
                            end = cu_seqlens[seq + 1]
                            if end > start:
                                for p in T.unroll(span):
                                    j = end - span + p
                                    for v in T.unroll(vec):
                                        hold[p * vec + v] = T.cast(0, dtype)
                                    if j >= start:
                                        for v in T.unroll(vec):
                                            hold[p * vec + v] = x[j, c0 + v]
                                    elif has_init and has_initial_state[seq] != 0:
                                        for v in T.unroll(vec):
                                            hold[p * vec + v] = conv_state[
                                                state_row(slots, seq), c0 + v, end - start + p
                                            ]
                                for p in T.unroll(span):
                                    for v in T.unroll(vec):
                                        conv_state[state_row(slots, seq), c0 + v, p] = hold[
                                            p * vec + v
                                        ]
                            seq = seq + 1

        @T.prim_func
        def main(
            x: T.StridedTensor((total, dim), (x_stride, 1), dtype),
            weight: T.Tensor((dim * width,), weight_dtype),
            bias: T.Tensor((dim,), weight_dtype),
            conv_state: T.Tensor((pool if pooled else batch, dim, state_len), dtype),
            cu_seqlens: T.Tensor((batch + 1,), "int32"),
            has_initial_state: T.Tensor((batch,), "uint8"),
            slots: T.Tensor((batch,) if pooled else (1,), "int32"),
            y: T.Tensor((total, dim), dtype),
        ):
            walk(
                x,
                weight,
                bias,
                conv_state,
                cu_seqlens,
                has_initial_state,
                slots if pooled else None,
                y,
            )

        return main

    return _func


class CausalConv1dKernel(Kernel, CausalConv1dFwdInterface):
    """Prefill over packed sequences, a warp a run of tokens of one channel strip.

    A warp walks ``seg * steps`` packed tokens of ``32 * vec`` channels through a
    ``stages``-slot cp.async ring in shared memory. A chunk lying whole inside one sequence,
    past the outputs the chunk before computes, walks its tokens without the per-token
    sequence checks. A chunk's channel strips run along the grid's x extent and the chunks
    along its y extent, wrapping onto z past the most blocks y holds. The sequence count and
    lengths are runtime values: one build serves every batch.
    ``x`` is read where it lies, its tokens ``x_stride`` elements apart, so the columns of a
    wider projection need no copy.

    Args:
        call: The convolution; ``CausalConv1dCall`` states its fields.
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def refusal(cls, call: CausalConv1dCall) -> str | None:
        reason = _state_refusal(call) or super().refusal(call)
        if reason is not None:
            return reason
        if call.x_stride < call.dim:
            return (
                f"x's tokens are {call.x_stride} elements apart, closer than its {call.dim} "
                "channels"
            )
        cfg = _prefill_config(call.dim, call.width, call.dtype, call.dilation, call.x_stride)
        need = _ring_bytes(cfg, call.dtype.itemsize)
        if need > call.smem_budget:
            return f"a block stages {need} bytes of tokens, past the {call.smem_budget} a block has"
        return None

    def __init__(self, call: CausalConv1dCall) -> None:
        super().__init__(device_index=call.device_index)
        self.dim, self.width, self.dtype = call.dim, call.width, call.dtype
        self.pooled, self.dilation, self.x_stride = call.pooled, call.dilation, call.x_stride
        self.kernel = _causal_conv1d_kernel(
            call.dim,
            call.width,
            self.dtype_str,
            self.dtype_to_str(call.weight_dtype),
            call.dilation,
            call.state_len,
            call.has_bias,
            call.has_init,
            call.silu,
            call.pooled,
            call.x_stride,
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        return _prefill_config(self.dim, self.width, self.dtype, self.dilation, self.x_stride)

    def _compile(self, cfg: dict):
        """The program ``forward`` launches, compiled from *cfg*."""
        resident = _resident(cfg, self.dilation, self.dtype.itemsize, self.build_target)
        return self.kernel(**cfg, resident=resident)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        bias: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
        cache_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = x.new_empty(x.shape)
        batch = cu_seqlens.shape[0] - 1
        # An absent bias, has_initial_state or cache_indices is never read; a view of its
        # shape and dtype fills the slot.
        if has_initial_state is None:
            flags = cu_seqlens.view(torch.uint8)[:batch]
        else:
            flags = has_initial_state.view(torch.uint8)
        self.program(self._compile)(
            x,
            weight.view(-1),
            bias if bias is not None else weight.view(-1)[: x.shape[1]],
            conv_state,
            cu_seqlens,
            flags,
            cache_indices if self.pooled else cu_seqlens[:1],
            y,
        )
        return y


def _update_block(dim: int, x_stride: int) -> tuple[int, int]:
    """The threads of an update block and the channels a thread convolves.

    When the channel count and token stride are even, a thread reads two adjacent
    16-bit channels in one aligned 4-byte load per token. Otherwise it reads one channel.
    At 128 threads, 16 blocks fill an SM's 64 warps and a block of 256 channels stages
    ``512 * L`` bytes of 16-bit state.
    """
    return 128, math.gcd(dim, x_stride, 2)


def _state_type(slots, dim, state_len, slot_pitch, channel_pitch, history_pitch, dtype):
    """The state's declaration: a flat row a slot, or ``[slots, D, L]`` at the pitches given."""
    if slot_pitch is None:
        return T.Tensor((slots, dim * state_len), dtype)
    return T.StridedTensor(
        (slots, dim, state_len), (slot_pitch, channel_pitch, history_pitch), dtype
    )


def _tap_product(weight, x, dtype, round_products):
    """``weight * x`` in float32, rounded to the weight's *dtype* under *round_products*."""
    product = T.cast(weight, "float32") * T.cast(x, "float32")
    return T.cast(T.cast(product, dtype), "float32") if round_products else product


@target_cache(maxsize=64)
def _causal_conv1d_update_kernel(
    dim: int,
    width: int,
    dilation: int,
    state_len: int,
    dtype: str,
    weight_dtype: str,
    has_bias: bool,
    silu: bool,
    pooled: bool,
    varlen: bool,
    rollback: bool,
    x_stride: int,
    state_strides: tuple[int, int, int] | None,
    round_products: bool = False,
):
    span = (width - 1) * dilation
    # The most tokens a sequence verifies: its state keeps span + q - 1 columns.
    tokens = state_len - span + 1 if varlen else 1
    window = span + tokens
    # Compact history uses the widest vector up to 16 bytes that divides a slot.
    state_vec = math.gcd(dim * state_len, 16 // DataType(dtype).bytes)

    slot_pitch, channel_pitch, history_pitch = state_strides or (None, None, None)

    @tilelang.jit(out_idx=[])
    def _func(threads: int, vec: int):
        batch = T.dynamic("batch")
        pool = T.dynamic("pool")
        slots_held = pool if pooled else batch
        state_type = _state_type(
            slots_held, dim, state_len, slot_pitch, channel_pitch, history_pitch, dtype
        )
        packed = T.dynamic("tokens")
        block_d = threads * vec
        region = block_d * state_len
        # A thread's vec filters are contiguous: a decode step reads them in the widest vector
        # of at most 16 bytes that divides them, and a verification one tap of vec at a time,
        # because the wider load slows a verification of one sequence.
        weight_vec = vec if rollback else math.gcd(vec * width, 16 // DataType(weight_dtype).bytes)

        @T.macro
        def step(x, weight, bias, conv_state, slots, accepted, offsets, y):
            # A block handles block_d channels of one sequence, vec per thread.
            # Compact history forms one contiguous region. For strided history each
            # thread gathers and scatters its channels one column at a time.
            with T.Kernel(T.ceildiv(dim, block_d), batch, threads=threads) as (bd, b):
                tx = T.get_thread_binding()
                c_first = bd * block_d
                c0 = c_first + tx * vec
                held = T.min(block_d, dim - c_first) * state_len
                rows = T.alloc_shared((region,), dtype)
                win = T.alloc_local((vec * window,), "float32")
                wraw = T.alloc_local((vec * width,), weight_dtype)
                bv = T.alloc_local((vec,), weight_dtype)
                xv = T.alloc_local((tokens * vec,), dtype)
                acc = T.alloc_local((vec,), "float32")
                out = T.alloc_local((vec,), dtype)
                slot = state_row(slots if pooled else None, b)
                first = accepted[b] - 1 if rollback else 0
                start = offsets[b] if varlen else b
                length = offsets[b + 1] - start if varlen else 1
                # The tokens, filters and state rows are all read before the first barrier, so
                # their loads are in flight together.
                if c0 < dim:
                    for i in T.unroll(tokens):
                        if i < length:
                            for v in T.vectorized(vec):
                                xv[i * vec + v] = x[start + i, c0 + v]
                    for q in T.unroll(vec * width // weight_vec):
                        for v in T.vectorized(weight_vec):
                            wraw[q * weight_vec + v] = weight[c0 * width + q * weight_vec + v]
                    if has_bias:
                        for v in T.vectorized(vec):
                            bv[v] = bias[c0 + v]
                if slot_pitch is not None:
                    if c0 < dim:
                        for j in T.serial(state_len):
                            for v in T.unroll(vec):
                                rows[(tx * vec + v) * state_len + j] = conv_state[slot, c0 + v, j]
                else:
                    for i in T.serial(T.ceildiv(region, threads * state_vec)):
                        flat = (tx + i * threads) * state_vec
                        if flat < held:
                            for e in T.vectorized(state_vec):
                                rows[flat + e] = conv_state[slot, c_first * state_len + flat + e]
                T.sync_threads()
                if c0 < dim:
                    for v in T.unroll(vec):
                        for j in T.unroll(span):
                            win[v * window + j] = T.cast(
                                rows[(tx * vec + v) * state_len + first + j], "float32"
                            )
                        for i in T.unroll(tokens):
                            win[v * window + span + i] = T.cast(xv[i * vec + v], "float32")
                    for i in T.unroll(tokens):
                        if i < length:
                            for v in T.unroll(vec):
                                acc[v] = T.cast(bv[v], "float32") if has_bias else T.float32(0)
                                for k in T.unroll(width):
                                    acc[v] += _tap_product(
                                        wraw[v * width + k],
                                        win[v * window + i + k * dilation],
                                        weight_dtype,
                                        round_products,
                                    )
                                out[v] = T.cast(_activate(acc[v], silu), dtype)
                            for v in T.vectorized(vec):
                                y[start + i, c0 + v] = out[v]
                # The first span + q - 1 columns take the window after its first token; the
                # columns past them keep what they held, and a sequence with no token keeps
                # its state.
                if length > 0:
                    if c0 < dim:
                        for v in T.unroll(vec):
                            for j in T.unroll(state_len):
                                if j < span + length - 1:
                                    rows[(tx * vec + v) * state_len + j] = T.cast(
                                        win[v * window + j + 1], dtype
                                    )
                    T.sync_threads()
                    if slot_pitch is not None:
                        if c0 < dim:
                            for j in T.serial(state_len):
                                for v in T.unroll(vec):
                                    conv_state[slot, c0 + v, j] = rows[
                                        (tx * vec + v) * state_len + j
                                    ]
                    else:
                        for i in T.serial(T.ceildiv(region, threads * state_vec)):
                            flat = (tx + i * threads) * state_vec
                            if flat < held:
                                for e in T.vectorized(state_vec):
                                    conv_state[slot, c_first * state_len + flat + e] = rows[
                                        flat + e
                                    ]

        @T.prim_func
        def main(
            x: T.StridedTensor((packed if varlen else batch, dim), (x_stride, 1), dtype),
            weight: T.Tensor((dim * width,), weight_dtype),
            bias: T.Tensor((dim,), weight_dtype),
            conv_state: state_type,
            slots: T.Tensor((batch,) if pooled else (1,), "int32"),
            accepted: T.Tensor((batch,) if rollback else (1,), "int32"),
            offsets: T.Tensor((batch + 1,) if varlen else (1,), "int32"),
            y: T.Tensor((packed if varlen else batch, dim), dtype),
        ):
            step(x, weight, bias, conv_state, slots, accepted, offsets, y)

        return main

    return _func


class CausalConv1dUpdateKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """Decode steps and draft verification: each sequence's tokens in turn from its state, a
    CTA a run of channels of one sequence.

    The block stages its channels' ``L``-column state rows in shared memory. It copies
    compact rows in vectors and gathers strided rows by indexing each channel and column.
    A thread reads history from column ``num_accepted_tokens - 1``, or 0 without it, and
    updates the first ``(W - 1) * dilation + q - 1`` columns. The block writes the rows
    back in the original layout, preserving the remaining columns.

    Args:
        call: The decode step; ``CausalConv1dUpdateCall`` states its fields.
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def refusal(cls, call: CausalConv1dUpdateCall) -> str | None:
        if call.state_strides is not None and not (call.varlen or call.rollback):
            return "a single step on strided history uses the register kernel"
        if call.varlen and not call.rollback:
            return "query_start_loc comes with num_accepted_tokens; it is not served alone"
        # The per-thread kernel touches at least one L2 line of every state row, whatever its
        # length; staging moves the whole row. A row of at most one line costs staging no line
        # the per-thread kernel does not touch, so a decode step stages its rows up to that
        # length; past it, which kernel is faster depends on the grid.
        line = 128  # bytes of an L2 cache line
        row = call.state_len * call.dtype.itemsize
        if not call.rollback and row > line:
            return f"a decode step's {row}-byte state rows are longer than one {line}-byte L2 line"
        threads, vec = _update_block(call.dim, call.x_stride)
        need = threads * vec * call.state_len * call.dtype.itemsize
        if need > call.smem_budget:
            return f"a block stages {need} bytes of state, past the {call.smem_budget} a block has"
        return _state_refusal(call) or super().refusal(call)

    def __init__(self, call: CausalConv1dUpdateCall) -> None:
        super().__init__(device_index=call.device_index)
        self.dim, self.dtype, self.pooled, self.varlen = (
            call.dim,
            call.dtype,
            call.pooled,
            call.varlen,
        )
        self.rollback = call.rollback
        self.x_stride = call.x_stride or call.dim
        self.kernel = _causal_conv1d_update_kernel(
            call.dim,
            call.width,
            call.dilation,
            call.state_len,
            self.dtype_str,
            self.dtype_to_str(call.weight_dtype),
            call.has_bias,
            call.silu,
            call.pooled,
            call.varlen,
            call.rollback,
            self.x_stride,
            call.state_strides,
            call.round_products,
        )

        self.init_config()
        # The index tensors this build leaves unread are declared one element wide.
        self._unread = torch.zeros(1, dtype=torch.int32, device=self._build_device)

    @property
    def default_config(self) -> dict:
        threads, vec = _update_block(self.dim, self.x_stride)
        return {"threads": threads, "vec": vec}

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        conv_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = x.new_empty(x.shape)
        self.program(self._compile)(
            x,
            weight.view(-1),
            bias if bias is not None else weight.view(-1)[: self.dim],
            conv_state.view(conv_state.shape[0], -1) if conv_state.is_contiguous() else conv_state,
            conv_state_indices if self.pooled else self._unread,
            num_accepted_tokens if self.rollback else self._unread,
            query_start_loc if self.varlen else self._unread,
            y,
        )
        return y


@target_cache(maxsize=64)
def _causal_conv1d_update_register_kernel(
    dim: int,
    width: int,
    dtype: str,
    weight_dtype: str,
    dilation: int,
    state_len: int,
    has_bias: bool,
    silu: bool,
    vec: int,
    pooled: bool,
    x_stride: int,
    state_strides: tuple[int, int, int] | None,
    round_products: bool = False,
):
    span = (width - 1) * dilation
    # For compact history, L == span places consecutive channels' windows back to back.
    packed = state_len == span
    # Keep weight and bias vectors at most 16 bytes, independently of the activation dtype.
    weight_vec = min(vec, 128 // DataType(weight_dtype).bits)

    slot_pitch, channel_pitch, history_pitch = state_strides or (None, None, None)

    @tilelang.jit(out_idx=[])
    def _func(threads: int):
        batch = T.dynamic("batch")
        pool = T.dynamic("pool")
        slots_held = pool if pooled else batch
        state_type = _state_type(
            slots_held, dim, state_len, slot_pitch, channel_pitch, history_pitch, dtype
        )
        block_d = threads * vec

        @T.macro
        def step(x, weight, bias, conv_state, slots, y):
            # A CTA handles block_d channels of one sequence. A thread holds vec filters
            # and reads the corresponding history windows using the pool's strides.
            with T.Kernel(T.ceildiv(dim, block_d), batch, threads=threads) as (bd, b):
                c0 = bd * block_d + T.get_thread_binding() * vec
                # A state is indexed by its row, so a pool slot stays out of the flat offset.
                base = c0 * state_len
                st = T.alloc_local((vec * span,), dtype)
                wraw = T.alloc_local((vec * width,), weight_dtype)
                xv = T.alloc_local((vec,), dtype)
                bv = T.alloc_local((vec,), weight_dtype)
                acc = T.alloc_local((vec,), "float32")
                out = T.alloc_local((vec,), dtype)
                if c0 < dim:
                    if slot_pitch is not None:
                        for k in T.unroll(span):
                            for v in T.vectorized(vec):
                                st[v * span + k] = conv_state[state_row(slots, b), c0 + v, k]
                    elif packed:
                        for q in T.unroll(span):
                            for v in T.vectorized(vec):
                                st[q * vec + v] = conv_state[
                                    state_row(slots, b), base + q * vec + v
                                ]
                    else:
                        for v in T.unroll(vec):
                            for k in T.unroll(span):
                                st[v * span + k] = conv_state[
                                    state_row(slots, b), base + v * state_len + k
                                ]
                    for q in T.unroll(vec * width // weight_vec):
                        for v in T.vectorized(weight_vec):
                            wraw[q * weight_vec + v] = weight[c0 * width + q * weight_vec + v]
                    for v in T.vectorized(vec):
                        xv[v] = x[b, c0 + v]
                    if has_bias:
                        for q in T.unroll(vec // weight_vec):
                            for v in T.vectorized(weight_vec):
                                bv[q * weight_vec + v] = bias[c0 + q * weight_vec + v]
                    for v in T.unroll(vec):
                        acc[v] = T.cast(bv[v], "float32") if has_bias else T.float32(0)
                        for k in T.unroll(width - 1):
                            acc[v] += _tap_product(
                                wraw[v * width + k],
                                st[v * span + k * dilation],
                                weight_dtype,
                                round_products,
                            )
                        acc[v] += _tap_product(
                            wraw[v * width + width - 1], xv[v], weight_dtype, round_products
                        )
                        out[v] = T.cast(_activate(acc[v], silu), dtype)
                    for v in T.vectorized(vec):
                        y[b, c0 + v] = out[v]
                    # Shift each channel's window by one token.
                    for v in T.unroll(vec):
                        for k in T.unroll(span - 1):
                            st[v * span + k] = st[v * span + k + 1]
                        st[v * span + span - 1] = xv[v]
                    if slot_pitch is not None:
                        for k in T.unroll(span):
                            for v in T.vectorized(vec):
                                conv_state[state_row(slots, b), c0 + v, k] = st[v * span + k]
                    elif packed:
                        for q in T.unroll(span):
                            for v in T.vectorized(vec):
                                conv_state[state_row(slots, b), base + q * vec + v] = st[
                                    q * vec + v
                                ]
                    else:
                        for v in T.unroll(vec):
                            for k in T.unroll(span):
                                conv_state[state_row(slots, b), base + v * state_len + k] = st[
                                    v * span + k
                                ]

        @T.prim_func
        def main(
            x: T.StridedTensor((batch, dim), (x_stride, 1), dtype),
            weight: T.Tensor((dim * width,), weight_dtype),
            bias: T.Tensor((dim,), weight_dtype),
            conv_state: state_type,
            slots: T.Tensor((batch,) if pooled else (1,), "int32"),
            y: T.Tensor((batch, dim), dtype),
        ):
            step(x, weight, bias, conv_state, slots if pooled else None, y)

        return main

    return _func


class CausalConv1dUpdateRegisterKernel(Kernel, CausalConv1dUpdateFwdInterface):
    """One decode token per sequence, a CTA a run of channels of one sequence, each thread's
    state tokens held in registers. Handles single steps on strided history and on
    compact history with state rows longer than one 128-byte L2 line.

    Args:
        call: The decode step; ``CausalConv1dUpdateCall`` states its fields.
    """

    supported_archs: list[int] = [80, 86, 89, 90]
    general: ClassVar[bool] = True

    @classmethod
    def refusal(cls, call: CausalConv1dUpdateCall) -> str | None:
        if call.varlen:
            return "the kernel convolves one token a sequence; query_start_loc is not served"
        if call.rollback:
            return "the kernel shifts the state by one token; num_accepted_tokens is not served"
        return _state_refusal(call) or super().refusal(call)

    def __init__(self, call: CausalConv1dUpdateCall) -> None:
        super().__init__(device_index=call.device_index)
        self.dtype = call.dtype
        self.pooled = call.pooled
        # A vector must divide every token pitch as well as the channel count.
        x_stride = call.x_stride or call.dim
        alignment = math.gcd(call.dim, x_stride)
        if call.state_strides is not None:
            slot, channel, history = call.state_strides
            # Cap at two channels per thread to keep enough blocks for small decode batches.
            # At D=10240 and 128 threads, eight channels would give only 10 blocks per token.
            alignment = math.gcd(alignment, 2, slot, history) if channel == 1 else 1
        self.kernel = _causal_conv1d_update_register_kernel(
            call.dim,
            call.width,
            self.dtype_str,
            self.dtype_to_str(call.weight_dtype),
            call.dilation,
            call.state_len,
            call.has_bias,
            call.silu,
            _vector(alignment, call.dtype),
            call.pooled,
            x_stride,
            call.state_strides,
            call.round_products,
        )
        self.init_config()
        # The slots an unpooled build leaves unread are declared one element wide.
        self._unread = torch.zeros(1, dtype=torch.int32, device=self._build_device)

    @property
    def default_config(self) -> dict:
        return {"threads": 128}

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        conv_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del num_accepted_tokens, query_start_loc
        y = x.new_empty(x.shape)
        # An absent bias is never read; a view of its shape and dtype fills the slot.
        self.program(self._compile)(
            x,
            weight.view(-1),
            bias if bias is not None else weight.view(-1)[: x.shape[1]],
            conv_state.view(conv_state.shape[0], -1) if conv_state.is_contiguous() else conv_state,
            conv_state_indices if self.pooled else self._unread,
            y,
        )
        return y
