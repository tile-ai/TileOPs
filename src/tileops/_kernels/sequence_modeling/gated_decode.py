"""Single-token gated residual and Gated DeltaNet fusion kernels."""

import math
import operator
from abc import abstractmethod
from dataclasses import dataclass

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.constants import LOG2E
from tileops._kernels.elementwise._division import approx_fdiv
from tileops._kernels.elementwise.activations import SigmoidFwdKernel, SiLUFwdKernel
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.linear_attention.prefill_common import softplus
from tileops._kernels.norm._config import block_sum, group_lanes
from tileops._kernels.streaming_load import load16_nc_evict_first
from tileops._kernels.warp_reduce import warp_reduce

__all__ = [
    "FusedGatedDeltaNetDecodeCall",
    "FusedGatedDeltaNetDecodeFwdInterface",
    "FusedGatedDeltaNetDecodeKernel",
    "GatedResidualMixCall",
    "GatedResidualMixFwdInterface",
    "GatedResidualMixKernel",
    "GatedResidualProjectionCall",
    "GatedResidualProjectionFwdInterface",
    "GatedResidualProjectionKernel",
    "MoEResidualMergeCall",
    "MoEResidualMergeFwdInterface",
    "MoEResidualMergeKernel",
]


@dataclass(frozen=True)
class GatedResidualMixCall(CallSpec):
    """``batch`` tokens of ``streams`` residual streams ``hidden`` wide, mixed at ``rank``."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    rank: int = 0
    eps: float = 1e-6


class GatedResidualMixFwdInterface(KernelInterface):
    """Grouped RMSNorm, low-rank stream mixing and raw injection logits."""

    request = GatedResidualMixCall

    @abstractmethod
    def forward(self, residual, norm_weight, joint_weight, up_weight):
        """Return two BF16 tensors [B,D] and [B,S], mixed input and raw injection logits; no read-only input is modified."""


@dataclass(frozen=True)
class GatedResidualProjectionCall(CallSpec):
    """``batch`` branches ``branch_width`` wide projected into ``streams`` streams ``hidden``
    wide."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    branch_width: int = 0


class GatedResidualProjectionFwdInterface(KernelInterface):
    """Branch projection injected into the gated residual streams."""

    request = GatedResidualProjectionCall

    @abstractmethod
    def forward(self, branch, weight, residual, logits):
        """Return BF16 residual [B,S*D] after projection and gated injection; no read-only input is modified."""


@dataclass(frozen=True)
class FusedGatedDeltaNetDecodeCall(CallSpec):
    """``batch`` inputs ``hidden`` wide projected to ``projected`` columns, ``channels`` of them
    convolved, over ``heads`` recurrent states ``head_dim`` square."""

    batch: int = 0
    hidden: int = 0
    projected: int = 0
    channels: int = 0
    heads: int = 0
    head_dim: int = 0
    eps: float = 1e-6


class FusedGatedDeltaNetDecodeFwdInterface(KernelInterface):
    """One projected Gated DeltaNet step over its convolution and recurrent states."""

    request = FusedGatedDeltaNetDecodeCall

    @abstractmethod
    def forward(self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight):
        """Return BF16 gated normalized output [B,H*K]; update both states in place; no read-only input is modified."""


@dataclass(frozen=True)
class MoEResidualMergeCall(CallSpec):
    """``batch`` expert outputs ``hidden`` wide merged into ``streams`` residual streams."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0


class MoEResidualMergeFwdInterface(KernelInterface):
    """Shared and routed expert outputs merged and injected into the residual streams."""

    request = MoEResidualMergeCall

    @abstractmethod
    def forward(self, shared, routed, shared_logit, logits, residual):
        """Return BF16 residual [B,S*D] after shared/routed merge and gated injection; no read-only input is modified."""


@T.macro
def warp_dot(x, weight, row, lane, acc, width: int, groups: int):
    a = T.alloc_local((8,), "bfloat16")
    b = T.alloc_local((8,), "bfloat16")
    for group in T.unroll(groups):
        acc[group] = 0.0
    for step in T.serial(T.ceildiv(width, groups * 256)):
        for group in T.unroll(groups):
            col = (step * groups + group) * 256 + lane * 8
            for j in T.vectorized(8):
                a[j] = T.if_then_else(col + j < width, x[0, col + j], T.cast(0, x.dtype))
                b[j] = T.if_then_else(col + j < width, weight[row, col + j], T.cast(0, x.dtype))
            for j in T.unroll(8):
                acc[group] += T.cast(a[j], "float32") * T.cast(b[j], "float32")
    warp_reduce(acc, operator.add, count=groups, high_first=True)
    if groups == 8:
        for j in T.unroll(4):
            acc[j] += acc[j + 4]
    if groups >= 4:
        for j in T.unroll(2):
            acc[j] += acc[j + 2]
    if groups >= 2:
        acc[0] += acc[1]


@T.macro
def split_input_dot(x, weight, row, lane, part, acc, width: int):
    prefetch_a = T.alloc_local((2, 8), "bfloat16")
    prefetch_b = T.alloc_local((2, 8), "bfloat16")
    for group in T.unroll(2):
        acc[group] = 0.0
    for step in T.serial(T.ceildiv(width, 1024)):
        for group in T.unroll(2):
            col = (step * 4 + part * 2 + group) * 256 + lane * 8
            for j in T.vectorized(8):
                prefetch_a[group, j] = T.if_then_else(
                    col + j < width, x[0, col + j], T.cast(0, x.dtype)
                )
            if col < width:
                load16_nc_evict_first(prefetch_b, (group, 0), weight, (row, col))
            else:
                for j in T.vectorized(8):
                    prefetch_b[group, j] = T.cast(0, x.dtype)
        for group in T.unroll(2):
            for j in T.unroll(8):
                acc[group] += T.cast(prefetch_a[group, j], "float32") * T.cast(
                    prefetch_b[group, j], "float32"
                )
    warp_reduce(acc, operator.add, count=2, high_first=True)


@target_cache(maxsize=8)
def _mix_kernel(eps, streams, hidden, rank, grid, ctas_per_sm):
    width = streams * hidden
    # RMSNormGroupedKernel's split of a stream, so its sum rounds as that kernel's does.
    norm_vec, norm_lanes, norm_steps = group_lanes(hidden, torch.bfloat16.itemsize)
    norm_held = norm_steps * norm_vec
    down_steps = width // 2048
    # Each step holds 16 BF16 weights per thread across the grid barrier.
    prefetch = min(down_steps, 4)
    projection_end = streams + (rank + streams) // 2
    flags = [*CUDA_BF16_COMPILE_FLAGS, *csrc_include("approx_math.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((1, width), "bfloat16"),
            norm_w: T.Tensor((width,), "bfloat16"),
            joint_w: T.Tensor((rank + streams, width), "bfloat16"),
            up_w: T.Tensor((width, rank), "bfloat16"),
            normed: T.Tensor((1, width), "bfloat16"),
            low: T.Tensor((1, rank), "bfloat16"),
            mixed: T.Tensor((1, hidden), "bfloat16"),
            logits: T.Tensor((1, streams), "bfloat16"),
        ):
            with T.Kernel(grid, threads=256) as block:
                T.annotate_min_blocks_per_sm(ctas_per_sm)
                tx = T.get_thread_binding()
                lane, warp = tx % 32, tx // 32
                acc = T.alloc_local((8,), "float32")
                red = T.alloc_local((1,), "float32")
                partial = T.alloc_shared((8,), "float32")
                down_partial = T.alloc_shared((2, 8), "float32")
                down_a = T.alloc_local((8,), "bfloat16")
                down_b = T.alloc_local((8,), "bfloat16")
                held = T.alloc_local((norm_held,), "bfloat16")
                up_parts = T.alloc_local((8,), "float32")
                up_a = T.alloc_local((8,), "bfloat16")
                up_b = T.alloc_local((8,), "bfloat16")
                early = T.alloc_local((prefetch, 2, 8), "bfloat16")

                # Reserve one CTA per stream for RMSNorm. The projection CTAs
                # can fetch their weights before the normalized input is ready.
                local_row = warp // 4
                row = (block - streams) * 2 + local_row
                part = warp % 4
                if block < streams:
                    acc[0] = 0.0
                    for step in T.unroll(norm_steps):
                        col = (step * norm_lanes + tx) * norm_vec
                        for j in T.unroll(norm_vec):
                            held[step * norm_vec + j] = T.cast(0, x.dtype)
                        if tx < norm_lanes and col < hidden:
                            for j in T.vectorized(norm_vec):
                                held[step * norm_vec + j] = x[0, block * hidden + col + j]
                    for j in T.unroll(norm_held):
                        value = T.cast(held[j], "float32")
                        acc[0] += value * value
                    block_sum(acc, red, partial, tx, 8)
                    inv = T.rsqrt(red[0] / T.float32(hidden) + T.float32(eps))
                    for step in T.unroll(norm_steps):
                        col = (step * norm_lanes + tx) * norm_vec
                        if tx < norm_lanes and col < hidden:
                            for j in T.vectorized(norm_vec):
                                at = block * hidden + col + j
                                normed[0, at] = (
                                    T.cast(held[step * norm_vec + j], "float32") * inv
                                ) * (T.cast(norm_w[at], "float32") + 1.0)
                elif block < projection_end:
                    for step in T.unroll(prefetch):
                        for group in T.unroll(2):
                            col = (step * 8 + part * 2 + group) * 256 + lane * 8
                            for j in T.vectorized(8):
                                early[step, group, j] = joint_w[row, col + j]
                T.sync_grid()
                if block >= streams and block < projection_end:
                    acc[0], acc[1] = 0.0, 0.0
                    for step in T.unroll(down_steps):
                        for group in T.unroll(2):
                            col = (step * 8 + part * 2 + group) * 256 + lane * 8
                            for j in T.vectorized(8):
                                down_a[j] = normed[0, col + j]
                                if step < prefetch:
                                    down_b[j] = early[step, group, j]
                                else:
                                    down_b[j] = joint_w[row, col + j]
                            for j in T.unroll(8):
                                acc[group] += T.cast(down_a[j], "float32") * T.cast(
                                    down_b[j], "float32"
                                )
                    warp_reduce(acc, operator.add, count=2, high_first=True)
                    if lane == 0:
                        down_partial[local_row, part * 2] = acc[0]
                        down_partial[local_row, part * 2 + 1] = acc[1]
                    T.sync_threads()
                    if tx % 128 == 0:
                        for group in T.unroll(8):
                            acc[group] = down_partial[local_row, group]
                        for group in T.unroll(4):
                            acc[group] += acc[group + 4]
                        for group in T.unroll(2):
                            acc[group] += acc[group + 2]
                        acc[0] += acc[1]
                        value = T.cast(acc[0], "bfloat16")
                        if row < rank:
                            low[0, row] = SiLUFwdKernel.op_func(value)
                        else:
                            logits[0, row - rank] = value
                T.sync_grid()
                for wave in T.serial(T.ceildiv(hidden, grid * 8)):
                    row = (block + wave * grid) * 8 + warp
                    if row < hidden:
                        stream = lane // 8
                        sub_lane = lane % 8
                        for part in T.unroll(8):
                            up_parts[part] = 0.0
                            col = part * 64 + sub_lane * 8
                            for j in T.vectorized(8):
                                up_a[j] = T.if_then_else(
                                    col + j < rank, low[0, col + j], T.cast(0, x.dtype)
                                )
                                up_b[j] = T.if_then_else(
                                    col + j < rank,
                                    up_w[stream * hidden + row, col + j],
                                    T.cast(0, x.dtype),
                                )
                            for j in T.unroll(8):
                                up_parts[part] += T.cast(up_a[j], "float32") * T.cast(
                                    up_b[j], "float32"
                                )
                        up_parts[0] += up_parts[2]
                        up_parts[1] += up_parts[3]
                        up_parts[0] += up_parts[1]
                        up_parts[4] += up_parts[6]
                        up_parts[5] += up_parts[7]
                        up_parts[4] += up_parts[5]
                        up_parts[1] = up_parts[4]
                        warp_reduce(up_parts, operator.add, count=2, lanes=8, high_first=True)
                        value = T.cast(up_parts[0] + up_parts[1], "bfloat16")
                        gate = T.cast(SigmoidFwdKernel.op_func(value), "bfloat16")
                        product = T.cast(
                            T.cast(gate, "float32")
                            * T.cast(normed[0, stream * hidden + row], "float32"),
                            "bfloat16",
                        )
                        red[0] = T.cast(product, "float32")
                        # Pair streams (0, 2) and (1, 3) to match MeanFwdOp at BF16 ties.
                        red[0] += T.shfl_down(red[0], 16, width=32)
                        red[0] += T.shfl_down(red[0], 8, width=32)
                        if lane == 0:
                            mixed[0, row] = red[0] * (1.0 / streams)

        return main

    return build


@target_cache(maxsize=8)
def _projection_kernel(hidden, projected):
    flags = [*CUDA_BF16_COMPILE_FLAGS, *csrc_include("streaming_load.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            mixed: T.Tensor((1, hidden), "bfloat16"),
            in_w: T.Tensor((projected, hidden), "bfloat16"),
            proj: T.Tensor((1, projected), "bfloat16"),
        ):
            with T.Kernel(projected // 2, threads=128) as block:
                tx = T.get_thread_binding()
                row = block * 2 + tx // 64
                part = (tx // 32) % 2
                acc = T.alloc_local((2,), "float32")
                partial = T.alloc_shared((2, 4), "float32")
                split_input_dot(mixed, in_w, row, tx % 32, part, acc, hidden)
                if tx % 32 == 0:
                    partial[tx // 64, part * 2] = acc[0]
                    partial[tx // 64, part * 2 + 1] = acc[1]
                T.sync_threads()
                if tx % 64 == 0:
                    # This fold keeps the projection bitwise equal to ordinary decode
                    # before the BF16 store.
                    sum02 = partial[tx // 64, 0] + partial[tx // 64, 2]
                    sum13 = partial[tx // 64, 1] + partial[tx // 64, 3]
                    proj[0, row] = sum02 + sum13

        return main

    return build


@target_cache(maxsize=8)
def _conv_kernel(projected, channels):
    flags = [*CUDA_BF16_COMPILE_FLAGS, *csrc_include("approx_math.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            proj: T.Tensor((1, projected), "bfloat16"),
            conv_w: T.Tensor((channels, 4), "bfloat16"),
            cache: T.Tensor((1, channels, 3), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(channels, 256), threads=256) as block:
                row = block * 256 + T.get_thread_binding()
                if row < channels:
                    value = proj[0, row]
                    conv = T.alloc_local((1,), "float32")
                    conv[0] = 0.0
                    for j in T.unroll(3):
                        conv[0] += T.cast(cache[0, row, j], "float32") * T.cast(
                            conv_w[row, j], "float32"
                        )
                    conv[0] += T.cast(value, "float32") * T.cast(conv_w[row, 3], "float32")
                    proj[0, row] = approx_fdiv(conv[0], 1.0 + T.exp2(-conv[0] * T.float32(LOG2E)))
                    cache[0, row, 0] = cache[0, row, 1]
                    cache[0, row, 1] = cache[0, row, 2]
                    cache[0, row, 2] = value

        return main

    return build


@target_cache(maxsize=8)
def _state_kernel(eps, heads, head_dim, channels):
    qk_heads = (channels - heads * head_dim) // (2 * head_dim)
    qk_width = qk_heads * head_dim
    value_width = heads * head_dim
    projected = channels + value_width + 2 * heads
    # RMSNormGatedKernel's split of a head, so its sum rounds as that kernel's does.
    norm_vec, norm_lanes, norm_steps = group_lanes(head_dim, torch.bfloat16.itemsize)
    flags = [*CUDA_BF16_COMPILE_FLAGS, "--use_fast_math", *csrc_include("approx_math.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            proj: T.Tensor((1, projected), "bfloat16"),
            state: T.Tensor((1, heads, head_dim, head_dim), "float32"),
            A_log: T.Tensor((heads,), "float32"),
            dt_bias: T.Tensor((heads,), "float32"),
            norm_w: T.Tensor((value_width,), "bfloat16"),
            normed: T.Tensor((1, value_width), "bfloat16"),
        ):
            with T.Kernel(heads, threads=256) as block:
                tx = T.get_thread_binding()
                q = T.alloc_shared((head_dim,), "float32")
                k = T.alloc_shared((head_dim,), "float32")
                o = T.alloc_shared((head_dim,), "bfloat16")
                norm_inv = T.alloc_shared((1,), "float32")
                state_local = T.alloc_local((64,), "float32")
                squares = T.alloc_local((2,), "float32")
                old = T.alloc_local((1,), "float32")
                acc = T.alloc_local((8,), "float32")
                if block < heads:
                    head = block
                    qk_head = head // (heads // qk_heads)
                    if tx < head_dim:
                        q[tx] = T.cast(proj[0, qk_head * head_dim + tx], "float32")
                        k[tx] = T.cast(proj[0, qk_width + qk_head * head_dim + tx], "float32")
                    T.sync_threads()
                    squares[0], squares[1] = 0.0, 0.0
                    for i in T.serial(4):
                        key = tx % 32 + i * 32
                        squares[0] += q[key] * q[key]
                        squares[1] += k[key] * k[key]
                    warp_reduce(squares, operator.add, count=2)
                    q_gain = T.rsqrt(squares[0] + T.float32(1e-6)) * T.float32(
                        1 / math.sqrt(head_dim)
                    )
                    k_gain = T.rsqrt(squares[1] + T.float32(1e-6))
                    if tx < head_dim:
                        q[tx] *= q_gain
                        k[tx] *= k_gain
                    T.sync_threads()
                    shifted = (
                        T.cast(proj[0, channels + value_width + heads + head], "float32")
                        + dt_bias[head]
                    )
                    log_decay = -T.exp2(A_log[head] * T.float32(LOG2E)) * softplus(shifted)
                    decay = T.exp2(log_decay * T.float32(LOG2E))
                    beta = T.sigmoid(T.cast(proj[0, channels + value_width + head], "float32"))
                    value_col = tx // 2
                    k_rank = tx % 2
                    old[0] = 0.0
                    for i in T.serial(64):
                        key = k_rank * 64 + i
                        state_local[i] = state[0, head, key, value_col] * decay
                        old[0] += state_local[i] * k[key]
                    old[0] += T.shfl_xor(old[0], 1, width=2)
                    delta = beta * (
                        T.cast(proj[0, 2 * qk_width + head * head_dim + value_col], "float32")
                        - old[0]
                    )
                    acc[0] = 0.0
                    for i in T.serial(64):
                        key = k_rank * 64 + i
                        updated = state_local[i] + k[key] * delta
                        state[0, head, key, value_col] = updated
                        acc[0] += updated * q[key]
                    acc[0] += T.shfl_down(acc[0], 1, width=2)
                    if k_rank == 0:
                        o[value_col] = T.cast(acc[0], "bfloat16")
                    T.sync_threads()
                    # One warp sums the squares and shares the scale with every output's thread.
                    if tx < 32:
                        acc[0] = 0.0
                        for step in T.unroll(norm_steps):
                            for j in T.unroll(norm_vec):
                                col = (step * norm_lanes + tx % norm_lanes) * norm_vec + j
                                value = T.cast(o[col], "float32")
                                acc[0] += value * value
                        warp_reduce(acc, operator.add, lanes=norm_lanes)
                        if tx == 0:
                            norm_inv[0] = T.rsqrt(acc[0] / T.float32(head_dim) + T.float32(eps))
                    T.sync_threads()
                    if tx < head_dim:
                        col = tx
                        value = T.cast(o[col], "float32")
                        weight = T.cast(norm_w[head * head_dim + col], "float32")
                        z = T.cast(proj[0, channels + head * head_dim + col], "float32")
                        # Bitwise equal to ordinary decode's sigmoid; T.sigmoid is not.
                        e = T.call_extern(
                            "float32",
                            "tileops::approx_exp2",
                            T.abs(z) * T.float32(-LOG2E) + T.float32(64),
                        )
                        r = T.call_extern(
                            "float32", "tileops::approx_rcp", T.float32(1) + e * T.float32(2.0**-64)
                        )
                        gate = T.if_then_else(z >= T.float32(0), r, e * r * T.float32(2.0**-64))
                        normed[0, head * head_dim + col] = ((value * norm_inv[0]) * weight) * gate

        return main

    return build


@target_cache(maxsize=8)
def _output_kernel(hidden, branch_width, streams):
    flags = [*CUDA_BF16_COMPILE_FLAGS, "--use_fast_math", *csrc_include("approx_math.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            normed: T.Tensor((1, branch_width), "bfloat16"),
            out_w: T.Tensor((hidden, branch_width), "bfloat16"),
            residual: T.Tensor((1, streams * hidden), "bfloat16"),
            logits: T.Tensor((1, streams), "bfloat16"),
            output: T.Tensor((1, streams * hidden), "bfloat16"),
        ):
            with T.Kernel(hidden // 4, threads=128) as block:
                tx = T.get_thread_binding()
                row = block * 4 + tx // 32
                acc = T.alloc_local((8,), "float32")
                warp_dot(normed, out_w, row, tx % 32, acc, branch_width, 8)
                if tx % 32 == 0:
                    branch = T.cast(acc[0], "bfloat16")
                    for stream in T.unroll(streams):
                        gate = T.cast(SigmoidFwdKernel.op_func(logits[0, stream]), "bfloat16")
                        scaled = T.cast(T.cast(gate, "float32") * 2.0, "bfloat16")
                        update = T.cast(
                            T.cast(scaled, "float32") * T.cast(branch, "float32"), "bfloat16"
                        )
                        output[0, stream * hidden + row] = T.cast(
                            residual[0, stream * hidden + row], "float32"
                        ) + T.cast(update, "float32")

        return main

    return build


@T.macro
def merge_column(
    shared, routed, shared_logit, injection_logits, residual, output, col, hidden: int, streams: int
):
    gate = T.cast(SigmoidFwdKernel.op_func(shared_logit[0, 0]), "bfloat16")
    shared_update = T.cast(T.cast(shared, "float32") * T.cast(gate, "float32"), "bfloat16")
    branch = T.cast(T.cast(routed, "float32") + T.cast(shared_update, "float32"), "bfloat16")
    for stream in T.unroll(streams):
        inject = T.cast(SigmoidFwdKernel.op_func(injection_logits[0, stream]), "bfloat16")
        scaled = T.cast(T.cast(inject, "float32") * 2.0, "bfloat16")
        update = T.cast(T.cast(scaled, "float32") * T.cast(branch, "float32"), "bfloat16")
        output[0, stream * hidden + col] = T.cast(
            residual[0, stream * hidden + col], "float32"
        ) + T.cast(update, "float32")


@target_cache(maxsize=8)
def _merge_kernel(hidden, streams):
    flags = [*CUDA_BF16_COMPILE_FLAGS, *csrc_include("approx_math.h")]

    @tilelang.jit(compile_flags=flags)
    def build():
        @T.prim_func
        def main(
            shared: T.Tensor((1, hidden), "bfloat16"),
            routed: T.Tensor((1, hidden), "bfloat16"),
            shared_logit: T.Tensor((1, 1), "bfloat16"),
            injection_logits: T.Tensor((1, streams), "bfloat16"),
            residual: T.Tensor((1, streams * hidden), "bfloat16"),
            output: T.Tensor((1, streams * hidden), "bfloat16"),
        ):
            with T.Kernel(hidden // 256, threads=256) as block:
                col = block * 256 + T.get_thread_binding()
                merge_column(
                    shared[0, col],
                    routed[0, col],
                    shared_logit,
                    injection_logits,
                    residual,
                    output,
                    col,
                    hidden,
                    streams,
                )

        return main

    return build


class GatedResidualMixKernel(Kernel, GatedResidualMixFwdInterface):
    """Hopper single-token specialization of GatedResidualMix."""

    supported_archs: list[int] = [90]
    min_sms = 132
    ctas_per_sm = 2

    @classmethod
    def refusal(cls, call: GatedResidualMixCall) -> str | None:
        hidden, rank = call.hidden, call.rank
        if call.batch != 1 or call.streams != 4 or hidden % 512 or not 512 <= hidden <= 4096:
            return (
                "requires single-token, four-stream residuals with D a multiple of 512 up to 4096"
            )
        if rank % 64 or not 64 <= rank <= 512:
            return "requires a mixing rank divisible by 64 between 64 and 512"
        if call.sm_count < cls.min_sms:
            return f"cooperative residual mix requires at least {cls.min_sms} SMs"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.streams, self.hidden, self.rank = call.streams, call.hidden, call.rank
        self.kernel = _mix_kernel(
            call.eps,
            self.streams,
            self.hidden,
            self.rank,
            self.min_sms * self.ctas_per_sm,
            self.ctas_per_sm,
        )
        self.init_config()

    def _compile(self, cfg):
        return self.kernel()

    def forward(self, residual, norm_weight, joint_weight, up_weight):
        normed = torch.empty_like(residual)
        low = residual.new_empty((1, self.rank))
        mixed = residual.new_empty((1, self.hidden))
        logits = residual.new_empty((1, self.streams))
        self.program(self._compile)(
            residual, norm_weight.reshape(-1), joint_weight, up_weight, normed, low, mixed, logits
        )
        return mixed, logits


class GatedResidualProjectionKernel(Kernel, GatedResidualProjectionFwdInterface):
    """Hopper single-token specialization of GatedResidualProjection."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: GatedResidualProjectionCall) -> str | None:
        if call.batch != 1 or call.hidden % 4:
            return "requires single-token projection with D divisible by four"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.kernel = _output_kernel(call.hidden, call.branch_width, call.streams)
        self.init_config()

    def _compile(self, cfg):
        return self.kernel()

    def forward(self, branch, weight, residual, logits):
        output = torch.empty_like(residual)
        self.program(self._compile)(branch, weight, residual, logits, output)
        return output


class FusedGatedDeltaNetDecodeKernel(Kernel, FusedGatedDeltaNetDecodeFwdInterface):
    """Hopper single-token specialization of FusedGatedDeltaNetDecode."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: FusedGatedDeltaNetDecodeCall) -> str | None:
        if call.batch != 1 or call.hidden % 8 or call.heads % 2 or call.head_dim != 128:
            return "requires single-token GDN with D divisible by eight, even H and K=128"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.projected, self.value_width = call.projected, call.heads * call.head_dim
        self.kernel = _projection_kernel(call.hidden, call.projected)
        self.conv_kernel = _conv_kernel(call.projected, call.channels)
        self.state_kernel = _state_kernel(call.eps, call.heads, call.head_dim, call.channels)
        self.init_config()

    def _compile(self, cfg):
        return self.kernel()

    def _compile_state(self, cfg):
        return self.state_kernel()

    def _compile_conv(self, cfg):
        return self.conv_kernel()

    def forward(self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight):
        projected = x.new_empty((1, self.projected))
        output = x.new_empty((1, self.value_width))
        self.program(self._compile)(x, in_weight, projected)
        self.program(self._compile_conv)(projected, conv_weight, conv_state)
        self.program(self._compile_state)(projected, state, a_log, dt_bias, norm_weight, output)
        return output


class MoEResidualMergeKernel(Kernel, MoEResidualMergeFwdInterface):
    """Hopper single-token specialization of MoEResidualMerge."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: MoEResidualMergeCall) -> str | None:
        if call.batch != 1 or call.hidden % 256:
            return "requires single-token merge with D divisible by 256"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.kernel = _merge_kernel(call.hidden, call.streams)
        self.init_config()

    def _compile(self, cfg):
        return self.kernel()

    def forward(self, shared, routed, shared_logit, logits, residual):
        output = torch.empty_like(residual)
        self.program(self._compile)(shared, routed, shared_logit, logits, residual, output)
        return output
