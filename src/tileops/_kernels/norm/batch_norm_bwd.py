"""Batch Normalization backward kernels.

Every kernel takes the ``(N, C, S)`` view of the ``(N, C, *spatial)`` input, with S the
product of the spatial axes. C is the channel count and L = N * S the reduction length of
one channel, whose element *l* sits at ``[l // S, c, l % S]``.
"""

import functools
import operator
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import CompiledProgram, Entry
from tileops._kernels.norm.batch_norm import _BatchNormKernel, _TiledPath, _vector_elements
from tileops._kernels.norm.call_spec import (
    BatchNormBwdInterface,
    BatchNormCall,
)
from tileops._kernels.warp_reduce import warp_reduce
from tileops._utils import WARP_LANES

__all__ = [
    "BatchNormBwdKernel",
    "BatchNormBwdSplitKernel",
    "BatchNormBwdWideKernel",
]


@target_cache(maxsize=32)
def _batch_norm_bwd_kernel(
    N: int,
    C: int,
    S: int,
    dtype: str,
) -> Callable:
    """Return the JIT-compiled backward kernel factory: from the saved mean and rstd,

      grad_bias[c]   = sum_i(grad_out[c, i])
      grad_weight[c] = sum_i(grad_out[c, i] * x_hat[c, i])
      grad_x[c, i]   = weight[c] * rstd[c] / L
                       * (L * grad_out[c, i] - grad_bias[c] - x_hat[c, i] * grad_weight[c])

    with ``x_hat[c, i] = (x[c, i] - mean[c]) * rstd[c]``. Element *l* of channel *c* is
    ``[l // S, c, l % S]`` of every tensor. Where ``block_l >= L`` the second pass reads
    ``grad_out`` and ``x`` from shared memory; else from global. A *block_l* that does not divide
    L masks the last tile.
    """
    accum_dtype = "float32"
    L = N * S

    @tilelang.jit(out_idx=[-1], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _bn_bwd_func(block_l: int, threads: int) -> Callable:
        # A divisible length keeps the unguarded body: a predicated load costs a read.
        ragged = L % block_l != 0
        tiles = -(-L // block_l)

        @T.prim_func
        def _bn_bwd(
            grad_out: T.Tensor([N, C, S], dtype),
            x: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], accum_dtype),
            mean: T.Tensor([C], accum_dtype),
            rstd: T.Tensor([C], accum_dtype),
            grad_weight: T.Tensor([C], accum_dtype),
            grad_bias: T.Tensor([C], accum_dtype),
            grad_x: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(C, threads=threads) as (bc):
                go_shared = T.alloc_shared([block_l], dtype)
                x_shared = T.alloc_shared([block_l], dtype)

                mean_val = mean[bc]
                rstd_val = rstd[bc]
                w_val = weight[bc]

                # Accumulators for sum(grad_out) and sum(grad_out * x_hat). A masked
                # element loads a zero gradient, which adds nothing to either sum.
                do_frag = T.alloc_fragment([1, block_l], accum_dtype)
                do_xhat_frag = T.alloc_fragment([1, block_l], accum_dtype)
                T.clear(do_frag)
                T.clear(do_xhat_frag)

                # Pass 1 – accumulate grad_bias and grad_weight contributions.
                if block_l >= L:
                    # One tile: a pipelined loop has nothing to overlap.
                    if ragged:
                        for _i, j in T.Parallel(1, block_l):
                            go_shared[j] = T.if_then_else(
                                j < L, grad_out[j // S, bc, j % S], T.cast(0, dtype)
                            )
                            x_shared[j] = T.if_then_else(
                                j < L, x[j // S, bc, j % S], T.cast(0, dtype)
                            )
                        # A padded lane adds nothing, whatever its normalized value would be.
                        for _i, j in T.Parallel(1, block_l):
                            go_val = T.cast(go_shared[j], accum_dtype)
                            x_hat = (T.cast(x_shared[j], accum_dtype) - mean_val) * rstd_val
                            zero = T.cast(0, accum_dtype)
                            do_frag[_i, j] += go_val
                            do_xhat_frag[_i, j] += T.if_then_else(j < L, go_val * x_hat, zero)
                    else:
                        for _i, j in T.Parallel(1, block_l):
                            go_shared[j] = grad_out[j // S, bc, j % S]
                            x_shared[j] = x[j // S, bc, j % S]
                        for _i, j in T.Parallel(1, block_l):
                            go_val = T.cast(go_shared[j], accum_dtype)
                            x_hat = (T.cast(x_shared[j], accum_dtype) - mean_val) * rstd_val
                            do_frag[_i, j] += go_val
                            do_xhat_frag[_i, j] += go_val * x_hat
                else:
                    # T.copy inside T.Pipelined races with the async copy.
                    for l_tile in T.Pipelined(tiles, num_stages=0):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if ragged:
                                go_val = T.if_then_else(
                                    l < L,
                                    T.cast(grad_out[l // S, bc, l % S], accum_dtype),
                                    T.cast(0, accum_dtype),
                                )
                                x_val = T.if_then_else(
                                    l < L, T.cast(x[l // S, bc, l % S], accum_dtype), mean_val
                                )
                            else:
                                go_val = T.cast(grad_out[l // S, bc, l % S], accum_dtype)
                                x_val = T.cast(x[l // S, bc, l % S], accum_dtype)
                            x_hat = (x_val - mean_val) * rstd_val
                            do_frag[_i, j] += go_val
                            do_xhat_frag[_i, j] += go_val * x_hat

                sum_do = T.alloc_fragment([1], accum_dtype)
                sum_do_xhat = T.alloc_fragment([1], accum_dtype)
                T.reduce_sum(do_frag, sum_do, dim=1)
                T.reduce_sum(do_xhat_frag, sum_do_xhat, dim=1)

                grad_bias[bc] = sum_do[0]
                grad_weight[bc] = sum_do_xhat[0]

                # Precompute per-channel constant.
                w_rstd_over_L = w_val * rstd_val / T.cast(L, accum_dtype)

                # Pass 2 – compute grad_x.
                if block_l >= L:
                    # Both shared buffers still hold the channel: no second read.
                    for _i, j in T.Parallel(1, block_l):
                        go_val = T.cast(go_shared[j], accum_dtype)
                        x_hat = (T.cast(x_shared[j], accum_dtype) - mean_val) * rstd_val
                        gx = w_rstd_over_L * (
                            T.cast(L, accum_dtype) * go_val - sum_do[0] - x_hat * sum_do_xhat[0]
                        )
                        if (not ragged) or j < L:
                            grad_x[j // S, bc, j % S] = T.cast(gx, dtype)
                else:
                    # T.copy inside T.Pipelined races with the async copy.
                    for l_tile in T.Pipelined(tiles, num_stages=0):
                        for _i, j in T.Parallel(1, block_l):
                            l = l_tile * block_l + j
                            if (not ragged) or l < L:
                                go_val = T.cast(grad_out[l // S, bc, l % S], accum_dtype)
                                x_hat = (
                                    T.cast(x[l // S, bc, l % S], accum_dtype) - mean_val
                                ) * rstd_val
                                gx = w_rstd_over_L * (
                                    T.cast(L, accum_dtype) * go_val
                                    - sum_do[0]
                                    - x_hat * sum_do_xhat[0]
                                )
                                grad_x[l // S, bc, l % S] = T.cast(gx, dtype)

        return _bn_bwd

    return _bn_bwd_func


@target_cache(maxsize=32)
def _batch_norm_bwd_wide_kernel(
    N: int,
    C: int,
    S: int,
    dtype: str,
) -> Callable:
    """Return the JIT-compiled backward factory for a register-held channel.

    The sums merge by a fixed shuffle tree, so ``grad_weight`` and ``grad_bias``
    are the same on every run. ``num_per_thread`` must divide *S*, so a vector
    never straddles two batch items; ``threads`` is a multiple of the warp width.
    """
    accum_dtype = "float32"
    L = N * S
    lanes = WARP_LANES

    @tilelang.jit(out_idx=[-1], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _bn_bwd_wide_func(threads: int, num_per_thread: int) -> Callable:
        steps = (L + threads * num_per_thread - 1) // (threads * num_per_thread)
        exact = steps * threads * num_per_thread == L
        n_warps = max(threads // lanes, 1)

        @T.prim_func
        def _bn_bwd_wide(
            grad_out: T.Tensor([N, C, S], dtype),
            x: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], accum_dtype),
            mean: T.Tensor([C], accum_dtype),
            rstd: T.Tensor([C], accum_dtype),
            grad_weight: T.Tensor([C], accum_dtype),
            grad_bias: T.Tensor([C], accum_dtype),
            grad_x: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(C, threads=threads) as bc:
                tx = T.get_thread_binding()
                # Read before the sums so the latency overlaps the element loads.
                params = T.alloc_local([3], accum_dtype)
                params[0] = weight[bc]
                params[1] = mean[bc]
                params[2] = rstd[bc]
                go_held = T.alloc_local([steps * num_per_thread], dtype)
                x_held = T.alloc_local([steps * num_per_thread], dtype)
                out = T.alloc_local([num_per_thread], dtype)
                acc = T.alloc_local([1], accum_dtype)
                acc_xhat = T.alloc_local([1], accum_dtype)
                acc[0] = T.cast(0, accum_dtype)
                acc_xhat[0] = T.cast(0, accum_dtype)

                for k in T.serial(steps):
                    head = (k * threads + tx) * num_per_thread
                    if exact or head + num_per_thread <= L:
                        for i in T.vectorized(num_per_thread):
                            go_held[k * num_per_thread + i] = grad_out[head // S, bc, head % S + i]
                        for i in T.vectorized(num_per_thread):
                            x_held[k * num_per_thread + i] = x[head // S, bc, head % S + i]
                        for i in T.serial(num_per_thread):
                            g = T.cast(go_held[k * num_per_thread + i], accum_dtype)
                            x_hat = (
                                T.cast(x_held[k * num_per_thread + i], accum_dtype) - params[1]
                            ) * params[2]
                            acc[0] += g
                            acc_xhat[0] += g * x_hat
                    else:
                        for i in T.serial(num_per_thread):
                            l = head + i
                            if l < L:
                                go_held[k * num_per_thread + i] = grad_out[l // S, bc, l % S]
                                x_held[k * num_per_thread + i] = x[l // S, bc, l % S]
                                g = T.cast(go_held[k * num_per_thread + i], accum_dtype)
                                x_hat = (
                                    T.cast(x_held[k * num_per_thread + i], accum_dtype) - params[1]
                                ) * params[2]
                                acc[0] += g
                                acc_xhat[0] += g * x_hat

                warp_reduce((acc, acc_xhat), operator.add, serial=True)

                warp_sum = T.alloc_shared([n_warps], accum_dtype)
                warp_sum_xhat = T.alloc_shared([n_warps], accum_dtype)
                if tx % lanes == 0:
                    warp_sum[tx // lanes] = acc[0]
                    warp_sum_xhat[tx // lanes] = acc_xhat[0]
                T.sync_threads()
                acc[0] = T.cast(0, accum_dtype)
                acc_xhat[0] = T.cast(0, accum_dtype)
                for w in T.serial(n_warps):
                    acc[0] += warp_sum[w]
                    acc_xhat[0] += warp_sum_xhat[w]

                if tx == 0:
                    grad_bias[bc] = acc[0]
                    grad_weight[bc] = acc_xhat[0]

                # grad_x = w * rstd * grad_out - (w * rstd / L) * (sum + x_hat * sum_xhat).
                scale_val = params[0] * params[2]
                per_elem = scale_val / T.cast(L, accum_dtype)
                shift_val = -per_elem * acc[0]
                xhat_coef = per_elem * acc_xhat[0]

                for k in T.serial(steps):
                    head = (k * threads + tx) * num_per_thread
                    if exact or head + num_per_thread <= L:
                        for i in T.serial(num_per_thread):
                            x_hat = (
                                T.cast(x_held[k * num_per_thread + i], accum_dtype) - params[1]
                            ) * params[2]
                            out[i] = T.cast(
                                scale_val * T.cast(go_held[k * num_per_thread + i], accum_dtype)
                                + shift_val
                                - xhat_coef * x_hat,
                                dtype,
                            )
                        for i in T.vectorized(num_per_thread):
                            grad_x[head // S, bc, head % S + i] = out[i]
                    else:
                        for i in T.serial(num_per_thread):
                            l = head + i
                            if l < L:
                                x_hat = (
                                    T.cast(x_held[k * num_per_thread + i], accum_dtype) - params[1]
                                ) * params[2]
                                grad_x[l // S, bc, l % S] = T.cast(
                                    scale_val * T.cast(go_held[k * num_per_thread + i], accum_dtype)
                                    + shift_val
                                    - xhat_coef * x_hat,
                                    dtype,
                                )

        return _bn_bwd_wide

    return _bn_bwd_wide_func


@target_cache(maxsize=32)
def _batch_norm_bwd_split_kernel(
    N: int,
    C: int,
    S: int,
    dtype: str,
) -> Callable:
    """Return the three-stage backward factories for a long channel.

    *splits* blocks per channel sum, one block merges the partial sums into the
    channel gradients and ``grad_x`` coefficients, and a flat map applies them.

    Returns:
        A ``(stats, finalize, apply)`` triple of JIT factories.
    """
    accum_dtype = "float32"
    L = N * S

    @tilelang.jit
    def _stats_func(splits: int, threads: int, num_per_thread: int) -> Callable:
        chunk = T.ceildiv(L, splits)
        # A vector never straddles two batch items, so its address stays affine.
        vector_holds_one_item = S % num_per_thread == 0 and -(-L // splits) % num_per_thread == 0

        @T.prim_func
        def _bn_bwd_stats(
            grad_out: T.Tensor([N, C, S], dtype),
            x: T.Tensor([N, C, S], dtype),
            mean: T.Tensor([C], accum_dtype),
            rstd: T.Tensor([C], accum_dtype),
            partial_sum: T.Tensor([C, splits], accum_dtype),
            partial_sum_xhat: T.Tensor([C, splits], accum_dtype),
        ):
            with T.Kernel(C * splits, threads=threads) as bx:
                bc = bx // splits
                start = (bx % splits) * chunk
                # The last vector step can run past this block's chunk into the next one's.
                end = T.min(start + chunk, L)
                mean_val = mean[bc]
                rstd_val = rstd[bc]
                # A fixed reduction tree: the channel gradients must not depend
                # on a merge order.
                sums = T.alloc_fragment([1, threads], accum_dtype)
                sums_xhat = T.alloc_fragment([1, threads], accum_dtype)
                T.clear(sums)
                T.clear(sums_xhat)
                held_g = T.alloc_local([num_per_thread], dtype)
                held_x = T.alloc_local([num_per_thread], dtype)
                for _i, j in T.Parallel(1, threads):
                    for step in T.serial(T.ceildiv(chunk, threads * num_per_thread)):
                        head = start + (step * threads + j) * num_per_thread
                        # The chunk bound is tested once a vector, so the vector loads in one
                        # access.
                        if head + num_per_thread <= end and vector_holds_one_item:
                            for i in T.vectorized(num_per_thread):
                                held_g[i] = grad_out[head // S, bc, head % S + i]
                            for i in T.vectorized(num_per_thread):
                                held_x[i] = x[head // S, bc, head % S + i]
                            for i in T.serial(num_per_thread):
                                g = T.cast(held_g[i], accum_dtype)
                                x_hat = (T.cast(held_x[i], accum_dtype) - mean_val) * rstd_val
                                sums[_i, j] += g
                                sums_xhat[_i, j] += g * x_hat
                        else:
                            for i in T.serial(num_per_thread):
                                l = head + i
                                if l < end:
                                    g = T.cast(grad_out[l // S, bc, l % S], accum_dtype)
                                    x_hat = (
                                        T.cast(x[l // S, bc, l % S], accum_dtype) - mean_val
                                    ) * rstd_val
                                    sums[_i, j] += g
                                    sums_xhat[_i, j] += g * x_hat
                sum_result = T.alloc_fragment([1], accum_dtype)
                sum_xhat_result = T.alloc_fragment([1], accum_dtype)
                T.reduce_sum(sums, sum_result, dim=1)
                T.reduce_sum(sums_xhat, sum_xhat_result, dim=1)
                if T.get_thread_binding() == 0:
                    partial_sum[bc, bx % splits] = sum_result[0]
                    partial_sum_xhat[bc, bx % splits] = sum_xhat_result[0]

        return _bn_bwd_stats

    @tilelang.jit
    def _finalize_func(splits: int, threads: int) -> Callable:
        @T.prim_func
        def _bn_bwd_finalize(
            partial_sum: T.Tensor([C, splits], accum_dtype),
            partial_sum_xhat: T.Tensor([C, splits], accum_dtype),
            weight: T.Tensor([C], accum_dtype),
            rstd: T.Tensor([C], accum_dtype),
            grad_weight: T.Tensor([C], accum_dtype),
            grad_bias: T.Tensor([C], accum_dtype),
            scale_out: T.Tensor([C], accum_dtype),
            shift_out: T.Tensor([C], accum_dtype),
            centered_coef_out: T.Tensor([C], accum_dtype),
        ):
            with T.Kernel(1, threads=threads) as _:
                tx = T.get_thread_binding()
                for step in T.serial(T.ceildiv(C, threads)):
                    bc = step * threads + tx
                    if bc < C:
                        total = T.alloc_local([1], accum_dtype)
                        total_xhat = T.alloc_local([1], accum_dtype)
                        total[0] = T.cast(0, accum_dtype)
                        total_xhat[0] = T.cast(0, accum_dtype)
                        for k in T.serial(splits):
                            total[0] += partial_sum[bc, k]
                            total_xhat[0] += partial_sum_xhat[bc, k]
                        grad_bias[bc] = total[0]
                        grad_weight[bc] = total_xhat[0]
                        # grad_x = scale * grad_out + shift - centered_coef * (x - mean).
                        rstd_val = rstd[bc]
                        scale_val = weight[bc] * rstd_val
                        per_elem = scale_val / T.cast(L, accum_dtype)
                        scale_out[bc] = scale_val
                        shift_out[bc] = -per_elem * total[0]
                        centered_coef_out[bc] = per_elem * total_xhat[0] * rstd_val

        return _bn_bwd_finalize

    @tilelang.jit(out_idx=[-1])
    def _apply_func(blocks: int, threads: int, num_per_thread: int) -> Callable:
        vector_holds_one_channel = S % num_per_thread == 0
        span = threads * num_per_thread
        total = C * L

        @T.prim_func
        def _bn_bwd_apply(
            grad_out_ncs: T.Tensor([N, C, S], dtype),
            x_ncs: T.Tensor([N, C, S], dtype),
            mean: T.Tensor([C], accum_dtype),
            scale: T.Tensor([C], accum_dtype),
            shift: T.Tensor([C], accum_dtype),
            centered_coef: T.Tensor([C], accum_dtype),
            grad_x_ncs: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(blocks, threads=threads) as bx:
                # T.reshape's size check multiplies in int32 and overflows on large tensors.
                grad_out = T.Tensor([total], dtype, grad_out_ncs.data)
                x = T.Tensor([total], dtype, x_ncs.data)
                grad_x = T.Tensor([total], dtype, grad_x_ncs.data)
                tx = T.get_thread_binding()
                g = T.alloc_local([num_per_thread], dtype)
                v = T.alloc_local([num_per_thread], dtype)
                o = T.alloc_local([num_per_thread], dtype)
                base = bx * span + tx * num_per_thread
                if base + num_per_thread <= total:
                    for i in T.vectorized(num_per_thread):
                        g[i] = grad_out[base + i]
                    for i in T.vectorized(num_per_thread):
                        v[i] = x[base + i]
                    if vector_holds_one_channel:
                        ch = (base // S) % C
                        for i in T.serial(num_per_thread):
                            o[i] = T.cast(
                                scale[ch] * T.cast(g[i], accum_dtype)
                                + shift[ch]
                                - centered_coef[ch] * (T.cast(v[i], accum_dtype) - mean[ch]),
                                dtype,
                            )
                    else:
                        for i in T.serial(num_per_thread):
                            ch = ((base + i) // S) % C
                            o[i] = T.cast(
                                scale[ch] * T.cast(g[i], accum_dtype)
                                + shift[ch]
                                - centered_coef[ch] * (T.cast(v[i], accum_dtype) - mean[ch]),
                                dtype,
                            )
                    for i in T.vectorized(num_per_thread):
                        grad_x[base + i] = o[i]
                else:
                    for i in T.serial(num_per_thread):
                        if base + i < total:
                            ch = ((base + i) // S) % C
                            grad_x[base + i] = T.cast(
                                scale[ch] * T.cast(grad_out[base + i], accum_dtype)
                                + shift[ch]
                                - centered_coef[ch] * (T.cast(x[base + i], accum_dtype) - mean[ch]),
                                dtype,
                            )

        return _bn_bwd_apply

    return _stats_func, _finalize_func, _apply_func


class _BatchNormBwd(_BatchNormKernel, BatchNormBwdInterface):
    """Backward: the launch every candidate shares. ``_compile`` returns what runs on
    ``(grad_out, x, weight, mean, rstd, grad_weight, grad_bias)``."""

    # The weight a call without one reads; an instance runs on one device.
    _unit_weight: torch.Tensor | None = None

    def forward(
        self,
        grad_out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        mean: torch.Tensor,
        rstd: torch.Tensor,
    ):
        """Run the backward pass on contiguous ``(N, C, *spatial)`` inputs.

        A ``None`` *weight* is a unit scale.

        Returns:
            ``(grad_x, grad_weight, grad_bias)``, ``grad_x`` shaped like *x*.
        """
        self._require_devices(grad_out=grad_out, x=x, weight=weight, mean=mean, rstd=rstd)
        if weight is None:
            if self._unit_weight is None:
                self._unit_weight = torch.ones(self.C, dtype=torch.float32, device=x.device)
            weight = self._unit_weight
        ncs = (x.shape[0], self.C, -1)
        grad_weight = torch.empty(self.C, device=x.device, dtype=torch.float32)
        grad_bias = torch.empty_like(grad_weight)
        grad_x = self.program(self._compile)(
            grad_out.view(ncs), x.view(ncs), weight, mean, rstd, grad_weight, grad_bias
        )
        return grad_x.view(x.shape), grad_weight, grad_bias


class BatchNormBwdWideKernel(_BatchNormBwd):
    """Backward with one channel per block, ``grad_out`` and ``x`` held in its registers.

    Serves a channel whose two tensors one block holds, a thread-held one included.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: grad_out/x/grad_x data type.
        launch: ``(threads, num_per_thread)`` of the block.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    @classmethod
    def refusal(cls, call: BatchNormCall) -> "str | None":
        holder = cls._holder(call, 2)
        if holder not in ("thread", "block"):
            return f"a channel of this call is held by a {holder}, not a thread or a block"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._entry(
            call, call.n, call.c, call.spatial, call.dtype, cls._block_launch(call, 2)
        )

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype,
        launch: tuple[int, int],
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self.dtype = dtype
        self.launch = launch
        self.kernel = _batch_norm_bwd_wide_kernel(N, C, S, self.dtype_str)

    def _compile(self, cfg: dict):
        """The program, launched as ``self.launch`` says."""
        return self.kernel(*self.launch)


class BatchNormBwdSplitKernel(_BatchNormBwd):
    """Backward with a channel across several blocks: sum, merge, then map.

    Serves a channel whose two tensors one block does not hold and that is long enough,
    among few enough channels, to cut across blocks. The split count and block width
    follow from the shape.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: grad_out/x/grad_x data type.
        splits: Pieces a channel is cut into.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    @classmethod
    def refusal(cls, call: BatchNormCall) -> "str | None":
        holder = cls._holder(call, 2)
        if holder != "split":
            return f"a channel of this call is held by a {holder}, not a split"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._entry(call, call.n, call.c, call.spatial, call.dtype, cls._split_seed(call))

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype,
        splits: int,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self.L = N * S
        self.splits = splits
        self.dtype = dtype
        self.stages = _batch_norm_bwd_split_kernel(N, C, S, self.dtype_str)
        self.init_config()

    @property
    def default_config(self) -> dict:
        # The block width is the tiled path's untuned one.
        return {
            "splits": self.splits,
            "threads": _TiledPath.for_length(self.L)[0]["threads"],
        }

    def _compile(self, cfg: dict) -> Callable:
        """Sum, merge, then map under *cfg* -- three launches over an element-wide grid, run
        on ``(grad_out, x, weight, mean, rstd, grad_weight, grad_bias)``."""
        stats, finalize, apply_ = self.stages
        splits, threads = cfg["splits"], cfg["threads"]
        num_per_thread = _vector_elements(self.dtype)
        span = threads * num_per_thread
        blocks = (self.C * self.L + span - 1) // span
        stats = CompiledProgram(stats(splits, threads, num_per_thread))
        finalize = CompiledProgram(finalize(splits, min(256, self.C)))
        apply_ = CompiledProgram(apply_(blocks, threads, num_per_thread))
        C = self.C

        def launch(grad_out, x, weight, mean, rstd, grad_weight, grad_bias):
            empty = functools.partial(torch.empty, device=x.device, dtype=torch.float32)
            partial_sum = empty((C, splits))
            partial_sum_xhat = empty((C, splits))
            stats(grad_out, x, mean, rstd, partial_sum, partial_sum_xhat)
            scale, shift, centered_coef = empty(C), empty(C), empty(C)
            finalize(
                partial_sum,
                partial_sum_xhat,
                weight,
                rstd,
                grad_weight,
                grad_bias,
                scale,
                shift,
                centered_coef,
            )
            return apply_(grad_out, x, mean, scale, shift, centered_coef)

        return launch


class BatchNormBwdKernel(_BatchNormBwd):
    """Backward with one channel per block, streamed through shared memory.

    The general implementation: it serves every shape the specialised ones do not.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: grad_out/x/grad_x data type.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    general: bool = True

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        return cls._entry(call, call.n, call.c, call.spatial, call.dtype)

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype = torch.float16,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.C = C
        self.L = N * S
        self.dtype = dtype
        self.kernel = _batch_norm_bwd_kernel(N, C, S, self.dtype_str)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return _TiledPath.for_length(self.L)[0]

    @property
    def autotune_configs(self) -> list[dict]:
        return _TiledPath.for_length(self.L)

    def _compile(self, cfg: dict):
        """The program *cfg* tiles."""
        return self.kernel(cfg["block_l"], cfg["threads"])
