"""Batch Normalization inference forward kernel.

Every kernel takes the ``(N, C, S)`` view of the ``(N, C, *spatial)`` input, with S the
product of the spatial axes. C is the channel count and L = N * S the reduction length of
one channel, whose element *l* sits at ``[l // S, c, l % S]``.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import Entry
from tileops._kernels.norm._affine import affine_or_constant
from tileops._kernels.norm.batch_norm import _BatchNormKernel, _vector_elements
from tileops._kernels.norm.call_spec import (
    BatchNormCall,
    BatchNormInferFwdInterface,
    InstanceNormInferFwdInterface,
)

__all__ = [
    "BatchNormFwdInferKernel",
]


@target_cache(maxsize=32)
def _batch_norm_fwd_infer_kernel(
    N: int,
    C: int,
    S: int,
    dtype: str,
    eps: float,
    input_dtype_params: bool,
    has_weight: bool,
    has_bias: bool,
) -> Callable:
    """Return the JIT-compiled inference-forward kernel factory: one map
    ``y = x * scale + shift`` over elements, element ``i`` in channel ``(i // S) % C``.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: Input/output data type.
        eps: Numerical stability constant.
        input_dtype_params: Whether ``weight`` and ``bias`` are in *dtype* and the running
            statistics are read rounded to it, as ``instance_norm`` reads them.
        has_weight: With *input_dtype_params*, whether ``weight`` is read; else the scale is one.
        has_bias: With *input_dtype_params*, whether ``bias`` is read; else the shift is zero.
    """
    accum_dtype = "float32"
    affine_dtype = dtype if input_dtype_params else accum_dtype
    total = N * C * S

    @tilelang.jit(out_idx=[-1], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _bn_fwd_infer_func(threads: int, num_per_thread: int, steps: int) -> Callable:
        # A vector stays inside one channel only where the channel's run
        # divides it; otherwise each element picks its own.
        vector_holds_one_channel = S % num_per_thread == 0
        span = threads * num_per_thread * steps
        # Derived, not a parameter: the autotuner binds by name, and every
        # parameter of this builder must therefore be a config key.
        blocks = -(-total // span)

        @T.macro
        def _channel_affine(weight, bias, running_mean, running_var, ch, sc, sh):
            """Write channel *ch*'s scale into ``sc[0]`` and its shift into ``sh[0]``."""
            if input_dtype_params:
                mean_c = T.cast(T.cast(running_mean[ch], dtype), accum_dtype)
                var_c = T.cast(T.cast(running_var[ch], dtype), accum_dtype)
                weight_c = T.cast(weight[ch], accum_dtype) if has_weight else T.float32(1.0)
                bias_c = T.cast(bias[ch], accum_dtype) if has_bias else T.float32(0.0)
                sc[0] = T.rsqrt(var_c + T.cast(eps, accum_dtype)) * weight_c
                sh[0] = bias_c - mean_c * sc[0]
            else:
                sc[0] = weight[ch] / T.sqrt(running_var[ch] + T.cast(eps, accum_dtype))
                sh[0] = bias[ch] - running_mean[ch] * sc[0]

        @T.prim_func
        def _bn_fwd_infer(
            x_ncs: T.Tensor([N, C, S], dtype),
            weight: T.Tensor([C], affine_dtype),
            bias: T.Tensor([C], affine_dtype),
            running_mean: T.Tensor([C], accum_dtype),
            running_var: T.Tensor([C], accum_dtype),
            y_ncs: T.Tensor([N, C, S], dtype),
        ):
            with T.Kernel(blocks, threads=threads) as bx:
                # T.reshape's size check multiplies in int32 and overflows on large tensors.
                x = T.Tensor([total], dtype, x_ncs.data)
                y = T.Tensor([total], dtype, y_ncs.data)
                tx = T.get_thread_binding()
                if vector_holds_one_channel:
                    # A thread's vectors each stay in one channel, whose scale and shift it
                    # computes itself after issuing the read: no table and no barrier
                    # stand between the block's start and its loads.
                    v = T.alloc_local([steps * num_per_thread], dtype)
                    o = T.alloc_local([num_per_thread], dtype)
                    sc = T.alloc_local([1], accum_dtype)
                    sh = T.alloc_local([1], accum_dtype)
                    for k in T.unroll(steps):
                        base = bx * span + (k * threads + tx) * num_per_thread
                        if base + num_per_thread <= total:
                            for i in T.vectorized(num_per_thread):
                                v[k * num_per_thread + i] = x[base + i]
                    for k in T.unroll(steps):
                        base = bx * span + (k * threads + tx) * num_per_thread
                        if base + num_per_thread <= total:
                            ch = (base // S) % C
                            _channel_affine(weight, bias, running_mean, running_var, ch, sc, sh)
                            for i in T.unroll(num_per_thread):
                                o[i] = T.cast(
                                    T.cast(v[k * num_per_thread + i], accum_dtype) * sc[0] + sh[0],
                                    dtype,
                                )
                            for i in T.vectorized(num_per_thread):
                                y[base + i] = o[i]
                else:
                    # One scale and shift per channel turns the body into a single
                    # multiply-add, and the block builds that table once rather than
                    # every element recomputing a root and a divide.
                    scale = T.alloc_shared([C], accum_dtype)
                    shift = T.alloc_shared([C], accum_dtype)
                    sc = T.alloc_local([1], accum_dtype)
                    sh = T.alloc_local([1], accum_dtype)
                    for c in T.serial(T.ceildiv(C, threads)):
                        ch = c * threads + tx
                        if ch < C:
                            _channel_affine(weight, bias, running_mean, running_var, ch, sc, sh)
                            scale[ch] = sc[0]
                            shift[ch] = sh[0]
                    T.sync_threads()

                    v = T.alloc_local([num_per_thread], dtype)
                    o = T.alloc_local([num_per_thread], dtype)
                    # Each step is contiguous across the block.
                    for k in T.serial(steps):
                        base = bx * span + (k * threads + tx) * num_per_thread
                        if base + num_per_thread <= total:
                            for i in T.vectorized(num_per_thread):
                                v[i] = x[base + i]
                            for i in T.serial(num_per_thread):
                                ch = ((base + i) // S) % C
                                o[i] = T.cast(
                                    T.cast(v[i], accum_dtype) * scale[ch] + shift[ch], dtype
                                )
                            for i in T.vectorized(num_per_thread):
                                y[base + i] = o[i]
                        else:
                            for i in T.serial(num_per_thread):
                                if base + i < total:
                                    ch = ((base + i) // S) % C
                                    y[base + i] = T.cast(
                                        T.cast(x[base + i], accum_dtype) * scale[ch] + shift[ch],
                                        dtype,
                                    )

        return _bn_fwd_infer

    return _bn_fwd_infer_func


class BatchNormFwdInferKernel(
    _BatchNormKernel, BatchNormInferFwdInterface, InstanceNormInferFwdInterface
):
    """Inference-mode batch normalization forward kernel.

    Args:
        N: Batch size.
        C: Number of channels.
        S: Elements per channel in one batch item, ``product(spatial)``.
        dtype: Input/output data type.
        eps: Numerical stability constant.
        input_dtype_params: See `_batch_norm_fwd_infer_kernel`.
        has_weight: See `_batch_norm_fwd_infer_kernel`.
        has_bias: See `_batch_norm_fwd_infer_kernel`.
        device_index: CUDA device the kernel runs on; ``None`` is the current one.
    """

    general: bool = True

    @classmethod
    def entry_for(cls, call: BatchNormCall) -> Entry:
        args = (
            call.n,
            call.c,
            call.spatial,
            call.dtype,
            call.eps,
            call.input_dtype_params,
            call.has_weight,
            call.has_bias,
        )
        return cls._entry(call, *args)

    def __init__(
        self,
        N: int,
        C: int,
        S: int,
        dtype: torch.dtype = torch.float16,
        eps: float = 1e-5,
        input_dtype_params: bool = False,
        has_weight: bool = True,
        has_bias: bool = True,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.total = N * C * S
        self.dtype = dtype
        self.input_dtype_params = input_dtype_params
        self.kernel = _batch_norm_fwd_infer_kernel(
            N, C, S, self.dtype_str, eps, input_dtype_params, has_weight, has_bias
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        # Elements one block covers, and its width. Each block pays the whole
        # per-channel table as a prologue, so the span fixes the block count and the
        # step count absorbs what the per-thread vector gives up.
        block_span = 2048
        threads = 256
        # The widest vector the element count divides, with steps keeping the
        # block span.
        vector = _vector_elements(self.dtype)
        for num_per_thread in (vector >> k for k in range(vector.bit_length())):
            if self.total % num_per_thread == 0:
                steps = max(1, block_span // (threads * num_per_thread))
                return {
                    "threads": threads,
                    "num_per_thread": num_per_thread,
                    "steps": steps,
                }
        return {"threads": threads, "num_per_thread": 1, "steps": block_span // threads}

    @property
    def autotune_configs(self) -> list[dict]:
        configs = []
        vector = _vector_elements(self.dtype)
        # Block widths, and how many per-thread vectors one block walks.
        for threads in (128, 256, 512, 1024):
            for num_per_thread in (vector >> k for k in range(vector.bit_length())):
                if self.total % num_per_thread:
                    continue
                for steps in (1, 2, 4):
                    configs.append(
                        {
                            "threads": threads,
                            "num_per_thread": num_per_thread,
                            "steps": steps,
                        }
                    )
        return configs if configs else [self.default_config]

    def forward(
        self,
        x: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run inference forward pass on a contiguous ``(N, C, *spatial)`` input.

        An absent ``weight`` or ``bias`` is ones or zeros for the float32 program, which reads
        both, and a placeholder the input-dtype program never reads.

        Returns:
            The normalized output, shaped like *x*.

        Raises:
            ValueError: An input is not on a CUDA device.
        """
        self._require_devices(
            x=x,
            weight=weight,
            bias=bias,
            running_mean=running_mean,
            running_var=running_var,
        )
        if not self.input_dtype_params:
            weight = affine_or_constant(weight, x.shape[1:2], 1.0, torch.float32, x.device)
            bias = affine_or_constant(bias, x.shape[1:2], 0.0, torch.float32, x.device)
        elif weight is None or bias is None:
            placeholder = torch.empty(x.shape[1], dtype=x.dtype, device=x.device)
            weight = placeholder if weight is None else weight
            bias = placeholder if bias is None else bias
        x_ncs = x.view(x.shape[0], x.shape[1], -1)
        y = self.program(self._compile)(x_ncs, weight, bias, running_mean, running_var)
        return y.view(x.shape)
