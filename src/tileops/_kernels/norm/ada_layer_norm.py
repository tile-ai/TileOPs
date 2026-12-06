"""Adaptive LayerNorm with per-token scale, shift, and optional output gate.

Serves the rows that queue on every SM past what a thread of `AdaLayerNormHeldKernel` holds.
Loads fill reduction tails with the row's first element; centered variance excludes padding
and stores mask output tails. Selected non-aligned shapes prefetch modulation tensors
with predicated ``cp.async``; aligned shapes use vectorized copies."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import STATIC_SHARED_BYTES
from tileops._kernels.norm._config import (
    make_centred_row_reduce,
    make_read_leads,
    select_row_configs,
)
from tileops._kernels.norm.call_spec import (
    AdaLayerNormFwdInterface,
    AdaLayerNormZeroFwdInterface,
)
from tileops._kernels.norm.layer_norm import _LayerNormRowsKernel
from tileops._kernels.norm.layer_norm_held import AdaLayerNormHeldKernel, AdaLayerNormZeroHeldKernel
from tileops._kernels.tiling import ALIGNMENT, align_up

__all__ = ["AdaLayerNormKernel", "AdaLayerNormZeroKernel"]


def _should_use_cp_async(n: int, dtype: torch.dtype, has_gate: bool) -> bool:
    """Select async prefetch when lowering and shared-memory limits allow it."""
    n_padded = align_up(n, ALIGNMENT)
    row_bytes = n * dtype.itemsize
    num_buffers = 4 if has_gate else 3
    shared_bytes = num_buffers * n_padded * dtype.itemsize
    return n_padded != n and row_bytes % 4 == 0 and shared_bytes <= STATIC_SHARED_BYTES


@target_cache(maxsize=32)
def _ada_layer_norm_kernel(M, N, eps, dtype, has_gate, use_cp_async):
    N_padded = align_up(N, ALIGNMENT)
    needs_pad = N_padded != N
    # The async policy guarantees that each source row is a whole number of
    # 4-byte cp.async transactions.
    async_copy_elems = 4 // getattr(torch, dtype).itemsize

    @tilelang.jit(out_idx=[4] if has_gate else [3])
    def _func(block_m, threads):
        @T.macro
        def load_x_padded(x, shared_buf, x_f32, shift, pid_m):
            for i, j in T.Parallel(block_m, N_padded):
                shared_buf[i, j] = T.if_then_else(
                    T.And(pid_m * block_m + i < M, j < N),
                    x[pid_m * block_m + i, j],
                    T.cast(shift[i], dtype),
                )
                x_f32[i, j] = T.cast(shared_buf[i, j], "float32") - shift[i]

        @T.macro
        def load_x_aligned(x, shared_buf, x_local, x_f32, shift, pid_m):
            T.copy(x[pid_m * block_m, 0], shared_buf)
            T.copy(shared_buf, x_local)
            for i, j in T.Parallel(block_m, N_padded):
                x_f32[i, j] = T.cast(x_local[i, j], "float32") - shift[i]

        def normed(value, centre, offset, rstd, i):
            """*value*, an element of row ``i`` in fp32, less the mean, times rstd."""
            return (value - centre[i]) * rstd[i] + offset[i]

        read_leads = make_read_leads(block_m, M)
        compute_mean_rstd = make_centred_row_reduce(block_m, N, N_padded, eps)

        @T.macro
        def prefetch_modulation(src, dst, pid_m):
            for i, j in T.Parallel(block_m, N_padded // async_copy_elems):
                row = pid_m * block_m + i
                col = j * async_copy_elems
                T.ptx_cp_async(
                    T.tvm_access_ptr(
                        T.type_annotation(dtype),
                        dst.data,
                        i * N_padded + col,
                        async_copy_elems,
                        2,
                    ),
                    T.tvm_access_ptr(
                        T.type_annotation(dtype),
                        src.data,
                        row * N + col,
                        async_copy_elems,
                        1,
                    ),
                    async_copy_elems,
                    predicate=T.And(row < M, col + async_copy_elems <= N),
                )
            T.ptx_commit_group()

        @T.macro
        def load_aligned_modulation(src, shared_buf, local, pid_m):
            T.copy(src[pid_m * block_m, 0], shared_buf)
            T.copy(shared_buf, local)

        @T.macro
        def kernel_body(x, scale, shift, gate, y):
            with T.Kernel(T.ceildiv(M, block_m), threads=threads) as pid_m:
                shared_buf = T.alloc_shared((block_m, N_padded), dtype)
                x_f32 = T.alloc_fragment((block_m, N_padded), "float32")
                shift_row = T.alloc_fragment((block_m,), "float32")
                acc = T.alloc_fragment((block_m,), "float32")
                rstd = T.alloc_fragment((block_m,), "float32")
                centre = T.alloc_fragment((block_m,), "float32")
                offset = T.alloc_fragment((block_m,), "float32")
                read_leads(x, pid_m, shift_row)

                if needs_pad:
                    if use_cp_async:
                        scale_shared = T.alloc_shared((block_m, N_padded), dtype)
                        shift_shared = T.alloc_shared((block_m, N_padded), dtype)
                        if has_gate:
                            gate_shared = T.alloc_shared((block_m, N_padded), dtype)
                    load_x_padded(x, shared_buf, x_f32, shift_row, pid_m)
                else:
                    x_local = T.alloc_fragment((block_m, N_padded), dtype)
                    scale_local = T.alloc_fragment((block_m, N_padded), dtype)
                    shift_local = T.alloc_fragment((block_m, N_padded), dtype)
                    if has_gate:
                        gate_local = T.alloc_fragment((block_m, N_padded), dtype)
                    load_x_aligned(x, shared_buf, x_local, x_f32, shift_row, pid_m)

                if needs_pad and use_cp_async:
                    prefetch_modulation(scale, scale_shared, pid_m)
                    prefetch_modulation(shift, shift_shared, pid_m)
                    if has_gate:
                        prefetch_modulation(gate, gate_shared, pid_m)
                compute_mean_rstd(
                    shared_buf if needs_pad else x_local,
                    x_f32,
                    shift_row,
                    acc,
                    centre,
                    offset,
                    rstd,
                )

                if needs_pad:
                    if use_cp_async:
                        T.ptx_wait_group(0)
                        T.sync_threads()
                    for i, j in T.Parallel(block_m, N_padded):
                        if T.And(pid_m * block_m + i < M, j < N):
                            normal = normed(
                                T.cast(shared_buf[i, j], "float32"), centre, offset, rstd, i
                            )
                            if use_cp_async:
                                value = T.cast(scale_shared[i, j], "float32") * normal + T.cast(
                                    shift_shared[i, j], "float32"
                                )
                                if has_gate:
                                    value *= T.cast(gate_shared[i, j], "float32")
                            else:
                                value = T.cast(
                                    scale[pid_m * block_m + i, j], "float32"
                                ) * normal + T.cast(shift[pid_m * block_m + i, j], "float32")
                                if has_gate:
                                    value *= T.cast(
                                        gate[pid_m * block_m + i, j],
                                        "float32",
                                    )
                            y[pid_m * block_m + i, j] = value
                else:
                    load_aligned_modulation(scale, shared_buf, scale_local, pid_m)
                    load_aligned_modulation(shift, shared_buf, shift_local, pid_m)
                    if has_gate:
                        load_aligned_modulation(gate, shared_buf, gate_local, pid_m)
                    for i, j in T.Parallel(block_m, N_padded):
                        value = T.cast(scale_local[i, j], "float32") * normed(
                            T.cast(x_local[i, j], "float32"), centre, offset, rstd, i
                        ) + T.cast(shift_local[i, j], "float32")
                        if has_gate:
                            value *= T.cast(gate_local[i, j], "float32")
                        x_local[i, j] = value
                    T.copy(x_local, shared_buf)
                    T.copy(shared_buf, y[pid_m * block_m, 0])

        if not has_gate:

            @T.prim_func
            def main(
                x: T.Tensor[(M, N), dtype],
                scale: T.Tensor[(M, N), dtype],
                shift: T.Tensor[(M, N), dtype],
                y: T.Tensor[(M, N), dtype],
            ):
                kernel_body(x, scale, shift, None, y)

            return main

        @T.prim_func
        def main_gated(
            x: T.Tensor[(M, N), dtype],
            scale: T.Tensor[(M, N), dtype],
            shift: T.Tensor[(M, N), dtype],
            gate: T.Tensor[(M, N), dtype],
            y: T.Tensor[(M, N), dtype],
        ):
            kernel_body(x, scale, shift, gate, y)

        return main_gated

    return _func


class AdaLayerNormKernel(_LayerNormRowsKernel, AdaLayerNormFwdInterface):
    """Adaptive LayerNorm kernel.

    Serves AdaLN, and AdaLN-Zero where ``_gated``.
    Uses 256-element alignment (512 bytes for fp16/bf16) for shared memory copies.
    """

    _held = AdaLayerNormHeldKernel
    # Whether a gate multiplies the output (AdaLN-Zero).
    _gated = False

    @property
    def use_cp_async(self) -> bool:
        return _should_use_cp_async(self.N, self.dtype, self._gated)

    @property
    def autotune_configs(self) -> list[dict]:
        num_buffers = (4 if self._gated else 3) if self.use_cp_async else 1
        return select_row_configs(self.N_padded, self.dtype, num_buffers=num_buffers, block_ms=(1,))

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalize and modulate ``x`` over its trailing ``N`` elements.

        Flattening to 2-D rows happens here.

        Args:
            x: Input whose trailing axis is ``N``, contiguous, on a CUDA device.
            scale: Per-row scale shaped like *x*.
            shift: Per-row shift shaped like *x*.
            gate: Per-row gate shaped like *x*, required by the gated variant.

        Returns:
            Tensor shaped like *x*.

        Raises:
            ValueError: An input is not on a CUDA device, or the gated variant gets no ``gate``.
        """
        self._require_devices(x=x, scale=scale, shift=shift, gate=gate)
        if self._gated and gate is None:
            raise ValueError(f"{type(self).__name__} requires a gate tensor")

        original_shape = x.shape
        rows = x.reshape(-1, self.N)
        scale = scale.reshape(-1, self.N)
        shift = shift.reshape(-1, self.N)

        program = self.program(self._compile, rows.shape[0])
        if self._gated:
            y = program(rows, scale, shift, gate.reshape(-1, self.N))
        else:
            y = program(rows, scale, shift)
        return y.reshape(original_shape)

    def _compile(self, cfg: dict, m: int):
        """The program for *m* rows."""
        self.kernel = kernel = _ada_layer_norm_kernel(
            m,
            self.N,
            self.eps,
            self.dtype_str,
            self._gated,
            self.use_cp_async,
        )
        return kernel(cfg["block_m"], cfg["threads"])


class AdaLayerNormZeroKernel(AdaLayerNormKernel, AdaLayerNormZeroFwdInterface):
    """The AdaLN-Zero variant: `AdaLayerNormKernel` built with the gate."""

    _held = AdaLayerNormZeroHeldKernel
    _gated = True
