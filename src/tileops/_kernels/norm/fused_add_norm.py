"""Fused Add + Norm forward kernels over rows padded to 256 elements.

FusedAddLayerNorm: y = LayerNorm(x + residual), also outputs (x + residual)
FusedAddRMSNorm:   y = RMSNorm(x + residual),   also outputs (x + residual); a zero-centered
                   call scales by 1 + weight, formed in f32

FusedAddLayerNorm's kernel here holds a row block in a register fragment, for rows that queue
on every SM past what a thread of `FusedAddLayerNormHeldKernel` holds. FusedAddRMSNorm reads
16-byte accesses and writes nothing until the reduction settles, staging its output chunk in
shared memory.
"""

import operator

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.norm._config import (
    make_corrected_row_reduce,
    read_first,
    rms_scale,
    select_row_config,
    select_row_configs,
)
from tileops._kernels.norm.call_spec import (
    FusedAddLayerNormFwdInterface,
    FusedAddRMSNormFwdInterface,
    LayerNormCall,
    RMSNormCall,
)
from tileops._kernels.norm.layer_norm import _LayerNormRowsKernel
from tileops._kernels.norm.layer_norm_held import FusedAddLayerNormHeldKernel
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops._kernels.warp_reduce import warp_reduce
from tileops._utils import WARP_LANES

__all__ = ["FusedAddLayerNormKernel", "FusedAddRMSNormKernel"]


def _run_padded(program, n: int, n_padded: int, shape, *operands) -> list[torch.Tensor]:
    """*program*'s outputs on *operands* padded from *n* to *n_padded* trailing elements, cut
    back to *n* and shaped *shape*."""
    pad = n_padded - n
    if pad:
        operands = [F.pad(t, (0, pad)) for t in operands]
    outputs = program(*operands)
    if pad:
        outputs = [out[:, :n] for out in outputs]
    return [out.reshape(shape) for out in outputs]


@target_cache(maxsize=32)
def _fused_add_layer_norm_kernel(M, N, eps, dtype):
    N_padded = align_up(N, ALIGNMENT)

    @tilelang.jit(out_idx=[4, 5])
    def _func(block_m, threads):
        # A tail row block runs past the end unless every index is guarded.
        row_guard = M % block_m != 0
        row_reduce = make_corrected_row_reduce(block_m, N, N_padded, eps)

        @T.prim_func
        def main(
            x: T.Tensor[(M, N_padded), dtype],
            residual: T.Tensor[(M, N_padded), dtype],
            weight: T.Tensor[(N_padded,), dtype],
            bias: T.Tensor[(N_padded,), dtype],
            y: T.Tensor[(M, N_padded), dtype],
            residual_out: T.Tensor[(M, N_padded), dtype],
        ):
            with T.Kernel(T.ceildiv(M, block_m), threads=threads) as pid_m:
                x_local = T.alloc_fragment((block_m, N_padded), dtype)
                r_local = T.alloc_fragment((block_m, N_padded), dtype)
                centered = T.alloc_fragment((block_m, N_padded), "float32")
                squares = T.alloc_fragment((block_m, N_padded), "float32")
                acc = T.alloc_fragment((block_m,), "float32")
                acc_squares = T.alloc_fragment((block_m,), "float32")
                shift = T.alloc_fragment((block_m,), "float32")
                centre = T.alloc_fragment((block_m,), "float32")
                offset = T.alloc_fragment((block_m,), "float32")
                rstd = T.alloc_fragment((block_m,), "float32")

                # Both operands are read once and reduced along the row the thread
                # already owns, so neither has to pass through shared memory.
                if row_guard:
                    for i, j in T.Parallel(block_m, N_padded):
                        x_local[i, j] = T.if_then_else(
                            pid_m * block_m + i < M,
                            x[pid_m * block_m + i, j],
                            T.cast(0.0, dtype),
                        )
                    for i, j in T.Parallel(block_m, N_padded):
                        r_local[i, j] = T.if_then_else(
                            pid_m * block_m + i < M,
                            residual[pid_m * block_m + i, j],
                            T.cast(0.0, dtype),
                        )
                else:
                    for i, j in T.Parallel(block_m, N_padded):
                        x_local[i, j] = x[pid_m * block_m + i, j]
                    for i, j in T.Parallel(block_m, N_padded):
                        r_local[i, j] = residual[pid_m * block_m + i, j]

                # Center on a row element to keep the offset out of the reductions.
                # Clamp padded rows to the last row.
                for i in T.Parallel(block_m):
                    row = T.min(pid_m * block_m + i, M - 1)
                    read_first(
                        shift,
                        i,
                        lambda j, row=row: T.cast(
                            T.cast(
                                T.cast(x[row, T.min(j, N - 1)], "float32")
                                + T.cast(residual[row, T.min(j, N - 1)], "float32"),
                                dtype,
                            ),
                            "float32",
                        ),
                    )

                # Fused add in the storage dtype, as residual_out holds it, so the statistics
                # and the output see one row. It equals rounding the fp32 sum: fp32's 24 bits
                # are at least 2p + 2 for bf16 and fp16 (p = 8, 11).
                for i, j in T.Parallel(block_m, N_padded):
                    x_local[i, j] = x_local[i, j] + r_local[i, j]
                for i, j in T.Parallel(block_m, N_padded):
                    if (not row_guard) or pid_m * block_m + i < M:
                        residual_out[pid_m * block_m + i, j] = x_local[i, j]

                for i, j in T.Parallel(block_m, N_padded):
                    centered[i, j] = T.cast(x_local[i, j], "float32")
                row_reduce(centered, squares, shift, acc, acc_squares, centre, offset, rstd)

                for i, j in T.Parallel(block_m, N_padded):
                    if (not row_guard) or pid_m * block_m + i < M:
                        y[pid_m * block_m + i, j] = T.cast(
                            (centered[i, j] - offset[i]) * rstd[i] * T.cast(weight[j], "float32")
                            + T.cast(bias[j], "float32"),
                            dtype,
                        )

        return main

    return _func


class FusedAddLayerNormKernel(_LayerNormRowsKernel, FusedAddLayerNormFwdInterface):
    """Fused Add + LayerNorm forward over a row block in a register fragment, rows padded to 256.

    Returns ``y = LayerNorm(x + residual)`` and ``x + residual``. Serves the calls
    :class:`FusedAddLayerNormHeldKernel` refuses: rows that queue on every SM while a thread of
    that kernel would hold more than its registers.
    """

    @classmethod
    def refusal(cls, call: LayerNormCall) -> "str | None":
        return FusedAddLayerNormHeldKernel.fragment_refusal(call) or super().refusal(call)

    @property
    def N_padded(self) -> int:
        return align_up(self.N, ALIGNMENT)

    @property
    def default_config(self) -> dict:
        return select_row_config()

    @property
    def autotune_configs(self) -> list[dict]:
        return select_row_configs(self.N_padded, self.dtype, num_buffers=2)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run fused add + LayerNorm over the trailing ``N`` elements.

        Flattening to 2-D rows happens here, as does the alignment padding the prim_func
        requires.

        Args:
            x: Input whose trailing axis is ``N``, on a CUDA device.
            residual: Residual shaped like *x*, on the same device.
            weight: Affine scale holding ``N`` elements, on the same device.
            bias: Affine shift holding ``N`` elements, on the same device.

        Returns:
            ``[y, residual_out]``, both shaped like *x*.

        Raises:
            ValueError: An input is not on a CUDA device.
        """
        self._require_devices(x=x, residual=residual, weight=weight, bias=bias)

        original_shape = x.shape
        rows = x.reshape(-1, self.N)
        residual = residual.reshape(-1, self.N)
        weight = weight.reshape(self.N)
        bias = bias.reshape(self.N)

        program = self.program(self._compile, rows.shape[0])
        return _run_padded(
            program, self.N, self.N_padded, original_shape, rows, residual, weight, bias
        )

    def _compile(self, cfg: dict, m: int):
        """The program for *m* rows."""
        self.kernel = kernel = _fused_add_layer_norm_kernel(m, self.N, self.eps, self.dtype_str)
        return kernel(cfg["block_m"], cfg["threads"])


# Fused Add + RMSNorm kernel


@target_cache(maxsize=32)
def _fused_add_rms_norm_kernel(M, N, eps, dtype, splits, vec, zero_centered):
    """Return the factory for one CTA per ``(row, chunk)`` pair.

    A CTA reduces a whole row and writes one chunk of it. Nothing is written until the
    reduction has settled, so the two reads and the two writes reach memory as two runs
    rather than interleaved.

    With ``splits > 1`` the CTAs sharing a row each reduce the whole row, paying reads
    that L2 serves to put a single row on more than one SM in one launch.
    """
    N_padded = align_up(N, ALIGNMENT)
    chunk = N_padded // splits

    @tilelang.jit(out_idx=[3, 4])
    def _func(threads):
        own = chunk // (threads * vec)  # accesses this CTA reduces and writes
        rest = (N_padded - chunk) // (threads * vec)  # accesses it only reduces
        warps = threads // WARP_LANES
        inv_n = 1.0 / N  # N, not N_padded: a padded column holds zero

        @T.macro
        def block_rsqrt(tx, acc, warp_sums, rrms):
            """Fold one fp32 partial per thread into ``rrms[0]``."""
            warp_reduce(acc, operator.add, serial=True)
            if tx % WARP_LANES == 0:
                warp_sums[tx // WARP_LANES] = acc[0]
            T.sync_threads()
            # One thread adds the per-warp totals: a block holds at most 32 warps.
            if tx == 0:
                acc[0] = T.cast(0, "float32")
                for w in T.serial(warps):
                    acc[0] += warp_sums[w]
                rrms[0] = T.rsqrt(acc[0] * inv_n + eps)
            T.sync_threads()

        @T.prim_func
        def main(
            x: T.Tensor[(M, N_padded), dtype],
            residual: T.Tensor[(M, N_padded), dtype],
            weight: T.Tensor[(N_padded,), dtype],
            y: T.Tensor[(M, N_padded), dtype],
            residual_out: T.Tensor[(M, N_padded), dtype],
        ):
            with T.Kernel(M * splits, threads=threads) as pid:
                row = pid // splits
                mine = (pid % splits) * chunk
                tx = T.get_thread_binding()
                a = T.alloc_local([vec], dtype)
                b = T.alloc_local([vec], dtype)
                summed = T.alloc_shared([chunk], dtype)
                acc = T.alloc_local([1], "float32")
                warp_sums = T.alloc_shared([warps], "float32")
                rrms = T.alloc_shared([1], "float32")

                acc[0] = T.cast(0, "float32")
                for step in T.serial(own):
                    base = (step * threads + tx) * vec
                    for i in T.vectorized(vec):
                        a[i] = x[row, mine + base + i]
                    for i in T.vectorized(vec):
                        b[i] = residual[row, mine + base + i]
                    for i in T.serial(vec):
                        # Adding in the storage dtype is bit-identical to rounding the
                        # f32 sum: f32 holds the exact sum of two 16-bit floats.
                        b[i] = a[i] + b[i]
                        v = T.cast(b[i], "float32")
                        acc[0] += v * v
                    for i in T.vectorized(vec):
                        summed[base + i] = b[i]

                # The rest of the row, reduced but not written. Starting past this CTA's
                # own chunk keeps the CTAs sharing a row off the same lines at once.
                for step in T.serial(rest):
                    base = (mine + chunk + (step * threads + tx) * vec) % N_padded
                    for i in T.vectorized(vec):
                        a[i] = x[row, base + i]
                    for i in T.vectorized(vec):
                        b[i] = residual[row, base + i]
                    for i in T.serial(vec):
                        v = T.cast(a[i] + b[i], "float32")
                        acc[0] += v * v

                block_rsqrt(tx, acc, warp_sums, rrms)

                scale = rrms[0]
                for step in T.serial(own):
                    base = (step * threads + tx) * vec
                    for i in T.vectorized(vec):
                        a[i] = summed[base + i]
                    for i in T.vectorized(vec):
                        b[i] = weight[mine + base + i]
                    for i in T.serial(vec):
                        b[i] = T.cast(
                            T.cast(a[i], "float32")
                            * scale
                            * rms_scale(T.cast(b[i], "float32"), zero_centered),
                            dtype,
                        )
                    for i in T.vectorized(vec):
                        residual_out[row, mine + base + i] = a[i]
                    for i in T.vectorized(vec):
                        y[row, mine + base + i] = b[i]

        return main

    return _func


class FusedAddRMSNormKernel(Kernel, FusedAddRMSNormFwdInterface):
    """Fused Add + RMSNorm forward kernel.

    Computes ``y = RMSNorm(x + residual)`` and returns both ``y`` and ``x + residual``,
    in the four passes over the row that two inputs and two outputs require.

    Supports SM80+ architectures. One CTA reduces a row and writes one chunk of it,
    through 16-byte accesses, parking that chunk in shared memory while the reduction
    settles.
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def entry_for(cls, call: RMSNormCall) -> Entry:
        identity = (call.n, call.eps, call.dtype, call.zero_centered)
        return identity, lambda: cls(call.n, call.eps, call.dtype, zero_centered=call.zero_centered)

    def _widest_dividing(self, target: int) -> int:
        """The widest block at or below *target* cutting the row into whole accesses.

        Floored at one warp, which a row padded to :data:`ALIGNMENT` always admits.
        """
        # Threads CUDA allows in one block.
        threads = 1024
        while threads > WARP_LANES and (threads > target or (self.N_padded // self._vec) % threads):
            threads //= 2
        return threads

    def _row_threads(self) -> int:
        """Block width for a call holding one row per CTA."""
        # A row at most 4096 wide takes the narrow block: while the shared park is small a
        # narrow block keeps more CTAs resident on an SM, and past this width the park caps
        # residency whatever the block is.
        narrow = self.N_padded <= 4096
        return self._widest_dividing(128 if narrow else 512)

    def _split_row_threads(self) -> int:
        """Block width for a single-row call, where the CTAs share one row.

        Sized by the whole row every CTA reduces rather than the chunk it writes,
        which is why it differs from :meth:`_row_threads`.
        """
        # Four accesses each CTA makes over the row it reduces.
        return self._widest_dividing(self.N_padded // (self._vec * 4))

    def _row_splits(self, threads: int, rows: int) -> int:
        """CTAs to put on one row -- more than one only when the call is a single row.

        A call with rows to spare fills the grid with them. A single row instead leaves
        one CTA holding it and the rest of the device idle.
        """
        if rows != 1:
            return 1
        accesses = self.N_padded // (self._vec * threads)
        # Most CTAs a single row is cut across. A power of two, so halving reaches every
        # candidate the row may admit.
        splits = 4
        while splits > 1 and accesses % splits:
            splits //= 2
        return splits

    def __init__(
        self,
        N: int,
        eps: float,
        dtype: torch.dtype,
        *,
        zero_centered: bool = False,
    ):
        """Build for a hidden size and dtype.

        The program for a given row count is compiled on the first launch with that row count.

        Args:
            N: Hidden size the rows are normalized over.
            eps: Epsilon for numerical stability.
            dtype: Element type the rows are stored in.
            zero_centered: Whether to scale by ``1 + weight`` instead of ``weight``.
        """
        super().__init__()
        self.N = N
        self.eps = eps
        self.dtype = dtype
        self.zero_centered = zero_centered
        self._vec = VECTOR_ACCESS_BYTES // 2  # Eight 16-bit elements per access.
        self.N_padded = align_up(N, ALIGNMENT)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"threads": self._row_threads()}

    @property
    def autotune_configs(self) -> list[dict]:
        """The one width :meth:`_row_threads` gives, so a tuned build equals an untuned one.

        The autotuner times repeats of one candidate back to back, which reads the row
        out of L2 and so ranks a kernel this one never runs as.
        """
        return [self.default_config]

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run fused add + RMSNorm over the trailing ``N`` elements.

        Flattening to 2-D rows happens here, as does the alignment padding the prim_func
        requires.

        Args:
            x: Input whose trailing axis is ``N``, on a CUDA device.
            residual: Residual shaped like *x*, on the same device.
            weight: Affine scale holding ``N`` elements, on the same device.

        Returns:
            ``[y, residual_out]``, both shaped like *x*.

        Raises:
            ValueError: An input is not on a CUDA device.
        """
        self._require_devices(x=x, residual=residual, weight=weight)

        original_shape = x.shape
        rows = x.reshape(-1, self.N)
        residual = residual.reshape(-1, self.N)
        weight = weight.reshape(self.N)
        program = self.program(self._compile, rows.shape[0])
        return _run_padded(program, self.N, self.N_padded, original_shape, rows, residual, weight)

    def _compile(self, cfg: dict, m: int):
        """The program for *m* rows."""
        # A single row puts several CTAs on it, which wants a different width from the
        # row-per-CTA case and so does not read the configured one.
        threads = self._split_row_threads() if m == 1 else cfg["threads"]
        splits = self._row_splits(threads, m)

        self.kernel = kernel = _fused_add_rms_norm_kernel(
            m, self.N, self.eps, self.dtype_str, splits, self._vec, self.zero_centered
        )
        return kernel(threads)
