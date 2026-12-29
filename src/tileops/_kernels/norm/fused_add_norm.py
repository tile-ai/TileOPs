"""Fused Add + Norm forward kernels with schedules aligned to 256 elements.

FusedAddLayerNorm: y = LayerNorm(x + residual), also outputs (x + residual)
FusedAddRMSNorm:   y = RMSNorm(x + residual),   also outputs (x + residual); a zero-centered
                   call scales by 1 + weight, formed in f32

FusedAddLayerNorm's kernel here holds a row block in a register fragment, for rows that queue
on every SM past what a thread of `FusedAddLayerNormHeldKernel` holds. FusedAddRMSNorm masks
the tail of each row and stages its output chunk in shared memory until the reduction settles.
"""

import operator

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import (
    BLOCK_SHARED_BYTES_OPT_IN,
    MAX_BLOCK_THREADS,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
)
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.norm._config import (
    make_corrected_row_reduce,
    rms_scale,
    select_row_config_by_width,
    select_row_configs,
)
from tileops._kernels.norm.call_spec import (
    FusedAddLayerNormFwdInterface,
    FusedAddRMSNormFwdInterface,
    RMSNormCall,
)
from tileops._kernels.norm.layer_norm import _LayerNormRowsKernel
from tileops._kernels.norm.layer_norm_held import FusedAddLayerNormHeldKernel
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops._kernels.warp_reduce import warp_reduce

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
        # Only the fragments extend past the input width. Mask partial rows and columns.
        row_guard = M % block_m != 0
        row_reduce = make_corrected_row_reduce(block_m, N, N_padded, eps)

        @T.prim_func
        def main(
            x: T.Tensor((M, N), dtype),
            residual: T.Tensor((M, N), dtype),
            weight: T.Tensor((N,), dtype),
            bias: T.Tensor((N,), dtype),
            y: T.Tensor((M, N), dtype),
            residual_out: T.Tensor((M, N), dtype),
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
                if row_guard or N_padded != N:
                    for i, j in T.Parallel(block_m, N_padded):
                        x_local[i, j] = T.if_then_else(
                            pid_m * block_m + i < M and j < N,
                            x[pid_m * block_m + i, j],
                            T.cast(0.0, dtype),
                        )
                    for i, j in T.Parallel(block_m, N_padded):
                        r_local[i, j] = T.if_then_else(
                            pid_m * block_m + i < M and j < N,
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
                    shift[i] = T.cast(
                        T.cast(
                            T.cast(x[row, 0], "float32") + T.cast(residual[row, 0], "float32"),
                            dtype,
                        ),
                        "float32",
                    )

                # Fused add in the storage dtype, as residual_out holds it, so the statistics
                # and the output see one row. It equals rounding the fp32 sum: fp32's 24 bits
                # are at least 2p + 2 for bf16 and fp16 (p = 8, 11).
                for i, j in T.Parallel(block_m, N_padded):
                    x_local[i, j] = x_local[i, j] + r_local[i, j]
                for i, j in T.Parallel(block_m, N_padded):
                    if ((not row_guard) or pid_m * block_m + i < M) and j < N:
                        residual_out[pid_m * block_m + i, j] = x_local[i, j]

                for i, j in T.Parallel(block_m, N_padded):
                    centered[i, j] = T.cast(x_local[i, j], "float32")
                row_reduce(centered, squares, shift, acc, acc_squares, centre, offset, rstd)

                for i, j in T.Parallel(block_m, N_padded):
                    if ((not row_guard) or pid_m * block_m + i < M) and j < N:
                        y[pid_m * block_m + i, j] = T.cast(
                            (centered[i, j] - offset[i]) * rstd[i] * T.cast(weight[j], "float32")
                            + T.cast(bias[j], "float32"),
                            dtype,
                        )

        return main

    return _func


class FusedAddLayerNormKernel(_LayerNormRowsKernel, FusedAddLayerNormFwdInterface):
    """Fused Add + LayerNorm forward with a masked tail in a register fragment.

    Returns ``y = LayerNorm(x + residual)`` and ``x + residual``. Serves the calls
    :class:`FusedAddLayerNormHeldKernel` refuses: rows that queue on every SM while a thread of
    that kernel would hold more than its registers.
    """

    _held = FusedAddLayerNormHeldKernel

    @property
    def default_config(self) -> dict:
        if self.N_padded != self.N:
            # Masked loads can scalarize. Spread the two inputs across at least
            # 256 threads and let the row planner widen the block for long rows.
            return select_row_config_by_width(self.N_padded, widths=(256, 512, 1024))
        return super().default_config

    @property
    def autotune_configs(self) -> list[dict]:
        return select_row_configs(
            self.N_padded,
            self.dtype,
            num_buffers=2,
            every_width_past_budget=self.N_padded != self.N,
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run fused add + LayerNorm over the trailing ``N`` elements.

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
        return [out.reshape(original_shape) for out in program(rows, residual, weight, bias)]

    def _compile(self, cfg: dict, m: int):
        """The program for *m* rows."""
        self.kernel = kernel = _fused_add_layer_norm_kernel(m, self.N, self.eps, self.dtype_str)
        return kernel(cfg["block_m"], cfg["threads"])


# Fused Add + RMSNorm kernel


def _rms_span(n: int) -> int:
    """Keep aligned rows unchanged. Give masked rows a whole four-warp tile when possible."""
    if n % ALIGNMENT == 0 or n < 4 * ALIGNMENT:
        return align_up(n, ALIGNMENT)
    # A single extra 256-element tile can otherwise reduce the block to one warp.
    span = align_up(n, 4 * ALIGNMENT)
    # Keep the old footprint near the shared-memory limit, even for FP32 sums.
    if span * torch.float32.itemsize >= min(BLOCK_SHARED_BYTES_OPT_IN.values()):
        return align_up(n, ALIGNMENT)
    return span


@target_cache(maxsize=32)
def _fused_add_rms_norm_kernel(M, N, eps, dtype, splits, vec, zero_centered, round_before_norm):
    """Return the factory for one CTA per ``(row, chunk)`` pair.

    A CTA reduces a whole row and writes one chunk of it. Nothing is written until the
    reduction has settled, so the two reads and the two writes reach memory as two runs
    rather than interleaved.

    Only the schedule rounds the width up. Masked reads contribute zero to the sum of
    squares, and both outputs keep the input width without staging padded tensors.

    With ``splits > 1`` the CTAs sharing a row each reduce the whole row, paying reads
    that L2 serves to put a single row on more than one SM in one launch.
    """
    N_padded = _rms_span(N)
    chunk = N_padded // splits
    sum_dtype = dtype if round_before_norm else "float32"

    @tilelang.jit(out_idx=[3, 4])
    def _func(threads):
        own = chunk // (threads * vec)  # accesses this CTA reduces and writes
        rest = (N_padded - chunk) // (threads * vec)  # accesses it only reduces
        warps = threads // WARP_LANES
        inv_n = 1.0 / N  # N, not N_padded: a padded column holds zero

        # When a row can start off a vector boundary, make adjacent lanes access
        # adjacent elements instead of issuing strided scalar loads and stores.
        aligned = N % vec == 0
        access = T.vectorized if aligned else T.unroll
        lane_step, item_step = (vec, 1) if aligned else (1, threads)

        @T.macro
        def load_pair(x, residual, row, col, a, b):
            for i in access(vec):
                a[i] = T.if_then_else(
                    col + i * item_step < N, x[row, col + i * item_step], T.cast(0, dtype)
                )
            for i in access(vec):
                b[i] = T.if_then_else(
                    col + i * item_step < N, residual[row, col + i * item_step], T.cast(0, dtype)
                )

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
            x: T.Tensor((M, N), dtype),
            residual: T.Tensor((M, N), dtype),
            weight: T.Tensor((N,), dtype),
            y: T.Tensor((M, N), dtype),
            residual_out: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(M * splits, threads=threads) as pid:
                row = pid // splits
                mine = (pid % splits) * chunk
                tx = T.get_thread_binding()
                a = T.alloc_local([vec], dtype)
                b = T.alloc_local([vec], dtype)
                s = T.alloc_local([vec], sum_dtype)
                summed = T.alloc_shared([chunk], sum_dtype)
                acc = T.alloc_local([1], "float32")
                warp_sums = T.alloc_shared([warps], "float32")
                rrms = T.alloc_shared([1], "float32")

                acc[0] = T.cast(0, "float32")
                for step in T.serial(own):
                    base = (step * threads + tx) * vec
                    col = mine + step * threads * vec + tx * lane_step
                    load_pair(x, residual, row, col, a, b)
                    for i in T.serial(vec):
                        # Both modes return the same residual: adding in the input dtype
                        # rounds to the same value as casting the float32 sum back to it.
                        s[i] = T.cast(a[i], sum_dtype) + T.cast(b[i], sum_dtype)
                        v = T.cast(s[i], "float32")
                        acc[0] += v * v
                    for i in T.vectorized(vec):
                        summed[base + i] = s[i]

                # The rest of the row, reduced but not written. Starting past this CTA's
                # own chunk keeps the CTAs sharing a row off the same lines at once.
                for step in T.serial(rest):
                    base = (mine + chunk + step * threads * vec + tx * lane_step) % N_padded
                    load_pair(x, residual, row, base, a, b)
                    for i in T.serial(vec):
                        s[i] = T.cast(a[i], sum_dtype) + T.cast(b[i], sum_dtype)
                        v = T.cast(s[i], "float32")
                        acc[0] += v * v

                block_rsqrt(tx, acc, warp_sums, rrms)

                scale = rrms[0]
                for step in T.serial(own):
                    base = (step * threads + tx) * vec
                    for i in T.vectorized(vec):
                        s[i] = summed[base + i]
                    col = mine + step * threads * vec + tx * lane_step
                    for i in access(vec):
                        b[i] = T.if_then_else(
                            col + i * item_step < N, weight[col + i * item_step], T.cast(0, dtype)
                        )
                    for i in T.serial(vec):
                        b[i] = T.cast(
                            T.cast(s[i], "float32")
                            * scale
                            * rms_scale(T.cast(b[i], "float32"), zero_centered),
                            dtype,
                        )
                    for i in access(vec):
                        if col + i * item_step < N:
                            residual_out[row, col + i * item_step] = T.cast(s[i], dtype)
                    for i in access(vec):
                        if col + i * item_step < N:
                            y[row, col + i * item_step] = b[i]

        return main

    return _func


class FusedAddRMSNormKernel(Kernel, FusedAddRMSNormFwdInterface):
    """Fused Add + RMSNorm forward kernel.

    Computes ``y = RMSNorm(x + residual)`` and returns both ``y`` and ``x + residual``,
    in the four passes over the row that two inputs and two outputs require.

    One CTA reduces a row and writes one chunk of it, parking that
    chunk in shared memory while the reduction settles.
    """

    supported_archs: list[int] = [80, 86, 89, 90]
    _vec = VECTOR_ACCESS_BYTES // 2  # Eight 16-bit elements per access.

    @classmethod
    def refusal(cls, call: RMSNormCall) -> str | None:
        padded = _rms_span(call.n)
        threads, splits = cls._row_schedule(padded, single_row=call.rows == 1)
        sum_bytes = call.dtype.itemsize if call.round_before_norm else torch.float32.itemsize
        # One shared sum per owned element, one float per warp and one for the inverse RMS.
        need = padded // splits * sum_bytes + (threads // WARP_LANES + 1) * 4
        if need > call.smem_budget:
            return (
                f"the residual chunk and reduction need {need} bytes of shared memory, "
                f"past the {call.smem_budget} available"
            )
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: RMSNormCall) -> Entry:
        identity = (call.n, call.eps, call.dtype, call.zero_centered, call.round_before_norm)
        return identity, lambda: cls(
            call.n,
            call.eps,
            call.dtype,
            zero_centered=call.zero_centered,
            round_before_norm=call.round_before_norm,
        )

    @classmethod
    def _row_schedule(cls, padded: int, *, single_row: bool = False) -> tuple[int, int]:
        """Block width and CTAs per row, shared by the budget check and launch."""
        # A row at most 4096 wide takes the narrow block: while the shared park is small a
        # narrow block keeps more CTAs resident on an SM, and past this width the park caps
        # residency whatever the block is.
        target = 128 if padded <= 4096 else 512
        vectors = padded // cls._vec
        if single_row:
            # A single row would leave the rest of the device idle. Size each CTA for
            # four accesses over the whole row it reduces, including the other chunks.
            target = vectors // 4
        threads = MAX_BLOCK_THREADS
        # ALIGNMENT is a multiple of WARP_LANES * cls._vec, so one warp always fits.
        while threads > WARP_LANES and (threads > target or vectors % threads):
            threads //= 2
        if not single_row:
            return threads, 1
        accesses = vectors // threads
        # Most CTAs a single row is cut across. A power of two, so halving reaches every
        # candidate the row may admit.
        splits = 4
        while splits > 1 and accesses % splits:
            splits //= 2
        return threads, splits

    def __init__(
        self,
        N: int,
        eps: float,
        dtype: torch.dtype,
        *,
        zero_centered: bool = False,
        round_before_norm: bool = True,
    ):
        super().__init__()
        self.N = N
        self.eps = eps
        self.dtype = dtype
        self.zero_centered = zero_centered
        self.round_before_norm = round_before_norm
        self.N_padded = _rms_span(N)
        self.init_config()

    @property
    def default_config(self) -> dict:
        threads, _ = self._row_schedule(self.N_padded)
        return {"threads": threads}

    @property
    def autotune_configs(self) -> list[dict]:
        """The one width :meth:`_row_schedule` gives, so a tuned build equals an untuned one.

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

        Raises:
            ValueError: An input is not on a CUDA device.
        """
        self._require_devices(x=x, residual=residual, weight=weight)

        original_shape = x.shape
        rows = x.reshape(-1, self.N)
        residual = residual.reshape(-1, self.N)
        weight = weight.reshape(self.N)
        program = self.program(self._compile, rows.shape[0])
        return [out.reshape(original_shape) for out in program(rows, residual, weight)]

    def _compile(self, cfg: dict, m: int):
        """The program for *m* rows."""
        # A single row puts several CTAs on it, which wants a different width from the
        # row-per-CTA case and so does not read the configured one.
        if m == 1:
            threads, splits = self._row_schedule(self.N_padded, single_row=True)
        else:
            threads, splits = cfg["threads"], 1

        self.kernel = kernel = _fused_add_rms_norm_kernel(
            m,
            self.N,
            self.eps,
            self.dtype_str,
            splits,
            self._vec,
            self.zero_centered,
            self.round_before_norm,
        )
        return kernel(threads)
