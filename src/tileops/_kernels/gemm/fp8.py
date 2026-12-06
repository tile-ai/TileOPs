"""FP8 GEMM with per-tensor or block128 scales: the warp-specialized SM90 kernel and its
split-K form, and the SM89 fallback."""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import QUANT_SCALE_BLOCK, WARPGROUP_THREADS, WGMMA_ROWS
from tileops._kernels.gemm.call_spec import GEMMFP8Call, GEMMFP8FwdInterface
from tileops._kernels.gemm.common import (
    CONSUMER_BAR_WG0,
    CONSUMER_BAR_WG1,
    GEMMOutputMixin,
    native_acc_layout,
    splitk_reduce_kernel,
    tma_misalignment,
)
from tileops._kernels.gemm.heuristics import fp8_ws_config
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.tiling import grouped_tile_id

__all__ = ["GEMMFP8BlockScaleKernel", "GEMMFP8TensorScaleKernel"]


class _GEMMFP8Kernel(GEMMOutputMixin, Kernel, GEMMFP8FwdInterface):
    """Shared body of the two FP8 GEMM kernels; ``BLOCK_SCALED`` picks the scale grid.

    Takes :func:`_gemm_fp8_ws_kernel`, or :func:`_gemm_fp8_kernel` on a call
    :meth:`_ws_refusal` rejects.
    """

    supported_archs: list[int] = [89, 90]

    # Whether this kernel reads block128 scale grids rather than per-tensor scalars.
    BLOCK_SCALED = False

    @staticmethod
    def _ws_refusal(m: int, n: int, k: int, dtype: torch.dtype, arch: int) -> str | None:
        """Why the warp-specialized variant cannot serve this call, or ``None``.

        It loads through TMA, and its epilogue releases a ring slot the mainloop
        named, so it needs at least one K-tile. The fallback carries neither.
        """
        if arch != 90:
            return f"TMA and WGMMA are SM90 instructions, the device is sm{arch}"
        if k == 0:
            return "the warp-specialized mainloop has no K-tile to run at k=0"
        return tma_misalignment(m, n, k, dtype, trans_a=False, trans_b=True)

    @classmethod
    def entry_for(cls, call: GEMMFP8Call) -> Entry:
        index = call.device_index
        identity = (
            call.m,
            call.n,
            call.k,
            call.dtype,
            call.scale_a_shape,
            call.scale_b_shape,
            call.out_dtype,
            index,
        )
        return identity, lambda: cls(
            call.m,
            call.n,
            call.k,
            call.dtype,
            call.out_dtype,
            device_index=index,
            b_scale_rows=QUANT_SCALE_BLOCK if cls.block_scale_grid(call) == "1d2d" else 1,
        )

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        out_dtype: torch.dtype,
        device_index: int | None = None,
        b_scale_rows: int = 1,
    ) -> None:
        super().__init__(device_index=device_index)
        self.b_scale_rows = b_scale_rows
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.out_dtype = out_dtype
        self.sm_count = self.build_target.sm_count
        self.ws_refusal = self._ws_refusal(m, n, k, dtype, self.build_target.arch)
        self.init_config()

    def _split_k_launcher(self, has_bias: bool, split_k: int, tile_config: dict) -> Callable:
        """The launch that runs the sliced mainloop and reduces its fp32 workspace into
        the output."""
        mainloop, reduce = _fp8_ws_splitk_pair(
            self.m,
            self.n,
            self.k,
            self.dtype_str,
            self.out_dtype_str,
            self.BLOCK_SCALED,
            has_bias,
            split_k,
            tile_config["block_n"],
            tile_config["num_stages"],
            tile_config["group_size_m"],
            self.b_scale_rows,
        )
        mainloop, reduce = CompiledProgram(mainloop), CompiledProgram(reduce)
        m, n, out_dtype = self.m, self.n, self.out_dtype

        def split(a, b, scale_a, scale_b, bias):
            slices = torch.empty((split_k, m, n), dtype=torch.float32, device=a.device)
            c = torch.empty((m, n), dtype=out_dtype, device=a.device)
            mainloop(a, b, scale_a, scale_b, self._bias_operand(bias, a), slices)
            reduce(slices, c)
            return c

        return split

    @property
    def default_config(self) -> dict:
        if self.ws_refusal is None:
            return fp8_ws_config(self.m, self.n, self.k, self.sm_count, self.BLOCK_SCALED)
        return {
            "block_m": 128,
            "block_n": 128,
            "block_k": 128,
            "num_stages": 3,
            "threads": 256,
        }

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.program(self._launcher, bias is not None)(a, b, scale_a, scale_b, bias)

    def _launcher(self, cfg: dict, has_bias: bool) -> Callable:
        """What one launch under *cfg* runs on ``(a, b, scale_a, scale_b, bias)``, with or
        without a bias epilogue as *has_bias* says."""
        if self.ws_refusal is None:
            tile_config = {key: value for key, value in cfg.items() if key != "split_k"}
            split_k = cfg.get("split_k", 1)
            if split_k > 1:
                return self._split_k_launcher(has_bias, split_k, tile_config)
            builder = _gemm_fp8_ws_kernel(
                self.m,
                self.n,
                self.k,
                self.dtype_str,
                self.out_dtype_str,
                self.BLOCK_SCALED,
                has_bias=has_bias,
                sm_count=self.sm_count,
                b_scale_rows=self.b_scale_rows,
            )
            ws = CompiledProgram(builder(**tile_config))
            return lambda a, b, scale_a, scale_b, bias: ws(
                a, b, scale_a, scale_b, self._bias_operand(bias, a)
            )
        compiled = CompiledProgram(
            _gemm_fp8_kernel(
                self.m,
                self.n,
                self.k,
                self.dtype_str,
                self.out_dtype_str,
                self.BLOCK_SCALED,
                has_bias=has_bias,
                b_scale_rows=self.b_scale_rows,
            )(**cfg)
        )
        if has_bias:
            return compiled
        return lambda a, b, scale_a, scale_b, bias: compiled(a, b, scale_a, scale_b)


class GEMMFP8TensorScaleKernel(_GEMMFP8Kernel):
    """FP8 NT GEMM for per-tensor scales; the two scalars land in the epilogue."""

    BLOCK_SCALED = False

    @classmethod
    def refusal(cls, call: GEMMFP8Call) -> "str | None":
        if call.scale_a_shape != (1, 1) or call.scale_b_shape != (1, 1):
            return "requires one scale per tensor"
        return super().refusal(call)


class GEMMFP8BlockScaleKernel(_GEMMFP8Kernel):
    """FP8 NT GEMM for block128 scale grids; each K-step's partial is scaled and folded in.

    Serves ``scale_b`` per row and per 128x128 block alike, on every shape, bias and
    output dtype the op admits, so it runs wherever no specialised block kernel does.
    """

    BLOCK_SCALED = True
    general = True

    @classmethod
    def refusal(cls, call: GEMMFP8Call) -> "str | None":
        if cls.block_scale_grid(call) is None:
            return (
                f"scales of shape {call.scale_a_shape} and {call.scale_b_shape} form no "
                f"block128 grid"
            )
        return super().refusal(call)


def _fp8_scale_shapes(
    m: int, n: int, k: int, block_scaled: bool, b_scale_rows: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """The shapes of ``scale_a`` and ``scale_b``: block128 grids, or one scalar each."""
    if not block_scaled:
        return (1, 1), (1, 1)
    scale_k = -(-k // QUANT_SCALE_BLOCK)
    return (m, scale_k), (-(-n // b_scale_rows), scale_k)


@target_cache(maxsize=32)
def _fp8_ws_splitk_pair(
    m: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    block_scaled: bool,
    has_bias: bool,
    split_k: int,
    block_n: int,
    num_stages: int,
    group_size_m: int,
    b_scale_rows: int = 1,
) -> tuple[Callable, Callable]:
    """The compiled (mainloop, reduce) pair for one split-K configuration.

    Resolved together so the host is not building the second launch while the
    first is already draining.
    """
    mainloop = _gemm_fp8_ws_splitk_kernel(
        m,
        n,
        k,
        dtype,
        out_dtype,
        block_scaled,
        has_bias,
        split_k=split_k,
        b_scale_rows=b_scale_rows,
    )(block_n, num_stages, group_size_m)
    return mainloop, splitk_reduce_kernel(split_k, m, n, out_dtype)()


@target_cache(maxsize=32)
def _gemm_fp8_kernel(
    m: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    block_scaled: bool,
    has_bias: bool = False,
    b_scale_rows: int = 1,
) -> Callable:
    """FP8 NT GEMM without TMA or warp specialization, for calls the warp-specialized
    kernel refuses; fp32 accumulation per K tile.

    Returns:
        JIT factory taking ``(block_m, block_n, block_k, num_stages, threads)``."""
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _gemm_fp8_func(
        block_m: int = 128,
        block_n: int = 128,
        block_k: int = 128,
        num_stages: int = 3,
        threads: int = 256,
    ) -> Callable:
        if block_scaled and QUANT_SCALE_BLOCK % block_k:
            raise ValueError(f"block_k must divide {QUANT_SCALE_BLOCK} for block128 scaling")
        scale_a_shape, scale_b_shape = _fp8_scale_shapes(m, n, k, block_scaled, b_scale_rows)

        def _epilogue(acc, scale_a, scale_b, bias, col):
            """One output: the per-tensor scales applied, then the bias added."""
            value = acc if block_scaled else acc * scale_a[0, 0] * scale_b[0, 0]
            return value + bias[col] if has_bias else value

        @T.macro
        def _gemm_fp8_body(a, b, scale_a, scale_b, bias, c):
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_shared = T.alloc_shared((block_m, block_k), dtype)
                b_shared = T.alloc_shared((block_n, block_k), dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                partial = T.alloc_fragment((block_m, block_n), accum_dtype)
                if block_scaled:
                    # Reuse each row/column scale across the complete output tile instead
                    # of reloading it for every scaled partial element.
                    scale_a_local = T.alloc_fragment((block_m,), accum_dtype)
                    scale_b_local = T.alloc_fragment((block_n,), accum_dtype)

                T.annotate_layout(
                    {
                        a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                        b_shared: tilelang.layout.make_swizzled_layout(b_shared),
                    }
                )

                m_start = by * block_m
                n_start = bx * block_n
                T.clear(c_local)

                for kk in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):
                    k_start = kk * block_k
                    for i, j in T.Parallel(block_m, block_k):
                        a_shared[i, j] = T.if_then_else(
                            (m_start + i < m) & (k_start + j < k),
                            a[m_start + i, k_start + j],
                            T.cast(0, dtype),
                        )
                    for i, j in T.Parallel(block_n, block_k):
                        b_shared[i, j] = T.if_then_else(
                            (n_start + i < n) & (k_start + j < k),
                            b[n_start + i, k_start + j],
                            T.cast(0, dtype),
                        )
                    if block_scaled:
                        scale_idx = kk * block_k // QUANT_SCALE_BLOCK
                        for i in T.Parallel(block_m):
                            scale_a_local[i] = T.if_then_else(
                                m_start + i < m,
                                scale_a[m_start + i, scale_idx],
                                0.0,
                            )
                        for j in T.Parallel(block_n):
                            scale_b_local[j] = T.if_then_else(
                                n_start + j < n,
                                scale_b[(n_start + j) // b_scale_rows, scale_idx],
                                0.0,
                            )
                    T.clear(partial)
                    T.gemm(
                        a_shared,
                        b_shared,
                        partial,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if block_scaled:
                        for i, j in T.Parallel(block_m, block_n):
                            if m_start + i < m and n_start + j < n:
                                c_local[i, j] += partial[i, j] * scale_a_local[i] * scale_b_local[j]
                    else:
                        for i, j in T.Parallel(block_m, block_n):
                            c_local[i, j] += partial[i, j]

                for i, j in T.Parallel(block_m, block_n):
                    if m_start + i < m and n_start + j < n:
                        c[m_start + i, n_start + j] = _epilogue(
                            c_local[i, j], scale_a, scale_b, bias, n_start + j
                        )

        # Only the program returned is parsed: the other would read the bias it lacks.
        if has_bias:

            @T.prim_func
            def _gemm_fp8_bias_main(
                a: T.Tensor((m, k), dtype),  # type: ignore
                b: T.Tensor((n, k), dtype),  # type: ignore
                scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
                scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
                bias: T.Tensor((n,), out_dtype),  # type: ignore
                c: T.Tensor((m, n), out_dtype),  # type: ignore
            ) -> None:
                _gemm_fp8_body(a, b, scale_a, scale_b, bias, c)

            return _gemm_fp8_bias_main

        @T.prim_func
        def _gemm_fp8_main(
            a: T.Tensor((m, k), dtype),  # type: ignore
            b: T.Tensor((n, k), dtype),  # type: ignore
            scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
            scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
            c: T.Tensor((m, n), out_dtype),  # type: ignore
        ) -> None:
            _gemm_fp8_body(a, b, scale_a, scale_b, None, c)

        return _gemm_fp8_main

    return _gemm_fp8_func


@T.macro
def _fp8_ws_stage(
    a,
    b,
    scale_a,
    scale_b,
    a_top,
    a_bot,
    b_smem,
    sa_stage,
    sb_stage,
    ab_full,
    slot,
    kb,
    m_start,
    n_start,
    *,
    m: int,
    n: int,
    block_n: int,
    block_scaled: bool,
    b_scale_rows: int,
    block_m: int,
):
    """One K-step of the producer: the step's A boxes, its B box and its two scale vectors.

    ``block_m`` is one or two consumers' 64 rows; ``a_bot`` is loaded only for the second.
    ``b_scale_rows`` is how many rows of ``b`` one ``scale_b`` row covers: 1 for a
    per-row grid, 128 for a per-128x128-block grid.
    """
    ks = kb * QUANT_SCALE_BLOCK
    T.tma_copy(
        a[m_start : m_start + WGMMA_ROWS, ks : ks + QUANT_SCALE_BLOCK],
        a_top[slot, :, :],
        barrier=ab_full[slot],
    )
    if block_m > WGMMA_ROWS:
        T.tma_copy(
            a[m_start + WGMMA_ROWS : m_start + block_m, ks : ks + QUANT_SCALE_BLOCK],
            a_bot[slot, :, :],
            barrier=ab_full[slot],
        )
    T.tma_copy(
        b[n_start : n_start + block_n, ks : ks + QUANT_SCALE_BLOCK],
        b_smem[slot, :, :],
        barrier=ab_full[slot],
    )
    if block_scaled:
        for i in T.Parallel(block_m):
            sa_stage[slot, i] = scale_a[T.min(m_start + i, m - 1), kb]
        for j in T.Parallel(block_n):
            sb_stage[slot, j] = scale_b[T.min(n_start + j, n - 1) // b_scale_rows, kb]
        T.fence_proxy_async()
    T.barrier_arrive(ab_full[slot])


@T.macro
def _fp8_ws_scaled_step(
    a_smem,
    b_smem,
    sa_stage,
    sb_stage,
    ab_full,
    ab_empty,
    acc,
    part,
    sa_f,
    sb_f,
    slot,
    phase,
    *,
    row_base: int,
    block_n: int,
):
    """One K-step of a block128 consumer: WGMMA into a fresh accumulator, then add it
    scaled into *acc*. ``row_base`` is this consumer's offset into the staged ``A`` row
    scales."""
    T.barrier_wait(ab_full[slot], phase)
    T.wgmma_gemm(
        a_smem[slot, :, :],
        b_smem[slot, :, :],
        part,
        transpose_B=True,
        policy=T.GemmWarpPolicy.FullRow,
        clear_accum=True,
    )
    T.copy(sa_stage[slot, row_base : row_base + WGMMA_ROWS], sa_f)
    T.copy(sb_stage[slot, :], sb_f)
    T.wait_wgmma(0)
    for i, j in T.Parallel(WGMMA_ROWS, block_n):
        acc[i, j] += part[i, j] * sa_f[i] * sb_f[j]
    T.barrier_arrive(ab_empty[slot])


@T.macro
def _fp8_ws_plain_step(
    a_smem, b_smem, ab_full, ab_empty, acc, prev, slot, phase, ki, *, native_n: int = 0
):
    """One K-step of a per-tensor consumer: WGMMA accumulates, the previous slot is released.

    The release trails by one step because step ``ki``'s WGMMA still reads slot
    ``ki``; ``prev`` carries the slot the next release belongs to. A nonzero
    ``native_n`` issues the step as ``native_n``-wide WGMMAs through
    ``dense_wgmma_helper.h``.
    """
    T.barrier_wait(ab_full[slot], phase)
    if native_n:
        T.call_extern(
            "handle",
            "tileops::dense_wgmma_8bit_64xN<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, "
            f"{native_n}, 1>",
            acc.data,
            T.address_of(a_smem[slot, 0, 0]),
            T.address_of(b_smem[slot, 0, 0]),
            0,
            ki > 0,
        )
    else:
        T.wgmma_gemm(
            a_smem[slot, :, :],
            b_smem[slot, :, :],
            acc,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=(ki == 0),
        )
    if ki > 0:
        T.wait_wgmma(1)
        T.barrier_arrive(ab_empty[prev[0]])
    prev[0] = slot


@T.macro
def _fp8_ws_plain_drain(ab_empty, acc, prev, scale_a, scale_b, *, num_regs: int, block_n: int):
    """Close a per-tensor consumer's mainloop and apply the two scalars."""
    T.wait_wgmma(0)
    T.barrier_arrive(ab_empty[prev[0]])
    T.warpgroup_fence_operand(acc, num_regs=num_regs)
    for i, j in T.Parallel(WGMMA_ROWS, block_n):
        acc[i, j] *= scale_a[0, 0] * scale_b[0, 0]


@target_cache(maxsize=32)
def _gemm_fp8_ws_kernel(
    m: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    block_scaled: bool,
    has_bias: bool,
    *,
    sm_count: int,
    b_scale_rows: int = 1,
) -> Callable:
    """Persistent FP8 NT GEMM with split-A/shared-B consumer warpgroups.

    Block128 scales apply per K tile; per-tensor scales apply in the epilogue.
    ``sm_count`` is part of the build cache key.

    Returns:
        JIT factory taking ``(block_n, num_stages, group_size_m)``."""
    accum_dtype = "float"
    # One consumer warpgroup's rows; the K tile is the block128 scale grid's.
    half_m, block_k = WGMMA_ROWS, QUANT_SCALE_BLOCK
    scale_a_shape, scale_b_shape = _fp8_scale_shapes(m, n, k, block_scaled, b_scale_rows)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "-DENABLE_FP8",
            *csrc_include("dense_wgmma_helper.h"),
        ],
    )
    def _gemm_fp8_ws_func(
        block_n: int = 128,
        num_stages: int = 4,
        group_size_m: int = 8,
        block_m: int = 2 * half_m,
    ) -> Callable:
        if block_m not in (half_m, 2 * half_m):
            raise ValueError(f"block_m must be {half_m} or {2 * half_m}, got {block_m}")

        # One consumer warpgroup per 64 rows of the tile, beside the producer warpgroup.
        consumers = block_m // half_m
        # These widths issue the tile's own width through ``dense_wgmma_helper.h``, under
        # per-tensor scales, whose accumulator nothing else reads inside the mainloop.
        native_widths = (176,)
        native_n = block_n if not block_scaled and block_n in native_widths else 0

        def consumer_acc_layout(buf, first_thread: int):
            """The accumulator layout of one consumer's 64 x ``block_n`` WGMMA."""
            return native_acc_layout(
                buf, half_m, block_n, block_k, T.float8_e4m3fn, T.float32, first_thread
            )

        nr = (half_m * block_n) // WARPGROUP_THREADS
        num_pid_m = -(-m // block_m)
        num_pid_n = -(-n // block_n)
        total_tiles = num_pid_m * num_pid_n
        grid = min(sm_count, total_tiles)
        max_waves = -(-total_tiles // grid) + 1
        k_iters = -(-k // block_k)
        bias_shape = (n,) if has_bias else (1,)
        stage_rows = num_stages if block_scaled else 1
        stage_store = m > half_m
        store_rows = half_m if stage_store else 1

        @T.macro
        def consumer(
            wg,
            a_smem,
            acc,
            part,
            sa,
            sb,
            out,
            c_smem,
            prev,
            gi: T.Ref,
            c,
            bias,
            scale_a,
            scale_b,
            b_smem,
            sa_stage,
            sb_stage,
            ab_full,
            ab_empty,
            mt,
            nt,
            pid,
        ):
            """Consumer warpgroup *wg*: the ``half_m`` rows from ``wg * half_m`` of each tile."""
            T.inc_max_nreg(232)
            for w in T.serial(max_waves):
                flat_id = T.int32(grid) * w + pid
                if flat_id < total_tiles:
                    grouped_tile_id(
                        flat_id,
                        mt,
                        nt,
                        group_size_m=group_size_m,
                        num_pid_m=num_pid_m,
                        num_pid_n=num_pid_n,
                    )
                    m_start = mt[0] * block_m + half_m if wg else mt[0] * block_m
                    n_start = nt[0] * block_n
                    # The second consumer of a tile ending inside the first's rows holds none.
                    rows = (
                        T.max(T.int32(0), T.min(T.int32(half_m), T.int32(m) - m_start))
                        if wg
                        else T.min(T.int32(half_m), T.int32(m) - m_start)
                    )
                    cols = T.min(T.int32(block_n), T.int32(n) - n_start)
                    if block_scaled:
                        T.clear(acc)
                        for _ki in T.Pipelined(k_iters, num_stages=0):
                            slot = gi % num_stages
                            _fp8_ws_scaled_step(
                                a_smem,
                                b_smem,
                                sa_stage,
                                sb_stage,
                                ab_full,
                                ab_empty,
                                acc,
                                part,
                                sa,
                                sb,
                                slot,
                                (gi // num_stages) & 1,
                                row_base=wg * half_m,
                                block_n=block_n,
                            )
                            gi = gi + 1
                    else:
                        for ki in T.Pipelined(k_iters, num_stages=0):
                            slot = gi % num_stages
                            _fp8_ws_plain_step(
                                a_smem,
                                b_smem,
                                ab_full,
                                ab_empty,
                                acc,
                                prev,
                                slot,
                                (gi // num_stages) & 1,
                                ki,
                                native_n=native_n,
                            )
                            gi = gi + 1
                        _fp8_ws_plain_drain(
                            ab_empty,
                            acc,
                            prev,
                            scale_a,
                            scale_b,
                            num_regs=nr,
                            block_n=block_n,
                        )
                    # Cast this consumer's rows and store them: one TMA box when full,
                    # elements otherwise. Without stage_store no row tile is full.
                    bar = CONSUMER_BAR_WG1 if wg else CONSUMER_BAR_WG0
                    if has_bias:
                        for i, j in T.Parallel(half_m, block_n):
                            out[i, j] = T.cast(
                                acc[i, j] + T.cast(bias[T.min(n_start + j, n - 1)], accum_dtype),
                                out_dtype,
                            )
                    else:
                        T.copy(acc, out)
                    if not stage_store:
                        if rows > T.int32(0):
                            for i, j in T.Parallel(half_m, block_n):
                                if i < rows and j < cols:
                                    c[m_start + i, n_start + j] = out[i, j]
                    elif rows == T.int32(half_m) and cols == T.int32(block_n):
                        T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                        if native_n:
                            # FIXME(staged-rollout): the native-width store skips stmatrix.
                            #
                            # Broken invariant: T.copy of a fragment to shared memory lowers
                            #   correctly inside a warp-role branch.
                            # Why: TileLang's stmatrix lowering subtracts the branch's first
                            #      thread from a layout already absolute in threads.
                            # Cleanup: return to T.copy once TileLang offsets the thread once.
                            for i, j in T.Parallel(half_m, block_n):
                                c_smem[i, j] = out[i, j]
                        else:
                            T.copy(out, c_smem)
                        T.fence_proxy_async()
                        T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                        T.copy(c_smem, c[m_start, n_start])
                    elif rows > T.int32(0):
                        for i, j in T.Parallel(half_m, block_n):
                            if i < rows and j < cols:
                                c[m_start + i, n_start + j] = out[i, j]

        @T.prim_func
        def _gemm_fp8_ws_main(
            a: T.Tensor((m, k), dtype),  # type: ignore
            b: T.Tensor((n, k), dtype),  # type: ignore
            scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
            scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
            bias: T.Tensor(bias_shape, out_dtype),  # type: ignore
            c: T.Tensor((m, n), out_dtype),  # type: ignore
        ) -> None:
            with T.Kernel(grid, threads=WARPGROUP_THREADS * (1 + consumers)) as (pid,):
                a_top = T.alloc_shared((num_stages, half_m, block_k), dtype)
                if consumers == 2:
                    a_bot = T.alloc_shared((num_stages, half_m, block_k), dtype)
                else:
                    # Nothing loads or reads a second consumer's rows when there is none.
                    a_bot = a_top
                b_smem = T.alloc_shared((num_stages, block_n, block_k), dtype)
                c_smem_0 = T.alloc_shared((store_rows, block_n), out_dtype)
                c_smem_1 = (
                    T.alloc_shared((store_rows, block_n), out_dtype) if consumers == 2 else c_smem_0
                )
                sa_stage = T.alloc_shared((stage_rows, block_m), accum_dtype)
                sb_stage = T.alloc_shared((stage_rows, block_n), accum_dtype)
                acc_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                acc_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                part_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                part_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                out_0 = T.alloc_fragment((half_m, block_n), out_dtype)
                out_1 = T.alloc_fragment((half_m, block_n), out_dtype)
                sa_0 = T.alloc_fragment((half_m,), accum_dtype)
                sa_1 = T.alloc_fragment((half_m,), accum_dtype)
                sb_0 = T.alloc_fragment((block_n,), accum_dtype)
                sb_1 = T.alloc_fragment((block_n,), accum_dtype)

                layouts = {
                    a_top: tilelang.layout.make_swizzled_layout(a_top),
                    a_bot: tilelang.layout.make_swizzled_layout(a_bot),
                    b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                }
                if stage_store:
                    layouts[c_smem_0] = tilelang.layout.make_swizzled_layout(c_smem_0)
                    layouts[c_smem_1] = tilelang.layout.make_swizzled_layout(c_smem_1)
                if native_n:
                    # No T.wgmma_gemm infers these; the producer warpgroup holds threads
                    # 0..127, then one consumer warpgroup each.
                    layouts[acc_0] = consumer_acc_layout(acc_0, WARPGROUP_THREADS)
                    layouts[out_0] = consumer_acc_layout(out_0, WARPGROUP_THREADS)
                    layouts[acc_1] = consumer_acc_layout(acc_1, 2 * WARPGROUP_THREADS)
                    layouts[out_1] = consumer_acc_layout(out_1, 2 * WARPGROUP_THREADS)
                T.annotate_layout(layouts)

                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([WARPGROUP_THREADS * consumers] * num_stages)

                gi_prod = T.alloc_var("int32", init=0)
                gi_cons_0 = T.alloc_var("int32", init=0)
                gi_cons_1 = T.alloc_var("int32", init=0)
                ps0 = T.alloc_local((1,), "int32")
                ps1 = T.alloc_local((1,), "int32")
                mt = T.alloc_local((1,), "int32")
                nt = T.alloc_local((1,), "int32")

                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for w in T.serial(max_waves):
                        flat_id = T.int32(grid) * w + pid
                        if flat_id < total_tiles:
                            grouped_tile_id(
                                flat_id,
                                mt,
                                nt,
                                group_size_m=group_size_m,
                                num_pid_m=num_pid_m,
                                num_pid_n=num_pid_n,
                            )
                            m_start = mt[0] * block_m
                            n_start = nt[0] * block_n
                            for ki in T.Pipelined(k_iters, num_stages=0):
                                slot = gi_prod % num_stages
                                T.barrier_wait(ab_empty[slot], ((gi_prod // num_stages) & 1) ^ 1)
                                _fp8_ws_stage(
                                    a,
                                    b,
                                    scale_a,
                                    scale_b,
                                    a_top,
                                    a_bot,
                                    b_smem,
                                    sa_stage,
                                    sb_stage,
                                    ab_full,
                                    slot,
                                    ki,
                                    m_start,
                                    n_start,
                                    m=m,
                                    n=n,
                                    block_n=block_n,
                                    block_scaled=block_scaled,
                                    b_scale_rows=b_scale_rows,
                                    block_m=block_m,
                                )
                                gi_prod = gi_prod + 1

                elif tx < 2 * WARPGROUP_THREADS:
                    consumer(
                        0,
                        a_top,
                        acc_0,
                        part_0,
                        sa_0,
                        sb_0,
                        out_0,
                        c_smem_0,
                        ps0,
                        gi_cons_0,
                        c,
                        bias,
                        scale_a,
                        scale_b,
                        b_smem,
                        sa_stage,
                        sb_stage,
                        ab_full,
                        ab_empty,
                        mt,
                        nt,
                        pid,
                    )
                elif consumers == 2:
                    consumer(
                        1,
                        a_bot,
                        acc_1,
                        part_1,
                        sa_1,
                        sb_1,
                        out_1,
                        c_smem_1,
                        ps1,
                        gi_cons_1,
                        c,
                        bias,
                        scale_a,
                        scale_b,
                        b_smem,
                        sa_stage,
                        sb_stage,
                        ab_full,
                        ab_empty,
                        mt,
                        nt,
                        pid,
                    )

        return _gemm_fp8_ws_main

    return _gemm_fp8_ws_func


@target_cache(maxsize=32)
def _gemm_fp8_ws_splitk_kernel(
    m: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    block_scaled: bool,
    has_bias: bool,
    *,
    split_k: int,
    b_scale_rows: int = 1,
) -> Callable:
    """Split-K FP8 NT GEMM writing fp32 ``slices[split_k, m, n]``.

    ``split_k`` must divide the block128 K-tile count. Only slice zero adds bias;
    ``splitk_reduce_kernel`` sums and casts the partials.

    Returns:
        JIT factory taking ``(block_n, num_stages, group_size_m)``."""
    accum_dtype = "float"
    half_m, block_k = WGMMA_ROWS, QUANT_SCALE_BLOCK
    block_m = 2 * half_m
    scale_a_shape, scale_b_shape = _fp8_scale_shapes(m, n, k, block_scaled, b_scale_rows)
    k_iters_total = -(-k // block_k)
    if k_iters_total % split_k:
        raise ValueError(
            f"split_k={split_k} must divide the K-tile count evenly "
            f"(k={k}, block_k={block_k} -> {k_iters_total} tiles)"
        )

    @tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS, "-DENABLE_FP8"],
    )
    def _gemm_fp8_ws_splitk_func(
        block_n: int = 64,
        num_stages: int = 5,
        group_size_m: int = 8,
    ) -> Callable:
        nr = (half_m * block_n) // WARPGROUP_THREADS
        num_pid_m = -(-m // block_m)
        num_pid_n = -(-n // block_n)
        total_tiles = num_pid_m * num_pid_n
        k_iters = k_iters_total // split_k
        stage_rows = num_stages if block_scaled else 1
        bias_shape = (n,) if has_bias else (1,)

        @T.macro
        def consumer(
            wg,
            a_smem,
            acc,
            part,
            sa,
            sb,
            prev,
            scale_a,
            scale_b,
            bias,
            slices,
            b_smem,
            sa_stage,
            sb_stage,
            ab_full,
            ab_empty,
            m_start,
            n_start,
            bz,
        ):
            """Consumer warpgroup *wg*: the ``half_m`` rows from ``wg * half_m`` of the tile."""
            T.inc_max_nreg(232)
            rows = (
                T.max(T.int32(0), T.min(T.int32(half_m), T.int32(m) - m_start - half_m))
                if wg
                else T.min(T.int32(half_m), T.int32(m) - m_start)
            )
            cols = T.min(T.int32(block_n), T.int32(n) - n_start)
            if block_scaled:
                T.clear(acc)
                for ki in T.Pipelined(k_iters, num_stages=0):
                    _fp8_ws_scaled_step(
                        a_smem,
                        b_smem,
                        sa_stage,
                        sb_stage,
                        ab_full,
                        ab_empty,
                        acc,
                        part,
                        sa,
                        sb,
                        ki % num_stages,
                        (ki // num_stages) & 1,
                        row_base=wg * half_m,
                        block_n=block_n,
                    )
            else:
                for ki in T.Pipelined(k_iters, num_stages=0):
                    _fp8_ws_plain_step(
                        a_smem,
                        b_smem,
                        ab_full,
                        ab_empty,
                        acc,
                        prev,
                        ki % num_stages,
                        (ki // num_stages) & 1,
                        ki,
                    )
                _fp8_ws_plain_drain(
                    ab_empty,
                    acc,
                    prev,
                    scale_a,
                    scale_b,
                    num_regs=nr,
                    block_n=block_n,
                )
            if has_bias and bz == 0:
                for i, j in T.Parallel(half_m, block_n):
                    acc[i, j] += T.cast(bias[T.min(n_start + j, n - 1)], accum_dtype)
            for i, j in T.Parallel(half_m, block_n):
                if i < rows and j < cols:
                    slices[bz, m_start + wg * half_m + i, n_start + j] = acc[i, j]

        @T.prim_func
        def _gemm_fp8_ws_splitk_main(
            a: T.Tensor((m, k), dtype),  # type: ignore
            b: T.Tensor((n, k), dtype),  # type: ignore
            scale_a: T.Tensor(scale_a_shape, "float32"),  # type: ignore
            scale_b: T.Tensor(scale_b_shape, "float32"),  # type: ignore
            bias: T.Tensor(bias_shape, out_dtype),  # type: ignore
            slices: T.Tensor((split_k, m, n), accum_dtype),  # type: ignore
        ) -> None:
            with T.Kernel(total_tiles, split_k, threads=3 * WARPGROUP_THREADS) as (pid, bz):
                a_top = T.alloc_shared((num_stages, half_m, block_k), dtype)
                a_bot = T.alloc_shared((num_stages, half_m, block_k), dtype)
                b_smem = T.alloc_shared((num_stages, block_n, block_k), dtype)
                sa_stage = T.alloc_shared((stage_rows, block_m), accum_dtype)
                sb_stage = T.alloc_shared((stage_rows, block_n), accum_dtype)
                acc_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                acc_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                part_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                part_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                sa_0 = T.alloc_fragment((half_m,), accum_dtype)
                sa_1 = T.alloc_fragment((half_m,), accum_dtype)
                sb_0 = T.alloc_fragment((block_n,), accum_dtype)
                sb_1 = T.alloc_fragment((block_n,), accum_dtype)

                T.annotate_layout(
                    {
                        a_top: tilelang.layout.make_swizzled_layout(a_top),
                        a_bot: tilelang.layout.make_swizzled_layout(a_bot),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                    }
                )

                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([2 * WARPGROUP_THREADS] * num_stages)

                ps0 = T.alloc_local((1,), "int32")
                ps1 = T.alloc_local((1,), "int32")
                mt = T.alloc_local((1,), "int32")
                nt = T.alloc_local((1,), "int32")

                grouped_tile_id(
                    pid,
                    mt,
                    nt,
                    group_size_m=group_size_m,
                    num_pid_m=num_pid_m,
                    num_pid_n=num_pid_n,
                )
                m_start = mt[0] * block_m
                n_start = nt[0] * block_n
                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for ki in T.Pipelined(k_iters, num_stages=0):
                        slot = ki % num_stages
                        T.barrier_wait(ab_empty[slot], ((ki // num_stages) & 1) ^ 1)
                        _fp8_ws_stage(
                            a,
                            b,
                            scale_a,
                            scale_b,
                            a_top,
                            a_bot,
                            b_smem,
                            sa_stage,
                            sb_stage,
                            ab_full,
                            slot,
                            bz * k_iters + ki,
                            m_start,
                            n_start,
                            m=m,
                            n=n,
                            block_n=block_n,
                            block_scaled=block_scaled,
                            b_scale_rows=b_scale_rows,
                            block_m=block_m,
                        )

                elif tx < 2 * WARPGROUP_THREADS:
                    consumer(
                        0,
                        a_top,
                        acc_0,
                        part_0,
                        sa_0,
                        sb_0,
                        ps0,
                        scale_a,
                        scale_b,
                        bias,
                        slices,
                        b_smem,
                        sa_stage,
                        sb_stage,
                        ab_full,
                        ab_empty,
                        m_start,
                        n_start,
                        bz,
                    )
                else:
                    consumer(
                        1,
                        a_bot,
                        acc_1,
                        part_1,
                        sa_1,
                        sb_1,
                        ps1,
                        scale_a,
                        scale_b,
                        bias,
                        slices,
                        b_smem,
                        sa_stage,
                        sb_stage,
                        ab_full,
                        ab_empty,
                        m_start,
                        n_start,
                        bz,
                    )

        return _gemm_fp8_ws_splitk_main

    return _gemm_fp8_ws_splitk_func
