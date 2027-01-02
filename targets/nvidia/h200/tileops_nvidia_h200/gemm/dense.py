import functools
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, BuildTarget, target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops.contracts.gemm import (
    GEMMCall,
    GEMMFwdInterface,
)
from tileops.trace import is_traced, trace
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.constants import (
    MAX_BLOCK_THREADS,
    WARP_LANES,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops_nvidia_h200.gemm.common import (
    CONSUMER_BAR_WG0,
    CONSUMER_BAR_WG1,
    GEMMOutputMixin,
    RuntimeGrid,
    fast_divisor,
    hold_bounds,
    narrow_grid,
    native_acc_layout,
    persistent_main,
    prim_main,
    runtime_grid_tile,
    splitk_reduce_kernel,
    tma_misalignment,
    wgmma_acc_layout,
)
from tileops_nvidia_h200.gemm.heuristics import (
    COOP2_SWAP_STAGING,
    SWAP_AB_MPAD,
    best_config,
    gemv_config,
    gemv_registers,
    gemv_ring_copies,
    gemv_row_bound,
    gemv_unrolled,
    persistent_schedule,
    small_batch_config,
    stream_width,
    two_row_gemv_wins,
)
from tileops_nvidia_h200.gemm.wgmma import (
    add_bias_64xn,
    store_trans_64,
    wgmma_64xn_k64,
    wgmma_128xn_k64,
)
from tileops_nvidia_h200.tiling import align_up, grouped_tile_id
from tileops_nvidia_h200.warp_reduce import warp_reduce

__all__ = [
    "GEMMCpAsyncKernel",
    "GEMMTMAKernel",
    "GemvKernel",
]


def _last_group(rows: int, group: int) -> int:
    """The height of the last raster group of *group* rows over *rows* row tiles; 1 for none."""
    return rows - (rows - 1) // group * group if rows > 0 else 1


def _b_eviction(m: int, block_m: int) -> str | None:
    """``"evict_first"`` for a ``B`` tile the grid reads at most twice, else ``None``.

    Each of the ``ceil(m / block_m)`` M-tiles reads the whole of ``B``. At one or two of
    them ``B`` is streamed and the L2 it would hold belongs to ``A``, which every N-tile
    re-reads; above two ``B`` is itself the reused operand.
    """
    return "evict_first" if -(-m // block_m) <= 2 else None


@T.macro
def _add_bias(acc, bias, start, n, *, by_row=False, native_layout=False):
    """Add FP32 column bias, or row bias for a transposed output tile.

    Out-of-range lanes read the last bias and are excluded from output stores.
    ``native_layout`` adds by the 64-row WGMMA accumulator's registers: ``T.Parallel`` over a
    fragment whose layout starts at thread 0 but that a later warpgroup holds drops the
    loop."""
    rows, cols = acc.shape
    if native_layout:
        add_bias_64xn(acc, bias, int(cols), start, n, by_row)
    else:
        for i, j in T.Parallel(rows, cols):
            acc[i, j] += T.cast(bias[T.min(start + (i if by_row else j), n - 1)], acc.dtype)


@T.macro
def _load_a(a, a_smem, ab_full, slot, m_start, k_start, block_m, block_k, rows, atom, trans_a):
    """TMA-load one K step of A into ring slot *slot*: ``rows`` rows of a K-major A, ``atom``
    K elements a copy.

    A grid of one M tile loads only A's rows, rounded up to an 8-row swizzle atom, because TMA's
    zero fill of rows past ``m`` costs more than loading real rows. The tile's other rows keep
    stale data, and their outputs are never stored. Fewer rows than the tile are copied one
    128-byte swizzle atom of K at a time, so each copy fills a contiguous shared region; a
    ``block_k`` the atom does not divide loads the full tile."""
    if trans_a:
        T.tma_copy(
            a[k_start : k_start + block_k, m_start : m_start + block_m],
            a_smem[slot, :, :],
            barrier=ab_full[slot],
        )
    elif rows < block_m:
        for kc in T.unroll(block_k // atom):
            T.tma_copy(
                a[m_start : m_start + rows, k_start + kc * atom : k_start + kc * atom + atom],
                a_smem[slot, 0:rows, kc * atom : kc * atom + atom],
                barrier=ab_full[slot],
            )
    else:
        T.tma_copy(
            a[m_start : m_start + block_m, k_start : k_start + block_k],
            a_smem[slot, :, :],
            barrier=ab_full[slot],
        )


@T.macro
def _load_b(b, b_smem, ab_full, slot, n_start, k_start, trans_b, evict):
    """TMA-load one full-width K step of B, laid out as the kernel's *trans_b* says, into ring
    slot *slot*."""
    if trans_b:
        block_n, block_k = b_smem.shape[1:]
        T.tma_copy(
            b[n_start : n_start + block_n, k_start : k_start + block_k],
            b_smem[slot, :, :],
            barrier=ab_full[slot],
            eviction_policy=evict,
        )
    else:
        block_k, block_n = b_smem.shape[1:]
        T.tma_copy(
            b[k_start : k_start + block_k, n_start : n_start + block_n],
            b_smem[slot, :, :],
            barrier=ab_full[slot],
            eviction_policy=evict,
        )


@T.macro
def _load_a_halves(a, a_top, a_bot, ab_full, slot, m_start, k_start):
    """TMA-load one K step of a K-major A tile into ring slot *slot*: its top half into
    *a_top*, its bottom half into *a_bot*."""
    half_m, block_k = a_top.shape[1:]
    T.tma_copy(
        a[m_start : m_start + half_m, k_start : k_start + block_k],
        a_top[slot, :, :],
        barrier=ab_full[slot],
    )
    T.tma_copy(
        a[m_start + half_m : m_start + 2 * half_m, k_start : k_start + block_k],
        a_bot[slot, :, :],
        barrier=ab_full[slot],
    )


@T.macro
def _wgmma_step(a_ring, b_ring, slot, acc, ki, width, trans_a, trans_b):
    """One K step of ring slot *slot* into *acc*: one ``width``-wide WGMMA per 16 of K, or
    ``T.wgmma_gemm`` where *width* is 0."""
    if width:
        wgmma_64xn_k64(
            acc,
            T.access_ptr(a_ring[slot, 0, 0], "r"),
            T.access_ptr(b_ring[slot, 0, 0], "r"),
            width,
            str(a_ring.dtype),
            T.if_then_else(ki > 0, 1, 0),
        )
    else:
        T.wgmma_gemm(
            a_ring[slot, :, :],
            b_ring[slot, :, :],
            acc,
            transpose_A=trans_a,
            transpose_B=trans_b,
            policy=T.GemmWarpPolicy.FullRow,
            clear_accum=(ki == 0),
        )


def _dense_entry(cls: type, call: GEMMCall) -> Entry:
    """The entry for a kernel taking ``(m, n, k, dtype)``, both flags and the output dtype.

    The device is in the identity: its SM count and name pick the config.
    """
    index = call.device_index
    identity = (
        call.m,
        call.n,
        call.k,
        call.dtype,
        call.trans_a,
        call.trans_b,
        call.out_dtype,
        index,
    )
    return identity, lambda: cls(
        call.m,
        call.n,
        call.k,
        call.dtype,
        trans_a=call.trans_a,
        trans_b=call.trans_b,
        device_index=index,
        out_dtype=call.out_dtype,
    )


def _basic_m_facts(m: int, cfg: dict, itemsize: int, trans_a: bool) -> tuple[int, str | None]:
    """What the basic tile *cfg* takes from *m*: the rows of A one K step loads, and B's
    eviction policy.

    A grid of one M tile loads only A's rows, rounded up to an 8-row swizzle atom; a K-major
    A, or a ``block_k`` the 128-byte atom does not divide, loads the full tile.
    """
    block_m, block_k = cfg["block_m"], cfg["block_k"]
    cluster_m = cfg.get("cluster_m", 1)
    m_tiles = -(-m // block_m)
    if m_tiles % cluster_m:
        raise ValueError(f"cluster_m={cluster_m} must divide the M grid of {m_tiles} tiles")
    a_atom = min(block_k, 128 // itemsize)
    full = trans_a or m_tiles > 1 or block_k % a_atom
    return block_m if full else min(block_m, align_up(m, 8)), _b_eviction(m, block_m)


@target_cache(maxsize=32)
def _gemm_kernel(
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    traced: bool = False,
    *,
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """SM90 GEMM with one TMA producer and one WGMMA consumer warpgroup, for any M.

    Supports all transpose layouts with fp32 accumulation. Operands must satisfy
    ``tma_misalignment``. Traced builds append a ``slots`` output after C.
    *has_bias* builds the program taking ``bias[n]`` before C. C is *out_dtype*, or
    *dtype* when it is ``None``. ``cluster_m`` launches that many M tiles of one N
    column as a cluster, so the SMs reading the same B tile run together. ``cluster_k = 2``
    splits a tile's K steps over a 2-CTA cluster that sums the float32 partials in shared
    memory. ``a_rows`` and ``b_evict`` are what :func:`_basic_m_facts` gives for the Ms the
    program serves.

    Returns:
        JIT factory taking ``(block_m, block_n, block_k, num_stages, panel_size,
        cluster_m, cluster_k)`` and the keywords ``a_rows`` and ``b_evict``."""
    accum_dtype = "float"
    c_dtype = out_dtype or dtype

    @tilelang.jit(
        out_idx=trace.out_idx(1, traced),
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            *csrc_include("cluster_partials.h"),
        ],
    )
    def _gemm_func(
        block_m: int = 128,
        block_n: int = 128,
        block_k: int = 64,
        num_stages: int = 3,
        panel_size: int = 10,
        cluster_m: int = 1,
        cluster_k: int = 1,
        *,
        a_rows: int,
        b_evict: str | None,
    ) -> Callable:
        m = T.dynamic("m")
        # One TMA producer and one WGMMA consumer warpgroup; the barrier counts assume it.
        threads = 256
        k_iters = T.ceildiv(k, block_k)
        # The K steps one CTA of a cluster_k pair runs, and the columns it stores.
        k_slice = k_iters // cluster_k
        out_n = block_n // cluster_k
        num_accum_regs = (block_m * block_n) // WARPGROUP_THREADS
        half_regs = num_accum_regs // cluster_k
        # SMEM tile shapes follow the storage layout; the WGMMA transpose flags
        # reconcile them with the logical (M,K) x (K,N) contraction.
        a_tile = (block_k, block_m) if trans_a else (block_m, block_k)
        b_tile = (block_n, block_k) if trans_b else (block_k, block_n)
        a_atom = min(block_k, 128 // getattr(torch, dtype).itemsize)
        # TMA stores the output where its rows are a whole number of 16-byte units.
        tma_epilogue = (n * getattr(torch, c_dtype).itemsize) % 16 == 0
        if cluster_m > 1 and panel_size > 0:
            raise ValueError(f"cluster_m={cluster_m} runs without a panel swizzle")
        # The native WGMMA's accumulator reaches global memory only through the shared-memory
        # TMA store: TileLang drops its layout in the predicated direct-store loop.
        native_wgmma = (
            tma_epilogue
            and not trans_a
            and trans_b
            and block_m == 64
            and block_k == 64
            and 256 % block_n != 0
        )
        # The pair exchange takes a thread's registers as its columns in order, which holds
        # for the native one 64 x block_n WGMMA accumulator; each rank TMA-stores whole
        # 8-column groups of its half.
        if cluster_k not in (1, 2) or (
            cluster_k > 1
            and (
                cluster_m > 1
                or k_iters % 2
                or out_n % 8
                or not native_wgmma
                or c_dtype != "float32"
            )
        ):
            raise ValueError(
                f"cluster_k={cluster_k} must be 1, or 2 on the 64-row native WGMMA tile with a "
                "float32 C, whole 8-column halves and an even K-step count, without cluster_m"
            )
        # The first thread of the native accumulator's layout.
        acc_first = WARPGROUP_THREADS if c_dtype == "float32" else 0

        def _launch():
            if cluster_k > 1:
                return T.ClusterKernel(
                    T.ceildiv(n, block_n),
                    T.ceildiv(m, block_m),
                    cluster_k,
                    cluster_dims=(1, 1, cluster_k),
                    threads=threads,
                )
            if cluster_m > 1:
                return T.ClusterKernel(
                    T.ceildiv(n, block_n),
                    T.ceildiv(m, block_m),
                    cluster_dims=(1, cluster_m, 1),
                    threads=threads,
                )
            return T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads)

        @T.macro
        def _pair_sum(c_local, landing, received, keep: int, t):
            """Send the column half rank ``1 - keep`` stores to that rank, and leave the sum of
            half ``keep`` and the half it sends in the registers of the first half."""
            T.call_extern(
                "handle",
                f"tileops::send_partials<{half_regs}, {(1 - keep) * half_regs}>",
                c_local.data,
                T.address_of(landing[0, 0, 0]),
                T.address_of(received[0]),
                1 - keep,
                t,
            )
            T.mbarrier_wait_parity(received[0], 0)
            T.call_extern(
                "handle",
                f"tileops::add_partials<{half_regs}, {keep * half_regs}>",
                c_local.data,
                T.address_of(landing[0, 0, 0]),
                t,
            )

        @T.macro
        def _gemm_body(a, b, bias, c):
            with _launch() as ids:
                bx, by = ids[0], ids[1]
                # The pair rank: rank r runs the r-th half of K and stores column half r.
                rank = ids[2] if cluster_k > 1 else 0
                T.use_swizzle(panel_size, enable=panel_size > 0)
                a_smem = T.alloc_shared((num_stages,) + a_tile, dtype)
                b_smem = T.alloc_shared((num_stages,) + b_tile, dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)

                smem = [a_smem, b_smem]
                if tma_epilogue:
                    c_smem = T.alloc_shared((block_m, out_n), c_dtype)
                    smem.append(c_smem)
                T.annotate_layout({buf: tilelang.layout.make_swizzled_layout(buf) for buf in smem})
                if native_wgmma:
                    # The accumulator layout T.wgmma_gemm gives a 64 x block_n tile; the
                    # native WGMMA writes the same registers. TileLang copies a 16-bit tile out
                    # with stmatrix, which places the warpgroup by the branch's threads, and
                    # a float32 one with a loop over the layout's own threads, which must be
                    # the consumer's: from threads 0-127 it stores nothing.
                    T.annotate_layout(
                        {
                            c_local: native_acc_layout(
                                c_local, block_m, block_n, block_k, dtype, "float32", acc_first
                            )
                        }
                    )
                if has_bias:
                    bias_smem = T.alloc_shared((block_n,), dtype)
                    bias_full = T.alloc_barrier([WARPGROUP_THREADS])

                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                if cluster_k > 1:
                    landing = T.alloc_shared((half_regs // 4, WARPGROUP_THREADS, 4), "float32")
                    received = T.alloc_barrier([1])

                m_start = by * block_m
                n_start = bx * block_n
                ki_base = rank * k_slice

                prev_slot = T.alloc_local((1,), "int32")

                tx = T.get_thread_binding()
                if cluster_k > 1:
                    # Each rank expects its peer's half before the cluster barrier that lets
                    # the peer send it.
                    if tx == 0:
                        T.call_extern(
                            "handle",
                            f"tileops::expect_peer_partials<{half_regs}>",
                            T.address_of(received[0]),
                            T.address_of(landing[0, 0, 0]),
                        )
                    T.cluster_arrive_relaxed()

                if tx < WARPGROUP_THREADS:
                    # Intern the "producer" group first so it gets gid 0.
                    T.dec_max_nreg(24)
                    with trace.group("producer", lead=0):
                        for ki in T.serial(k_slice):
                            slot = ki % num_stages
                            phase = (ki // num_stages) % 2
                            k_start = (ki_base + ki) * block_k
                            T.barrier_wait(ab_empty[slot], phase ^ 1)
                            with trace.range("tma", lane="tma"):
                                _load_a(
                                    a,
                                    a_smem,
                                    ab_full,
                                    slot,
                                    m_start,
                                    k_start,
                                    block_m,
                                    block_k,
                                    a_rows,
                                    a_atom,
                                    trans_a,
                                )
                                _load_b(
                                    b, b_smem, ab_full, slot, n_start, k_start, trans_b, b_evict
                                )
                            with trace.range("arrive", lane="barrier"):
                                T.barrier_arrive(ab_full[slot])
                    if has_bias:
                        for j in T.serial(T.ceildiv(block_n, WARPGROUP_THREADS)):
                            col = j * WARPGROUP_THREADS + tx
                            if col < block_n:
                                bias_smem[col] = bias[T.min(n_start + col, n - 1)]
                        T.barrier_arrive(bias_full[0])
                else:
                    T.inc_max_nreg(240)
                    with trace.group("consumer", lead=WARPGROUP_THREADS):
                        for ki in T.serial(k_slice):
                            slot = ki % num_stages
                            phase = (ki // num_stages) % 2
                            with trace.range("wait", lane="barrier"):
                                T.barrier_wait(ab_full[slot], phase)
                            with trace.range("mma", lane="wgmma"):
                                if native_wgmma:
                                    wgmma_64xn_k64(
                                        c_local,
                                        T.access_ptr(a_smem[slot, 0, 0], "r"),
                                        T.access_ptr(b_smem[slot, 0, 0], "r"),
                                        block_n,
                                        dtype,
                                        T.if_then_else(ki > 0, 1, 0),
                                    )
                                else:
                                    T.wgmma_gemm(
                                        a_smem[slot, :, :],
                                        b_smem[slot, :, :],
                                        c_local,
                                        transpose_A=trans_a,
                                        transpose_B=trans_b,
                                        policy=T.GemmWarpPolicy.FullRow,
                                        clear_accum=(ki == 0),
                                    )
                            if ki > 0:
                                T.wait_wgmma(1)
                                T.warpgroup_fence_operand(c_local, num_regs=num_accum_regs)
                                T.barrier_arrive(ab_empty[prev_slot[0]])
                            prev_slot[0] = slot

                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(c_local, num_regs=num_accum_regs)
                        T.barrier_arrive(ab_empty[prev_slot[0]])
                        if cluster_k > 1:
                            T.cluster_wait()
                            if rank == 0:
                                _pair_sum(c_local, landing, received, 0, tx - WARPGROUP_THREADS)
                            else:
                                _pair_sum(c_local, landing, received, 1, tx - WARPGROUP_THREADS)
                        if has_bias:
                            T.barrier_wait(bias_full[0], 0)
                            _add_bias(
                                c_local,
                                bias_smem,
                                rank * out_n,
                                block_n,
                                native_layout=native_wgmma,
                            )
                        if tma_epilogue:
                            with trace.range("epilogue"):
                                T.copy(c_local[:, 0:out_n], c_smem)
                                T.fence_proxy_async()
                                T.sync_threads(barrier_id=4, arrive_count=WARPGROUP_THREADS)
                                T.copy(c_smem, c[m_start, n_start + rank * out_n])
                        else:
                            with trace.range("epilogue"):
                                for i, j in T.Parallel(block_m, block_n):
                                    if m_start + i < m and n_start + j < n:
                                        c[m_start + i, n_start + j] = c_local[i, j]

                # Each producer "arrive" pairs with the consumer "wait" of the same K step.
                trace.dag("arrive", "wait")

        main = prim_main(
            "_gemm",
            _gemm_body,
            (((k, m) if trans_a else (m, k), dtype), ((n, k) if trans_b else (k, n), dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

        # Traced: materialize markers and append ``slots`` (matches ``out_idx``); untraced:
        # drop them, giving the un-instrumented CUDA.
        return trace.finalize(main, traced=traced, max_events=1024)

    return _gemm_func


@target_cache(maxsize=32)
def _gemm_splitk_kernel(
    n: int, k: int, trans_a: bool, trans_b: bool, dtype: str = "float16"
) -> Callable:
    """Split-K GEMM writing fp32 ``w[split_k, m, n]`` for ``splitk_reduce_kernel``.

    ``split_k`` must divide the K-tile count.

    Returns:
        JIT factory taking the split-K tile and the basic tile's A load and B eviction facts."""
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_splitk_func(
        block_m: int = 128,
        block_n: int = 128,
        block_k: int = 64,
        num_stages: int = 4,
        panel_size: int = 16,
        split_k: int = 2,
        *,
        a_rows: int,
        b_evict: str | None,
        static_m: int | None,
    ) -> Callable:
        m = T.dynamic("m") if static_m is None else static_m
        threads = 256
        k_iters = T.ceildiv(k, block_k)
        if k_iters % split_k != 0:
            raise ValueError(
                f"split_k={split_k} must divide the K-tile count evenly "
                f"(k={k}, block_k={block_k} -> {k_iters} tiles)"
            )
        k_slice = k_iters // split_k
        a_atom = min(block_k, 128 // getattr(torch, dtype).itemsize)
        a_tile = (block_k, block_m) if trans_a else (block_m, block_k)
        b_tile = (block_n, block_k) if trans_b else (block_k, block_n)

        @T.prim_func
        def _gemm_splitk_main(
            a: T.Tensor((k, m) if trans_a else (m, k), dtype),
            b: T.Tensor((n, k) if trans_b else (k, n), dtype),
            w: T.Tensor((split_k, m, n), accum_dtype),
        ) -> None:
            with T.Kernel(
                T.ceildiv(n, block_n), T.ceildiv(m, block_m), split_k, threads=threads
            ) as (bx, by, bz):
                T.use_swizzle(panel_size, enable=panel_size > 0)
                a_smem = T.alloc_shared((num_stages,) + a_tile, dtype)
                b_smem = T.alloc_shared((num_stages,) + b_tile, dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)

                T.annotate_layout(
                    {
                        a_smem: tilelang.layout.make_swizzled_layout(a_smem),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                    }
                )

                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                prev_slot = T.alloc_local((1,), "int32")

                m_start = by * block_m
                n_start = bx * block_n
                ki_base = bz * k_slice

                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for ki in T.serial(k_slice):
                        slot = ki % num_stages
                        phase = (ki // num_stages) % 2
                        k_start = (ki_base + ki) * block_k
                        T.barrier_wait(ab_empty[slot], phase ^ 1)
                        _load_a(
                            a,
                            a_smem,
                            ab_full,
                            slot,
                            m_start,
                            k_start,
                            block_m,
                            block_k,
                            a_rows,
                            a_atom,
                            trans_a,
                        )
                        _load_b(b, b_smem, ab_full, slot, n_start, k_start, trans_b, b_evict)
                        T.barrier_arrive(ab_full[slot])
                else:
                    T.inc_max_nreg(240)
                    num_accum_regs = (block_m * block_n) // WARPGROUP_THREADS
                    for ki in T.serial(k_slice):
                        slot = ki % num_stages
                        phase = (ki // num_stages) % 2
                        T.barrier_wait(ab_full[slot], phase)
                        T.wgmma_gemm(
                            a_smem[slot, :, :],
                            b_smem[slot, :, :],
                            c_local,
                            transpose_A=trans_a,
                            transpose_B=trans_b,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=(ki == 0),
                        )
                        if ki > 0:
                            T.wait_wgmma(1)
                            T.warpgroup_fence_operand(c_local, num_regs=num_accum_regs)
                            T.barrier_arrive(ab_empty[prev_slot[0]])
                        prev_slot[0] = slot

                    T.wait_wgmma(0)
                    T.warpgroup_fence_operand(c_local, num_regs=num_accum_regs)
                    T.barrier_arrive(ab_empty[prev_slot[0]])
                    for i, j in T.Parallel(block_m, block_n):
                        if m_start + i < m and n_start + j < n:
                            w[bz, m_start + i, n_start + j] = c_local[i, j]

        return _gemm_splitk_main

    return _gemm_splitk_func


@target_cache(maxsize=32)
def _gemm_coop2_kernel(
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    *,
    sm_count: int,
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Persistent GEMM with two consumers sharing B and splitting A's rows.

    All layouts; a ``block_n`` that does not divide 256, and narrow tiles, are NT only.
    ``sm_count`` is part of the cache key. With ``narrow_n`` set, the last
    ``narrow_rows`` row tiles start with ``narrow_cols`` tiles ``narrow_n`` wide that run
    after every wide tile. *has_bias* builds the program taking ``bias[n]`` before C.
    C is *out_dtype*, or *dtype* when it is ``None``.

    M is the runtime extent of A; the program takes ``group_size_m``, ``narrow_rows``,
    ``narrow_cols``, its CTA and wave counts and its divisors at launch (see
    :class:`RuntimeGrid`).

    Returns:
        JIT factory taking ``(block_n, block_k, num_stages, stage_n, narrow_n, b_evict)``."""
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    cast = c_dtype != "float32"
    block_m = 128

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_coop2_func(
        block_n: int = 256,
        block_k: int = 64,
        num_stages: int = 3,
        stage_n: int = 0,
        narrow_n: int = 0,
        b_evict: str | None = None,
    ) -> Callable:
        half_m = block_m // 2
        num_accum_regs = (half_m * block_n) // WARPGROUP_THREADS
        chunk_n = block_n if stage_n <= 0 else stage_n
        # The epilogue stores the tile ``chunk_n`` columns at a time, so a chunk that does not
        # divide the tile would drop its last columns.
        if block_n % chunk_n or chunk_n % 8:
            raise ValueError(f"stage_n must divide block_n and be a multiple of 8, got {chunk_n}")
        n_chunks = block_n // chunk_n
        m = T.dynamic("m")
        mixed = narrow_n > 0
        # Narrow tiles leave through whole TMA-stored chunks over 64-wide K steps.
        if mixed and not (narrow_n >= chunk_n and n % 8 == 0 and block_k == 64):
            raise ValueError(
                f"narrow_n {narrow_n} needs n % 8 == 0, {chunk_n}-wide chunks at most and "
                f"64-wide K steps"
            )
        if (trans_a or not trans_b) and (256 % block_n or mixed):
            raise ValueError(
                "coop2 tiles whose width does not divide 256, and narrow ones, are NT-only"
            )
        a_tile = (block_k, half_m) if trans_a else (half_m, block_k)
        b_tile = (block_n, block_k) if trans_b else (block_k, block_n)
        k_iters = T.ceildiv(k, block_k)
        # A width that does not divide 256, and a narrow tile's, issue one N-wide WGMMA per 16
        # of K over 64-wide K steps; other K steps keep T.wgmma_gemm.
        wide_wgmma = (256 % block_n or mixed) and block_k == 64

        # The accumulator layout T.wgmma_gemm gives one consumer's 64 x block_n tile; the
        # native WGMMA writes the same registers. TileLang places the warpgroup by the branch's
        # threads when it copies a 16-bit tile out with stmatrix, or a float32 one in
        # chunks, but copies a whole float32 tile with a loop over the layout's own
        # threads: then the layout starts at the consumer's first thread.
        acc_first = WARPGROUP_THREADS if not cast and n_chunks == 1 else 0

        # TMA addresses the output only where its rows are a whole number of 16-byte
        # units; there it also drops what an M / N tail puts past the output.
        tma_rows = (n * getattr(torch, c_dtype).itemsize) % 16 == 0

        # A last chunk overlapping the one before waits for its global writes.
        narrow_chunks = -(-narrow_n // chunk_n)
        narrow_overlap = mixed and narrow_n % chunk_n != 0

        @T.macro
        def store_half_narrow(c, c_cast, c_smem, row_start, n_start, bar):
            for i in T.unroll(narrow_chunks):
                c0 = T.min(i * chunk_n, narrow_n - chunk_n)
                if narrow_overlap and i == narrow_chunks - 1:
                    T.tma_store_wait(0, read=False)
                else:
                    T.tma_store_wait(0)
                T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                T.copy(c_cast[:, c0 : c0 + chunk_n], c_smem)
                T.fence_proxy_async()
                T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                T.tma_copy(
                    c_smem,
                    c[row_start : row_start + half_m, n_start + c0 : n_start + c0 + chunk_n],
                )

        @T.macro
        def store_half(c, c_cast, c_smem, row_start, rows, n_start, bar):
            """Store one consumer's ``rows`` (at most ``half_m``) of the tile."""
            if tma_rows:
                for ch in range(n_chunks):
                    c0 = ch * chunk_n
                    # The previous store may still read c_smem; it overlapped the mainloop since.
                    T.tma_store_wait(0)
                    T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                    T.copy(c_cast[:, c0 : c0 + chunk_n], c_smem)
                    T.fence_proxy_async()
                    T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                    T.tma_copy(
                        c_smem,
                        c[row_start : row_start + half_m, n_start + c0 : n_start + c0 + chunk_n],
                    )
            else:
                # A warp stores one row at a time, its lanes on consecutive columns. The
                # row loop stays rolled: unrolled, each thread holds every store address
                # live and the consumer spills its accumulator.
                lane = T.get_thread_binding() % 32
                warp = T.get_thread_binding() % WARPGROUP_THREADS // 32
                for ch in range(n_chunks):
                    c0 = ch * chunk_n
                    cols = T.min(T.int32(chunk_n), T.int32(n) - n_start - c0)
                    T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                    T.copy(c_cast[:, c0 : c0 + chunk_n], c_smem)
                    T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
                    for r in T.serial(half_m // 4):
                        i = r * 4 + warp
                        if i < rows:
                            for t in T.unroll(-(-chunk_n // 32)):
                                j = t * 32 + lane
                                if j < cols:
                                    c[row_start + i, n_start + c0 + j] = c_smem[i, j]

        @T.macro
        def load_a(a, a_smem, ab_full, slot, row_start, ks):
            if trans_a:
                T.tma_copy(
                    a[ks : ks + block_k, row_start : row_start + half_m],
                    a_smem[slot, :, :],
                    barrier=ab_full[slot],
                )
            else:
                T.tma_copy(
                    a[row_start : row_start + half_m, ks : ks + block_k],
                    a_smem[slot, :, :],
                    barrier=ab_full[slot],
                )

        @T.macro
        def load_b(b, b_smem, ab_full, slot, n_start, ks, width):
            if trans_b:
                T.tma_copy(
                    b[n_start : n_start + width, ks : ks + block_k],
                    b_smem[slot, :, :] if width == block_n else b_smem[slot, 0:width, :],
                    barrier=ab_full[slot],
                    eviction_policy=b_evict,
                )
            else:
                T.tma_copy(
                    b[ks : ks + block_k, n_start : n_start + block_n],
                    b_smem[slot, :, :],
                    barrier=ab_full[slot],
                    eviction_policy=b_evict,
                )

        @T.macro
        def mainloop(a_smem, b_smem, ab_full, ab_empty, acc, prev, gi: T.Ref, narrow):
            for ki in T.Pipelined(k_iters, num_stages=0):
                slot = T.cast(gi % num_stages, "int32")
                T.barrier_wait(ab_full[slot], (gi // num_stages) & 1)
                _wgmma_step(
                    a_smem,
                    b_smem,
                    slot,
                    acc,
                    ki,
                    narrow_n if narrow else block_n if wide_wgmma else 0,
                    trans_a,
                    trans_b,
                )
                if ki > 0:
                    T.wait_wgmma(1)
                    T.barrier_arrive(ab_empty[prev[0]])
                prev[0] = slot
                gi = gi + 1

        @T.macro
        def consumer(
            wg,
            a_smem,
            acc,
            acc_cast,
            c_smem,
            prev,
            gi: T.Ref,
            c,
            bias,
            b_smem,
            ab_full,
            ab_empty,
            mt,
            nt,
            pid,
            s,
        ):
            """Consumer warpgroup *wg*: the ``half_m`` rows from ``wg * half_m`` of each tile."""
            T.inc_max_nreg(240)
            bar = CONSUMER_BAR_WG1 if wg else CONSUMER_BAR_WG0
            for w in T.serial(s.waves):
                flat_id = s.ctas * w + pid
                if flat_id < s.total_tiles:
                    runtime_grid_tile(flat_id, mt, nt, grid=s)
                    m_start = mt[0] * block_m
                    n_start = nt[0] if mixed else nt[0] * block_n
                    if wg:
                        # Rows the second consumer holds; none in a tile ending inside the
                        # first consumer's half.
                        bot_rows = T.int32(m) - m_start - T.int32(half_m)
                    # One mainloop per width, so a K step tests nothing.
                    if mixed and nt[1] == 1:
                        mainloop(a_smem, b_smem, ab_full, ab_empty, acc, prev, gi, 1)
                    else:
                        mainloop(a_smem, b_smem, ab_full, ab_empty, acc, prev, gi, 0)
                    T.wait_wgmma(0)
                    T.barrier_arrive(ab_empty[prev[0]])
                    T.warpgroup_fence_operand(acc, num_regs=num_accum_regs)
                    if has_bias:
                        _add_bias(acc, bias, n_start, n, native_layout=wide_wgmma)
                    if cast:
                        T.copy(acc, acc_cast)
                    if mixed and nt[1] == 1:
                        store_half_narrow(
                            c, acc_cast, c_smem, m_start + half_m if wg else m_start, n_start, bar
                        )
                    elif not wg:
                        store_half(
                            c,
                            acc_cast,
                            c_smem,
                            m_start,
                            T.min(T.int32(half_m), T.int32(m) - m_start),
                            n_start,
                            bar,
                        )
                    elif bot_rows > T.int32(0):
                        store_half(c, acc_cast, c_smem, m_start + half_m, bot_rows, n_start, bar)
            # Drain the last store before the CTA's shared memory goes.
            T.tma_store_wait(0)

        @T.macro
        def _gemm_coop2_body(
            a, b, bias, c, group_size_m, narrow_rows, narrow_cols, ctas, waves, divisors
        ):
            s = RuntimeGrid(
                m,
                n,
                block_n,
                narrow_n,
                group_size_m,
                narrow_rows,
                narrow_cols,
                sm_count,
                ctas,
                waves,
                divisors,
            )
            with T.Kernel(s.launch, threads=3 * WARPGROUP_THREADS) as (pid,):
                tiles = T.alloc_local((3,), "int32")
                hold_bounds(s, tiles)
                s.hold(tiles)
                a_smem_top = T.alloc_shared((num_stages,) + a_tile, dtype)
                a_smem_bot = T.alloc_shared((num_stages,) + a_tile, dtype)
                b_smem = T.alloc_shared((num_stages,) + b_tile, dtype)
                c_local_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                c_local_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                c_cast_0 = T.alloc_fragment((half_m, block_n), c_dtype) if cast else c_local_0
                c_cast_1 = T.alloc_fragment((half_m, block_n), c_dtype) if cast else c_local_1
                c_smem_0 = T.alloc_shared((half_m, chunk_n), c_dtype)
                c_smem_1 = T.alloc_shared((half_m, chunk_n), c_dtype)

                T.annotate_layout(
                    {
                        a_smem_top: tilelang.layout.make_swizzled_layout(a_smem_top),
                        a_smem_bot: tilelang.layout.make_swizzled_layout(a_smem_bot),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        c_smem_0: tilelang.layout.make_swizzled_layout(c_smem_0),
                        c_smem_1: tilelang.layout.make_swizzled_layout(c_smem_1),
                    }
                )
                if wide_wgmma:
                    T.annotate_layout(
                        {
                            c_local_0: native_acc_layout(
                                c_local_0, half_m, block_n, block_k, dtype, "float32", acc_first
                            ),
                            c_local_1: native_acc_layout(
                                c_local_1,
                                half_m,
                                block_n,
                                block_k,
                                dtype,
                                "float32",
                                2 * acc_first,
                            ),
                        }
                    )

                ab_full = T.alloc_barrier([32] * num_stages)
                ab_empty = T.alloc_barrier([2 * WARPGROUP_THREADS] * num_stages)

                # Unsigned, so a ring slot is a plain modulo under a runtime trip count.
                gi_prod = T.alloc_var("uint32", init=0)
                gi_cons_0 = T.alloc_var("uint32", init=0)
                gi_cons_1 = T.alloc_var("uint32", init=0)
                prev_0 = T.alloc_local((1,), "int32")
                prev_1 = T.alloc_local((1,), "int32")
                mt = T.alloc_local((1,), "int32")
                # nt[0]: column tile, or first column under narrow tiles; nt[1]: narrow.
                nt = T.alloc_local((2 if mixed else 1,), "int32")

                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    # One producer warp avoids redundant barrier work under the power cap.
                    if tx < 32:
                        for w in T.serial(s.waves):
                            flat_id = s.ctas * w + pid
                            if flat_id < s.total_tiles:
                                runtime_grid_tile(flat_id, mt, nt, grid=s)
                                m_start = mt[0] * block_m
                                n_start = nt[0] if mixed else nt[0] * block_n
                                for ki in T.Pipelined(k_iters, num_stages=0):
                                    slot = T.cast(gi_prod % num_stages, "int32")
                                    ks = ki * block_k
                                    T.barrier_wait(
                                        ab_empty[slot], ((gi_prod // num_stages) & 1) ^ 1
                                    )
                                    load_a(a, a_smem_top, ab_full, slot, m_start, ks)
                                    load_a(a, a_smem_bot, ab_full, slot, m_start + half_m, ks)
                                    if mixed and nt[1] == 1:
                                        load_b(b, b_smem, ab_full, slot, n_start, ks, narrow_n)
                                    else:
                                        load_b(b, b_smem, ab_full, slot, n_start, ks, block_n)
                                    T.barrier_arrive(ab_full[slot])
                                    gi_prod = gi_prod + 1

                elif tx < 2 * WARPGROUP_THREADS:
                    consumer(
                        0,
                        a_smem_top,
                        c_local_0,
                        c_cast_0,
                        c_smem_0,
                        prev_0,
                        gi_cons_0,
                        c,
                        bias,
                        b_smem,
                        ab_full,
                        ab_empty,
                        mt,
                        nt,
                        pid,
                        s,
                    )
                else:
                    consumer(
                        1,
                        a_smem_bot,
                        c_local_1,
                        c_cast_1,
                        c_smem_1,
                        prev_1,
                        gi_cons_1,
                        c,
                        bias,
                        b_smem,
                        ab_full,
                        ab_empty,
                        mt,
                        nt,
                        pid,
                        s,
                    )

        a_shape = (k, m) if trans_a else (m, k)
        b_shape = (n, k) if trans_b else (k, n)
        return persistent_main(
            "_gemm_coop2",
            _gemm_coop2_body,
            ((a_shape, dtype), (b_shape, dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_coop2_func


@target_cache(maxsize=32)
def _gemm_coop2_swap_kernel(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    *,
    sm_count: int,
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Persistent GEMM over 256 x ``block_n`` tiles of ``C.T = op(B).T @ op(A).T``.

    Two consumers each hold 128 rows of the transposed tile, that is 128 columns
    of C; ``block_n`` is the tile's extent in M and need not divide 256. C is stored
    through TMA, so its rows must be whole 16-byte units. ``sm_count`` is part of the
    cache key.

    With ``narrow_n`` set, ``row_mix = (split, wide_a, narrow_a, wide_b, narrow_b)``
    covers each 256-row block of the first ``split`` with ``wide_a`` tiles
    ``block_n`` wide then ``narrow_a`` tiles ``narrow_n`` wide, and the other blocks
    with ``wide_b`` and ``narrow_b``; every wide tile runs before every narrow one, each
    run of blocks in raster groups of ``group_size_m``. With ``trans_a``, a ``block_n`` that
    is a multiple of 64 stages ``op(A).T`` in 64-column swizzle atoms, so ``narrow_n`` must
    be a multiple of 64.
    *has_bias* builds the program taking ``bias[n]`` before C. C is in *dtype*:
    ``stmatrix.trans`` stores 16-bit elements only, so an *out_dtype* other than *dtype*
    is refused.

    Returns:
        JIT factory taking ``(block_n, num_stages, group_size_m, narrow_n, row_mix)``."""
    if out_dtype not in (None, dtype):
        raise ValueError(
            f"coop2_swap stores C through stmatrix.trans, {dtype} only, not {out_dtype}"
        )
    if n % 8:
        raise ValueError(f"coop2_swap stores C through TMA and needs n % 8 == 0, got n={n}")
    accum_dtype = "float"
    block_k, store_m = 64, COOP2_SWAP_STAGING[1]
    a_mn, b_mn = not trans_b, trans_a

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_coop2_swap_func(
        block_n: int = 160,
        num_stages: int = 4,
        group_size_m: int = 1,
        narrow_n: int = 0,
        row_mix: tuple = (),
    ) -> Callable:
        if block_n % store_m or narrow_n % store_m or narrow_n >= block_n:
            raise ValueError(
                f"block_n and narrow_n must be multiples of {store_m} with narrow_n < block_n,"
                f" got {block_n} and {narrow_n}"
            )
        if trans_a and block_n % 64 == 0 and narrow_n % 64:
            raise ValueError(
                f"with trans_a, a block_n of {block_n} needs narrow_n a multiple of 64,"
                f" got {narrow_n}"
            )
        if bool(narrow_n) != bool(row_mix) or len(row_mix) not in (0, 5):
            raise ValueError(
                f"narrow_n needs a five-entry row_mix and row_mix needs narrow_n,"
                f" got narrow_n={narrow_n}, row_mix={row_mix}"
            )
        rows, cols = -(-n // 256), -(-m // block_n)
        if narrow_n:
            split, wide_a, narrow_a, wide_b, narrow_b = row_mix
            if not (
                0 <= split <= rows
                and (split == 0 or wide_a * block_n + narrow_a * narrow_n >= m)
                and (split == rows or wide_b * block_n + narrow_b * narrow_n >= m)
            ):
                raise ValueError(f"row_mix {row_mix} does not cover {m} columns of C.T")
            # (first id, first block, blocks, tiles per block, first column, width, narrow)
            # per run.
            runs = [
                (split, 0, wide_a, 0, block_n, 0),
                (rows - split, split, wide_b, 0, block_n, 0),
                (split, 0, narrow_a, wide_a * block_n, narrow_n, 1),
                (rows - split, split, narrow_b, wide_b * block_n, narrow_n, 1),
            ]
            segs, total_tiles = [], 0
            for blocks, row0, per_row, col0, width, narrow in runs:
                if blocks and per_row:
                    segs.append((total_tiles, row0, blocks, per_row, col0, width, narrow))
                    total_tiles += blocks * per_row
            segs = tuple(segs)
        else:
            total_tiles = rows * cols
        # The fewest CTAs that run the tiles in as many waves as sm_count CTAs.
        ctas = sm_count if narrow_n else -(-total_tiles // -(-total_tiles // sm_count))
        max_waves = -(-total_tiles // ctas) + 1
        k_iters = T.ceildiv(k, block_k)
        a_half = (128, block_k) if trans_b else (block_k, 128)
        b_tile = (block_k, block_n) if trans_a else (block_n, block_k)

        @T.macro
        def mixed_tile(flat_id, mt, nt, runs):
            if len(runs) == 1 or flat_id < runs[1][0]:
                first, row0, blocks, per_row, col0, width, narrow = runs[0]
                grouped_tile_id(
                    flat_id - first,
                    mt,
                    nt,
                    group_size_m=group_size_m,
                    num_pid_m=blocks,
                    num_pid_n=per_row,
                    row0=row0,
                )
                nt[0] = col0 + nt[0] * width
                nt[1] = narrow
            else:
                mixed_tile(flat_id, mt, nt, runs[1:])

        @T.macro
        def tile_at(flat_id, mt, nt):
            """Tile ``flat_id``'s 256-row block to ``mt[0]``, its first column of C.T to
            ``nt[0]`` and, with narrow tiles, 1 for a narrow tile to ``nt[1]``."""
            if narrow_n:
                mixed_tile(flat_id, mt, nt, segs)
            else:
                grouped_tile_id(
                    flat_id, mt, nt, group_size_m=group_size_m, num_pid_m=rows, num_pid_n=cols
                )
                nt[0] = nt[0] * block_n

        @T.macro
        def load_a(b, a_smem, full, slot, row_start, ks):
            if not trans_b:
                T.tma_copy(
                    b[ks : ks + block_k, row_start : row_start + 128],
                    a_smem[slot, :, :],
                    barrier=full[slot],
                )
            else:
                T.tma_copy(
                    b[row_start : row_start + 128, ks : ks + block_k],
                    a_smem[slot, :, :],
                    barrier=full[slot],
                )

        @T.macro
        def load_b(a, b_smem, full, slot, col_start, ks, width):
            if trans_a:
                T.tma_copy(
                    a[ks : ks + block_k, col_start : col_start + width],
                    b_smem[slot, :, 0:width],
                    barrier=full[slot],
                )
            else:
                T.tma_copy(
                    a[col_start : col_start + width, ks : ks + block_k],
                    b_smem[slot, 0:width, :],
                    barrier=full[slot],
                )

        @T.macro
        def mainloop(a_smem, b_smem, full, empty, lo, hi, gi, prev_slot, width):
            for ki in T.Pipelined(k_iters, num_stages=0):
                slot = gi[0] % num_stages
                T.barrier_wait(full[slot], (gi[0] // num_stages) & 1)
                wgmma_128xn_k64(
                    lo,
                    hi,
                    T.access_ptr(a_smem[slot, 0, 0], "r"),
                    T.access_ptr(b_smem[slot, 0, 0], "r"),
                    width,
                    dtype,
                    a_mn,
                    b_mn,
                    block_n,
                    T.if_then_else(ki > 0, 1, 0),
                )
                if ki > 0:
                    T.wait_wgmma(1)
                    T.barrier_arrive(empty[prev_slot[0]])
                prev_slot[0] = slot
                gi[0] = gi[0] + 1
            T.wait_wgmma(0)
            T.barrier_arrive(empty[prev_slot[0]])
            T.warpgroup_fence_operand(lo, num_regs=width // 2)
            T.warpgroup_fence_operand(hi, num_regs=width // 2)

        @T.macro
        def store_chunk(c, lo, hi, c_smem, c0, row_start, ch, bar):
            """Columns ``[ch * store_m, (ch + 1) * store_m)`` of both halves, stored as rows
            ``c0 ...`` of C."""
            T.tma_store_wait(0)
            T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
            for q, acc in enumerate((lo, hi)):
                store_trans_64(
                    acc,
                    T.access_ptr(c_smem[q, 0, 0], "w", extent=store_m * 64),
                    block_n,
                    store_m,
                    ch * store_m // 8,
                    dtype,
                )
            T.fence_proxy_async()
            T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
            for q in T.unroll(2):
                T.tma_copy(
                    c_smem[q, :, :],
                    c[c0 : c0 + store_m, row_start + q * 64 : row_start + q * 64 + 64],
                )

        @T.macro
        def consumer(
            c,
            bias,
            a_smem,
            b_smem,
            full,
            empty,
            lo,
            hi,
            c_smem,
            gi,
            prev_slot,
            pid,
            mt,
            nt,
            half,
            bar,
        ):
            """One consumer's 128 rows of every tile it owns, mainloop then transposed store."""
            for w in T.serial(max_waves):
                flat_id = T.int32(ctas) * w + pid
                if flat_id < total_tiles:
                    tile_at(flat_id, mt, nt)
                    row_start = mt[0] * 256 + half * 128
                    col_start = nt[0]
                    if narrow_n and nt[1] == 1:
                        mainloop(a_smem, b_smem, full, empty, lo, hi, gi, prev_slot, narrow_n)
                    else:
                        mainloop(a_smem, b_smem, full, empty, lo, hi, gi, prev_slot, block_n)
                    if has_bias:
                        _add_bias(lo, bias, row_start, n, by_row=True, native_layout=True)
                        _add_bias(hi, bias, row_start + 64, n, by_row=True, native_layout=True)
                    for ch in T.unroll(block_n // store_m):
                        if ch < narrow_n // store_m or not narrow_n or nt[1] == 0:
                            c0 = col_start + ch * store_m
                            store_chunk(c, lo, hi, c_smem, c0, row_start, ch, bar)
            T.tma_store_wait(0)

        @T.macro
        def _gemm_coop2_swap_body(a, b, bias, c):
            with T.Kernel(ctas, threads=3 * WARPGROUP_THREADS) as (pid,):
                a_smem_top = T.alloc_shared((num_stages,) + a_half, dtype)
                a_smem_bot = T.alloc_shared((num_stages,) + a_half, dtype)
                b_smem = T.alloc_shared((num_stages,) + b_tile, dtype)
                lo_0 = T.alloc_fragment((64, block_n), accum_dtype)
                hi_0 = T.alloc_fragment((64, block_n), accum_dtype)
                lo_1 = T.alloc_fragment((64, block_n), accum_dtype)
                hi_1 = T.alloc_fragment((64, block_n), accum_dtype)
                c_smem_0 = T.alloc_shared(COOP2_SWAP_STAGING, dtype)
                c_smem_1 = T.alloc_shared(COOP2_SWAP_STAGING, dtype)
                T.annotate_layout(
                    {
                        a_smem_top: tilelang.layout.make_swizzled_layout(a_smem_top),
                        a_smem_bot: tilelang.layout.make_swizzled_layout(a_smem_bot),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        c_smem_0: tilelang.layout.make_swizzled_layout(c_smem_0),
                        c_smem_1: tilelang.layout.make_swizzled_layout(c_smem_1),
                        **{
                            frag: wgmma_acc_layout(frag, 64, block_n, block_k, dtype, "float32")
                            for frag in (lo_0, hi_0, lo_1, hi_1)
                        },
                    }
                )
                full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                empty = T.alloc_barrier([2 * WARPGROUP_THREADS] * num_stages)
                gi_prod = T.alloc_var("int32", init=0)
                gi_cons_0 = T.alloc_local((1,), "int32")
                gi_cons_1 = T.alloc_local((1,), "int32")
                prev_0 = T.alloc_local((1,), "int32")
                prev_1 = T.alloc_local((1,), "int32")
                mt = T.alloc_local((1,), "int32")
                nt = T.alloc_local((2 if narrow_n else 1,), "int32")

                tx = T.get_thread_binding()
                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for w in T.serial(max_waves):
                        flat_id = T.int32(ctas) * w + pid
                        if flat_id < total_tiles:
                            tile_at(flat_id, mt, nt)
                            for ki in T.Pipelined(k_iters, num_stages=0):
                                slot = gi_prod % num_stages
                                ks = ki * block_k
                                T.barrier_wait(empty[slot], ((gi_prod // num_stages) & 1) ^ 1)
                                load_a(b, a_smem_top, full, slot, mt[0] * 256, ks)
                                load_a(b, a_smem_bot, full, slot, mt[0] * 256 + 128, ks)
                                if narrow_n and nt[1] == 1:
                                    load_b(a, b_smem, full, slot, nt[0], ks, narrow_n)
                                else:
                                    load_b(a, b_smem, full, slot, nt[0], ks, block_n)
                                T.barrier_arrive(full[slot])
                                gi_prod = gi_prod + 1
                elif tx < 2 * WARPGROUP_THREADS:
                    T.inc_max_nreg(240)
                    gi_cons_0[0] = 0
                    consumer(
                        c,
                        bias,
                        a_smem_top,
                        b_smem,
                        full,
                        empty,
                        lo_0,
                        hi_0,
                        c_smem_0,
                        gi_cons_0,
                        prev_0,
                        pid,
                        mt,
                        nt,
                        0,
                        CONSUMER_BAR_WG0,
                    )
                else:
                    T.inc_max_nreg(240)
                    gi_cons_1[0] = 0
                    consumer(
                        c,
                        bias,
                        a_smem_bot,
                        b_smem,
                        full,
                        empty,
                        lo_1,
                        hi_1,
                        c_smem_1,
                        gi_cons_1,
                        prev_1,
                        pid,
                        mt,
                        nt,
                        1,
                        CONSUMER_BAR_WG1,
                    )

        return prim_main(
            "_gemm_coop2_swap",
            _gemm_coop2_swap_body,
            (((k, m) if trans_a else (m, k), dtype), ((n, k) if trans_b else (k, n), dtype)),
            ((m, n), dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_coop2_swap_func


@target_cache(maxsize=32)
def _gemm_pingpong_kernel(
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    *,
    sm_count: int,
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Persistent NT GEMM with two consumers alternating whole 128-row tiles, one's
    epilogue overlapping the other's mainloop.

    C is stored through TMA, so its rows must be whole 16-byte units. *has_bias* builds
    the program taking ``bias[n]`` before C. C is *out_dtype*, or *dtype* when it is
    ``None``. With ``narrow_n`` set, the last ``narrow_rows`` row tiles start with
    ``narrow_cols`` tiles ``narrow_n`` wide that run after every wide tile. M is the
    runtime extent of A; the program takes ``group_size_m``, ``narrow_rows``,
    ``narrow_cols``, its CTA and wave counts and its divisors at launch (see
    :class:`RuntimeGrid`).

    Returns:
        JIT factory taking ``(block_n, block_k, num_stages, stage_n, epi_bufs, narrow_n,
        b_evict)``."""
    if trans_a or not trans_b:
        raise ValueError("_gemm_pingpong_kernel is NT-only (trans_a=False, trans_b=True)")
    c_dtype = out_dtype or dtype
    # Every tile leaves through the TMA store, which addresses output rows only in whole
    # 16-byte units.
    if (n * getattr(torch, c_dtype).itemsize) % 16:
        raise ValueError(f"_gemm_pingpong_kernel needs {c_dtype} rows of 16-byte units, got n={n}")
    accum_dtype = "float"
    block_m = 128
    half_m = WGMMA_ROWS

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_pingpong_func(
        block_n: int = 128,
        block_k: int = 64,
        num_stages: int = 4,
        stage_n: int = 0,
        epi_bufs: int = 1,
        narrow_n: int = 0,
        b_evict: str | None = None,
    ) -> Callable:
        # A consumer holds 128 x block_n f32 in 240 registers a thread; past 192
        # columns the accumulators spill.
        if block_n > 192:
            raise ValueError(f"block_n must be at most 192, got {block_n}")
        # The epilogue casts and stages the tile ``chunk_n`` columns at a time, straight from
        # the accumulators; a TMA store box row is a multiple of 16 bytes.
        chunk_n = block_n if stage_n <= 0 else stage_n
        if block_n % chunk_n or chunk_n % 8:
            raise ValueError(f"stage_n must divide block_n and be a multiple of 8, got {chunk_n}")
        n_chunks = block_n // chunk_n
        num_accum_regs = (half_m * block_n) // WARPGROUP_THREADS
        m = T.dynamic("m")
        mixed = narrow_n > 0
        if mixed and narrow_n % chunk_n:
            raise ValueError(f"narrow_n {narrow_n} must be whole {chunk_n}-wide epilogue chunks")
        narrow_chunks = narrow_n // chunk_n
        k_iters = -(-k // block_k)
        wide_wgmma = block_n in (176, 192) and block_k == 64
        if mixed and not wide_wgmma:
            raise ValueError("narrow tiles run on 64-wide K steps")

        @T.macro
        def load_b(b, b_smem, ab_full, slot, n_start, ks, width):
            T.tma_copy(
                b[n_start : n_start + width, ks : ks + block_k],
                b_smem[slot, :, :] if width == block_n else b_smem[slot, 0:width, :],
                barrier=ab_full[slot],
                eviction_policy=b_evict,
            )

        @T.macro
        def mainloop(a_top, a_bot, b_smem, ab_full, ab_empty, acc_top, acc_bot, prev, pos, narrow):
            for ki in T.Pipelined(k_iters, num_stages=0):
                slot = pos[0]
                T.barrier_wait(ab_full[slot], pos[1])
                # A narrow WGMMA writes a prefix of the wide one's accumulator registers.
                _wgmma_step(
                    a_top,
                    b_smem,
                    slot,
                    acc_top,
                    ki,
                    narrow_n if narrow else block_n if wide_wgmma else 0,
                    False,
                    True,
                )
                _wgmma_step(
                    a_bot,
                    b_smem,
                    slot,
                    acc_bot,
                    ki,
                    narrow_n if narrow else block_n if wide_wgmma else 0,
                    False,
                    True,
                )
                if ki > 0:
                    T.wait_wgmma(2)
                    T.barrier_arrive(ab_empty[prev[0]])
                prev[0] = slot
                # The next ring position, without dividing by num_stages.
                pos[0] = pos[0] + 1
                if pos[0] == num_stages:
                    pos[0] = 0
                    pos[1] = pos[1] ^ 1

        @T.macro
        def store_chunk(acc_top, acc_bot, c_smem, c, m_start, n_start, ch, epilogue_bar):
            c0 = ch * chunk_n
            # A buffer is free with epi_bufs - 1 stores in flight; the first chunk waits
            # for all, since the previous tile's stores may hold any buffer.
            if ch == 0:
                T.tma_store_wait(0)
            else:
                T.tma_store_wait(epi_bufs - 1)
            T.sync_threads(barrier_id=epilogue_bar, arrive_count=WARPGROUP_THREADS)
            T.copy(acc_top[:, c0 : c0 + chunk_n], c_smem[ch % epi_bufs, 0:half_m, :])
            T.copy(acc_bot[:, c0 : c0 + chunk_n], c_smem[ch % epi_bufs, half_m:block_m, :])
            T.fence_proxy_async()
            T.sync_threads(barrier_id=epilogue_bar, arrive_count=WARPGROUP_THREADS)
            T.tma_copy(
                c_smem[ch % epi_bufs, :, :],
                c[m_start : m_start + block_m, n_start + c0 : n_start + c0 + chunk_n],
            )

        @T.macro
        def consumer(
            wg,
            pid,
            c,
            bias,
            a_top,
            a_bot,
            b_smem,
            ab_full,
            ab_empty,
            turn,
            acc_top,
            acc_bot,
            c_smem,
            mt,
            nt,
            prev,
            pos,
            epilogue_bar,
            grid,
        ):
            # Each consumer takes every other wave.
            for j in T.serial(T.ceildiv(grid.waves, 2)):
                w = 2 * j + wg
                flat_id = T.int32(sm_count) * w + pid
                if flat_id < grid.total_tiles:
                    runtime_grid_tile(flat_id, mt, nt, grid=grid)
                    m_start = mt[0] * block_m
                    n_start = nt[0] if mixed else nt[0] * block_n
                    # This consumer's j-th turn on the tensor cores.
                    T.barrier_wait(turn[wg], j & 1)
                    pos[0] = (w * k_iters) % num_stages
                    pos[1] = ((w * k_iters) // num_stages) & 1
                    # One mainloop per width, so a K step tests nothing.
                    if mixed and nt[1] == 1:
                        mainloop(
                            a_top, a_bot, b_smem, ab_full, ab_empty, acc_top, acc_bot, prev, pos, 1
                        )
                    else:
                        mainloop(
                            a_top, a_bot, b_smem, ab_full, ab_empty, acc_top, acc_bot, prev, pos, 0
                        )
                    # The other consumer's next tile may start its WGMMAs; they queue
                    # behind this tile's last.
                    if flat_id + T.int32(sm_count) < grid.total_tiles:
                        T.barrier_arrive(turn[1 - wg])
                    T.wait_wgmma(0)
                    T.barrier_arrive(ab_empty[prev[0]])
                    T.warpgroup_fence_operand(acc_top, num_regs=num_accum_regs)
                    T.warpgroup_fence_operand(acc_bot, num_regs=num_accum_regs)
                    if has_bias:
                        _add_bias(acc_top, bias, n_start, n, native_layout=wide_wgmma)
                        _add_bias(acc_bot, bias, n_start, n, native_layout=wide_wgmma)
                    for ch in T.unroll(n_chunks):
                        if mixed and ch >= narrow_chunks:
                            # A narrow tile ends after its narrow_chunks chunks.
                            if nt[1] == 0:
                                store_chunk(
                                    acc_top, acc_bot, c_smem, c, m_start, n_start, ch, epilogue_bar
                                )
                        else:
                            store_chunk(
                                acc_top, acc_bot, c_smem, c, m_start, n_start, ch, epilogue_bar
                            )
            # Drain the last store before the CTA's shared memory goes.
            T.tma_store_wait(0)

        @T.macro
        def _gemm_pingpong_body(
            a, b, bias, c, group_size_m, narrow_rows, narrow_cols, ctas, waves, divisors
        ):
            grid = RuntimeGrid(
                m,
                n,
                block_n,
                narrow_n,
                group_size_m,
                narrow_rows,
                narrow_cols,
                sm_count,
                ctas,
                waves,
                divisors,
            )
            with T.Kernel(sm_count, threads=3 * WARPGROUP_THREADS) as (pid,):
                tiles = T.alloc_local((3,), "int32")
                hold_bounds(grid, tiles)
                grid.hold(tiles)
                a_top = T.alloc_shared((num_stages, half_m, block_k), dtype)
                a_bot = T.alloc_shared((num_stages, half_m, block_k), dtype)
                b_smem = T.alloc_shared((num_stages, block_n, block_k), dtype)
                acc_top_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                acc_bot_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                acc_top_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                acc_bot_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                c_smem_0 = T.alloc_shared((epi_bufs, block_m, chunk_n), c_dtype)
                c_smem_1 = T.alloc_shared((epi_bufs, block_m, chunk_n), c_dtype)
                T.annotate_layout(
                    {
                        a_top: tilelang.layout.make_swizzled_layout(a_top),
                        a_bot: tilelang.layout.make_swizzled_layout(a_bot),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        c_smem_0: tilelang.layout.make_swizzled_layout(c_smem_0),
                        c_smem_1: tilelang.layout.make_swizzled_layout(c_smem_1),
                    }
                )
                if wide_wgmma:
                    T.annotate_layout(
                        {
                            frag: wgmma_acc_layout(frag, half_m, block_n, block_k, dtype, "float32")
                            for frag in (acc_top_0, acc_bot_0, acc_top_1, acc_bot_1)
                        }
                    )
                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                # One per consumer: completes a phase when the other consumer hands it
                # the tensor cores.
                turn = T.alloc_barrier([WARPGROUP_THREADS] * 2)
                # Ring positions (slot, phase): the producer's, and each consumer's.
                producer_pos = T.alloc_local((2,), "int32")
                pos_0 = T.alloc_local((2,), "int32")
                pos_1 = T.alloc_local((2,), "int32")
                producer_pos[0] = 0
                producer_pos[1] = 0
                prev_0 = T.alloc_local((1,), "int32")
                prev_1 = T.alloc_local((1,), "int32")
                mt = T.alloc_local((1,), "int32")
                # nt[0]: column tile, or first column under narrow tiles; nt[1]: narrow.
                nt = T.alloc_local((2 if mixed else 1,), "int32")
                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for w in T.serial(grid.waves):
                        flat_id = T.int32(sm_count) * w + pid
                        if flat_id < grid.total_tiles:
                            runtime_grid_tile(flat_id, mt, nt, grid=grid)
                            m_start = mt[0] * block_m
                            n_start = nt[0] if mixed else nt[0] * block_n
                            for ki in T.Pipelined(k_iters, num_stages=0):
                                slot = producer_pos[0]
                                ks = ki * block_k
                                T.barrier_wait(ab_empty[slot], producer_pos[1] ^ 1)
                                _load_a_halves(a, a_top, a_bot, ab_full, slot, m_start, ks)
                                if mixed and nt[1] == 1:
                                    load_b(b, b_smem, ab_full, slot, n_start, ks, narrow_n)
                                else:
                                    load_b(b, b_smem, ab_full, slot, n_start, ks, block_n)
                                T.barrier_arrive(ab_full[slot])
                                producer_pos[0] = producer_pos[0] + 1
                                if producer_pos[0] == num_stages:
                                    producer_pos[0] = 0
                                    producer_pos[1] = producer_pos[1] ^ 1
                elif tx < 2 * WARPGROUP_THREADS:
                    T.inc_max_nreg(240)
                    consumer(
                        0,
                        pid,
                        c,
                        bias,
                        a_top,
                        a_bot,
                        b_smem,
                        ab_full,
                        ab_empty,
                        turn,
                        acc_top_0,
                        acc_bot_0,
                        c_smem_0,
                        mt,
                        nt,
                        prev_0,
                        pos_0,
                        CONSUMER_BAR_WG0,
                        grid,
                    )
                else:
                    T.inc_max_nreg(240)
                    # The first consumer's first tile goes first.
                    if pid < grid.total_tiles:
                        T.barrier_arrive(turn[0])
                    consumer(
                        1,
                        pid,
                        c,
                        bias,
                        a_top,
                        a_bot,
                        b_smem,
                        ab_full,
                        ab_empty,
                        turn,
                        acc_top_1,
                        acc_bot_1,
                        c_smem_1,
                        mt,
                        nt,
                        prev_1,
                        pos_1,
                        CONSUMER_BAR_WG1,
                        grid,
                    )

        return persistent_main(
            "_gemm_pingpong",
            _gemm_pingpong_body,
            (((m, k), dtype), ((n, k), dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_pingpong_func


# M tile height shared by the two Coop2 split-K consumers and the B eviction policy.
_COOP2_SPLITK_BLOCK_M = 128


@target_cache(maxsize=32)
def _gemm_coop2_splitk_kernel(
    n: int, k: int, trans_a: bool, trans_b: bool, dtype: str = "float16"
) -> Callable:
    """Split-K NT GEMM with two 64-row consumers sharing B.

    Writes fp32 ``w[split_k, m, n]`` for ``splitk_reduce_kernel``.
    ``split_k`` must divide the K-tile count.

    Returns:
        JIT factory taking the split-K tile and B eviction policy."""
    if trans_a or not trans_b:
        raise ValueError("_gemm_coop2_splitk_kernel is NT-only (trans_a=False, trans_b=True)")
    accum_dtype = "float"
    block_m = _COOP2_SPLITK_BLOCK_M

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_coop2_splitk_func(
        block_n: int = 64,
        block_k: int = 128,
        num_stages: int = 4,
        split_k: int = 4,
        *,
        b_evict: str | None,
    ) -> Callable:
        m = T.dynamic("m")
        half_m = block_m // 2
        num_accum_regs = (half_m * block_n) // WARPGROUP_THREADS
        k_iters_total = T.ceildiv(k, block_k)
        if k_iters_total % split_k != 0:
            raise ValueError(
                f"split_k={split_k} must divide the K-tile count evenly "
                f"(k={k}, block_k={block_k} -> {k_iters_total} tiles)"
            )
        k_slice = k_iters_total // split_k

        @T.macro
        def consumer(wg, a_smem, acc, prev, b_smem, ab_full, ab_empty, w, m_start, n_start, bz):
            """Consumer warpgroup *wg*: the ``half_m`` rows from ``wg * half_m`` of the tile."""
            T.inc_max_nreg(240)
            for ki in T.Pipelined(k_slice, num_stages=0):
                slot = ki % num_stages
                T.barrier_wait(ab_full[slot], (ki // num_stages) % 2)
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
            T.wait_wgmma(0)
            T.barrier_arrive(ab_empty[prev[0]])
            T.warpgroup_fence_operand(acc, num_regs=num_accum_regs)
            for i, j in T.Parallel(half_m, block_n):
                if m_start + wg * half_m + i < m and n_start + j < n:
                    w[bz, m_start + wg * half_m + i, n_start + j] = acc[i, j]

        @T.prim_func
        def _gemm_coop2_splitk_main(
            a: T.Tensor((m, k), dtype),
            b: T.Tensor((n, k), dtype),
            w: T.Tensor((split_k, m, n), accum_dtype),
        ) -> None:
            with T.Kernel(
                T.ceildiv(n, block_n), T.ceildiv(m, block_m), split_k, threads=3 * WARPGROUP_THREADS
            ) as (
                bx,
                by,
                bz,
            ):
                a_smem_top = T.alloc_shared((num_stages, half_m, block_k), dtype)
                a_smem_bot = T.alloc_shared((num_stages, half_m, block_k), dtype)
                b_smem = T.alloc_shared((num_stages, block_n, block_k), dtype)
                c_local_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                c_local_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                T.annotate_layout(
                    {
                        a_smem_top: tilelang.layout.make_swizzled_layout(a_smem_top),
                        a_smem_bot: tilelang.layout.make_swizzled_layout(a_smem_bot),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                    }
                )
                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([2 * WARPGROUP_THREADS] * num_stages)

                prev_0 = T.alloc_local((1,), "int32")
                prev_1 = T.alloc_local((1,), "int32")

                m_start = by * block_m
                n_start = bx * block_n
                ki_base = bz * k_slice
                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for ki in T.Pipelined(k_slice, num_stages=0):
                        slot = ki % num_stages
                        ks = (ki_base + ki) * block_k
                        T.barrier_wait(ab_empty[slot], ((ki // num_stages) % 2) ^ 1)
                        _load_a_halves(a, a_smem_top, a_smem_bot, ab_full, slot, m_start, ks)
                        T.tma_copy(
                            b[n_start : n_start + block_n, ks : ks + block_k],
                            b_smem[slot, :, :],
                            barrier=ab_full[slot],
                            eviction_policy=b_evict,
                        )
                        T.barrier_arrive(ab_full[slot])
                elif tx < 2 * WARPGROUP_THREADS:
                    consumer(
                        0,
                        a_smem_top,
                        c_local_0,
                        prev_0,
                        b_smem,
                        ab_full,
                        ab_empty,
                        w,
                        m_start,
                        n_start,
                        bz,
                    )
                else:
                    consumer(
                        1,
                        a_smem_bot,
                        c_local_1,
                        prev_1,
                        b_smem,
                        ab_full,
                        ab_empty,
                        w,
                        m_start,
                        n_start,
                        bz,
                    )

        return _gemm_coop2_splitk_main

    return _gemm_coop2_splitk_func


@target_cache(maxsize=32)
def _splitk_pair(
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str,
    coop2: bool,
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    panel_size: int,
    split_k: int,
    activation: str = "none",
    has_bias: bool = False,
    out_dtype: str | None = None,
    *,
    a_rows: int,
    b_evict: str | None,
    static_m: int | None,
) -> tuple[Callable, Callable]:
    """Resolve the (mainloop, reduce) compiled pair for a split-K config; *has_bias*
    builds the reduction that adds ``bias[n]``, and the reduction writes *out_dtype*.

    Both resolve in one cached lookup because host time between the two launches is
    GPU idle.
    """
    if coop2:
        mainloop = _gemm_coop2_splitk_kernel(n, k, trans_a, trans_b, dtype)(
            block_n, block_k, num_stages, split_k, b_evict=b_evict
        )
    else:
        mainloop = _gemm_splitk_kernel(n, k, trans_a, trans_b, dtype)(
            block_m,
            block_n,
            block_k,
            num_stages,
            panel_size,
            split_k,
            a_rows=a_rows,
            b_evict=b_evict,
            static_m=static_m,
        )
    # Choose the plain reduction's CTA size from N alone to share it across M.
    # On H200 at M=64, 256 elements per CTA beat 1024 at the router widths (256, 288)
    # and at N=512. Use 512 as a conservative cutoff since the next power of two favored 1024.
    elems_per_cta = 256 if activation != "none" or n <= 512 else 1024
    reduce_ = splitk_reduce_kernel(split_k, static_m, n, dtype, activation, has_bias, out_dtype)
    return mainloop, reduce_(elems_per_cta)


@target_cache(maxsize=32)
def _gemm_simple_kernel(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """``T.Pipelined`` + ``T.gemm`` GEMM without warp specialization, for short mainloops.

    Tiles must divide the problem exactly; the builder raises ``ValueError`` otherwise.
    *has_bias* builds the program taking ``bias[n]`` before C. C is *out_dtype*, or *dtype*
    when it is ``None``.
    """
    if trans_a:
        raise ValueError("_gemm_simple_kernel supports trans_a=False only")
    accum_dtype = "float"
    c_dtype = out_dtype or dtype

    @tilelang.jit(out_idx=[-1], compile_flags=[*CUDA_BF16_COMPILE_FLAGS])
    def _gemm_simple_func(
        block_m: int = 64,
        block_n: int = 128,
        block_k: int = 128,
        num_stages: int = 4,
        threads: int = 128,
        panel_size: int = 8,
        cluster_m: int = 1,
    ) -> Callable:
        if m % block_m or n % block_n or k % block_k:
            raise ValueError(
                f"_gemm_simple_kernel requires exact tiling: got "
                f"m={m} % {block_m}, n={n} % {block_n}, k={k} % {block_k}"
            )
        if cluster_m > 1:
            if (m // block_m) % cluster_m:
                raise ValueError(
                    f"cluster_m={cluster_m} must divide the M grid ({m // block_m} tiles)"
                )
            if panel_size > 0:
                raise ValueError("cluster_m > 1 requires panel_size == 0")
        b_tile = (block_n, block_k) if trans_b else (block_k, block_n)
        # A cluster multicasts one B tile to all cluster_m of its M-tiles.
        b_evict = _b_eviction(m, block_m * cluster_m)

        @T.macro
        def _gemm_simple_body(a, b, bias, c):
            with (
                T.ClusterKernel(
                    n // block_n, m // block_m, cluster_dims=(1, cluster_m, 1), threads=threads
                )
                if cluster_m > 1
                else T.Kernel(n // block_n, m // block_m, threads=threads)
            ) as (bx, by):
                T.use_swizzle(panel_size, enable=panel_size > 0)
                a_smem = T.alloc_shared((block_m, block_k), dtype)
                b_smem = T.alloc_shared(b_tile, dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                c_smem = T.alloc_shared((block_m, block_n), c_dtype)
                T.clear(c_local)
                for ki in T.Pipelined(k // block_k, num_stages=num_stages):
                    T.copy(a[by * block_m, ki * block_k], a_smem)
                    if trans_b:
                        T.copy(b[bx * block_n, ki * block_k], b_smem, eviction_policy=b_evict)
                    else:
                        T.copy(b[ki * block_k, bx * block_n], b_smem, eviction_policy=b_evict)
                    T.gemm(a_smem, b_smem, c_local, transpose_B=trans_b)
                if has_bias:
                    _add_bias(c_local, bias, bx * block_n, n)
                T.copy(c_local, c_smem)
                T.copy(c_smem, c[by * block_m, bx * block_n])

        return prim_main(
            "_gemm_simple",
            _gemm_simple_body,
            (((m, k), dtype), ((n, k) if trans_b else (k, n), dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_simple_func


@target_cache(maxsize=32)
def _gemm_swap_ab_kernel(
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Tiny-M NT GEMM computing ``C.T = B @ A.T`` to avoid padding M to 64.

    Serves a runtime ``m <= SWAP_AB_MPAD``, which the caller checks. *has_bias* builds the
    program taking ``bias[n]`` before C. C is *out_dtype*, or *dtype* when it is ``None``.

    Returns:
        JIT factory taking ``(block_nn, block_k, num_stages)``."""
    if trans_a or not trans_b:
        raise ValueError("_gemm_swap_ab_kernel is NT-only (trans_a=False, trans_b=True)")
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    # A float32 C stores the accumulator as it is.
    cast = c_dtype != "float32"

    @tilelang.jit(out_idx=[-1], compile_flags=[*CUDA_BF16_COMPILE_FLAGS])
    def _gemm_swap_ab_func(block_nn: int = 64, block_k: int = 128, num_stages: int = 4) -> Callable:
        mpad = SWAP_AB_MPAD
        m = T.dynamic("m")

        @T.macro
        def _gemm_swap_ab_body(a, b, bias, c):
            with T.Kernel(T.ceildiv(n, block_nn), threads=128) as bx:
                b_smem = T.alloc_shared((block_nn, block_k), dtype)
                a_smem = T.alloc_shared((mpad, block_k), dtype)
                ct_local = T.alloc_fragment((block_nn, mpad), accum_dtype)
                ct_cast = T.alloc_fragment((block_nn, mpad), c_dtype) if cast else ct_local
                ct_smem = T.alloc_shared((block_nn, mpad), c_dtype)
                T.clear(ct_local)
                # Each CTA reads its rows of ``b`` once, so they are evicted first; ``a`` is
                # what L2 keeps.
                for ki in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):
                    T.copy(b[bx * block_nn, ki * block_k], b_smem, eviction_policy="evict_first")
                    T.copy(a[0, ki * block_k], a_smem)
                    T.gemm(b_smem, a_smem, ct_local, transpose_B=True)
                if has_bias:
                    _add_bias(ct_local, bias, bx * block_nn, n, by_row=True)
                if cast:
                    T.copy(ct_local, ct_cast)
                T.copy(ct_cast, ct_smem)
                for mi, j in T.Parallel(mpad, block_nn):
                    if mi < m and bx * block_nn + j < n:
                        c[mi, bx * block_nn + j] = ct_smem[j, mi]

        return prim_main(
            "_gemm_swap_ab",
            _gemm_swap_ab_body,
            (((m, k), dtype), ((n, k), dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_swap_ab_func


@target_cache(maxsize=32)
def _gemm_stream_kernel(
    mpad: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Small-M NT GEMM streaming ``B`` one 64-row block at a time: ``C.T = B @ A.T``.

    Serves every M whose :func:`stream_width` is *mpad*, at most 256. Each CTA runs ``blocks``
    consecutive 64-row blocks of ``B``, each over all of K. *has_bias* builds the program
    taking ``bias[n]`` before C. C is *out_dtype*, or *dtype* when it is ``None``.

    Returns:
        JIT factory taking ``(block_k, num_stages, blocks)``."""
    if trans_a or not trans_b:
        raise ValueError("_gemm_stream_kernel is NT-only (trans_a=False, trans_b=True)")
    # A's rows are the WGMMA's N, at most 256.
    if mpad > 256:
        raise ValueError(f"_gemm_stream_kernel serves m <= 256, got a width of {mpad}")
    native_width = stream_width(mpad)[1]
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    # The output tile stores through TMA, which needs 16-byte output rows.
    tma_epilogue = (n * getattr(torch, c_dtype).itemsize) % 16 == 0

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_stream_func(block_k: int, num_stages: int, blocks: int) -> Callable:
        m = T.dynamic("m")
        # One WGMMA's M: the rows of B one block streams.
        rows = 64
        ctas = T.ceildiv(T.ceildiv(n, rows), blocks)
        k_iters = T.ceildiv(k, block_k)
        # One TMA copy per 128-byte swizzle atom of K: a window of a two-atom swizzled tile
        # is not contiguous in shared memory.
        atom = min(block_k, 128 // getattr(torch, dtype).itemsize)
        num_accum_regs = rows * mpad // WARPGROUP_THREADS
        # The native WGMMA issues one 64-wide K chunk a call.
        native_wgmma = native_width and block_k % 64 == 0
        # A float32 C is staged from the accumulator itself.
        cast = c_dtype != "float32"
        acc_first = 0 if cast else WARPGROUP_THREADS

        @T.macro
        def _gemm_stream_body(a, b, bias, c):
            with T.Kernel(ctas, threads=256) as bx:
                b_smem = T.alloc_shared((num_stages, rows, block_k), dtype)
                a_smem = T.alloc_shared((num_stages, mpad, block_k), dtype)
                ct = T.alloc_fragment((rows, mpad), accum_dtype)
                c_smem = T.alloc_shared((mpad, rows), c_dtype)
                if native_wgmma:
                    ct_smem = T.alloc_shared((rows, mpad), c_dtype)
                    # The accumulator layout T.wgmma_gemm gives a 64 x mpad tile; the native
                    # WGMMA writes the same registers. Its first thread follows the copy below:
                    # 0 for stmatrix, the consumer's 128 for a float32 loop.
                    T.annotate_layout(
                        {ct: native_acc_layout(ct, rows, mpad, 64, dtype, "float32", acc_first)}
                    )
                elif cast:
                    ct_cast = T.alloc_fragment((rows, mpad), c_dtype)
                else:
                    ct_cast = ct
                T.annotate_layout(
                    {
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        a_smem: tilelang.layout.make_swizzled_layout(a_smem),
                    }
                )
                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                prev_slot = T.alloc_local((1,), "int32")
                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for s in T.serial(blocks):
                        n_start = (bx * blocks + s) * rows
                        for ki in T.serial(k_iters):
                            step = s * k_iters + ki
                            slot = step % num_stages
                            phase = (step // num_stages) % 2
                            k_start = ki * block_k
                            T.barrier_wait(ab_empty[slot], phase ^ 1)
                            if n_start < n:
                                for kc in T.unroll(block_k // atom):
                                    k0 = k_start + kc * atom
                                    # Each block reads its rows of B once.
                                    T.tma_copy(
                                        b[n_start : n_start + rows, k0 : k0 + atom],
                                        b_smem[slot, :, kc * atom : kc * atom + atom],
                                        barrier=ab_full[slot],
                                        eviction_policy="evict_first",
                                    )
                                    T.tma_copy(
                                        a[0:mpad, k0 : k0 + atom],
                                        a_smem[slot, :, kc * atom : kc * atom + atom],
                                        barrier=ab_full[slot],
                                    )
                            T.barrier_arrive(ab_full[slot])
                else:
                    T.inc_max_nreg(240)
                    for s in T.serial(blocks):
                        n_start = (bx * blocks + s) * rows
                        for ki in T.serial(k_iters):
                            step = s * k_iters + ki
                            slot = step % num_stages
                            phase = (step // num_stages) % 2
                            T.barrier_wait(ab_full[slot], phase)
                            if native_wgmma:
                                # One commit group per 64 of K.
                                for kc in T.unroll(block_k // 64):
                                    wgmma_64xn_k64(
                                        ct,
                                        T.access_ptr(b_smem[slot, 0, kc * 64], "r"),
                                        T.access_ptr(a_smem[slot, 0, kc * 64], "r"),
                                        mpad,
                                        dtype,
                                        T.if_then_else(ki + kc > 0, 1, 0),
                                    )
                            else:
                                T.wgmma_gemm(
                                    b_smem[slot, :, :],
                                    a_smem[slot, :, :],
                                    ct,
                                    transpose_B=True,
                                    policy=T.GemmWarpPolicy.FullRow,
                                    clear_accum=(ki == 0),
                                )
                            if ki > 0:
                                T.wait_wgmma(block_k // 64 if native_wgmma else 1)
                                T.warpgroup_fence_operand(ct, num_regs=num_accum_regs)
                                T.barrier_arrive(ab_empty[prev_slot[0]])
                            prev_slot[0] = slot
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(ct, num_regs=num_accum_regs)
                        T.barrier_arrive(ab_empty[prev_slot[0]])
                        if has_bias:
                            _add_bias(ct, bias, n_start, n, by_row=True, native_layout=native_wgmma)
                        if native_wgmma:
                            # A transposed read of the native accumulator makes ptxas
                            # serialize its WGMMAs (C7514), so it goes through a plain shared
                            # copy first.
                            T.copy(ct, ct_smem)
                            T.sync_threads(barrier_id=4, arrive_count=WARPGROUP_THREADS)
                            for mi, j in T.Parallel(mpad, rows):
                                c_smem[mi, j] = ct_smem[j, mi]
                        else:
                            if cast:
                                T.copy(ct, ct_cast)
                            for j, mi in T.Parallel(rows, mpad):
                                c_smem[mi, j] = ct_cast[j, mi]
                        if tma_epilogue:
                            T.fence_proxy_async()
                            T.sync_threads(barrier_id=4, arrive_count=WARPGROUP_THREADS)
                            if n_start < n:
                                T.copy(c_smem, c[0, n_start])
                        else:
                            T.sync_threads(barrier_id=4, arrive_count=WARPGROUP_THREADS)
                            for mi, j in T.Parallel(mpad, rows):
                                if mi < m and n_start + j < n:
                                    c[mi, n_start + j] = c_smem[mi, j]
                        # The next block's tile reuses c_smem.
                        T.sync_threads(barrier_id=4, arrive_count=WARPGROUP_THREADS)

        return prim_main(
            "_gemm_stream",
            _gemm_stream_body,
            (((m, k), dtype), ((n, k), dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_stream_func


@target_cache(maxsize=32)
def _gemm_coop2s_kernel(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    *,
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Single-tile NN GEMM with two consumers splitting A and sharing B.

    Tiles must divide the problem exactly; one tile per CTA. *has_bias* builds the program
    taking ``bias[n]`` before C. C is *out_dtype*, or *dtype* when it is ``None``; a
    float32 C is staged from the accumulator itself.

    Returns:
        JIT factory taking ``(block_n, block_k, num_stages)``."""
    if trans_a or trans_b:
        raise ValueError("_gemm_coop2s_kernel is NN-only (trans_a=False, trans_b=False)")
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    cast = c_dtype != "float32"
    block_m = 128

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_coop2s_func(block_n: int = 64, block_k: int = 128, num_stages: int = 4) -> Callable:
        if m % block_m or n % block_n or k % block_k:
            raise ValueError(
                f"_gemm_coop2s_kernel requires exact tiling: got "
                f"m={m} % {block_m}, n={n} % {block_n}, k={k} % {block_k}"
            )
        half_m = block_m // 2
        b_evict = _b_eviction(m, block_m)
        num_accum_regs = (half_m * block_n) // WARPGROUP_THREADS
        k_iters = k // block_k

        @T.macro
        def consumer(
            wg,
            a_smem,
            acc,
            acc_cast,
            c_smem,
            prev,
            b_smem,
            ab_full,
            ab_empty,
            bias,
            c,
            m_start,
            n_start,
        ):
            """Consumer warpgroup *wg*: the ``half_m`` rows from ``wg * half_m`` of the tile."""
            T.inc_max_nreg(240)
            bar = CONSUMER_BAR_WG1 if wg else CONSUMER_BAR_WG0
            for ki in T.serial(k_iters):
                slot = ki % num_stages
                phase = (ki // num_stages) % 2
                T.barrier_wait(ab_full[slot], phase)
                T.wgmma_gemm(
                    a_smem[slot, :, :],
                    b_smem[slot, :, :],
                    acc,
                    transpose_B=False,
                    policy=T.GemmWarpPolicy.FullRow,
                    clear_accum=(ki == 0),
                )
                if ki > 0:
                    T.wait_wgmma(1)
                    T.barrier_arrive(ab_empty[prev[0]])
                    T.warpgroup_fence_operand(acc, num_regs=num_accum_regs)
                prev[0] = slot
            T.wait_wgmma(0)
            T.warpgroup_fence_operand(acc, num_regs=num_accum_regs)
            T.barrier_arrive(ab_empty[prev[0]])
            if has_bias:
                _add_bias(acc, bias, n_start, n)
            if cast:
                T.copy(acc, acc_cast)
            T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
            T.copy(acc_cast, c_smem)
            T.fence_proxy_async()
            T.sync_threads(barrier_id=bar, arrive_count=WARPGROUP_THREADS)
            T.copy(c_smem, c[m_start + wg * half_m, n_start])

        @T.macro
        def _gemm_coop2s_body(a, b, bias, c):
            with T.Kernel(n // block_n, m // block_m, threads=3 * WARPGROUP_THREADS) as (bx, by):
                a_smem_top = T.alloc_shared((num_stages, half_m, block_k), dtype)
                a_smem_bot = T.alloc_shared((num_stages, half_m, block_k), dtype)
                b_smem = T.alloc_shared((num_stages, block_k, block_n), dtype)
                c_local_0 = T.alloc_fragment((half_m, block_n), accum_dtype)
                c_local_1 = T.alloc_fragment((half_m, block_n), accum_dtype)
                c_cast_0 = T.alloc_fragment((half_m, block_n), c_dtype) if cast else c_local_0
                c_cast_1 = T.alloc_fragment((half_m, block_n), c_dtype) if cast else c_local_1
                c_smem_0 = T.alloc_shared((half_m, block_n), c_dtype)
                c_smem_1 = T.alloc_shared((half_m, block_n), c_dtype)

                T.annotate_layout(
                    {
                        a_smem_top: tilelang.layout.make_swizzled_layout(a_smem_top),
                        a_smem_bot: tilelang.layout.make_swizzled_layout(a_smem_bot),
                        b_smem: tilelang.layout.make_swizzled_layout(b_smem),
                        c_smem_0: tilelang.layout.make_swizzled_layout(c_smem_0),
                        c_smem_1: tilelang.layout.make_swizzled_layout(c_smem_1),
                    }
                )

                ab_full = T.alloc_barrier([WARPGROUP_THREADS] * num_stages)
                ab_empty = T.alloc_barrier([2 * WARPGROUP_THREADS] * num_stages)
                m_start = by * block_m
                n_start = bx * block_n
                prev_0 = T.alloc_local((1,), "int32")
                prev_1 = T.alloc_local((1,), "int32")

                tx = T.get_thread_binding()

                if tx < WARPGROUP_THREADS:
                    T.dec_max_nreg(24)
                    for ki in T.serial(k_iters):
                        slot = ki % num_stages
                        phase = (ki // num_stages) % 2
                        ks = ki * block_k
                        T.barrier_wait(ab_empty[slot], phase ^ 1)
                        _load_a_halves(a, a_smem_top, a_smem_bot, ab_full, slot, m_start, ks)
                        T.tma_copy(
                            b[ks : ks + block_k, n_start : n_start + block_n],
                            b_smem[slot, :, :],
                            barrier=ab_full[slot],
                            eviction_policy=b_evict,
                        )
                        T.barrier_arrive(ab_full[slot])
                elif tx < 2 * WARPGROUP_THREADS:
                    consumer(
                        0,
                        a_smem_top,
                        c_local_0,
                        c_cast_0,
                        c_smem_0,
                        prev_0,
                        b_smem,
                        ab_full,
                        ab_empty,
                        bias,
                        c,
                        m_start,
                        n_start,
                    )
                else:
                    consumer(
                        1,
                        a_smem_bot,
                        c_local_1,
                        c_cast_1,
                        c_smem_1,
                        prev_1,
                        b_smem,
                        ab_full,
                        ab_empty,
                        bias,
                        c,
                        m_start,
                        n_start,
                    )

        return prim_main(
            "_gemm_coop2s",
            _gemm_coop2s_body,
            (((m, k), dtype), ((k, n), dtype)),
            ((m, n), c_dtype),
            ((n,), dtype) if has_bias else None,
        )

    return _gemm_coop2s_func


class GEMMTMAKernel(GEMMOutputMixin, Kernel, GEMMFwdInterface):
    """SM90 dense GEMM ``C = op(A) @ op(B)`` for any ``(trans_a, trans_b)`` layout.

    The default structure is one TMA producer and one WGMMA consumer warpgroup; a
    structure flag in ``config`` (one of ``_STRUCTURE_FLAGS``) or ``split_k > 1`` selects
    another. ``activation="silu_and_mul"`` requires a split-K config and returns
    ``[M, N / 2]``. fp16 / bf16 inputs, fp32 accumulation. The output is ``out_dtype``,
    or the input dtype when it is ``None``; coop2_swap writes the input dtype only.
    Claims only shapes whose operands TMA can address; ``GEMMCpAsyncKernel`` takes the
    rest. A basic, stream, split-K, swap_ab, coop2 or ping-pong program serves every M with
    its :meth:`m_facts`.
    """

    supported_archs: list[int] = [90]

    # The config whose launches are memoized, whether the selector chose it, and the
    # launch of each M: the facts its program is built from and its schedule arguments.
    _launches: tuple[dict, bool, dict] | None = None

    # The config the selector chose at construction; None for a caller's config.
    _selected: dict | None = None

    # The config keys a persistent grid takes per launch rather than per program.
    _SCHEDULE_KEYS = ("group_size_m", "narrow_rows", "narrow_cols")

    _STRUCTURE_FLAGS = (
        "coop2",
        "coop2s",
        "coop2_splitk",
        "coop2_swap",
        "pingpong",
        "simple",
        "stream",
        "swap_ab",
    )

    # The basic tile a board without a calibration runs, and the schema an unflagged
    # caller config fills where the selector picked a config outside that schema.
    _MODAL_CONFIG = {
        "block_m": 128,
        "block_n": 128,
        "block_k": 64,
        "num_stages": 4,
        "panel_size": 16,
        "split_k": 1,
    }

    def init_config(self, config: dict | None = None) -> None:
        """Take a flagged config verbatim, and fill an unflagged one into the basic schema.

        An unflagged config states a basic or split-K tile, so it fills the modal basic tile
        where the selector's config has other keys: a flagged structure's, or the cluster of
        a fill tile.
        """
        if config is not None and any(config.get(f) for f in self._STRUCTURE_FLAGS):
            self.config = dict(config)
            return
        selected = self.default_config
        if config is None:
            self._selected = selected
        elif selected.keys() != self._MODAL_CONFIG.keys():
            selected = self._MODAL_CONFIG
        self.config = (
            selected
            if config is None
            else {k: config[k] if config.get(k) is not None else v for k, v in selected.items()}
        )

    @classmethod
    def refusal(cls, call: GEMMCall) -> str | None:
        if call.k == 0:
            return "the warp-specialized mainloop has no K-tile to run at k=0"
        return tma_misalignment(call.m, call.n, call.k, call.dtype, call.trans_a, call.trans_b)

    @staticmethod
    def _persistent(cfg: dict) -> bool:
        """Whether the launcher runs *cfg* as a coop2 or ping-pong grid: the first structure
        flag of *cfg* in launch order is one of the two."""
        for flag in ("simple", "swap_ab", "stream", "coop2s", "coop2", "coop2_swap", "pingpong"):
            if cfg.get(flag):
                return flag in ("coop2", "pingpong")
        return False

    @classmethod
    def m_facts(cls, cfg: dict, m: int, dtype: torch.dtype, trans_a: bool) -> tuple | None:
        """Return the build-time facts of M, or ``None`` for a structure built for one M.

        Split-K also records a static M when the short grid fills its A loads exactly.
        A config with several flags takes the launcher's first."""
        if cfg.get("simple"):
            return None
        if cfg.get("swap_ab"):
            return ()
        if cfg.get("stream"):
            return (stream_width(m)[0],)
        if cls._persistent(cfg):
            return (_b_eviction(m, 128),)
        if cfg.get("coop2s") or cfg.get("coop2_swap"):
            return None
        if cfg.get("coop2_splitk"):
            block_m = _COOP2_SPLITK_BLOCK_M
            return (block_m, _b_eviction(m, block_m), None)
        a_rows, b_evict = _basic_m_facts(m, cfg, dtype.itemsize, trans_a)
        if cfg.get("split_k", 1) > 1:
            # Keep constant workspace strides when one or two M tiles have no
            # unused A rows. Longer grids and partial loads share runtime M.
            static_m = m if m in (a_rows, 2 * cfg["block_m"]) else None
            return a_rows, b_evict, static_m
        return a_rows, b_evict

    @classmethod
    def entry_for(cls, call: GEMMCall) -> Entry:
        identity, build = _dense_entry(cls, call)
        out_dtype = call.out_dtype or call.dtype
        args = (call.n, call.k, call.trans_a, call.trans_b, out_dtype, call)
        cfg = cls.selected_config(call.m, *args)
        facts = cls.m_facts(cfg, call.m, call.dtype, call.trans_a)
        if facts is None:
            return identity, build
        signature = tuple(sorted(i for i in cfg.items() if i[0] not in cls._SCHEDULE_KEYS))
        return (signature, *identity[1:]), build

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        config: dict | None = None,
        trans_a: bool = False,
        trans_b: bool = False,
        device_index: int | None = None,
        activation: str = "none",
        out_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        if activation not in ("none", "silu_and_mul"):
            raise ValueError("activation must be 'none' or 'silu_and_mul'")
        if activation != "none" and n % 2:
            raise ValueError("silu_and_mul requires an even output width")
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.out_dtype = out_dtype or dtype
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.activation = activation
        self.sm_count = self.build_target.sm_count
        self.init_config(config)
        if activation != "none":
            split_k = self.config.get("split_k", 1)
            # Only the split-K structures reduce through the kernel that fuses the activation.
            unsupported = any(
                self.config.get(flag) for flag in self._STRUCTURE_FLAGS if flag != "coop2_splitk"
            )
            if split_k <= 1 or unsupported:
                raise ValueError("a fused activation requires a split-K GEMM config")

    @classmethod
    def selected_config(
        cls,
        m: int,
        n: int,
        k: int,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        facts: BuildTarget | GEMMCall,
    ) -> dict:
        """The config this kernel runs for these dims on the device *facts* describe: the
        selector's, or the modal basic tile where the selector has none."""
        scored = best_config(
            m,
            n,
            k,
            trans_a,
            trans_b,
            facts.sm_count,
            facts.calibration,
            # The raster group of a persistent tile depends on what L2 holds.
            l2_bytes=facts.l2_bytes,
            out_bytes=out_dtype.itemsize,
        )
        return scored if scored is not None else dict(cls._MODAL_CONFIG)

    @property
    def default_config(self) -> dict:
        return self.selected_config(
            self.m, self.n, self.k, self.trans_a, self.trans_b, self.out_dtype, self.build_target
        )

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        m = a.shape[1] if self.trans_a else a.shape[0]
        cfg = self.config
        memo = self._launches
        # Every distinct M adds a launch. The cap bounds the host memory of a server that sees
        # many token counts; a memo that starts over only recomputes its launches.
        if memo is None or memo[0] is not cfg or len(memo[2]) >= 1024:
            memo = self._launches = (cfg, self._selected == cfg, {})
        launches = memo[2]
        launch = launches.get(m)
        if launch is None:
            launch = self._launch_of(cfg, memo[1], m)
            launches[m] = launch
        rows, facts, schedule = launch
        # The traced build is another program, chosen by the switch at launch.
        build = self.program(self._launcher, trace.enabled, bias is not None, rows, facts)
        biases = () if bias is None else (bias,)
        return build(a, b, *biases, *schedule)

    def _launch_of(self, cfg: dict, selected: bool, m: int) -> tuple:
        """``(rows, facts, schedule)`` of a launch over *m* rows: the row count a structure
        compiles in, else None; the facts its program is built from; and the schedule a
        persistent grid takes at launch, the selector's for *m* where it chose *cfg*, else
        *cfg*'s own, followed by its CTA count, wave count and divisors."""
        facts = self.m_facts(cfg, m, self.dtype, self.trans_a)
        # Only the 32-token shared expert fuses SiLU into the split-K reduction.
        # Keep that reduction specialized and key its launcher by the actual M.
        rows = m if facts is None or self.activation != "none" else None
        if cfg.get("swap_ab") and not cfg.get("simple") and m > SWAP_AB_MPAD:
            raise ValueError(f"the swap_ab tile serves m <= {SWAP_AB_MPAD}, got m={m}")
        if not self._persistent(cfg):
            return rows, facts, ()
        if selected:
            l2_bytes = self.build_target.l2_bytes
            schedule = persistent_schedule(cfg, m, self.n, self.k, self.sm_count, l2_bytes)
        else:
            schedule = tuple(cfg.get(key, 0) for key in self._SCHEDULE_KEYS)
        width = cfg.get("narrow_n", 0)
        group, narrow_rows, narrow_cols = schedule if width else (schedule[0], 0, 0)
        total = narrow_grid(m, self.n, cfg["block_n"], width, narrow_rows, narrow_cols).total_tiles
        # The grid the program launches: every SM for ping-pong (built only without coop2,
        # as in _launcher) or a narrow width, else the fewest CTAs that run the tiles in as
        # many waves.
        sm = self.sm_count
        pingpong = cfg.get("pingpong") and not cfg.get("coop2")
        ctas = sm if pingpong or width else -(-total // -(-total // sm))
        # The raster groups of each section: every row, or the rows above the narrow tiles,
        # and the narrow rows.
        rows_above = -(-m // 128) - (narrow_rows if width else 0)
        tail_cols = -(-(self.n - narrow_cols * width) // cfg["block_n"]) if width else 1
        divisors = [
            *fast_divisor(group),
            *fast_divisor(_last_group(rows_above, group)),
            *fast_divisor(_last_group(narrow_rows, group)),
            *fast_divisor(max(tail_cols, 1)),
            *fast_divisor(max(narrow_cols, 1)),
        ]
        return rows, facts, (*schedule, ctas, -(-total // ctas), *divisors)

    def _launcher(
        self, cfg: dict, traced: bool, has_bias: bool, m: int | None, facts: tuple | None
    ) -> Callable:
        """Build the configured GEMM launcher with optional bias, for *m* rows where the
        structure compiles M in, else for the Ms with *facts*.

        Split-K launchers include the FP32 reduction. Tracing is available only
        for the default decomposition."""
        n, k, trans_a, trans_b, dtype, out = (
            self.n,
            self.k,
            self.trans_a,
            self.trans_b,
            self.dtype_str,
            self.out_dtype_str,
        )
        if cfg.get("simple"):
            return _gemm_simple_kernel(m, n, k, trans_a, trans_b, dtype, has_bias, out)(
                cfg["block_m"],
                cfg["block_n"],
                cfg["block_k"],
                cfg["num_stages"],
                cfg.get("threads", 128),
                cfg.get("panel_size", 8),
                cfg.get("cluster_m", 1),
            )
        if cfg.get("swap_ab"):
            return _gemm_swap_ab_kernel(n, k, trans_a, trans_b, dtype, has_bias, out)(
                cfg["block_nn"], cfg["block_k"], cfg["num_stages"]
            )
        if cfg.get("stream"):
            (mpad,) = facts
            return _gemm_stream_kernel(mpad, n, k, trans_a, trans_b, dtype, has_bias, out)(
                cfg["block_k"], cfg["num_stages"], cfg["blocks"]
            )
        if cfg.get("coop2s"):
            return _gemm_coop2s_kernel(
                m,
                n,
                k,
                trans_a,
                trans_b,
                dtype,
                has_bias=has_bias,
                out_dtype=out,
            )(cfg["block_n"], cfg["block_k"], cfg["num_stages"])
        if cfg.get("coop2"):
            (b_evict,) = facts
            return _gemm_coop2_kernel(
                n,
                k,
                trans_a,
                trans_b,
                dtype,
                sm_count=self.sm_count,
                has_bias=has_bias,
                out_dtype=out,
            )(
                block_n=cfg["block_n"],
                block_k=cfg["block_k"],
                num_stages=cfg["num_stages"],
                stage_n=cfg.get("stage_n", 0),
                narrow_n=cfg.get("narrow_n", 0),
                b_evict=b_evict,
            )
        if cfg.get("coop2_swap"):
            return _gemm_coop2_swap_kernel(
                m,
                n,
                k,
                trans_a,
                trans_b,
                dtype,
                sm_count=self.sm_count,
                has_bias=has_bias,
                out_dtype=out,
            )(
                cfg["block_n"],
                cfg["num_stages"],
                cfg["group_size_m"],
                cfg.get("narrow_n", 0),
                tuple(cfg.get("row_mix", ())),
            )
        if cfg.get("pingpong"):
            (b_evict,) = facts
            return _gemm_pingpong_kernel(
                n,
                k,
                trans_a,
                trans_b,
                dtype,
                sm_count=self.sm_count,
                has_bias=has_bias,
                out_dtype=out,
            )(
                block_n=cfg["block_n"],
                block_k=cfg["block_k"],
                num_stages=cfg["num_stages"],
                stage_n=cfg.get("stage_n", 0),
                epi_bufs=cfg.get("epi_bufs", 1),
                narrow_n=cfg.get("narrow_n", 0),
                b_evict=b_evict,
            )
        coop2 = bool(cfg.get("coop2_splitk"))
        split_k = cfg["split_k"] if coop2 else cfg.get("split_k", 1)
        if coop2 or split_k > 1:
            a_rows, b_evict, static_m = facts
            mainloop, reduce_ = _splitk_pair(
                n,
                k,
                trans_a,
                trans_b,
                dtype,
                coop2,
                0 if coop2 else cfg["block_m"],
                cfg["block_n"],
                cfg["block_k"],
                cfg["num_stages"],
                0 if coop2 else cfg["panel_size"],
                split_k,
                self.activation,
                has_bias,
                out,
                a_rows=a_rows,
                b_evict=b_evict,
                static_m=m if self.activation != "none" else static_m,
            )
            out_n = n // 2 if self.activation != "none" else n
            mainloop, reduce_ = CompiledProgram(mainloop), CompiledProgram(reduce_)
            out_dtype = self.out_dtype

            def splitk(a: torch.Tensor, b: torch.Tensor, *bias: torch.Tensor) -> torch.Tensor:
                rows = a.shape[1] if trans_a else a.shape[0]
                c = torch.empty((rows, out_n), dtype=out_dtype, device=a.device)
                reduce_(mainloop(a, b), *bias, c)
                return c

            return splitk
        main_cfg = {key: value for key, value in cfg.items() if key != "split_k"}
        a_rows, b_evict = facts
        compiled = _gemm_kernel(
            n,
            k,
            trans_a,
            trans_b,
            dtype,
            traced=traced,
            has_bias=has_bias,
            out_dtype=out,
        )(**main_cfg, a_rows=a_rows, b_evict=b_evict)
        if not is_traced(compiled):
            return compiled
        launch = CompiledProgram(compiled)
        layout = f"{'T' if trans_a else 'N'}{'T' if trans_b else 'N'}"

        def traced_launch(a: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
            rows = a.shape[1] if trans_a else a.shape[0]
            stem = f"gemm_{rows}x{n}x{k}_{layout}_{dtype}"
            return trace.run(launch, (a, *args), stem=stem, traced=True)

        return traced_launch


@target_cache(maxsize=32)
def _gemm_small_batch_kernel(
    m: int, n: int, k: int, dtype: str = "float16", bias_len: int = 0, out_dtype: str | None = None
) -> Callable:
    """Small-M NT GEMM reusing each streamed B tile across all M rows, reducing over K
    on CUDA cores.

    A nonzero *bias_len* builds the program taking ``bias[bias_len]`` before C, added to
    each fp32 sum after the K reduction: ``n`` adds one per column, 1 adds ``bias[0]``
    to every output. C is *out_dtype*, or *dtype* when it is ``None``.

    Returns:
        JIT factory taking ``(block_n, reduce_threads, num_stages)`` and producing C."""
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    flags = [
        *CUDA_BF16_COMPILE_FLAGS,
        *(csrc_include("streaming_load.h") if bias_len else ()),
    ]

    @tilelang.jit(out_idx=[-1], compile_flags=flags)
    def _gemm_small_batch_func(
        block_n: int = 1,
        reduce_threads: int = 128,
        num_stages: int = 4,
    ) -> Callable:
        tile_k = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
        block_k = reduce_threads * tile_k
        b_evict = "evict_first"  # one N range per CTA, so B is read once

        @T.macro
        def _gemm_small_batch_body(a, b, bias, c):
            with T.Kernel(T.ceildiv(n, block_n), threads=(reduce_threads, block_n)) as bn:
                tk = T.get_thread_binding(0)
                tn = T.get_thread_binding(1)
                c_accum = T.alloc_local((m,), accum_dtype)
                T.clear(c_accum)
                if bias_len:
                    col = 0 if bias_len == 1 else T.min(bn * block_n + tn, n - 1)
                    bias_value = T.alloc_local((1,), accum_dtype)
                    bias_value[0] = T.cast(0, accum_dtype)
                    if tk == 0:
                        bias_value[0] = T.call_extern(
                            accum_dtype, "tileops::load_before_barrier_f32", T.address_of(bias[col])
                        )
                b_shared = T.alloc_shared((block_n, block_k), dtype)
                a_local = T.alloc_local((m, tile_k), dtype)

                for bk in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):
                    T.copy(
                        b[bn * block_n, bk * block_k],
                        b_shared,
                        disable_tma=True,
                        eviction_policy=b_evict,
                    )
                    for mi in T.serial(m):
                        for _k in T.vectorized(tile_k):
                            a_local[mi, _k] = a[mi, bk * block_k + tk * tile_k + _k]
                    for mi in T.serial(m):
                        for _k in T.serial(tile_k):
                            c_accum[mi] += a_local[mi, _k].astype(accum_dtype) * b_shared[
                                tn, tk * tile_k + _k
                            ].astype(accum_dtype)

                c_reduced = T.alloc_local((1,), accum_dtype)
                for mi in T.serial(m):
                    with T.attr(
                        T.comm_reducer(lambda x, y: x + y, [T.Cast(accum_dtype, 0)]),
                        "reduce_scope",
                        T.reinterpret(T.uint64(0), dtype="handle"),
                    ):
                        T.evaluate(
                            T.tvm_thread_allreduce(
                                T.uint32(1), c_accum[mi], True, c_reduced[0], tk, dtype="handle"
                            )
                        )
                    # block_n need not divide n.
                    if bn * block_n + tn < n:
                        if bias_len:
                            if tk == 0:
                                c[mi, bn * block_n + tn] = c_reduced[0] + bias_value[0]
                        else:
                            c[mi, bn * block_n + tn] = c_reduced[0]

        return prim_main(
            "_gemm_small_batch",
            _gemm_small_batch_body,
            (((m, k), dtype), ((n, k), dtype)),
            ((m, n), c_dtype),
            ((bias_len,), dtype) if bias_len else None,
        )

    return _gemm_small_batch_func


@target_cache(maxsize=32)
def _gemv_row_kernel(
    n: int,
    k: int,
    dtype: str = "float16",
    bias_len: int = 0,
    out_dtype: str | None = None,
    pdl: bool = False,
) -> Callable:
    """One-row GEMV, ``c[0, :] = a[0, :] @ b.T``, each row split over ``split`` warps.

    A row's products are added in the order :func:`_gemm_small_batch_kernel` adds them with
    ``reduce_threads`` threads, so both give the same bits: ring lane ``t`` sums K positions
    ``[i * reduce_threads * 8 + t * 8, +8)`` in order of ``i``, each warp of lanes folds its
    sums from the farthest lane, and the warps' sums are added pairwise from the farthest.
    Each of a row's warps stands in for ``reduce_threads / 32 / split`` of the ring's warps:
    its lanes load their 16-byte slices straight into registers, ``depth / split`` slices a
    burst, and a split row's warps hand their sums to its first warp through shared memory.
    An unsplit warp holds ``rows`` rows. A warp unrolls its bursts where
    :func:`gemv_unrolled` says it fits. A build asks ptxas for the blocks an SM
    :func:`gemv_row_bound` gives it. Buffer extents predicate the K-tail loads, which read
    zero. A nonzero *bias_len* adds ``bias[col]``, or ``bias[0]`` at 1, after the reduction;
    C is *out_dtype*, or *dtype* when it is ``None``. Under *pdl* every thread first lets the
    next kernel launch, then waits for the previous one: ``b`` is read after the wait too,
    since loading it before slowed decode seams.

    Returns:
        JIT factory taking ``(reduce_threads, warps, rows, depth, split)`` and producing C:
        ``reduce_threads`` a power-of-two number of warps, ``split`` a divisor of it and of
        ``warps``, ``depth`` a multiple of ``reduce_threads / 32``, and ``rows`` 1 when a
        row is split.
    """
    accum_dtype = "float"
    c_dtype = out_dtype or dtype
    vec = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
    flags = [*CUDA_BF16_COMPILE_FLAGS]

    @tilelang.jit(out_idx=[-1], compile_flags=flags)
    def _gemv_row_func(
        reduce_threads: int = 128, warps: int = 1, rows: int = 1, depth: int = 32, split: int = 1
    ) -> Callable:
        groups = reduce_threads // WARP_LANES
        if reduce_threads % WARP_LANES or groups & (groups - 1) or depth % groups:
            raise ValueError(
                f"reduce_threads {reduce_threads} must be a power-of-two number of warps and "
                f"depth {depth} a multiple of it"
            )
        if groups % split or warps % split or (split > 1 and rows > 1):
            raise ValueError(
                f"split {split} must divide the {groups} reduction warps and the {warps} "
                "warps of a block, and a split row is its warps' only row"
            )
        own = groups // split
        block_k = reduce_threads * vec
        slices = -(-k // block_k) * own
        burst = min(depth // split, slices)
        bursts, tail = divmod(slices, burst)
        unrolled = gemv_unrolled(k % vec == 0, rows * slices)
        tile_rows = warps // split * rows
        folds = tuple(groups >> (i + 1) for i in range(groups.bit_length() - 1))
        blocks = gemv_row_bound(reduce_threads, warps, rows, depth, split)

        def slice_col(s, part, lane):
            return (s // own) * block_k + ((part * own + s % own) * WARP_LANES + lane) * vec

        @T.macro
        def load_slice(b, b_local, row0, col, j):
            for r in T.unroll(rows, explicit=True):
                row = T.min(row0 + r, n - 1)
                for e in T.vectorized(vec):
                    b_local[r, j, e] = b[row, col + e]

        @T.macro
        def add_slice(a, b_local, acc, col, j):
            a_local = T.alloc_local((vec,), dtype)
            for e in T.vectorized(vec):
                a_local[e] = a[0, col + e]
            for r in T.unroll(rows, explicit=True):
                for e in T.unroll(vec, explicit=True):
                    acc[r * own + j % own] = acc[r * own + j % own] + T.cast(
                        a_local[e], accum_dtype
                    ) * T.cast(b_local[r, j, e], accum_dtype)

        @T.macro
        def write_row(c, bias, total, row):
            if bias_len:
                col_bias = 0 if bias_len == 1 else row
                c[0, row] = T.cast(total + T.cast(bias[col_bias], accum_dtype), c_dtype)
            else:
                c[0, row] = T.cast(total, c_dtype)

        @T.macro
        def _gemv_row_body(a, b, bias, c):
            with T.Kernel(T.ceildiv(n, tile_rows), threads=warps * WARP_LANES) as bx:
                if blocks:
                    T.annotate_min_blocks_per_sm(blocks)
                if pdl:
                    T.pdl_trigger()
                    T.pdl_sync()
                tx = T.get_thread_binding(0)
                lane = tx % WARP_LANES
                part = tx // WARP_LANES % split
                row0 = bx * tile_rows + tx // WARP_LANES // split * rows
                b_local = T.alloc_local((rows, burst, vec), dtype)
                acc = T.alloc_local((rows * own,), accum_dtype)
                T.clear(acc)
                for j in T.unroll(burst, explicit=True):
                    load_slice(b, b_local, row0, slice_col(j, part, lane), j)
                if bursts > 1:
                    for ib in (T.unroll if unrolled else T.serial)(bursts - 1):
                        for j in T.unroll(burst, explicit=True):
                            add_slice(a, b_local, acc, slice_col(ib * burst + j, part, lane), j)
                            load_slice(
                                b, b_local, row0, slice_col((ib + 1) * burst + j, part, lane), j
                            )
                for j in T.unroll(burst, explicit=True):
                    add_slice(a, b_local, acc, slice_col((bursts - 1) * burst + j, part, lane), j)
                    if j < tail:
                        load_slice(b, b_local, row0, slice_col(bursts * burst + j, part, lane), j)
                if tail:
                    for j in T.unroll(tail, explicit=True):
                        add_slice(a, b_local, acc, slice_col(bursts * burst + j, part, lane), j)
                warp_reduce(acc, lambda x, y: x + y, count=rows * own, high_first=True)
                if split == 1:
                    for r in T.unroll(rows, explicit=True):
                        for fold in folds:
                            for g in T.unroll(fold, explicit=True):
                                acc[r * groups + g] = (
                                    acc[r * groups + g] + acc[r * groups + g + fold]
                                )
                        if lane == 0 and row0 + r < n:
                            write_row(c, bias, acc[r * groups], row0 + r)
                else:
                    sums = T.alloc_shared((tile_rows, groups), accum_dtype)
                    if lane == 0:
                        for g in T.unroll(own, explicit=True):
                            sums[tx // WARP_LANES // split, part * own + g] = acc[g]
                    T.sync_threads()
                    if part == 0 and lane == 0:
                        tree = T.alloc_local((groups,), accum_dtype)
                        for g in T.unroll(groups, explicit=True):
                            tree[g] = sums[tx // WARP_LANES // split, g]
                        for fold in folds:
                            for g in T.unroll(fold, explicit=True):
                                tree[g] = tree[g] + tree[g + fold]
                        if row0 < n:
                            write_row(c, bias, tree[0], row0)

        return prim_main(
            "_gemv_row",
            _gemv_row_body,
            (((1, k), dtype), ((n, k), dtype)),
            ((1, n), c_dtype),
            ((bias_len,), dtype) if bias_len else None,
        )

    return _gemv_row_func


class GemvKernel(GEMMOutputMixin, Kernel, GEMMFwdInterface):
    """GEMV and two-row GEMM on :func:`_gemm_small_batch_kernel`.

    Serves three bands: the two layouts a vector operand can take, and SM90 ``m == 2``
    NT calls where ``two_row_gemv_wins``. On SM90, a one-row band over rows
    ``gemv_registers`` admits reads them into registers with :func:`_gemv_row_kernel`,
    which adds a row's products in the ring's order, so a row's bits do not depend on the
    body.

    Args:
        band: Which band this instance serves, one of :attr:`BANDS`.
        dtype: Input torch dtype (fp16 / bf16); fp32 accumulation.
        device_index: Device whose SM count and name pick the config.
        out_dtype: Output torch dtype; ``None`` for *dtype*.
        pdl: Whether the ``lhs_row`` band's register body launches as a programmatic
            dependent launch on SM90; the other bands and the staged ring never do, as each of
            the ring's CTA waves would pay the wait.
    """

    supported_archs: list[int] = [89, 90]
    # A vector operand is TMA-addressable as often as any other shape, so this band
    # overlaps the warp-specialized kernel; reducing over K on CUDA cores wins there.
    preferred_over = frozenset({"gemm_tma"})

    #: The bands this class serves. ``lhs_row`` and ``rhs_col`` name the vector
    #: operand; ``lhs_rows`` is the two-row NT band.
    BANDS: tuple[str, ...] = ("lhs_row", "rhs_col", "lhs_rows")

    @classmethod
    def band_for(cls, call: GEMMCall) -> str | None:
        """The band serving *call*, or ``None`` when this class does not serve it.

        A vector operand is ``a`` as a single row with ``b`` transposed, or ``b`` as a
        single column with neither transposed; the other two layouts have no GEMV form.
        """
        if call.trans_a:
            return None
        if call.m == 1 and call.trans_b:
            return "lhs_row"
        if call.n == 1 and not call.trans_b:
            return "rhs_col"
        # The two-row crossover is calibrated on SM90 only.
        if call.arch != 90 or not call.trans_b or call.m != 2:
            return None
        if not two_row_gemv_wins(call.n, call.k, call.sm_count, call.calibration):
            return None
        return "lhs_rows"

    @classmethod
    def refusal(cls, call: GEMMCall) -> str | None:
        if cls.band_for(call) is None:
            return "no GEMV band serves this shape"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GEMMCall) -> Entry:
        """The cache identity and the thunk that builds this class for *call*.

        The device is in the identity: the ``lhs_rows`` band's config reads its SM count.
        """
        index = call.device_index
        band = cls.band_for(call)
        identity = (band, call.m, call.n, call.k, call.dtype, call.out_dtype, index, call.pdl)
        return identity, lambda: cls(
            band,
            call.m,
            call.n,
            call.k,
            call.dtype,
            device_index=index,
            out_dtype=call.out_dtype,
            pdl=call.pdl,
        )

    def __init__(
        self,
        band: str,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        device_index: int | None = None,
        out_dtype: torch.dtype | None = None,
        pdl: bool = False,
    ) -> None:
        super().__init__(device_index=device_index)
        if band not in self.BANDS:
            raise ValueError(f"{type(self).__name__} serves bands {self.BANDS}, got {band!r}")
        self.band = band
        # Programmatic dependent launch is an SM90 feature, taken by the one-row band only.
        self.pdl = pdl and band == "lhs_row" and self.build_target.arch >= 90
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.out_dtype = out_dtype or dtype
        # What the body produces: the other operand's free dim, one row per row of ``a``.
        self.rows, self.out_len = (
            (m, n) if band == "lhs_rows" else (1, n if band == "lhs_row" else m)
        )
        self.kernel = self._builder(bias_len=0)
        self.init_config()

    @functools.cached_property
    def staged(self) -> bool:
        """Whether this instance runs the staged ring rather than the register body: the
        two-row band does, and a one-row call does off SM90, where the register body was
        calibrated, when the ring can copy its rows, or where ``gemv_registers`` keeps it."""
        if self.band == "lhs_rows":
            return True
        if self.build_target.arch != 90 and gemv_ring_copies(self.k):
            return True
        return not gemv_registers(self.out_len, self.k, self.build_target.sm_count, self.dtype_str)

    def _builder(self, bias_len: int) -> Callable:
        """The JIT factory of this band's body, taking ``bias[bias_len]`` when nonzero."""
        if self.staged:
            return _gemm_small_batch_kernel(
                self.rows,
                self.out_len,
                self.k,
                self.dtype_str,
                bias_len=bias_len,
                out_dtype=self.out_dtype_str,
            )
        return _gemv_row_kernel(
            self.out_len,
            self.k,
            self.dtype_str,
            bias_len=bias_len,
            out_dtype=self.out_dtype_str,
            pdl=self.pdl,
        )

    @property
    def default_config(self) -> dict:
        if self.band == "lhs_rows":
            return small_batch_config(self.n, self.k, self.build_target.sm_count)
        return gemv_config(
            self.out_len,
            self.k,
            self.build_target.sm_count,
            registers=not self.staged,
            dtype=self.dtype_str,
        )

    @property
    def autotune_configs(self) -> list[dict]:
        """Configs within the block's thread cap. The staged ring's ``B`` stages, 8 K
        elements of 2 bytes per reduce thread and stage, fit the shared-memory budget. In
        registers a row is split over its ``reduce_threads / 32`` warps or held whole by
        one; two rows a warp take bursts of 8 slices, as deeper ones reach the register cap."""
        if self.band == "lhs_rows":
            thread_counts, block_ns, stage_counts = (32, 64, 128), (1, 2, 4), (2, 3, 4, 5)
        elif self.staged:
            thread_counts, block_ns, stage_counts = (
                (32, 64, 128, 256),
                (1, 2, 4, 8, 16),
                (1, 2, 3, 4, 5, 6),
            )
        else:
            return [
                {"reduce_threads": rt, "warps": w, "rows": rows, "depth": depth, "split": split}
                for rt in (32, 64, 128, 256)
                for split in sorted({1, rt // WARP_LANES})
                for w in (split, 2 * split, 4 * split)
                for rows, depth in ((1, 16), (1, 32), (2, 8))
                if split == 1 or rows == 1
            ]
        smem_cap = self.build_target.smem_budget
        return [
            {"block_n": bn, "reduce_threads": rt, "num_stages": ns}
            for rt in thread_counts
            for bn in block_ns
            if rt * bn <= MAX_BLOCK_THREADS
            for ns in stage_counts
            if bn * rt * 8 * 2 * ns <= smem_cap
        ]

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        kernel = self.program(self._compile, bias is not None)
        biases = () if bias is None else (bias,)
        if self.band == "lhs_rows":
            return kernel(a, b, *biases)
        vector, matrix = (a, b) if self.band == "lhs_row" else (b, a)
        out = kernel(vector.reshape(1, -1).contiguous(), matrix, *biases)
        return out.reshape(1, self.n) if self.band == "lhs_row" else out.reshape(self.m, 1)

    def _compile(self, cfg: dict, has_bias: bool) -> Callable:
        """Compile this band's body with optional column bias.

        The ``rhs_col`` band broadcasts ``bias[0]`` over its output column."""
        builder = self._builder(self.n) if has_bias else self.kernel
        if self.staged:
            return builder(cfg["block_n"], cfg["reduce_threads"], cfg["num_stages"])
        return builder(cfg["reduce_threads"], cfg["warps"], cfg["rows"], cfg["depth"], cfg["split"])


@target_cache(maxsize=32)
def _gemm_basic_kernel(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Pipelined dense GEMM ``C = op(A) @ op(B)`` for any tensor-core target.

    All four ``(trans_a, trans_b)`` layouts; compiles on sm80 / sm86 / sm89 / sm90.
    *has_bias* builds a ``split_k == 1`` program taking ``bias[n]`` before C; split
    slices leave the bias to the reduction. A ``split_k == 1`` C is *out_dtype*, or
    *dtype* when it is ``None``; ``split_k > 1`` writes fp32 ``[split_k, m, n]``.
    """
    accum_dtype = "float"
    c_dtype = out_dtype or dtype

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _gemm_basic_func(
        block_m: int = 64,
        block_n: int = 64,
        block_k: int = 64,
        num_stages: int = 2,
        threads: int = 128,
        split_k: int = 1,
    ) -> Callable:
        # Built here, not closed over: the autotuner refuses a closure that holds a tuple.
        a_shape = (k, m) if trans_a else (m, k)
        b_shape = (n, k) if trans_b else (k, n)
        # SMEM tile shapes follow the storage layout; the T.gemm transpose
        # flags reconcile them with the logical (M,K) x (K,N) contraction.
        a_tile = (block_k, block_m) if trans_a else (block_m, block_k)
        b_tile = (block_n, block_k) if trans_b else (block_k, block_n)
        n_exact = n % block_n == 0
        k_tiles = T.ceildiv(k, block_k)
        if split_k < 1 or k_tiles % split_k:
            raise ValueError("split_k must divide the K tile count")
        if split_k > 1 and (m % block_m or not n_exact or k % block_k):
            raise ValueError("split-K basic GEMM requires exact M/N/K tiles")
        k_slice = k_tiles // split_k
        output_shape = (m, n) if split_k == 1 else (split_k, m, n)
        output_dtype = c_dtype if split_k == 1 else accum_dtype

        @T.macro
        def _gemm_basic_body(a, b, bias, c):
            with T.Kernel(
                T.ceildiv(n, block_n), T.ceildiv(m, block_m), split_k, threads=threads
            ) as (
                bx,
                by,
                bz,
            ):
                a_smem = T.alloc_shared(a_tile, dtype)
                b_smem = T.alloc_shared(b_tile, dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)

                smem = [a_smem, b_smem]
                if split_k == 1:
                    c_smem = T.alloc_shared((block_m, block_n), c_dtype)
                    smem.append(c_smem)
                T.annotate_layout({buf: tilelang.layout.make_swizzled_layout(buf) for buf in smem})

                T.use_swizzle(10, enable=True)

                T.clear(c_local)
                m_start = by * block_m
                n_start = bx * block_n

                for ki in T.Pipelined(k_slice, num_stages=num_stages):
                    k_start = (bz * k_slice + ki) * block_k
                    # M/N tail reads land in c_local rows/cols that the epilogue guard
                    # skips; T.copy zero-fills a K tail.
                    if trans_a:
                        T.copy(
                            a[k_start : k_start + block_k, m_start : m_start + block_m],
                            a_smem,
                        )
                    else:
                        T.copy(
                            a[m_start : m_start + block_m, k_start : k_start + block_k],
                            a_smem,
                        )
                    if trans_b:
                        T.copy(
                            b[n_start : n_start + block_n, k_start : k_start + block_k],
                            b_smem,
                            eviction_policy="evict_first" if split_k > 1 else None,
                        )
                    elif n_exact:
                        T.copy(
                            b[k_start : k_start + block_k, n_start : n_start + block_n],
                            b_smem,
                        )
                    else:
                        # NN with an N tail: the b tile's N rows can be narrower than
                        # the 4/8/16-byte cp_async accesses, so mask the copy instead.
                        for i, j in T.Parallel(block_k, block_n):
                            b_smem[i, j] = T.if_then_else(
                                n_start + j < n,
                                b[k_start + i, n_start + j],
                                T.cast(0, dtype),
                            )
                    T.gemm(
                        a_smem,
                        b_smem,
                        c_local,
                        transpose_A=trans_a,
                        transpose_B=trans_b,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                if split_k == 1:
                    if has_bias:
                        _add_bias(c_local, bias, n_start, n)
                    T.copy(c_local, c_smem)
                    for i, j in T.Parallel(block_m, block_n):
                        if m_start + i < m and n_start + j < n:
                            c[m_start + i, n_start + j] = c_smem[i, j]
                else:
                    T.copy(
                        c_local,
                        c[
                            bz,
                            m_start : m_start + block_m,
                            n_start : n_start + block_n,
                        ],
                    )

        return prim_main(
            "_gemm_basic",
            _gemm_basic_body,
            ((a_shape, dtype), (b_shape, dtype)),
            (output_shape, output_dtype),
            ((n,), dtype) if has_bias and split_k == 1 else None,
        )

    return _gemm_basic_func


class GEMMCpAsyncKernel(GEMMOutputMixin, Kernel, GEMMFwdInterface):
    """Pipelined dense GEMM ``C = op(A) @ op(B)`` for any ``(trans_a, trans_b)`` layout,
    sm80+.

    The general implementation: it loads through ``cp.async``, which addresses any
    extent, so it serves every shape no other kernel claims. fp16 / bf16 inputs, fp32
    accumulation, an output in ``out_dtype`` or, when it is ``None``, the input dtype.
    M / N / K need not be multiples of the block sizes. A config with ``split_k > 1``
    returns the reduced ``[M, N]`` result and requires exact M / N / K tiles.
    """

    supported_archs: list[int] = [80, 86, 89, 90]
    general = True

    @staticmethod
    def _narrow_row(axis: str, extent: int, dtype: torch.dtype) -> str | None:
        """Why an operand row of *extent* elements along *axis* is too narrow for one
        vectorized load, or ``None``.

        ``_gemm_basic_kernel`` loads each operand's innermost (contiguous) dimension in
        4-byte units, so a row shorter than that is rejected by the backend. K need not be
        16-aligned beyond this — the backend zero-pads K tails.
        """
        if extent * dtype.itemsize >= 4:
            return None
        return (
            f"the pipelined mainloop loads its innermost dimension in 4-byte units, so "
            f"{axis} must span at least one; {axis}={extent} of a {dtype.itemsize}-byte "
            f"dtype does not"
        )

    @classmethod
    def refusal(cls, call: GEMMCall) -> str | None:
        # At k=0 the operands hold no element and the mainloop runs no K step, so no row is
        # loaded and the program writes the bias, or zeros.
        if call.k == 0:
            return None
        reason = cls._narrow_row("k", call.k, call.dtype)
        if reason is None:
            return None
        # A transposed A and non-transposed B have contiguous M and N axes;
        # a short contraction does not make their physical rows short.
        a_row = ("m", call.m) if call.trans_a else ("k", call.k)
        b_row = ("k", call.k) if call.trans_b else ("n", call.n)
        return cls._narrow_row(*min(a_row, b_row, key=lambda row: row[1]), call.dtype)

    @classmethod
    def entry_for(cls, call: GEMMCall) -> Entry:
        return _dense_entry(cls, call)

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        config: dict | None = None,
        trans_a: bool = False,
        trans_b: bool = False,
        device_index: int | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.out_dtype = out_dtype or dtype
        self.trans_a = trans_a
        self.trans_b = trans_b

        self.kernel = _gemm_basic_kernel(
            m, n, k, trans_a, trans_b, self.dtype_str, out_dtype=self.out_dtype_str
        )

        self.init_config(config)

    @property
    def default_config(self) -> dict:
        return {
            "block_m": 64,
            "block_n": 64,
            # The widest K step that divides k; otherwise 16, the mma.sync floor, whose K
            # tail the loads zero-fill.
            "block_k": ([bk for bk in (64, 32) if self.k % bk == 0] or [16])[0],
            "num_stages": 2,
            "threads": 128,
            "split_k": 1,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        return [
            {
                "block_m": bm,
                "block_n": bn,
                "block_k": bk,
                "num_stages": ns,
                "threads": 128,
                "split_k": 1,
            }
            for bm in [64, 128]
            for bn in [64, 128]
            for bk in ([step for step in (64, 32) if self.k % step == 0] or [16])
            for ns in [2, 3, 4]
        ]

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        biases = () if bias is None else (bias,)
        return self.program(self._launcher, bias is not None)(a, b, *biases)

    def _launcher(self, cfg: dict, has_bias: bool) -> Callable:
        """Build the pipelined GEMM launcher with optional bias.

        Split-K bias is applied once in the FP32 reduction."""
        split_k = cfg.get("split_k", 1)
        builder = self.kernel
        out = self.out_dtype_str
        if has_bias and split_k == 1:
            builder = _gemm_basic_kernel(
                self.m, self.n, self.k, self.trans_a, self.trans_b, self.dtype_str, has_bias, out
            )
        mainloop = builder(**cfg)
        if split_k == 1:
            return mainloop
        mainloop = CompiledProgram(mainloop)
        reduce_ = CompiledProgram(
            splitk_reduce_kernel(
                split_k, self.m, self.n, self.dtype_str, has_bias=has_bias, out_dtype=out
            )()
        )
        m, n, out_dtype = self.m, self.n, self.out_dtype

        def split(a: torch.Tensor, b: torch.Tensor, *bias: torch.Tensor) -> torch.Tensor:
            result = mainloop(a, b)
            output = a.new_empty((m, n), dtype=out_dtype)
            reduce_(result, *bias, output)
            return output

        return split
