import dataclasses
from collections.abc import Callable

import tilelang
import torch
from tilelang import language as T

from tileops._kernels.autotune import candidate_busy_ms, tune_launch
from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import BF16_SPLIT_EXP2_SPAN, LOG2E
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.linear_attention.call_spec import (
    GLAChunkCall,
    GLAChunkFwdInterface,
    head_count_refusal,
)
from tileops._kernels.linear_attention.gla.call_spec import PASS_CONFIGS


@T.macro
def chunk_gate_cumsum(g_s, g_cumsum_s, chunk_size: int, dim_k: int, threads: int, dtype: str):
    """The in-chunk cumulative sum of the gate into ``g_cumsum_s``.

    A 16-bit gate is summed on tensor cores as the lower-triangular ones times g, exact
    products into a float32 accumulator. A float32 gate would round to TF32 there, so it is
    summed in order, one key channel a thread.
    """
    if dtype == "float32":
        tx = T.get_thread_binding()
        running = T.alloc_local([1], "float32")
        T.sync_threads()
        for i_r in T.serial(T.ceildiv(dim_k, threads)):
            i_k = i_r * threads + tx
            if i_k < dim_k:
                running[0] = 0.0
                for i_t in T.serial(chunk_size):
                    running[0] = running[0] + g_s[i_t, i_k]
                    g_cumsum_s[i_t, i_k] = running[0]
        T.sync_threads()
    else:
        lower_s = T.alloc_shared([chunk_size, chunk_size], dtype)
        for i_t, i_j in T.Parallel(chunk_size, chunk_size):
            lower_s[i_t, i_j] = T.cast(T.if_then_else(i_j <= i_t, 1.0, 0.0), dtype)
        running = T.alloc_fragment([chunk_size, dim_k], "float32")
        T.clear(running)
        T.gemm(lower_s, g_s, running)
        T.copy(running, g_cumsum_s)


@target_cache(maxsize=32)
def gla_chunk_update_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    dtype: str,
    backward: bool = False,
    scale: float = 1.0,
) -> Callable:
    """Each chunk's last gate cumsum and update: forward (k * exp(g_last - g))^T v, backward
    scale * (q * exp(g))^T do."""
    accum_dtype = "float32"
    num_chunks = seq_len // chunk_size

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs=PASS_CONFIGS,
    )
    def _update_func(threads=128):
        @T.macro
        def body(bx, a, b, g, update, g_last, g_s, g_cumsum_s, b_s, a_gated_s):
            # a is k (forward) or q (backward); b is v or do.
            i_b = bx // (heads * num_chunks)
            i_h = (bx // num_chunks) % heads
            i_c = bx % num_chunks
            start = i_c * chunk_size

            T.copy(g[i_b, start : start + chunk_size, i_h, :], g_s, disable_tma=True)
            T.copy(b[i_b, start : start + chunk_size, i_h, :], b_s, disable_tma=True)
            chunk_gate_cumsum(g_s, g_cumsum_s, chunk_size, dim_k, threads, dtype)

            for i_t, i_k in T.Parallel(chunk_size, dim_k):
                a_gated_s[i_t, i_k] = T.cast(
                    T.cast(a[i_b, start + i_t, i_h, i_k], accum_dtype)
                    # The gate exponent of row i_t: g (backward) or g_last - g (forward).
                    * T.exp2(
                        (
                            g_cumsum_s[i_t, i_k]
                            if backward
                            else g_cumsum_s[chunk_size - 1, i_k] - g_cumsum_s[i_t, i_k]
                        )
                        * LOG2E
                    ),
                    dtype,
                )
            acc = T.alloc_fragment([dim_k, dim_v], accum_dtype)
            T.clear(acc)
            T.gemm(a_gated_s, b_s, acc, transpose_A=True)
            if backward:
                for i_k, i_v in T.Parallel(dim_k, dim_v):
                    update[i_b, i_c, i_h, i_k, i_v] = acc[i_k, i_v] * scale
            else:
                T.copy(acc, update[i_b, i_c, i_h, :, :])
            for i_k in T.Parallel(dim_k):
                g_last[i_b, i_c, i_h, i_k] = g_cumsum_s[chunk_size - 1, i_k]

        # The parameter and shared buffer names are the generated kernel's names.
        if backward:

            @T.prim_func
            def _main(
                q: T.Tensor([batch, seq_len, heads, dim_k], dtype),
                do: T.Tensor([batch, seq_len, heads, dim_v], dtype),
                g: T.Tensor([batch, seq_len, heads, dim_k], dtype),
                update: T.Tensor([batch, num_chunks, heads, dim_k, dim_v], accum_dtype),
                g_last: T.Tensor([batch, num_chunks, heads, dim_k], accum_dtype),
            ):
                with T.Kernel(batch * heads * num_chunks, threads=threads) as bx:
                    g_s = T.alloc_shared([chunk_size, dim_k], dtype)
                    g_cumsum_s = T.alloc_shared([chunk_size, dim_k], accum_dtype)
                    do_s = T.alloc_shared([chunk_size, dim_v], dtype)
                    q_gated_s = T.alloc_shared([chunk_size, dim_k], dtype)
                    body(bx, q, do, g, update, g_last, g_s, g_cumsum_s, do_s, q_gated_s)

        else:

            @T.prim_func
            def _main(
                k: T.Tensor([batch, seq_len, heads, dim_k], dtype),
                v: T.Tensor([batch, seq_len, heads, dim_v], dtype),
                g: T.Tensor([batch, seq_len, heads, dim_k], dtype),
                update: T.Tensor([batch, num_chunks, heads, dim_k, dim_v], accum_dtype),
                g_last: T.Tensor([batch, num_chunks, heads, dim_k], accum_dtype),
            ):
                with T.Kernel(batch * heads * num_chunks, threads=threads) as bx:
                    g_s = T.alloc_shared([chunk_size, dim_k], dtype)
                    g_cumsum_s = T.alloc_shared([chunk_size, dim_k], accum_dtype)
                    v_s = T.alloc_shared([chunk_size, dim_v], dtype)
                    k_adj_s = T.alloc_shared([chunk_size, dim_k], dtype)
                    body(bx, k, v, g, update, g_last, g_s, g_cumsum_s, v_s, k_adj_s)

        return _main

    return _update_func


@target_cache(maxsize=32)
def gla_state_walk_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    state_rows: int,
    has_initial_state: bool,
    reverse: bool = False,
) -> Callable:
    """A state walked chunk by chunk from per-chunk updates: S <- exp(g_last) * S + U.

    One block a (batch, head, ``state_rows`` state rows) carries its rows of the state in
    registers and per chunk writes them, then applies the chunk's update: no matmul on the
    serial chain. The pipelined loop prefetches the updates.

    Forward, ``out[c]`` is the state entering chunk c and ``out[num_chunks]`` the one the last
    chunk leaves. With *reverse* the walk runs from the last chunk to the first, as the
    gradient of the state does: ``out[c + 1]`` is the state chunk c is handed and ``out[0]``
    the one the first chunk leaves. ``last`` is a contiguous copy of that last-written state.
    """
    accum_dtype = "float32"
    num_chunks = seq_len // chunk_size
    row_tiles = dim_k // state_rows

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs=PASS_CONFIGS,
    )
    def _walk_func(num_stages, threads):
        init_state_shape = [batch, heads, dim_k, dim_v] if has_initial_state else [1]

        @T.prim_func
        def _main(
            update: T.Tensor([batch, num_chunks, heads, dim_k, dim_v], accum_dtype),
            g_last: T.Tensor([batch, num_chunks, heads, dim_k], accum_dtype),
            initial_state: T.Tensor(init_state_shape, accum_dtype),
            h_out: T.Tensor([batch, num_chunks + 1, heads, dim_k, dim_v], accum_dtype),
            last: T.Tensor([batch, heads, dim_k, dim_v], accum_dtype),
        ):
            with T.Kernel(batch * heads * row_tiles, threads=threads) as bx:
                i_b = bx // (heads * row_tiles)
                i_h = (bx // row_tiles) % heads
                k0 = (bx % row_tiles) * state_rows

                state = T.alloc_fragment([state_rows, dim_v], accum_dtype)
                update_s = T.alloc_shared([state_rows, dim_v], accum_dtype)
                g_last_s = T.alloc_shared([state_rows], accum_dtype)

                if has_initial_state:
                    T.copy(initial_state[i_b, i_h, k0 : k0 + state_rows, :], state)
                else:
                    T.clear(state)

                for i_t in T.Pipelined(num_chunks, num_stages=num_stages):
                    i_c = num_chunks - 1 - i_t if reverse else i_t
                    T.copy(
                        update[i_b, i_c, i_h, k0 : k0 + state_rows, :], update_s, disable_tma=True
                    )
                    T.copy(g_last[i_b, i_c, i_h, k0 : k0 + state_rows], g_last_s, disable_tma=True)
                    T.copy(
                        state, h_out[i_b, i_c + 1 if reverse else i_c, i_h, k0 : k0 + state_rows, :]
                    )
                    for i_k, i_v in T.Parallel(state_rows, dim_v):
                        state[i_k, i_v] = (
                            state[i_k, i_v] * T.exp2(g_last_s[i_k] * LOG2E) + update_s[i_k, i_v]
                        )

                T.copy(
                    state, h_out[i_b, 0 if reverse else num_chunks, i_h, k0 : k0 + state_rows, :]
                )
                T.copy(state, last[i_b, i_h, k0 : k0 + state_rows, :])

        return _main

    return _walk_func


def state_walk_plan(
    batch: int, heads: int, dim_k: int, dim_v: int, stages: int, budget: int, sm_count: int
) -> tuple:
    """``(state_rows, num_stages, threads)`` of :func:`gla_state_walk_kernel` on a device with
    *budget* bytes of shared memory a block and *sm_count* SMs.

    The narrowest tile of state rows whose blocks fit one wave, else the widest whose stage
    fits shared memory; a stage holds one tile of the update and its rows' decay, the state
    stays in registers. At most *stages* stages, fewer where shared memory cannot hold them;
    four state elements a thread, clamped to between one warp and two warp groups.
    """
    stage_bytes = {
        rows: rows * (dim_v + 1) * 4
        for rows in (2**i for i in range(1, dim_k.bit_length()))
        if dim_k % rows == 0 and rows * (dim_v + 1) * 4 <= budget
    }
    rows = next(
        (rows for rows in stage_bytes if batch * heads * (dim_k // rows) <= sm_count),
        max(stage_bytes),
    )
    return rows, min(stages, budget // stage_bytes[rows]), max(32, min(256, rows * dim_v // 4))


@target_cache(maxsize=32)
def _gla_fwd_output_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    scale: float,
    dtype: str,
) -> Callable:
    """Every chunk's output in parallel: o = scale * (q * exp(g)) S + A v.

    One block a (batch, head, chunk). The causal attention A[i, j] = scale * sum_d q[i, d]
    k[j, d] exp(g[i, d] - g[j, d]) is a tensor-core product of the factors q * exp(g) and
    k * exp(-g) while the chunk's gate decay keeps both representable; a chunk that decays
    further takes the exact per-pair form. Each factor is held as a bfloat16 pair, its
    leading part and the remainder, and the product sums the three terms that carry
    float32-level precision: bfloat16 has float32's exponent range, which the factors span.
    The factors are formed and multiplied 64 key channels at a time.
    """
    accum_dtype = "float32"
    num_chunks = seq_len // chunk_size
    # Key channels a factor tile holds; wider heads take several tiles.
    block_k = min(dim_k, 64)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs=PASS_CONFIGS,
    )
    def _output_func(threads=128):
        @T.prim_func
        def _main(
            q: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            k: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            v: T.Tensor([batch, seq_len, heads, dim_v], dtype),
            g: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            h: T.Tensor([batch, num_chunks + 1, heads, dim_k, dim_v], accum_dtype),
            o: T.Tensor([batch, seq_len, heads, dim_v], dtype),
        ):
            with T.Kernel(batch * heads * num_chunks, threads=threads) as bx:
                i_b = bx // (heads * num_chunks)
                i_h = (bx // num_chunks) % heads
                i_c = bx % num_chunks
                start = i_c * chunk_size

                g_s = T.alloc_shared([chunk_size, dim_k], dtype)
                g_cumsum_s = T.alloc_shared([chunk_size, dim_k], accum_dtype)
                q_hi_s = T.alloc_shared([chunk_size, block_k], "bfloat16")
                q_lo_s = T.alloc_shared([chunk_size, block_k], "bfloat16")
                k_hi_s = T.alloc_shared([chunk_size, block_k], "bfloat16")
                k_lo_s = T.alloc_shared([chunk_size, block_k], "bfloat16")
                q_gated_s = T.alloc_shared([chunk_size, dim_k], dtype)
                a_s = T.alloc_shared([chunk_size, chunk_size], dtype)
                v_s = T.alloc_shared([chunk_size, dim_v], dtype)
                h_s = T.alloc_shared([dim_k, dim_v], dtype)
                factor = T.alloc_fragment([chunk_size, block_k], accum_dtype)
                spans = T.alloc_fragment([dim_k], accum_dtype)
                span = T.alloc_fragment([1], accum_dtype)
                a_frag = T.alloc_fragment([chunk_size, chunk_size], accum_dtype)

                T.copy(g[i_b, start : start + chunk_size, i_h, :], g_s, disable_tma=True)
                chunk_gate_cumsum(g_s, g_cumsum_s, chunk_size, dim_k, threads, dtype)

                # The chunk's whole decay sets the range of exp(g) and exp(-g).
                for i_k in T.Parallel(dim_k):
                    spans[i_k] = -g_cumsum_s[chunk_size - 1, i_k] * LOG2E
                T.reduce_max(spans, span, dim=0)

                T.clear(a_frag)
                if span[0] < BF16_SPLIT_EXP2_SPAN:
                    for i_kb in T.serial(dim_k // block_k):
                        k0 = i_kb * block_k
                        for i_t, i_k in T.Parallel(chunk_size, block_k):
                            factor[i_t, i_k] = T.cast(
                                q[i_b, start + i_t, i_h, k0 + i_k], accum_dtype
                            ) * T.exp2(g_cumsum_s[i_t, k0 + i_k] * LOG2E)
                        for i_t, i_k in T.Parallel(chunk_size, block_k):
                            q_gated_s[i_t, k0 + i_k] = T.cast(factor[i_t, i_k], dtype)
                            q_hi_s[i_t, i_k] = T.cast(factor[i_t, i_k], "bfloat16")
                            q_lo_s[i_t, i_k] = T.cast(
                                factor[i_t, i_k]
                                - T.cast(T.cast(factor[i_t, i_k], "bfloat16"), accum_dtype),
                                "bfloat16",
                            )
                        for i_t, i_k in T.Parallel(chunk_size, block_k):
                            factor[i_t, i_k] = T.cast(
                                k[i_b, start + i_t, i_h, k0 + i_k], accum_dtype
                            ) * T.exp2(-g_cumsum_s[i_t, k0 + i_k] * LOG2E)
                        for i_t, i_k in T.Parallel(chunk_size, block_k):
                            k_hi_s[i_t, i_k] = T.cast(factor[i_t, i_k], "bfloat16")
                            k_lo_s[i_t, i_k] = T.cast(
                                factor[i_t, i_k]
                                - T.cast(T.cast(factor[i_t, i_k], "bfloat16"), accum_dtype),
                                "bfloat16",
                            )
                        T.gemm(q_hi_s, k_hi_s, a_frag, transpose_B=True)
                        T.gemm(q_hi_s, k_lo_s, a_frag, transpose_B=True)
                        T.gemm(q_lo_s, k_hi_s, a_frag, transpose_B=True)
                else:
                    for i_k in T.Serial(dim_k):
                        for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                            a_frag[i_t, i_j] = a_frag[i_t, i_j] + (
                                T.cast(q[i_b, start + i_t, i_h, i_k], accum_dtype)
                                * T.cast(k[i_b, start + i_j, i_h, i_k], accum_dtype)
                                * T.exp2((g_cumsum_s[i_t, i_k] - g_cumsum_s[i_j, i_k]) * LOG2E)
                            )
                    for i_t, i_k in T.Parallel(chunk_size, dim_k):
                        q_gated_s[i_t, i_k] = T.cast(
                            T.cast(q[i_b, start + i_t, i_h, i_k], accum_dtype)
                            * T.exp2(g_cumsum_s[i_t, i_k] * LOG2E),
                            dtype,
                        )
                for i_t, i_j in T.Parallel(chunk_size, chunk_size):
                    a_s[i_t, i_j] = T.cast(
                        T.if_then_else(i_j <= i_t, a_frag[i_t, i_j] * scale, 0.0), dtype
                    )

                T.copy(v[i_b, start : start + chunk_size, i_h, :], v_s, disable_tma=True)
                for i_k, i_v in T.Parallel(dim_k, dim_v):
                    h_s[i_k, i_v] = T.cast(h[i_b, i_c, i_h, i_k, i_v], dtype)

                acc = T.alloc_fragment([chunk_size, dim_v], accum_dtype)
                T.clear(acc)
                T.gemm(q_gated_s, h_s, acc)
                for i_t, i_v in T.Parallel(chunk_size, dim_v):
                    acc[i_t, i_v] = acc[i_t, i_v] * scale
                T.gemm(a_s, v_s, acc)
                T.copy(acc, o[i_b, start : start + chunk_size, i_h, :])

        return _main

    return _output_func


class GLATuningSweep:
    """A tuning sweep that times each candidate on random inputs of the call's shape.

    The kernel builds its launches in ``_programs``; ``_tuning_launch`` states the launch the
    sweep times, by default the forward from a zero state.
    """

    def _tuning_launch(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor
    ) -> Callable[[], object]:
        """The launch the sweep times on the random inputs *q*, *k*, *v* and *g*."""
        # State-reading specializations need a real input while tuning. Zero-state
        # specializations ignore it; prepare it once, outside the timed calls.
        B, H, K, V = self.batch, self.heads, self.dim_k, self.dim_v
        initial_state = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
        return lambda: self.forward(q, k, v, g, initial_state)

    def autotune(self, warmup: int = 10, rep: int = 10) -> None:
        """Time every candidate and publish the fastest."""
        B, T, H, K, V = (self.batch, self.seq_len, self.heads, self.dim_k, self.dim_v)
        device, dtype = self._build_device, self.dtype
        q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
        k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
        v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
        g = -torch.rand(B, T, H, K, device=device, dtype=dtype).abs()
        tune_launch(
            self,
            self._tuning_launch(q, k, v, g),
            warmup,
            rep,
            candidate_busy_ms,
            lambda config: self._publish(config, self._programs),
        )


class GLAChunkLaunches(GLATuningSweep):
    """Launch config of the chunked forward and backward: chunk-parallel launches around a
    walk of the state across the chunks."""

    @classmethod
    def entry_for(cls, call: GLAChunkCall) -> Entry:
        """``has_initial_state`` is a launch argument, so it is out of the identity."""
        return dataclasses.replace(call, has_initial_state=False), lambda: cls(call)

    @property
    def default_config(self) -> dict:
        """One warp group for the chunk-parallel launches and the walk's prefetch depth, on
        every device and extent: the walk takes fewer stages where the device cannot hold them.
        """
        return {"threads": 128, "num_stages": 16}

    @property
    def autotune_configs(self) -> list[dict]:
        return [
            {"threads": threads, "num_stages": stages}
            for threads in (128, 256)
            for stages in (4, 8, 16, 32)
        ]

    def _walk_plan(self, cfg: dict) -> tuple[int, int, int]:
        """``(state_rows, num_stages, threads)`` of the walk *cfg* states on the build device."""
        target = self.build_target
        return state_walk_plan(
            self.batch,
            self.heads,
            self.dim_k,
            self.dim_v,
            cfg["num_stages"],
            target.smem_budget,
            target.sm_count,
        )


class GLAChunkFwdKernel(GLAChunkLaunches, Kernel, GLAChunkFwdInterface):
    """The chunked forward as the training op calls it, with its own recurrent state.

    Three launches: every chunk's state update in parallel; a walk of the state across the
    chunks, which writes the state entering each chunk (the backward reads it) and carries no
    matmul on its serial chain; and every chunk's output in parallel from the state it is
    handed.

    Reference:
        https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gla/chunk.py
    """

    supported_archs: list[int] = [80, 89, 90]

    # The one-element state a walk from zeros is handed and never reads, made on first use.
    _unread_state: torch.Tensor | None = None

    def __init__(self, call: GLAChunkCall) -> None:
        super().__init__(device_index=call.device_index)
        self.batch = call.batch
        self.seq_len = call.seq_len
        self.heads = call.heads
        self.dim_k = call.dim_k
        self.dim_v = call.dim_v
        self.chunk_size = call.chunk_size
        self.scale = call.scale
        self.dtype = call.dtype
        self.dtype_name = self.dtype_str
        reason = self.region_refusal(self.dim_k, self.dim_v, self.chunk_size)
        if reason:
            raise ValueError(f"{type(self).__name__} does not serve this call: {reason}")
        self.init_config()
        self.program(self._programs)

    @staticmethod
    def region_refusal(dim_k: int, dim_v: int, chunk_size: int) -> str | None:
        """Why the update and output launches cannot tile these extents, or ``None``.

        Their products take whole 16 x 8 tiles a warp. A 16-token chunk runs on one warp; a
        longer chunk is a multiple of 32 rows.
        """
        if not (chunk_size == 16 or chunk_size % 32 == 0):
            return f"chunk_size={chunk_size} must be 16 or a multiple of 32"
        if not (dim_k % 64 == 0 and dim_v % 32 == 0 or dim_k == 32 and dim_v % 64 == 0):
            return (
                f"dim_k={dim_k}, dim_v={dim_v}: dim_k must be a multiple of 64 with dim_v a "
                "multiple of 32, or 32 with dim_v a multiple of 64"
            )
        return None

    @staticmethod
    def _shared_bytes(c: int, k: int, v: int, elem: int) -> int:
        """Shared memory the forward's launches need at chunk *c*, head dims *k* / *v*.

        Both chunk-parallel launches first hold the gate, its fp32 cumsum and, for a 16-bit
        gate, the lower-triangular ones; the update also holds v by then. The update then holds
        the cumsum, v and the scaled k. The output holds the cumsum, the four bfloat16 factor
        tiles (64 key channels each) and the gated q while A is formed, then the gated q, A, v
        and the cast state for the two products. The walk needs one stage of its narrowest
        tile.
        """
        cumsum = c * k * (elem + 4) + (c * c * elem if elem < 4 else 0)
        update = max(cumsum + c * v * elem, c * k * (4 + elem) + c * v * elem)
        output = max(
            cumsum,
            c * k * (4 + elem) + 8 * c * min(k, 64),
            (c * k + c * c + c * v + k * v) * elem,
        )
        walk_stage = 2 * (v + 1) * 4
        return max(update, output, walk_stage)

    def _programs(self, cfg: dict) -> tuple:
        """The update and output launches *cfg* states."""
        # A 16-token chunk is one warp's rows in every product.
        threads = cfg["threads"] if self.chunk_size >= 32 else 32
        shape = (self.batch, self.seq_len, self.heads, self.dim_k, self.dim_v, self.chunk_size)
        return (
            CompiledProgram(gla_chunk_update_kernel(*shape, self.dtype_name)(threads)),
            CompiledProgram(_gla_fwd_output_kernel(*shape, self.scale, self.dtype_name)(threads)),
        )

    def _walk_program(self, cfg: dict, has_initial_state: bool):
        """The walk *cfg* states, starting from a given state or from zeros."""
        rows, stages, threads = self._walk_plan(cfg)
        return gla_state_walk_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            self.dim_v,
            self.chunk_size,
            rows,
            has_initial_state,
        )(stages, threads)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v, g = (tensor.to(self.dtype).contiguous() for tensor in (q, k, v, g))
        update_fn, output_fn = self.program(self._programs)
        update, g_last = update_fn(k, v, g)
        if initial_state is None:
            if self._unread_state is None:
                self._unread_state = torch.empty(1, dtype=torch.float32, device=q.device)
            h, final_state = self.program(self._walk_program, False)(
                update, g_last, self._unread_state
            )
        else:
            h, final_state = self.program(self._walk_program, True)(
                update, g_last, initial_state.to(torch.float32).contiguous()
            )
        o = output_fn(q, k, v, g, h)
        return o, final_state, h

    @classmethod
    def refusal(cls, call: GLAChunkCall) -> str | None:
        """Why no program serves this call, or ``None``.

        Refuses a call whose launches need more shared memory at once than the device gives.
        """
        reason = head_count_refusal(call.heads) or cls.region_refusal(
            call.dim_k, call.dim_v, call.chunk_size
        )
        if reason is not None or not call.smem_budget:
            return reason or super().refusal(call)
        c, k, v = call.chunk_size, call.dim_k, call.dim_v
        need = cls._shared_bytes(c, k, v, call.dtype.itemsize)
        if need <= call.smem_budget:
            return super().refusal(call)
        return (
            f"needs at least {need} bytes of shared memory per block at chunk {c}, head dims "
            f"{k} / {v} in {call.dtype}; the device gives {call.smem_budget}"
        )
