"""GLA prefill with tiled, gate-aware intra-chunk products."""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import BF16_SPLIT_EXP2_SPAN, LOG2E
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.linear_attention.call_spec import build_entry
from tileops._kernels.linear_attention.gla.call_spec import (
    PASS_CONFIGS,
    GLACall,
    GLAFwdInterface,
    dense_refusal,
)
from tileops._kernels.linear_attention.gla.chunk_fwd import GLATuningSweep
from tileops._kernels.linear_attention.v_tile import GEMM_MIN_N, min_gemm_n

__all__ = ["GLADensePrefillSubchunkKernel"]


@target_cache(maxsize=32)
def gla_precompute_g_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    chunk_size: int,
    dtype: str,
    output_dtype: str = "float32",
) -> Callable:
    """Intra-chunk cumulative sum of g, one block a (batch, head, chunk)."""
    accum_dtype = "float32"
    num_chunks = seq_len // chunk_size

    @tilelang.jit(
        out_idx=[-1],
        pass_configs=PASS_CONFIGS,
    )
    def _fn(threads=128):
        g_shape = [batch, seq_len, heads, dim_k]
        g_cumsum_shape = [batch, seq_len, heads, dim_k]

        @T.prim_func
        def _main(
            g: T.Tensor(g_shape, dtype),
            g_cumsum: T.Tensor(g_cumsum_shape, output_dtype),
        ):
            with T.Kernel(batch * heads * num_chunks, threads=threads) as bx:
                i_b = bx // (heads * num_chunks)
                i_h = (bx // num_chunks) % heads
                i_c = bx % num_chunks
                cs = i_c * chunk_size

                g_s = T.alloc_shared([chunk_size, dim_k], dtype)
                g_out_s = T.alloc_shared([chunk_size, dim_k], accum_dtype)

                T.copy(g[i_b, cs : cs + chunk_size, i_h, :], g_s, disable_tma=True)

                for i_k in T.Parallel(dim_k):
                    g_out_s[0, i_k] = T.cast(g_s[0, i_k], accum_dtype)
                for i_t in T.Serial(1, chunk_size):
                    for i_k in T.Parallel(dim_k):
                        g_out_s[i_t, i_k] = g_out_s[i_t - 1, i_k] + T.cast(
                            g_s[i_t, i_k], accum_dtype
                        )

                T.copy(g_out_s, g_cumsum[i_b, cs : cs + chunk_size, i_h, :])

        return _main

    return _fn


@target_cache(maxsize=32)
def gla_fwd_h_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    dtype: str,
    num_v_partitions: int = 1,
    num_k_partitions: int = 1,
    has_initial_state: bool = True,
) -> Callable:
    """Compute per-chunk hidden states h in forward order.

    Sequential over chunks (inter-chunk recurrence); the pipelined loop prefetches k, v and
    g_cumsum.

    KV-partition parallelism: splits K and V dimensions across thread blocks
    for higher SM utilization and more square GEMM shapes.
    Grid: B * H * num_k_partitions * num_v_partitions blocks.
    """
    accum_dtype = "float32"
    num_chunks = seq_len // chunk_size
    if dim_v % num_v_partitions:
        raise ValueError(
            f"dim_v ({dim_v}) is not divisible by num_v_partitions ({num_v_partitions})"
        )
    dim_v_part = dim_v // num_v_partitions
    if dim_v_part < GEMM_MIN_N:
        raise ValueError(
            f"dim_v ({dim_v}) split across num_v_partitions ({num_v_partitions}) gives a "
            f"{dim_v_part}-column T.gemm B operand, below the minimum N extent ({GEMM_MIN_N})"
        )
    dim_k_part = dim_k // num_k_partitions
    num_kv = num_k_partitions * num_v_partitions

    @tilelang.jit(
        out_idx=[-1],
        pass_configs=PASS_CONFIGS,
    )
    def _h_func(num_stages, threads=128):
        if dim_v_part < min_gemm_n(threads):
            raise ValueError(
                f"dim_v ({dim_v}) split across num_v_partitions ({num_v_partitions}) "
                f"gives a {dim_v_part}-column T.gemm B operand, below the minimum N "
                f"extent ({min_gemm_n(threads)}) at {threads} threads"
            )
        k_shape = [batch, seq_len, heads, dim_k]
        v_shape = [batch, seq_len, heads, dim_v]
        g_cumsum_shape = [batch, seq_len, heads, dim_k]
        init_state_shape = [batch, heads, dim_k, dim_v] if has_initial_state else [1]
        h_out_shape = [batch, num_chunks + 1, heads, dim_k, dim_v]

        @T.prim_func
        def _main(
            k: T.Tensor(k_shape, dtype),
            v: T.Tensor(v_shape, dtype),
            g_cumsum: T.Tensor(g_cumsum_shape, accum_dtype),
            initial_state: T.Tensor(init_state_shape, accum_dtype),
            h_out: T.Tensor(h_out_shape, accum_dtype),
        ):
            with T.Kernel(batch * heads * num_kv, threads=threads) as bx:
                i_b = bx // (heads * num_kv)
                i_h = (bx // num_kv) % heads
                i_kv = bx % num_kv
                i_kp = i_kv // num_v_partitions
                i_vp = i_kv % num_v_partitions
                k_offset = i_kp * dim_k_part
                v_offset = i_vp * dim_v_part

                h_s = T.alloc_shared([dim_k_part, dim_v_part], accum_dtype)
                k_s = T.alloc_shared([chunk_size, dim_k_part], dtype)
                v_s = T.alloc_shared([chunk_size, dim_v_part], dtype)
                g_cumsum_s = T.alloc_shared([chunk_size, dim_k_part], accum_dtype)

                if has_initial_state:
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        h_s[i_k, i_v] = initial_state[i_b, i_h, k_offset + i_k, v_offset + i_v]
                else:
                    T.clear(h_s)

                for i_c in T.Pipelined(num_chunks, num_stages=num_stages):
                    T.copy(
                        k[
                            i_b,
                            i_c * chunk_size : (i_c + 1) * chunk_size,
                            i_h,
                            k_offset : k_offset + dim_k_part,
                        ],
                        k_s,
                        disable_tma=True,
                    )
                    T.copy(
                        v[
                            i_b,
                            i_c * chunk_size : (i_c + 1) * chunk_size,
                            i_h,
                            v_offset : v_offset + dim_v_part,
                        ],
                        v_s,
                        disable_tma=True,
                    )
                    T.copy(
                        g_cumsum[
                            i_b,
                            i_c * chunk_size : (i_c + 1) * chunk_size,
                            i_h,
                            k_offset : k_offset + dim_k_part,
                        ],
                        g_cumsum_s,
                        disable_tma=True,
                    )

                    # h_out[i_c] is the state entering chunk i_c.
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        h_out[i_b, i_c, i_h, k_offset + i_k, v_offset + i_v] = h_s[i_k, i_v]

                    g_last = T.alloc_fragment([dim_k_part], accum_dtype)
                    for i_k in T.Parallel(dim_k_part):
                        g_last[i_k] = g_cumsum_s[chunk_size - 1, i_k]

                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        h_s[i_k, i_v] = h_s[i_k, i_v] * T.exp2(g_last[i_k] * LOG2E)

                    # k_adj in fragment (RS GEMM: A=register, B=shared)
                    k_adj_f = T.alloc_fragment([chunk_size, dim_k_part], dtype)
                    for i_t, i_k in T.Parallel(chunk_size, dim_k_part):
                        k_adj_f[i_t, i_k] = T.cast(
                            T.cast(k_s[i_t, i_k], accum_dtype)
                            * T.exp2((g_last[i_k] - g_cumsum_s[i_t, i_k]) * LOG2E),
                            dtype,
                        )

                    delta_h = T.alloc_fragment([dim_k_part, dim_v_part], accum_dtype)
                    T.fill(delta_h, 0.0)
                    T.gemm(k_adj_f, v_s, delta_h, transpose_A=True, policy=T.GemmWarpPolicy.FullRow)
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        h_s[i_k, i_v] = h_s[i_k, i_v] + delta_h[i_k, i_v]

                for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                    h_out[i_b, num_chunks, i_h, k_offset + i_k, v_offset + i_v] = h_s[i_k, i_v]

        return _main

    return _h_func


@target_cache(maxsize=32)
def gla_fwd_a_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    chunk_size: int,
    scale: float,
    dtype: str,
    gate_dtype: str = "float32",
):
    """Contract 16-token blocks on tensor cores, and keep the diagonal exact where it must be.

    A block below the diagonal anchors both exponents on the query block's first row, where
    the causal pairing makes both nonpositive, so neither factor can overflow. The diagonal
    block's key exponent is positive and the two factors together span the block's whole gate
    decay; it takes the same product where that span is representable and the exact per-pair
    form where it is not.
    """
    num_chunks = seq_len // chunk_size
    block_c = 16
    num_subchunks = chunk_size // block_c

    @tilelang.jit(out_idx=[-1])
    def _a_func(threads: int = 128):
        @T.prim_func
        def _main(
            q: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            k: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            g_cumsum: T.Tensor([batch, seq_len, heads, dim_k], gate_dtype),
            a: T.Tensor([batch, seq_len, heads, chunk_size], dtype),
        ):
            with T.Kernel(
                batch * heads * num_chunks * num_subchunks * num_subchunks,
                threads=threads,
            ) as bx:
                pair = bx % (num_subchunks * num_subchunks)
                bi = pair // num_subchunks
                bj = pair % num_subchunks
                chunk_idx = bx // (num_subchunks * num_subchunks)
                i_b = chunk_idx // (heads * num_chunks)
                i_h = (chunk_idx // num_chunks) % heads
                i_c = chunk_idx % num_chunks
                start = i_c * chunk_size

                q_s = T.alloc_shared([block_c, dim_k], dtype)
                k_s = T.alloc_shared([block_c, dim_k], dtype)
                g_q = T.alloc_shared([block_c, dim_k], "float32")
                g_k = T.alloc_shared([block_c, dim_k], "float32")
                a_s = T.alloc_shared([block_c, block_c], dtype)
                # The gate-scaled operands are staged in bfloat16 whatever the activations
                # are: it is the wider exponent of the two, and the diagonal block needs every
                # bit of it. Where even bfloat16 is too narrow the block takes the exact form.
                q_gated = T.alloc_shared([block_c, dim_k], "bfloat16")
                k_gated = T.alloc_shared([block_c, dim_k], "bfloat16")
                spans = T.alloc_fragment([dim_k], "float32")
                span = T.alloc_fragment([1], "float32")

                # Only the diagonal block reads a span, and it is the one that measures it.
                span[0] = 0.0
                if bj <= bi:
                    T.copy(
                        q[i_b, start + bi * block_c : start + (bi + 1) * block_c, i_h, :],
                        q_s,
                        disable_tma=True,
                    )
                    T.copy(
                        k[i_b, start + bj * block_c : start + (bj + 1) * block_c, i_h, :],
                        k_s,
                        disable_tma=True,
                    )
                    T.copy(
                        g_cumsum[i_b, start + bi * block_c : start + (bi + 1) * block_c, i_h, :],
                        g_q,
                        disable_tma=True,
                    )
                    T.copy(
                        g_cumsum[i_b, start + bj * block_c : start + (bj + 1) * block_c, i_h, :],
                        g_k,
                        disable_tma=True,
                    )

                    if bj == bi:
                        for d in T.Parallel(dim_k):
                            spans[d] = (g_q[0, d] - g_k[block_c - 1, d]) * LOG2E
                        T.reduce_max(spans, span, dim=0)

                if bj < bi or (bj == bi and span[0] < BF16_SPLIT_EXP2_SPAN):
                    # Below the diagonal the query block's first row makes both exponents
                    # nonpositive, so neither factor can overflow.
                    for i, d in T.Parallel(block_c, dim_k):
                        q_gated[i, d] = T.cast(
                            T.cast(q_s[i, d], "float32")
                            * T.exp2((g_q[i, d] - g_q[0, d]) * LOG2E)
                            * scale,
                            "bfloat16",
                        )
                    for j, d in T.Parallel(block_c, dim_k):
                        k_gated[j, d] = T.cast(
                            T.cast(k_s[j, d], "float32") * T.exp2((g_q[0, d] - g_k[j, d]) * LOG2E),
                            "bfloat16",
                        )
                    product = T.alloc_fragment([block_c, block_c], "float32")
                    T.fill(product, 0.0)
                    T.gemm(q_gated, k_gated, product, transpose_B=True)
                    for i, j in T.Parallel(block_c, block_c):
                        a_s[i, j] = T.cast(
                            T.if_then_else(bj < bi or j <= i, product[i, j], 0.0), dtype
                        )
                elif bj == bi:
                    products = T.alloc_fragment([block_c, dim_k], "float32")
                    sums = T.alloc_fragment([block_c], "float32")
                    for j in T.Serial(block_c):
                        for i, d in T.Parallel(block_c, dim_k):
                            products[i, d] = (
                                T.cast(q_s[i, d], "float32")
                                * T.cast(k_s[j, d], "float32")
                                * T.exp2((g_q[i, d] - g_k[j, d]) * LOG2E)
                            )
                        T.reduce_sum(products, sums, dim=1)
                        for i in T.Parallel(block_c):
                            a_s[i, j] = T.cast(T.if_then_else(j <= i, sums[i] * scale, 0.0), dtype)
                else:
                    for i, j in T.Parallel(block_c, block_c):
                        a_s[i, j] = 0.0

                T.copy(
                    a_s,
                    a[
                        i_b,
                        start + bi * block_c : start + (bi + 1) * block_c,
                        i_h,
                        bj * block_c : (bj + 1) * block_c,
                    ],
                )

        return _main

    return _a_func


@target_cache(maxsize=32)
def _gla_fwd_o_from_a_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    scale: float,
    dtype: str,
):
    """Form the recurrent and intra-chunk outputs with two tensor-core GEMMs."""
    num_chunks = seq_len // chunk_size

    @tilelang.jit(out_idx=[-1])
    def _o_func(threads: int = 128):
        @T.prim_func
        def _main(
            q: T.Tensor([batch, seq_len, heads, dim_k], dtype),
            v: T.Tensor([batch, seq_len, heads, dim_v], dtype),
            g_cumsum: T.Tensor([batch, seq_len, heads, dim_k], "float32"),
            h: T.Tensor([batch, num_chunks + 1, heads, dim_k, dim_v], "float32"),
            a: T.Tensor([batch, seq_len, heads, chunk_size], dtype),
            o: T.Tensor([batch, seq_len, heads, dim_v], dtype),
        ):
            with T.Kernel(batch * heads * num_chunks, threads=threads) as bx:
                i_b = bx // (heads * num_chunks)
                i_h = (bx // num_chunks) % heads
                i_c = bx % num_chunks
                start = i_c * chunk_size

                q_s = T.alloc_shared([chunk_size, dim_k], dtype)
                v_s = T.alloc_shared([chunk_size, dim_v], dtype)
                g_s = T.alloc_shared([chunk_size, dim_k], "float32")
                a_s = T.alloc_shared([chunk_size, chunk_size], dtype)
                q_gated = T.alloc_shared([chunk_size, dim_k], dtype)
                h_s = T.alloc_shared([dim_k, dim_v], dtype)

                T.copy(q[i_b, start : start + chunk_size, i_h, :], q_s, disable_tma=True)
                T.copy(
                    g_cumsum[i_b, start : start + chunk_size, i_h, :],
                    g_s,
                    disable_tma=True,
                )
                for i, d in T.Parallel(chunk_size, dim_k):
                    q_gated[i, d] = T.cast(
                        T.cast(q_s[i, d], "float32") * T.exp2(g_s[i, d] * LOG2E),
                        dtype,
                    )
                # Loaded once q and g are spent, so they do not share the peak with them.
                T.copy(v[i_b, start : start + chunk_size, i_h, :], v_s, disable_tma=True)
                T.copy(a[i_b, start : start + chunk_size, i_h, :], a_s, disable_tma=True)
                for d, j in T.Parallel(dim_k, dim_v):
                    h_s[d, j] = T.cast(h[i_b, i_c, i_h, d, j], dtype)

                acc = T.alloc_fragment([chunk_size, dim_v], "float32")
                T.fill(acc, 0.0)
                T.gemm(q_gated, h_s, acc)
                for i, j in T.Parallel(chunk_size, dim_v):
                    acc[i, j] *= scale
                T.gemm(a_s, v_s, acc)
                for i, j in T.Parallel(chunk_size, dim_v):
                    o[i_b, start + i, i_h, j] = T.cast(acc[i, j], dtype)

        return _main

    return _o_func


class _GLADensePrefillKernel(Kernel, GLAFwdInterface):
    """A dense GLA prefill over whole chunks: the call's extents, one build per presence of an
    initial state, and the zero state handed to a build that reads none."""

    supported_archs = [80, 89, 90]
    # The tokens one chunk of the recurrence contracts over; every launch is laid out on it.
    chunk_size = 64

    @classmethod
    def entry_for(cls, call: GLACall) -> Entry:
        return build_entry(
            cls,
            call,
            scale=call.scale,
            dtype=call.dtype,
            batch=call.batch,
            seq_len=call.seq_len,
            heads=call.heads,
            dim_k=call.dim_k,
            dim_v=call.dim_v,
            has_initial_state=call.has_initial_state,
        )

    def __init__(
        self,
        batch: int,
        seq_len: int,
        heads: int,
        dim_k: int,
        dim_v: int,
        scale: float,
        dtype: torch.dtype,
        has_initial_state: bool = False,
        device_index: int | None = None,
    ) -> None:
        self.has_initial_state = has_initial_state
        super().__init__(device_index=device_index)
        self.batch = batch
        self.seq_len = seq_len
        self.heads = heads
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.scale = scale
        self.dtype = dtype
        self.dtype_name = self.dtype_to_str(dtype)
        self.init_config()
        self.program(self._programs)
        self._unread_state = torch.empty(1, dtype=torch.float32, device=self._build_device)

    def _state_in(self, initial_state: torch.Tensor | None) -> torch.Tensor:
        """The state the build's launches read: the caller's, or one they never read."""
        return initial_state if self.has_initial_state else self._unread_state


class GLADensePrefillSubchunkKernel(GLATuningSweep, _GLADensePrefillKernel):
    """The chunked state pass, then outputs from tiled gate-aware intra-chunk products.

    Reference:
        https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gla/chunk.py
    """

    general = True

    @classmethod
    def refusal(cls, call: GLACall) -> str | None:
        reason = dense_refusal(call)
        if reason is not None:
            return reason
        if call.seq_len < cls.chunk_size or call.seq_len % cls.chunk_size != 0:
            return f"requires a positive multiple of {cls.chunk_size} tokens, got {call.seq_len}"
        return super().refusal(call)

    @staticmethod
    def _v_partitions(dim_v: int, threads: int, candidates: list[int]) -> list[int]:
        """Return the candidates the recurrence can build at *threads*, widest first."""
        floor = max(GEMM_MIN_N, min_gemm_n(threads))
        return [n for n in candidates if dim_v % n == 0 and dim_v // n >= floor]

    @staticmethod
    def _state_shared_bytes(c: int, k: int, v: int, elem: int, stages: int) -> int:
        """Shared memory of the state pass over a k x v slice: the fp32 state, and k, v and the
        fp32 gate once per stage."""
        return stages * c * (k * (elem + 4) + v * elem) + k * v * 4

    @property
    def default_config(self) -> dict:
        return self._default_config_for(
            self.build_target.smem_budget,
            self.chunk_size,
            self.dim_k,
            self.dim_v,
            self.dtype.itemsize,
        )

    @classmethod
    def _default_config_for(
        cls, budget: int, chunk_size: int, dim_k: int, dim_v: int, elem: int
    ) -> dict:
        """The config this kernel builds at *budget* bytes of shared memory per block."""
        threads = 64
        num_v_partitions, num_k_partitions = cls._v_partitions(dim_v, threads, [4, 2, 1])[0], 2
        k, v = dim_k // num_k_partitions, dim_v // num_v_partitions
        # Only the state pass pipelines, so its size alone sets the stages.
        stages = next(
            (s for s in (3, 2) if cls._state_shared_bytes(chunk_size, k, v, elem, s) <= budget),
            1,
        )
        return {
            "num_stages": stages,
            "threads_par": threads,
            "threads_seq": threads,
            "num_v_partitions": num_v_partitions,
            "num_k_partitions": num_k_partitions,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        configs = []
        for ns in [1, 2, 3]:
            for t_par in [64, 128, 256]:
                for t_seq in [64, 128, 256]:
                    for nvp in self._v_partitions(self.dim_v, t_seq, [2, 4]):
                        for nkp in [1, 2]:
                            configs.append(
                                {
                                    "num_stages": ns,
                                    "threads_par": t_par,
                                    "threads_seq": t_seq,
                                    "num_v_partitions": nvp,
                                    "num_k_partitions": nkp,
                                }
                            )
        return configs

    def _programs(self, cfg: dict) -> tuple:
        """The gate, state, attention and output launches *cfg* states."""
        ns, thr_seq, thr_par = cfg["num_stages"], cfg["threads_seq"], cfg["threads_par"]
        num_vp, num_kp = cfg["num_v_partitions"], cfg["num_k_partitions"]
        c = self.chunk_size
        g_fn = gla_precompute_g_kernel(
            self.batch, self.seq_len, self.heads, self.dim_k, c, self.dtype_name
        )(thr_par)
        h_fn = gla_fwd_h_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            self.dim_v,
            c,
            self.dtype_name,
            has_initial_state=self.has_initial_state,
            num_v_partitions=num_vp,
            num_k_partitions=num_kp,
        )(ns, thr_seq)
        a_fn = gla_fwd_a_kernel(
            self.batch, self.seq_len, self.heads, self.dim_k, c, self.scale, self.dtype_name
        )(thr_par)
        o_fn = _gla_fwd_o_from_a_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.dim_k,
            self.dim_v,
            c,
            self.scale,
            self.dtype_name,
        )(thr_par)
        return tuple(CompiledProgram(fn) for fn in (g_fn, h_fn, a_fn, o_fn))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_fn, h_fn, a_fn, o_fn = self.program(self._programs)
        gate = g_fn(g)
        h = h_fn(k, v, gate, self._state_in(initial_state))
        a = a_fn(q, k, gate)
        o = o_fn(q, v, gate, h, a)
        return o, h[:, -1]
