"""Dense BSHD grouped-query sliding-window attention kernels."""

import itertools
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang.layout import make_swizzled_layout

from tileops._kernels.attention.call_spec import AttentionCall, GQADenseFwdInterface
from tileops._kernels.attention.gqa.dense_rope import make_dense_qk_rope_preprocessor
from tileops._kernels.attention.online_softmax import make_apply_softcap, make_dense_sink_scale
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel

__all__ = ["GQADenseSlidingWindowBandKernel", "GQADenseSlidingWindowKernel"]


@target_cache(maxsize=32)
def _gqa_sw_fwd_wgmma_pipelined_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len: int,
    dim: int,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    dtype: str = "float16",
    has_sinks: bool = False,
) -> Callable:
    score_scale = dim**-0.5 if sm_scale is None else sm_scale
    use_softcap = softcap > 0.0
    scale = LOG2E if use_softcap else score_scale * LOG2E
    groups = heads // heads_kv
    accum_dtype = "float"
    has_window = window_size_left >= 0 or window_size_right >= 0

    @tilelang.jit(
        out_idx=[4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _gqa_sw_fwd_wgmma_pipelined_func(block_m, block_n, num_stages, threads):
        sink_scale = make_dense_sink_scale(scale, block_m)
        q_shape = (batch, seq_len, heads, dim)
        kv_shape = (batch, seq_len, heads_kv, dim)
        apply_softcap = (
            make_apply_softcap(score_scale, softcap, accum_dtype, block_m, block_n)
            if use_softcap
            else None
        )

        @T.macro
        def mma0(
            k: T.Tensor(kv_shape, dtype),
            q_shared: T.SharedBuffer([block_m, dim], dtype),
            k_shared: T.SharedBuffer([block_n, dim], dtype),
            acc_s: T.FragmentBuffer([block_m, block_n], accum_dtype),
            k_idx: T.int32,
            bx: T.int32,
            by: T.int32,
            bz: T.int32,
        ) -> None:
            T.copy(k[bz, k_idx * block_n : (k_idx + 1) * block_n, by // groups, :], k_shared)
            if is_causal and has_window:
                for i, j in T.Parallel(block_m, block_n):
                    causal_mask = bx * block_m + i < k_idx * block_n + j
                    left_mask = (window_size_left >= 0) and (
                        k_idx * block_n + j < bx * block_m + i - window_size_left
                    )
                    acc_s[i, j] = T.if_then_else(
                        causal_mask or left_mask, -T.infinity(accum_dtype), 0
                    )
            elif is_causal:
                for i, j in T.Parallel(block_m, block_n):
                    acc_s[i, j] = T.if_then_else(
                        bx * block_m + i < k_idx * block_n + j, -T.infinity(accum_dtype), 0
                    )
            elif has_window:
                for i, j in T.Parallel(block_m, block_n):
                    out_of_bounds = k_idx * block_n + j >= seq_len
                    left_mask = (window_size_left >= 0) and (
                        k_idx * block_n + j < bx * block_m + i - window_size_left
                    )
                    right_mask = (window_size_right >= 0) and (
                        k_idx * block_n + j > bx * block_m + i + window_size_right
                    )
                    acc_s[i, j] = T.if_then_else(
                        out_of_bounds or left_mask or right_mask,
                        -T.infinity(accum_dtype),
                        0,
                    )
            else:
                T.clear(acc_s)
            T.gemm(q_shared, k_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

        @T.macro
        def mma1(
            v: T.Tensor(kv_shape, dtype),
            v_shared: T.SharedBuffer([block_n, dim], dtype),
            acc_s_cast: T.FragmentBuffer([block_m, block_n], dtype),
            acc_o: T.FragmentBuffer([block_m, dim], accum_dtype),
            k_idx: T.int32,
            by: T.int32,
            bz: T.int32,
        ) -> None:
            T.copy(v[bz, k_idx * block_n : (k_idx + 1) * block_n, by // groups, :], v_shared)
            T.gemm(acc_s_cast, v_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

        @T.prim_func
        def _gqa_sw_fwd_wgmma_pipelined_main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            sinks: T.Tensor([heads] if has_sinks else q_shape, "float32" if has_sinks else dtype),
            output: T.Tensor(q_shape, dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(seq_len, block_m), heads, batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                q_shared = T.alloc_shared([block_m, dim], dtype)
                k_shared = T.alloc_shared([block_n, dim], dtype)
                v_shared = T.alloc_shared([block_n, dim], dtype)
                o_shared = T.alloc_shared([block_m, dim], dtype)
                acc_s = T.alloc_fragment([block_m, block_n], accum_dtype)
                acc_s_cast = T.alloc_fragment([block_m, block_n], dtype)
                acc_o = T.alloc_fragment([block_m, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_m], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_m], accum_dtype)
                scores_scale = T.alloc_fragment([block_m], accum_dtype)
                scores_sum = T.alloc_fragment([block_m], accum_dtype)
                logsum = T.alloc_fragment([block_m], accum_dtype)

                T.annotate_layout({o_shared: tilelang.layout.make_swizzled_layout(o_shared)})
                T.copy(q[bz, bx * block_m : (bx + 1) * block_m, by, :], q_shared)
                T.clear(acc_o)
                T.clear(logsum)
                T.fill(scores_max, -T.infinity(accum_dtype))

                if is_causal:
                    k_end = T.ceildiv(T.min(seq_len, (bx + 1) * block_m), block_n)
                elif has_window and window_size_right >= 0:
                    k_end = T.ceildiv(
                        T.min(seq_len, (bx + 1) * block_m + window_size_right), block_n
                    )
                else:
                    k_end = T.ceildiv(seq_len, block_n)

                if has_window and window_size_left >= 0:
                    k_start = T.max(0, bx * block_m - window_size_left) // block_n
                else:
                    k_start = 0

                loop_count = T.max(k_end - k_start, 0)

                for k_offset in T.Pipelined(loop_count, num_stages=num_stages):
                    k_idx = k_start + k_offset
                    mma0(k, q_shared, k_shared, acc_s, k_idx, bx, by, bz)
                    if use_softcap:
                        apply_softcap(acc_s)
                    T.copy(scores_max, scores_max_prev)
                    T.fill(scores_max, -T.infinity(accum_dtype))
                    T.reduce_max(acc_s, scores_max, dim=1, clear=False)
                    for i in T.Parallel(block_m):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    for i in T.Parallel(block_m):
                        # Clamp to a finite floor so exp2(prev - curr) never
                        # evaluates to exp2(-inf - (-inf)) = exp2(nan).
                        scores_max[i] = T.max(scores_max[i], T.cast(-1e38, accum_dtype))
                    for i in T.Parallel(block_m):
                        # Subtract before scaling: two clamped maxima then differ by exactly 0,
                        # where fast math's fused prev * scale - curr * scale leaves the
                        # product's rounding error (about 2**99) in the exponent.
                        scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
                    for i, j in T.Parallel(block_m, block_n):
                        acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                    T.reduce_sum(acc_s, scores_sum, dim=1)
                    for i in T.Parallel(block_m):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    T.copy(acc_s, acc_s_cast)
                    for i, j in T.Parallel(block_m, dim):
                        acc_o[i, j] *= scores_scale[i]
                    mma1(v, v_shared, acc_s_cast, acc_o, k_idx, by, bz)

                if has_sinks:
                    sink_scale(logsum, scores_max, sinks, scores_scale, by, 0, block_m)
                    for i, j in T.Parallel(block_m, dim):
                        acc_o[i, j] *= scores_scale[i]
                for i, j in T.Parallel(block_m, dim):
                    acc_o[i, j] /= logsum[i]
                # Guard the swizzled o_shared round-trip against a shared-memory
                # race under WGMMA pipelining. Any non-zero barrier slot works;
                # a bare T.sync_threads() aliases the implicit barrier-0 and is
                # elided.
                T.sync_threads(3, threads)
                T.copy(acc_o, o_shared)
                T.sync_threads(3, threads)
                T.copy(o_shared, output[bz, bx * block_m : (bx + 1) * block_m, by, :])

        return _gqa_sw_fwd_wgmma_pipelined_main

    return _gqa_sw_fwd_wgmma_pipelined_func


@target_cache(maxsize=32)
def _gqa_sw_fwd_packed_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len: int,
    dim: int,
    window_size_left: int,
    block_m: int,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    dtype: str = "float16",
    has_sinks: bool = False,
) -> Callable:
    """Causal sliding window whose band fits two key tiles, one CTA a (query tile, KV head).

    The band's key and value tiles load once and serve the group's query heads in turn,
    with the next head's query tile in flight while the current one is reduced.
    """
    score_scale = dim**-0.5 if sm_scale is None else sm_scale
    use_softcap = softcap > 0.0
    scale = LOG2E if use_softcap else score_scale * LOG2E
    groups = heads // heads_kv
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[4],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _gqa_sw_fwd_packed_func(num_stages):
        block_n = block_m
        threads = 256
        sink_scale = make_dense_sink_scale(scale, block_m)
        q_shape = (batch, seq_len, heads, dim)
        kv_shape = (batch, seq_len, heads_kv, dim)
        apply_softcap = (
            make_apply_softcap(score_scale, softcap, accum_dtype, block_m, block_n)
            if use_softcap
            else None
        )

        @T.macro
        def band_step(
            q_shared: T.SharedBuffer([block_m, dim], dtype),
            k_shared: T.SharedBuffer([block_n, dim], dtype),
            v_shared: T.SharedBuffer([block_n, dim], dtype),
            acc_s: T.FragmentBuffer([block_m, block_n], accum_dtype),
            acc_s_cast: T.FragmentBuffer([block_m, block_n], dtype),
            acc_o: T.FragmentBuffer([block_m, dim], accum_dtype),
            scores_max: T.FragmentBuffer([block_m], accum_dtype),
            scores_max_prev: T.FragmentBuffer([block_m], accum_dtype),
            scores_scale: T.FragmentBuffer([block_m], accum_dtype),
            scores_sum: T.FragmentBuffer([block_m], accum_dtype),
            logsum: T.FragmentBuffer([block_m], accum_dtype),
            k_idx: T.int32,
            bx: T.int32,
        ) -> None:
            for i, j in T.Parallel(block_m, block_n):
                row = bx * block_m + i
                col = k_idx * block_n + j
                acc_s[i, j] = T.if_then_else(
                    (row < col) or (col < row - window_size_left), -T.infinity(accum_dtype), 0
                )
            T.gemm(q_shared, k_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
            if use_softcap:
                apply_softcap(acc_s)
            T.copy(scores_max, scores_max_prev)
            T.fill(scores_max, -T.infinity(accum_dtype))
            T.reduce_max(acc_s, scores_max, dim=1, clear=False)
            for i in T.Parallel(block_m):
                # A finite floor keeps exp2(prev - curr) defined on a fully masked tile.
                scores_max[i] = T.max(
                    T.max(scores_max[i], scores_max_prev[i]), T.cast(-1e38, accum_dtype)
                )
            for i in T.Parallel(block_m):
                scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
            for i, j in T.Parallel(block_m, block_n):
                acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
            T.reduce_sum(acc_s, scores_sum, dim=1)
            for i in T.Parallel(block_m):
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
            T.copy(acc_s, acc_s_cast)
            for i, j in T.Parallel(block_m, dim):
                acc_o[i, j] *= scores_scale[i]
            T.gemm(acc_s_cast, v_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

        @T.prim_func
        def _gqa_sw_fwd_packed_main(
            q: T.Tensor(q_shape, dtype),
            k: T.Tensor(kv_shape, dtype),
            v: T.Tensor(kv_shape, dtype),
            sinks: T.Tensor([heads] if has_sinks else q_shape, "float32" if has_sinks else dtype),
            output: T.Tensor(q_shape, dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(seq_len, block_m), heads_kv, batch, threads=threads) as (
                bx,
                hk,
                bz,
            ):
                q_shared = T.alloc_shared([block_m, dim], dtype)
                k_lo = T.alloc_shared([block_n, dim], dtype)
                v_lo = T.alloc_shared([block_n, dim], dtype)
                k_hi = T.alloc_shared([block_n, dim], dtype)
                v_hi = T.alloc_shared([block_n, dim], dtype)
                o_shared = T.alloc_shared([block_m, dim], dtype)
                acc_s = T.alloc_fragment([block_m, block_n], accum_dtype)
                acc_s_cast = T.alloc_fragment([block_m, block_n], dtype)
                acc_o = T.alloc_fragment([block_m, dim], accum_dtype)
                scores_max = T.alloc_fragment([block_m], accum_dtype)
                scores_max_prev = T.alloc_fragment([block_m], accum_dtype)
                scores_scale = T.alloc_fragment([block_m], accum_dtype)
                scores_sum = T.alloc_fragment([block_m], accum_dtype)
                logsum = T.alloc_fragment([block_m], accum_dtype)

                T.annotate_layout({o_shared: make_swizzled_layout(o_shared)})
                hi = bx
                lo = T.max(bx - 1, 0)
                T.copy(k[bz, lo * block_n : (lo + 1) * block_n, hk, :], k_lo)
                T.copy(v[bz, lo * block_n : (lo + 1) * block_n, hk, :], v_lo)
                T.copy(k[bz, hi * block_n : (hi + 1) * block_n, hk, :], k_hi)
                T.copy(v[bz, hi * block_n : (hi + 1) * block_n, hk, :], v_hi)

                for g in T.Pipelined(groups, num_stages=num_stages):
                    head = hk * groups + g
                    T.copy(q[bz, bx * block_m : (bx + 1) * block_m, head, :], q_shared)
                    T.clear(acc_o)
                    T.clear(logsum)
                    T.fill(scores_max, -T.infinity(accum_dtype))
                    if bx > 0:
                        band_step(
                            q_shared,
                            k_lo,
                            v_lo,
                            acc_s,
                            acc_s_cast,
                            acc_o,
                            scores_max,
                            scores_max_prev,
                            scores_scale,
                            scores_sum,
                            logsum,
                            lo,
                            bx,
                        )
                    band_step(
                        q_shared,
                        k_hi,
                        v_hi,
                        acc_s,
                        acc_s_cast,
                        acc_o,
                        scores_max,
                        scores_max_prev,
                        scores_scale,
                        scores_sum,
                        logsum,
                        hi,
                        bx,
                    )
                    if has_sinks:
                        sink_scale(logsum, scores_max, sinks, scores_scale, head, 0, block_m)
                        for i, j in T.Parallel(block_m, dim):
                            acc_o[i, j] *= scores_scale[i]
                    for i, j in T.Parallel(block_m, dim):
                        acc_o[i, j] /= logsum[i]
                    T.sync_threads(3, threads)
                    T.copy(acc_o, o_shared)
                    T.sync_threads(3, threads)
                    T.copy(o_shared, output[bz, bx * block_m : (bx + 1) * block_m, head, :])

        return _gqa_sw_fwd_packed_main

    return _gqa_sw_fwd_packed_func


class GQADenseSlidingWindowKernel(Kernel, GQADenseFwdInterface):
    """SM90 Dense sliding-window kernel with a native BSHD ABI."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """The contiguous windowed region, which FP8 has its own implementation for."""
        if call.return_lse:
            return "does not return the log-sum-exp"
        if call.is_fp8 or not call.uses_sliding_window:
            return "does not serve this call"
        if not call.whole_head_groups:
            return "requires heads to be a multiple of heads_kv"
        if call.max_seqlen_q != call.seqlen_kv:
            return "a sliding window requires equal Q and KV lengths"
        return call.tensor_core_dim_refusal

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """Compiles exact extents, so the query length is in the identity."""
        args = dict(
            batch=call.batch,
            heads=call.heads,
            heads_kv=call.heads_kv,
            seq_len=call.max_seqlen_q,
            dim=call.dim,
            is_causal=call.is_causal,
            window_size_left=call.window_size_left,
            window_size_right=call.window_size_right,
            dtype=call.dtype,
            sm_scale=call.sm_scale,
            softcap=call.softcap,
            has_sinks=call.has_sinks,
            **call.rope_args,
            device_index=call.device_index,
        )
        return tuple(args.values()), lambda: cls(**args)

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len: int,
        dim: int,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        dtype: torch.dtype,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        *,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        has_sinks: bool = False,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.has_sinks = has_sinks
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.seq_len = seq_len
        self.dim = dim
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.dtype = dtype
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.rope = make_dense_qk_rope_preprocessor(
            fuse_rope=fuse_rope,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            seq_len_q=seq_len,
            seq_len_kv=seq_len,
            dim=dim,
            max_position=max_position,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            dtype=self.dtype_str,
        )
        self.kernel = self._builder()
        self.init_config()

    def _builder(self):
        """The attention program's builder, which takes the configuration."""
        return _gqa_sw_fwd_wgmma_pipelined_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.seq_len,
            self.dim,
            self.is_causal,
            self.window_size_left,
            self.window_size_right,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
            has_sinks=self.has_sinks,
        )

    @property
    def default_config(self) -> dict:
        return {
            "block_m": 128,
            "block_n": 128,
            "num_stages": 3,
            "threads": 256,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        configs = itertools.product([64, 128], [64, 128], [2, 3], [128, 256])
        # Each 128-thread warpgroup takes 64 rows of the FullRow GEMMs, so 256 threads
        # need a 128-row tile.
        return [
            {"block_m": m, "block_n": n, "num_stages": s, "threads": t}
            for m, n, s, t in configs
            if m >= t // 2
        ]

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._require_devices(q=q, k=k, v=v)
        attention, rope = self.program(self._compile)
        if rope is not None:
            q, k = rope(q, k, rope_cos, rope_sin)
        return attention(q, k, v, sinks if self.has_sinks else q)

    def _compile(self, cfg: dict) -> tuple:
        """The attention program for *cfg*, and the Q/K rotation ahead of it or ``None``."""
        attention = self.kernel(cfg["block_m"], cfg["block_n"], cfg["num_stages"], cfg["threads"])
        rope = self.rope.build() if self.rope is not None else None
        return CompiledProgram(attention), rope


class GQADenseSlidingWindowBandKernel(GQADenseSlidingWindowKernel):
    """SM90 causal sliding window whose band fits two key tiles.

    One CTA serves a (query tile, KV head): the band's key and value tiles load once and
    serve the KV head's query heads in turn.
    """

    preferred_over = frozenset({"gqa_dense_sliding_window"})
    _BAND_TILE = 128

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """A causal window of at most one key tile whose band fits shared memory."""
        reason = super().refusal(call)
        if reason is not None:
            return reason
        if not call.is_causal or not 0 <= call.window_size_left <= cls._BAND_TILE:
            return "the window reaches past one key tile"
        # Two key and two value tiles, a double-buffered query tile and the output tile:
        # seven 128 x 128 16-bit tiles, 224 KB, inside SM90's 227 KB a block may opt into.
        if call.dim > 128:
            return "the band and a double-buffered query tile exceed shared memory"
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """Compiles exact extents, so the query length is in the identity."""
        args = dict(
            batch=call.batch,
            heads=call.heads,
            heads_kv=call.heads_kv,
            seq_len=call.max_seqlen_q,
            dim=call.dim,
            window_size_left=call.window_size_left,
            dtype=call.dtype,
            sm_scale=call.sm_scale,
            softcap=call.softcap,
            has_sinks=call.has_sinks,
            **call.rope_args,
            device_index=call.device_index,
        )
        return tuple(args.values()), lambda: cls(**args)

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len: int,
        dim: int,
        window_size_left: int,
        dtype: torch.dtype,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        *,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        has_sinks: bool = False,
        device_index: int | None = None,
    ) -> None:
        # The band serves causal windows only, which see no key past the query.
        super().__init__(
            batch,
            heads,
            heads_kv,
            seq_len,
            dim,
            True,
            window_size_left,
            0,
            dtype,
            sm_scale,
            softcap,
            fuse_rope=fuse_rope,
            max_position=max_position,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            has_sinks=has_sinks,
            device_index=device_index,
        )

    def _builder(self):
        """The attention program's builder, which takes the stage count."""
        return _gqa_sw_fwd_packed_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.seq_len,
            self.dim,
            self.window_size_left,
            self._BAND_TILE,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
            has_sinks=self.has_sinks,
        )

    @property
    def default_config(self) -> dict:
        return {"num_stages": 2}

    @property
    def autotune_configs(self) -> list[dict]:
        return [{"num_stages": stages} for stages in (1, 2)]

    def _compile(self, cfg: dict) -> tuple:
        """The attention program for *cfg*, and the Q/K rotation ahead of it or ``None``."""
        rope = self.rope.build() if self.rope is not None else None
        return CompiledProgram(self.kernel(cfg["num_stages"])), rope
