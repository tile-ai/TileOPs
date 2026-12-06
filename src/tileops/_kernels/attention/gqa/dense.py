"""Dense BSHD grouped-query attention kernels."""

import tilelang
import tilelang.language as T
import torch
from tilelang.layout import make_swizzled_layout

from tileops._kernels.attention.call_spec import AttentionCall, GQADenseFwdInterface
from tileops._kernels.attention.gqa.dense_rope import dense_qk_rope_builder
from tileops._kernels.attention.online_softmax import (
    make_apply_softcap,
    make_dense_sink_scale,
)
from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel

__all__ = ["GQADenseWSKernel"]


# The build options of every dense GQA program, the persistent ones included.
PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}
COMPILE_FLAGS = ["--use_fast_math", *CUDA_COMPILE_FLAGS]


# Keep O at slot 3 in both signatures: JIT output indices are shared across specializations.
@target_cache(maxsize=32)
@tilelang.jit(out_idx=[3], pass_configs=PASS_CONFIGS, compile_flags=COMPILE_FLAGS)
def _gqa_dense_ws_kernel(
    B,
    H,
    Hkv,
    D,
    is_causal,
    sm_scale,
    softcap,
    dtype,
    has_sinks=False,
    with_lse=False,
):
    """Build the Dense WS program; its online softmax carries the previous tile's alpha.

    With ``with_lse`` the program also writes each query row's natural-log log-sum-exp
    into ``Lse``, ``[B, H, seq_len_q]``."""
    score_scale = (1.0 / D) ** 0.5 if sm_scale is None else sm_scale
    use_softcap = softcap > 0.0
    scale = LOG2E if use_softcap else score_scale * LOG2E
    groups = H // Hkv
    accum = "float"
    block_M = block_N = 128
    nsK = nsV = 2
    threads = 384
    half = block_M // 2
    # Threads of the two MMA consumer warpgroups.
    nmma = 256
    Pol = T.GemmWarpPolicy.FullRow
    seq_len_q = T.dynamic("seq_len_q")
    seq_len_kv = T.dynamic("seq_len_kv")

    sink_scale = make_dense_sink_scale(scale, half)
    apply_softcap = make_apply_softcap(score_scale, softcap, accum, half, block_N)

    @T.macro
    def store_lse(Lse, logsum, sm, bz, by, row0):
        # exp2(s * scale - sm * scale) summed to logsum: ln(logsum) + sm * scale * ln 2.
        for i in T.Parallel(half):
            if row0 + i < seq_len_q:
                Lse[bz, by, row0 + i] = T.if_then_else(
                    logsum[i] > 0,
                    T.log(logsum[i]) + sm[i] * T.cast(scale / LOG2E, accum),
                    -T.infinity(accum),
                )

    @T.macro
    def kv_step(
        wg,
        k,
        masked,
        Qs,
        Ks,
        Vs,
        kready,
        kfree,
        vready,
        vfree,
        acc_s,
        pcast,
        acc_o,
        sm,
        smp,
        alpha,
        ss,
        logsum,
        row_limit,
        my_bar,
        nxt_bar,
    ):
        """Key step k: under the issue turn, QK of key tile k and PV of tile k - 1; then the
        softmax of tile k. With ``masked`` it masks the keys past ``row_limit`` (causal) or
        past the keys."""
        sk = k % nsK
        svp = (k - 1) % nsV
        T.sync_threads(my_bar, nmma)
        T.mbarrier_wait_parity(kready[sk], (k // nsK) % 2)
        T.wgmma_gemm(
            Qs[wg, :, :], Ks[sk, :, :], acc_s, transpose_B=True, policy=Pol, clear_accum=True
        )
        for i, j in T.Parallel(half, D):
            acc_o[i, j] *= alpha[i]
        T.mbarrier_wait_parity(vready[svp], ((k - 1) // nsV) % 2)
        T.wgmma_gemm(pcast, Vs[svp, :, :], acc_o, policy=Pol, clear_accum=False)
        T.named_barrier_arrive(nxt_bar, nmma)
        T.wait_wgmma(1)
        T.mbarrier_arrive(kfree[sk])
        if masked:
            if is_causal:
                for i, j in T.Parallel(half, block_N):
                    acc_s[i, j] = T.if_then_else(
                        row_limit - k * block_N + i >= j, acc_s[i, j], -T.infinity(accum)
                    )
            else:
                for i, j in T.Parallel(half, block_N):
                    acc_s[i, j] = T.if_then_else(
                        k * block_N + j < seq_len_kv, acc_s[i, j], -T.infinity(accum)
                    )
        if use_softcap:
            apply_softcap(acc_s)
        T.copy(sm, smp)
        T.reduce_max(acc_s, sm, dim=1, clear=False)
        for i in T.Parallel(half):
            alpha[i] = T.exp2(smp[i] * scale - sm[i] * scale)
        for i, j in T.Parallel(half, block_N):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - sm[i] * scale)
        T.reduce_sum(acc_s, ss, dim=1)
        T.wait_wgmma(0)
        T.mbarrier_arrive(vfree[svp])
        for i in T.Parallel(half):
            logsum[i] = logsum[i] * alpha[i] + ss[i]
        T.copy(acc_s, pcast)

    @T.macro
    def consume(
        wg,
        Qs,
        Ks,
        Vs,
        Os,
        O,
        q_bar,
        kready,
        kfree,
        vready,
        vfree,
        Sinks,
        Lse,
        q0,
        eff,
        causal_offset,
        by,
        bz,
    ):
        """Consumer warpgroup ``wg``: query rows ``q0 + 64 wg`` onward; the two groups pass the
        MMA issue turn between them."""
        T.set_max_nreg(240, 1)
        r0 = wg * half
        my_bar = wg + 1
        nxt_bar = 2 - wg
        acc_s = T.alloc_fragment([half, block_N], accum)
        pcast = T.alloc_fragment([half, block_N], dtype)  # register-P (rs-wgmma)
        acc_o = T.alloc_fragment([half, D], accum)
        sm = T.alloc_fragment([half], accum)
        smp = T.alloc_fragment([half], accum)
        alpha = T.alloc_fragment([half], accum)
        ss = T.alloc_fragment([half], accum)
        logsum = T.alloc_fragment([half], accum)

        T.fill(acc_o, 0)
        T.fill(logsum, 0)
        T.fill(alpha, 1.0)
        T.fill(sm, -T.infinity(accum))
        T.mbarrier_wait_parity(q_bar, 0)
        if wg == 1:
            T.named_barrier_arrive(1, nmma)

        T.sync_threads(my_bar, nmma)
        T.mbarrier_wait_parity(kready[0], 0)
        T.wgmma_gemm(
            Qs[wg, :, :], Ks[0, :, :], acc_s, transpose_B=True, policy=Pol, clear_accum=True
        )
        T.named_barrier_arrive(nxt_bar, nmma)
        T.wait_wgmma(0)
        T.mbarrier_arrive(kfree[0])
        row_limit = q0 + r0 + causal_offset
        if is_causal and row_limit < block_N - 1:
            for i, j in T.Parallel(half, block_N):
                acc_s[i, j] = T.if_then_else(row_limit + i >= j, acc_s[i, j], -T.infinity(accum))
        elif not is_causal and seq_len_kv < block_N:
            for i, j in T.Parallel(half, block_N):
                acc_s[i, j] = T.if_then_else(j < seq_len_kv, acc_s[i, j], -T.infinity(accum))
        if use_softcap:
            apply_softcap(acc_s)
        T.reduce_max(acc_s, sm, dim=1, clear=False)
        for i, j in T.Parallel(half, block_N):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - sm[i] * scale)
        T.reduce_sum(acc_s, ss, dim=1)
        for i in T.Parallel(half):
            logsum[i] = ss[i]
        T.copy(acc_s, pcast)

        # Key tiles below nu need no mask.
        if is_causal:
            nu = T.alloc_var("int32", init=T.max(1, T.min(eff, T.floordiv(row_limit + 1, block_N))))
        else:
            nu = T.alloc_var("int32", init=T.max(1, T.floordiv(seq_len_kv, block_N)))
        for k in T.serial(1, nu):
            kv_step(
                wg,
                k,
                False,
                Qs,
                Ks,
                Vs,
                kready,
                kfree,
                vready,
                vfree,
                acc_s,
                pcast,
                acc_o,
                sm,
                smp,
                alpha,
                ss,
                logsum,
                row_limit,
                my_bar,
                nxt_bar,
            )
        for k in T.serial(nu, eff):
            kv_step(
                wg,
                k,
                True,
                Qs,
                Ks,
                Vs,
                kready,
                kfree,
                vready,
                vfree,
                acc_s,
                pcast,
                acc_o,
                sm,
                smp,
                alpha,
                ss,
                logsum,
                row_limit,
                my_bar,
                nxt_bar,
            )

        svp = (eff - 1) % nsV
        for i, j in T.Parallel(half, D):
            acc_o[i, j] *= alpha[i]
        T.mbarrier_wait_parity(vready[svp], ((eff - 1) // nsV) % 2)
        T.wgmma_gemm(pcast, Vs[svp, :, :], acc_o, policy=Pol, clear_accum=False)
        T.wait_wgmma(0)
        T.mbarrier_arrive(vfree[svp])
        if has_sinks:
            sink_scale(logsum, sm, Sinks, alpha, by, 0, half)
            for i in T.Parallel(half):
                alpha[i] /= logsum[i]
        else:
            for i in T.Parallel(half):
                alpha[i] = 1.0 / logsum[i]
        if with_lse:
            store_lse(Lse, logsum, sm, bz, by, q0 + r0)
        for i, j in T.Parallel(half, D):
            acc_o[i, j] *= alpha[i]
        T.copy(acc_o, Os[wg, :, :])
        T.fence_proxy_async()
        T.sync_threads(3 + wg, 128)
        T.copy(Os[wg, :, :], O[bz, q0 + r0 : q0 + r0 + half, by, :])

    @T.macro
    def attention(
        Q: T.Tensor([B, seq_len_q, H, D], dtype),
        K: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
        V: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
        O: T.Tensor([B, seq_len_q, H, D], dtype),
        Sinks=None,
        Lse=None,
    ):
        with T.Kernel(T.ceildiv(seq_len_q, block_M), H, B, threads=threads) as (bx, by, bz):
            Qs = T.alloc_shared([2, half, D], dtype)
            Ks = T.alloc_shared([nsK, block_N, D], dtype)
            Vs = T.alloc_shared([nsV, block_N, D], dtype)
            # Each consumer warpgroup stages its output here for one TMA store.
            Os = T.alloc_shared([2, half, D], dtype)
            T.annotate_layout(
                {
                    Qs: make_swizzled_layout(Qs),
                    Ks: make_swizzled_layout(Ks),
                    Vs: make_swizzled_layout(Vs),
                }
            )

            q_bar = T.alloc_barrier([32])
            kready = T.alloc_barrier([32] * nsK)
            kfree = T.alloc_barrier([nmma] * nsK)
            vready = T.alloc_barrier([32] * nsV)
            vfree = T.alloc_barrier([nmma] * nsV)

            cv = by // groups
            q0 = bx * block_M
            causal_offset = T.alloc_var("int32", init=seq_len_kv - seq_len_q)
            if is_causal:
                eff = T.alloc_var(
                    "int32",
                    init=T.min(
                        T.ceildiv(seq_len_kv, block_N),
                        T.ceildiv(q0 + block_M + causal_offset, block_N),
                    ),
                )
            else:
                eff = T.alloc_var("int32", init=T.ceildiv(seq_len_kv, block_N))
            tx = T.get_thread_binding()

            if tx >= 256:
                T.set_max_nreg(24, 0)  # the producer only issues TMA
            if tx >= 256 and tx < 288:  # one producer warp issues the loads
                T.tma_copy(Q[bz, q0 : q0 + half, by, :], Qs[0, :, :], barrier=q_bar)
                T.tma_copy(Q[bz, q0 + half : q0 + block_M, by, :], Qs[1, :, :], barrier=q_bar)
                T.mbarrier_arrive(q_bar)
                for k in T.serial(eff):
                    sk = k % nsK
                    T.mbarrier_wait_parity(kfree[sk], ((k // nsK) % 2) ^ 1)
                    T.tma_copy(
                        K[bz, k * block_N : (k + 1) * block_N, cv, :],
                        Ks[sk, :, :],
                        barrier=kready[sk],
                    )
                    T.mbarrier_arrive(kready[sk])
                    sv = k % nsV
                    T.mbarrier_wait_parity(vfree[sv], ((k // nsV) % 2) ^ 1)
                    T.tma_copy(
                        V[bz, k * block_N : (k + 1) * block_N, cv, :],
                        Vs[sv, :, :],
                        barrier=vready[sv],
                    )
                    T.mbarrier_arrive(vready[sv])

            with T.ws(0):
                consume(
                    0,
                    Qs,
                    Ks,
                    Vs,
                    Os,
                    O,
                    q_bar,
                    kready,
                    kfree,
                    vready,
                    vfree,
                    Sinks,
                    Lse,
                    q0,
                    eff,
                    causal_offset,
                    by,
                    bz,
                )
            with T.ws(1):
                consume(
                    1,
                    Qs,
                    Ks,
                    Vs,
                    Os,
                    O,
                    q_bar,
                    kready,
                    kfree,
                    vready,
                    vfree,
                    Sinks,
                    Lse,
                    q0,
                    eff,
                    causal_offset,
                    by,
                    bz,
                )

    if has_sinks:

        @T.prim_func
        def with_sinks(
            Q: T.Tensor([B, seq_len_q, H, D], dtype),
            K: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
            V: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
            O: T.Tensor([B, seq_len_q, H, D], dtype),
            Sinks: T.Tensor([H], "float32"),
        ):
            attention(Q, K, V, O, Sinks)

        return with_sinks

    if with_lse:

        @T.prim_func
        def main_with_lse(
            Q: T.Tensor([B, seq_len_q, H, D], dtype),
            K: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
            V: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
            O: T.Tensor([B, seq_len_q, H, D], dtype),
            Lse: T.Tensor([B, H, seq_len_q], accum),
        ):
            attention(Q, K, V, O, Lse=Lse)

        return main_with_lse

    @T.prim_func
    def main(
        Q: T.Tensor([B, seq_len_q, H, D], dtype),
        K: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
        V: T.Tensor([B, seq_len_kv, Hkv, D], dtype),
        O: T.Tensor([B, seq_len_q, H, D], dtype),
    ):
        attention(Q, K, V, O)

    return main


class GQADenseWSKernel(Kernel, GQADenseFwdInterface):
    """Dense attention using the FA3 two-consumer pipeline."""

    supported_archs: list[int] = [90]
    _program = staticmethod(_gqa_dense_ws_kernel)

    @classmethod
    def shared_bytes(cls, dim: int) -> int:
        """Dynamic shared memory of the program at head dimension ``dim``: two 64-row query
        slots, two key and two value stages of 128 rows and two 64-row output stages."""
        return (2 * 64 + 2 * 128 + 2 * 128 + 2 * 64) * dim * 2

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        """The contiguous prefill region: more than one query position, no window, not FP8,
        at head dimensions whose buffers fit the device."""
        if call.is_fp8 or call.max_seqlen_q == 1 or call.uses_sliding_window:
            return "does not serve this call"
        if not call.whole_head_groups:
            return "requires heads to be a multiple of heads_kv"
        if call.return_lse and call.has_sinks:
            return "does not return the log-sum-exp with sinks"
        reason = call.tensor_core_dim_refusal
        if reason is not None:
            return reason
        if cls.shared_bytes(call.dim) > call.smem_budget:
            return "the query slots and key/value stages exceed shared memory"
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """Accepts its sequence extents at runtime unless RoPE compiles them in."""
        args = cls._entry_args(call)
        runtime = () if call.fuse_rope else ("seq_len_q", "seq_len_kv")
        return tuple(v for k, v in args.items() if k not in runtime), lambda: cls(**args)

    @classmethod
    def _entry_args(cls, call: AttentionCall) -> dict:
        """The constructor arguments for ``call``."""
        return dict(
            **call.contiguous_args,
            seq_len_q=call.max_seqlen_q,
            seq_len_kv=call.seqlen_kv,
            is_causal=call.is_causal,
            return_lse=call.return_lse,
            **call.rope_args,
        )

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len_q: int,
        seq_len_kv: int,
        dim: int,
        is_causal: bool,
        dtype: torch.dtype,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        *,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        has_sinks: bool = False,
        return_lse: bool = False,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.has_sinks = has_sinks
        self.return_lse = return_lse
        self.dtype = dtype
        self._shape_args = (
            batch,
            heads,
            heads_kv,
            dim,
            is_causal,
            dim**-0.5 if sm_scale is None else sm_scale,
            softcap,
            self.dtype_str,
        )
        self._extra_args = self._program_args(dim)
        self.rope = dense_qk_rope_builder(
            fuse_rope=fuse_rope,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            dim=dim,
            max_position=max_position,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            dtype=self.dtype_str,
        )
        self.init_config()
        self.program(self._compile)

    def _compile(self, cfg: dict) -> tuple:
        """The attention program, and the Q/K rotation ahead of it or ``None``."""
        # Exposed as ``self.kernel`` because that is what profiling reads.
        lse = {"with_lse": True} if self.return_lse else {}
        self.kernel = kernel = self._program(
            *self._shape_args, has_sinks=self.has_sinks, **lse, **self._extra_args
        )
        rope = self.rope() if self.rope is not None else None
        return CompiledProgram(kernel), rope

    def _program_args(self, dim: int) -> dict:
        """Build arguments beyond the call's shape; the two-consumer program takes none."""
        return {}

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
        if self.has_sinks:
            return attention(q, k, v, sinks)
        if self.return_lse:
            batch, seq_len_q, heads, _ = q.shape
            lse = torch.empty((batch, heads, seq_len_q), dtype=torch.float32, device=q.device)
            return attention(q, k, v, lse), lse
        return attention(q, k, v)
