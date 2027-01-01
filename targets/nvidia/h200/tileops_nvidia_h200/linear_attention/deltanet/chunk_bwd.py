"""
DeltaNet backward: given dL/do, compute (dq, dk, dv, dbeta); the recurrence has no gate.

Backward:
  1. bwd_parallel: per-chunk gradients and the walk's operator -(W^T K)
     (grid: num_chunks x B x H)
  2. dh_walk: sequential dh propagation, one matmul a chunk (grid: DV / block_v x B x H)
  3. compute_w_u_bwd: the dh corrections, the w/u backward and the A_inv backward
     -> dk, dv, dbeta (grid: num_chunks x B x H)
"""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops.contracts.linear_attention import DeltaNetChunkBwdInterface, DeltaNetChunkCall
from tileops_nvidia_h200.linear_attention._common import head_count_refusal
from tileops_nvidia_h200.linear_attention.deltanet.autotune import tune_program
from tileops_nvidia_h200.linear_attention.deltanet.compute_w_u_bwd import compute_w_u_bwd_tl
from tileops_nvidia_h200.linear_attention.deltanet.walk import (
    extent_refusal,
    walk_block_v,
    walk_block_v_options,
    walk_shared_bytes,
    walk_stage_options,
    walk_threads,
    walk_tl,
)
from tileops_nvidia_h200.linear_attention.v_tile import (
    fit_launches,
    gemm_threads,
    min_gemm_n,
    min_gemm_n_threads,
    wgmma_capable,
)

__all__ = [
    "DeltaNetChunkBwdKernel",
]


@target_cache(maxsize=32)
def _bwd_parallel_tl(
    batch: int,
    head: int,
    seq_len: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    dtype: str = "float32",
):
    """Parallel per-chunk backward gradients.

    Grid: (num_chunks, batch, head) -- fully parallel across chunks.
    Computes everything that does NOT depend on dh_buf from other chunks.

    Outputs: dq, dk_partial, du_partial, v_new, dh_local and the walk's per-chunk operator
    -(w^T k).
    """
    accum_dtype = "float32"
    block_C = chunk_size
    num_chunks = seq_len // block_C

    @tilelang.jit(
        out_idx=[-6, -5, -4, -3, -2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        },
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _func(threads=256):
        if dim_v < min_gemm_n(threads):
            raise ValueError(
                f"dim_v ({dim_v}) is below the minimum T.gemm N extent "
                f"({min_gemm_n(threads)}) at {threads} threads"
            )

        @T.prim_func
        def bwd_parallel_kernel(
            do: T.Tensor([batch, head, seq_len, dim_v], dtype),
            q: T.Tensor([batch, head, seq_len, dim_k], dtype),
            k: T.Tensor([batch, head, seq_len, dim_k], dtype),
            w: T.Tensor([batch, head, seq_len, dim_k], dtype),
            u: T.Tensor([batch, head, seq_len, dim_v], dtype),
            S: T.Tensor([batch, head, num_chunks + 1, dim_k, dim_v], accum_dtype),
            # Outputs
            dq: T.Tensor([batch, head, seq_len, dim_k], dtype),
            dk_partial: T.Tensor([batch, head, seq_len, dim_k], dtype),
            du_partial: T.Tensor([batch, head, seq_len, dim_v], dtype),
            v_new_out: T.Tensor([batch, head, seq_len, dim_v], dtype),
            dh_local: T.Tensor([batch, head, num_chunks, dim_k, dim_v], accum_dtype),
            neg_wk: T.Tensor([batch, head, num_chunks, dim_k, dim_k], dtype),
        ):
            with T.Kernel(num_chunks, batch, head, threads=threads) as (tid, bid, hid):
                q_c = T.alloc_shared([block_C, dim_k], dtype)
                k_c = T.alloc_shared([block_C, dim_k], dtype)
                w_c = T.alloc_shared([block_C, dim_k], dtype)
                u_c = T.alloc_shared([block_C, dim_v], dtype)
                do_c = T.alloc_shared([block_C, dim_v], dtype)
                h_c = T.alloc_shared([dim_k, dim_v], dtype)
                v_new_c = T.alloc_shared([block_C, dim_v], dtype)
                attn = T.alloc_shared([block_C, block_C], dtype)
                d_v_new_c = T.alloc_shared([block_C, dim_v], dtype)
                d_attn = T.alloc_shared([block_C, block_C], dtype)
                ws_frag = T.alloc_fragment([block_C, dim_v], accum_dtype)
                attn_frag = T.alloc_fragment([block_C, block_C], accum_dtype)
                d_v_new_frag = T.alloc_fragment([block_C, dim_v], accum_dtype)
                d_attn_frag = T.alloc_fragment([block_C, block_C], accum_dtype)
                d_q_c_frag = T.alloc_fragment([block_C, dim_k], accum_dtype)
                d_k_c_frag = T.alloc_fragment([block_C, dim_k], accum_dtype)
                dh_frag = T.alloc_fragment([dim_k, dim_v], accum_dtype)

                T.copy(q[bid, hid, tid * block_C : (tid + 1) * block_C, :], q_c, disable_tma=True)
                T.copy(k[bid, hid, tid * block_C : (tid + 1) * block_C, :], k_c, disable_tma=True)
                T.clear(attn_frag)
                T.gemm(q_c, k_c, attn_frag, transpose_B=True)
                for i, j in T.Parallel(block_C, block_C):
                    attn[i, j] = T.if_then_else(i >= j, attn_frag[i, j], T.float32(0.0))

                T.copy(w[bid, hid, tid * block_C : (tid + 1) * block_C, :], w_c, disable_tma=True)
                T.copy(u[bid, hid, tid * block_C : (tid + 1) * block_C, :], u_c, disable_tma=True)
                T.copy(S[bid, hid, tid, :, :], h_c, disable_tma=True)
                # Recompute the values consumed by the backward recurrence.
                T.clear(ws_frag)
                T.gemm(w_c, h_c, ws_frag)
                for i, j in T.Parallel(block_C, dim_v):
                    v_new_c[i, j] = u_c[i, j] - ws_frag[i, j]

                T.copy(
                    v_new_c,
                    v_new_out[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )

                T.copy(do[bid, hid, tid * block_C : (tid + 1) * block_C, :], do_c, disable_tma=True)
                # d_v_new_c = attn^T @ do_c (partial du)
                T.clear(d_v_new_frag)
                T.gemm(attn, do_c, d_v_new_frag, transpose_A=True)
                T.copy(d_v_new_frag, d_v_new_c)

                # d_attn = do_c @ v_new_c^T (causal masked)
                T.clear(d_attn_frag)
                T.gemm(do_c, v_new_c, d_attn_frag, transpose_B=True)
                for i, j in T.Parallel(block_C, block_C):
                    d_attn[i, j] = T.if_then_else(i >= j, d_attn_frag[i, j], T.float32(0.0))

                T.clear(d_q_c_frag)
                # dq from inter-chunk: do * q @ h -> dq += do @ h^T
                T.gemm(do_c, h_c, d_q_c_frag, transpose_B=True)
                q_late = T.alloc_shared([block_C, dim_k], dtype)
                T.copy(
                    q[bid, hid, tid * block_C : (tid + 1) * block_C, :], q_late, disable_tma=True
                )
                k_late = T.alloc_shared([block_C, dim_k], dtype)
                T.copy(
                    k[bid, hid, tid * block_C : (tid + 1) * block_C, :], k_late, disable_tma=True
                )
                # dq/dk from d_attn
                T.gemm(d_attn, k_late, d_q_c_frag)
                T.copy(
                    d_q_c_frag,
                    dq[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )

                T.clear(d_k_c_frag)
                T.gemm(d_attn, q_late, d_k_c_frag, transpose_A=True)
                T.copy(
                    d_k_c_frag,
                    dk_partial[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )

                T.clear(dh_frag)
                # dh from q: q^T @ do
                T.gemm(q_late, do_c, dh_frag, transpose_A=True)

                w_late = T.alloc_shared([block_C, dim_k], dtype)
                T.copy(
                    w[bid, hid, tid * block_C : (tid + 1) * block_C, :], w_late, disable_tma=True
                )
                dh_sub_frag = T.alloc_fragment([dim_k, dim_v], accum_dtype)
                T.clear(dh_sub_frag)
                T.gemm(w_late, d_v_new_c, dh_sub_frag, transpose_A=True)
                for i, j in T.Parallel(dim_k, dim_v):
                    dh_frag[i, j] -= dh_sub_frag[i, j]
                T.copy(
                    d_v_new_c,
                    du_partial[bid, hid, tid * block_C : (tid + 1) * block_C, :],
                    disable_tma=True,
                )
                T.copy(dh_frag, dh_local[bid, hid, tid, :, :], disable_tma=True)

                # The walk's chunk operator: dh <- dh + dh_local - (w^T k) dh.
                wk_frag = T.alloc_fragment([dim_k, dim_k], accum_dtype)
                T.clear(wk_frag)
                T.gemm(w_late, k_late, wk_frag, transpose_A=True)
                for i, j in T.Parallel(dim_k, dim_k):
                    neg_wk[bid, hid, tid, i, j] = -wk_frag[i, j]

        return bwd_parallel_kernel

    return _func


def _parallel_outputs(c: int, k: int, v: int) -> tuple[tuple[int, int], ...]:
    """Output extents of the per-chunk gradient program's matmuls."""
    return (c, c), (c, k), (c, v), (k, k), (k, v)


def _wu_outputs(c: int, k: int, v: int) -> tuple[tuple[int, int], ...]:
    """Output extents of the w/u program's matmuls."""
    return (c, c), (c, k), (c, v)


class DeltaNetChunkBwdKernel(Kernel, DeltaNetChunkBwdInterface):
    """DeltaNet backward kernel: do -> (dq, dk, dv, dbeta) in the module's three programs."""

    supported_archs: list[int] = [80, 89, 90]

    @classmethod
    def refusal(cls, call: DeltaNetChunkCall) -> str | None:
        """Why no program serves this call, or ``None``.

        Reads the shared memory the three programs hold as written at their smallest
        configuration (the walk at one stage over its narrowest value tile, the w/u program
        reusing storage where the head dims are equal); TileLang may place a program in more
        or less.
        """
        reason = head_count_refusal(call.heads) or extent_refusal(call, reduces_v=True)
        if reason is not None or not call.smem_budget:
            return reason or super().refusal(call)
        c, k, v, elem = call.chunk_size, call.dim_k, call.dim_v, call.dtype.itemsize
        need = max(
            cls._parallel_live_bytes(c, k, v, elem),
            walk_shared_bytes(k, walk_block_v_options(v)[0], elem, 1),
            cls._wu_live_bytes(c, k, v, elem, reuse=k == v),
        )
        if need <= call.smem_budget:
            return super().refusal(call)
        return (
            f"needs at least {need} bytes of shared memory per block at chunk {c}, head dims "
            f"{k} / {v} in {call.dtype}; the device gives {call.smem_budget}"
        )

    def __init__(self, call: DeltaNetChunkCall):
        super().__init__(device_index=call.device_index)
        self.batch = call.batch
        self.head = call.heads
        self.seq_len = call.seq_len
        self.chunk_size = call.chunk_size
        self.dim_k = call.dim_k
        self.dim_v = call.dim_v
        self.dtype = call.dtype
        budget = self.build_target.smem_budget
        elem = call.dtype.itemsize
        self.wgmma = wgmma_capable(self.build_target.arch, elem)
        self._wu_reuse = (
            bool(budget)
            and call.dim_k == call.dim_v
            and self._wu_live_bytes(call.chunk_size, call.dim_k, call.dim_v, elem, reuse=False)
            > budget
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        return self._default_config_for(
            self.build_target.smem_budget,
            self.build_target.sm_count,
            self.batch * self.head,
            self.chunk_size,
            self.dim_k,
            self.dim_v,
            self.dtype.itemsize,
            self.wgmma,
        )

    @classmethod
    def _default_config_for(
        cls,
        budget: int,
        sm_count: int,
        heads: int,
        chunk_size: int,
        dim_k: int,
        dim_v: int,
        elem: int,
        wgmma: bool,
    ) -> dict:
        """The config this kernel builds at *budget* bytes of shared memory per block."""
        parallel_threads = gemm_threads(
            min_gemm_n_threads(256 if chunk_size >= 64 else 128, dim_v),
            wgmma,
            *_parallel_outputs(chunk_size, dim_k, dim_v),
        )
        block_v = walk_block_v(budget, sm_count, heads, dim_k, dim_v, elem)
        # The w/u program keeps several [chunk, head dim] f32 fragments live; one warp group
        # holds a 64 x 64 one in 32 registers a thread, and past that it spills.
        wu_threads = gemm_threads(
            min_gemm_n_threads(
                256 if chunk_size * max(dim_k, dim_v) > 64 * 64 else 128,
                min(chunk_size, dim_k, dim_v),
            ),
            wgmma,
            *_wu_outputs(chunk_size, dim_k, dim_v),
        )
        return {
            "num_stages": max(walk_stage_options(budget, dim_k, block_v, elem)),
            "block_v": block_v,
            "threads": wu_threads,
            "parallel_threads": parallel_threads,
        }

    @staticmethod
    def _parallel_live_bytes(c: int, k: int, v: int, elem: int) -> int:
        """Live operands after the early q/k/w loads end and before their later reloads."""
        return (
            max(
                c * k + c * v + k * v + c * c,
                3 * c * v + k * v + c * c,
                2 * c * v + k * v + c * c,
                2 * c * k + 2 * c * v + c * c,
            )
            * elem
        )

    @staticmethod
    def _wu_live_bytes(c: int, k: int, v: int, elem: int, reuse: bool) -> int:
        """Operands the w/u program holds in each phase as written, with the FP32 beta row and
        *reuse* as in ``compute_w_u_bwd_tl``; TileLang may share more of them itself."""
        held = 1 if reuse else 2
        return 4 * c + elem * max(
            c * k + held * (k * v + c * v),  # du, dk_corr and dw products
            3 * c * k + 3 * c * v,  # dA_inv products
            3 * c * k + 2 * c * v + held * c * c,  # Au and Aw products
            2 * c * k + 4 * c * c,  # inverse derivative
        )

    def autotune(self, warmup: int = 10, rep: int = 10) -> None:
        """Autotune each sub-kernel independently and merge best configs."""
        args = (
            self.batch,
            self.head,
            self.seq_len,
            self.chunk_size,
            self.dim_k,
            self.dim_v,
            self.dtype_str,
        )
        default = self.default_config
        elem = self.dtype.itemsize
        budget = self.build_target.smem_budget

        def tune(jit, configs, untuned):
            return tune_program(self, jit, configs, untuned, warmup, rep)

        shape = (self.chunk_size, self.dim_k, self.dim_v)
        parallel_best = tune(
            _bwd_parallel_tl(*args),
            fit_launches(
                [{"threads": min_gemm_n_threads(t, self.dim_v)} for t in (128, 256)],
                self.wgmma,
                *_parallel_outputs(*shape),
            ),
            {"threads": default["parallel_threads"]},
        )
        walk_best = tune(
            walk_tl(*args, backward=True),
            [
                {"block_v": b, "num_stages": ns, "threads": walk_threads(b, self.dim_k, self.wgmma)}
                for b in walk_block_v_options(self.dim_v)
                for ns in walk_stage_options(budget, self.dim_k, b, elem)
            ],
            {
                "block_v": default["block_v"],
                "num_stages": default["num_stages"],
                "threads": walk_threads(default["block_v"], self.dim_k, self.wgmma),
            },
        )
        wu_best = tune(
            compute_w_u_bwd_tl(*args, reuse=self._wu_reuse),
            fit_launches(
                [{"threads": min_gemm_n_threads(t, min(shape))} for t in (128, 256)],
                self.wgmma,
                *_wu_outputs(*shape),
            ),
            {"threads": default["threads"]},
        )
        self._publish_tuned(
            {
                "num_stages": walk_best["num_stages"],
                "block_v": walk_best["block_v"],
                "threads": wu_best["threads"],
                "parallel_threads": parallel_best["threads"],
            }
        )

    def _programs(self, cfg: dict):
        """The per-chunk gradients, the dh walk and the w/u backward *cfg* states."""
        args = (
            self.batch,
            self.head,
            self.seq_len,
            self.chunk_size,
            self.dim_k,
            self.dim_v,
            self.dtype_str,
        )
        block_v = cfg["block_v"]
        return (
            CompiledProgram(_bwd_parallel_tl(*args)(cfg["parallel_threads"])),
            CompiledProgram(
                walk_tl(*args, backward=True)(
                    block_v, cfg["num_stages"], walk_threads(block_v, self.dim_k, self.wgmma)
                )
            ),
            CompiledProgram(compute_w_u_bwd_tl(*args, reuse=self._wu_reuse)(cfg["threads"])),
        )

    def forward(
        self,
        do: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        S: torch.Tensor,
        Aw: torch.Tensor,
        Au: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # The compiled programs use packed buffers, including the saved forward inputs.
        do, q, k, v, beta, S, Aw, Au, w, u = (
            tensor.contiguous() for tensor in (do, q, k, v, beta, S, Aw, Au, w, u)
        )
        bwd_parallel_fn, dh_walk_fn, wu_bwd_fn = self.program(self._programs)
        dq, dk_partial, du_partial, v_new, dh_local, neg_wk = bwd_parallel_fn(do, q, k, w, u, S)
        dh = dh_walk_fn(neg_wk, dh_local)
        dk, dv, dbeta = wu_bwd_fn(dh, v_new, du_partial, S, Aw, Au, k, v, beta, dk_partial)
        return dq, dk, dv, dbeta
