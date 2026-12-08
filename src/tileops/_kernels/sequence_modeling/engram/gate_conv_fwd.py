"""Engram GateConv forward kernel (post-projection fusion).

Assumes projection (k = E @ W_K, v = E @ W_V) is done externally via GEMM.
This kernel fuses the remaining memory-bound operations:

    h_norm = RMSNorm(H, w_h)                                   # (M, T, d)
    k_norm = RMSNorm(k, w_h)                                   # (M, T, d)
    alpha  = sigmoid(dot(h_norm, k_norm) / sqrt(d))             # (M, T)
    v_hat  = alpha * v                                          # (M, T, d)
    v_hat_norm = RMSNorm(v_hat, w_v)                            # (M, T, d)
    conv_out = CausalDWConv1D(v_hat_norm, conv_w, kernel=4)     # (M, T, d)
    Y = SiLU(conv_out) + v_hat                                  # (M, T, d)

Saved for backward:
    alpha, rrms_h, rrms_k, rrms_v  — all (M, T) scalars per position

Grid: (T, M) — one thread block per (batch, position).
"""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.sequence_modeling.engram.call_spec import (
    CONV_KERNEL_SIZE,
    EngramGateConvCall,
    EngramGateConvFwdInterface,
)
from tileops._kernels.sequence_modeling.engram.padding import pad_channels, trim_channels
from tileops._kernels.tiling import ALIGNMENT, align_up

__all__ = ["EngramGateConvFwdKernel"]


@T.macro
def causal_conv(conv_out, vhat, rrms_v, rms_w_v, conv_w, bid, tid, d_padded):
    """``conv_out``: the causal depthwise convolution of ``RMSNorm(vhat, rms_w_v)`` at position
    ``tid`` of sequence ``bid``, a position before the sequence reading as zero.

    As PyTorch's left-padded conv1d, ``conv_w[p]`` multiplies position ``tid - (K - 1) + p``.
    """
    for j in T.Parallel(d_padded):
        conv_out[j] = 0.0
    for p in T.serial(CONV_KERNEL_SIZE):
        src_t = tid - (CONV_KERNEL_SIZE - 1) + p
        for j in T.Parallel(d_padded):
            raw_val = T.if_then_else(
                src_t >= 0,
                T.cast(vhat[bid, src_t, j], conv_out.dtype),
                0.0,
            )
            src_rrms = T.if_then_else(
                src_t >= 0,
                rrms_v[bid, src_t],
                0.0,
            )
            normed = raw_val * src_rrms * T.cast(rms_w_v[j], conv_out.dtype)
            conv_out[j] += T.cast(conv_w[p, j], conv_out.dtype) * normed


@target_cache(maxsize=32)
def _engram_gate_conv_fwd_kernel(M, seq_len, d, eps, dtype):
    accum_dtype = "float"
    d_padded = align_up(d, ALIGNMENT)

    @tilelang.jit(
        out_idx=[6, 7, 8, 9, 10, 11],
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _func(threads):
        @T.prim_func
        def main(
            H: T.Tensor((M, seq_len, d_padded), dtype),
            k: T.Tensor((M, seq_len, d_padded), dtype),
            v: T.Tensor((M, seq_len, d_padded), dtype),
            rms_w_h: T.Tensor((d_padded,), dtype),
            rms_w_v: T.Tensor((d_padded,), dtype),
            conv_w: T.Tensor((CONV_KERNEL_SIZE, d_padded), dtype),
            Y: T.Tensor((M, seq_len, d_padded), dtype),
            vhat_buf: T.Tensor((M, seq_len, d_padded), dtype),
            alpha_buf: T.Tensor((M, seq_len), accum_dtype),
            rrms_h_buf: T.Tensor((M, seq_len), accum_dtype),
            rrms_k_buf: T.Tensor((M, seq_len), accum_dtype),
            rrms_v_buf: T.Tensor((M, seq_len), accum_dtype),
        ):
            with T.Kernel(seq_len, M, threads=threads) as (bx, by):
                h_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                k_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                v_1d = T.alloc_fragment((d_padded,), accum_dtype)
                hsq = T.alloc_fragment((1, d_padded), accum_dtype)
                ksq = T.alloc_fragment((1, d_padded), accum_dtype)
                hk_prod = T.alloc_fragment((1, d_padded), accum_dtype)
                sumsq_h = T.alloc_fragment((1,), accum_dtype)
                sumsq_k = T.alloc_fragment((1,), accum_dtype)
                dot_hk = T.alloc_fragment((1,), accum_dtype)

                bid = by
                tid = bx

                for j in T.Parallel(d_padded):
                    h_2d[0, j] = T.cast(H[bid, tid, j], accum_dtype)
                    k_2d[0, j] = T.cast(k[bid, tid, j], accum_dtype)
                    v_1d[j] = T.cast(v[bid, tid, j], accum_dtype)

                for j in T.Parallel(d_padded):
                    hsq[0, j] = h_2d[0, j] * h_2d[0, j]
                T.reduce_sum(hsq, sumsq_h, dim=1)

                for j in T.Parallel(d_padded):
                    ksq[0, j] = k_2d[0, j] * k_2d[0, j]
                T.reduce_sum(ksq, sumsq_k, dim=1)

                rrms_h_val = T.rsqrt(sumsq_h[0] / float(d) + eps)
                rrms_k_val = T.rsqrt(sumsq_k[0] / float(d) + eps)
                rrms_h_buf[bid, tid] = rrms_h_val
                rrms_k_buf[bid, tid] = rrms_k_val

                for j in T.Parallel(d_padded):
                    h_2d[0, j] = h_2d[0, j] * rrms_h_val * T.cast(rms_w_h[j], accum_dtype)
                    k_2d[0, j] = k_2d[0, j] * rrms_k_val * T.cast(rms_w_h[j], accum_dtype)
                for j in T.Parallel(d_padded):
                    hk_prod[0, j] = h_2d[0, j] * k_2d[0, j]
                T.reduce_sum(hk_prod, dot_hk, dim=1)

                alpha_val = 1.0 / (1.0 + T.exp(-(dot_hk[0] / T.sqrt(float(d)))))
                alpha_buf[bid, tid] = alpha_val

                # vhat = alpha * v, and compute rrms_v while vhat is in registers
                vhsq = T.alloc_fragment((1, d_padded), accum_dtype)
                sumsq_v = T.alloc_fragment((1,), accum_dtype)
                for j in T.Parallel(d_padded):
                    vhat_val = alpha_val * v_1d[j]
                    vhat_buf[bid, tid, j] = T.cast(vhat_val, dtype)
                    vhsq[0, j] = vhat_val * vhat_val
                T.reduce_sum(vhsq, sumsq_v, dim=1)
                rrms_v_buf[bid, tid] = T.rsqrt(sumsq_v[0] / float(d) + eps)

            with T.Kernel(seq_len, M, threads=threads) as (bx, by):
                conv_out = T.alloc_fragment((d_padded,), accum_dtype)
                vhat_cur = T.alloc_fragment((d_padded,), accum_dtype)

                bid = by
                tid = bx

                for j in T.Parallel(d_padded):
                    vhat_cur[j] = T.cast(vhat_buf[bid, tid, j], accum_dtype)

                causal_conv(conv_out, vhat_buf, rrms_v_buf, rms_w_v, conv_w, bid, tid, d_padded)

                for j in T.Parallel(d_padded):
                    sig = 1.0 / (1.0 + T.exp(-conv_out[j]))
                    Y[bid, tid, j] = T.cast(conv_out[j] * sig + vhat_cur[j], dtype)

        return main

    return _func


class EngramGateConvFwdKernel(Kernel, EngramGateConvFwdInterface):
    """Engram GateConv forward kernel; the module docstring states the fusion."""

    supported_archs: list[int] = [80, 86, 89, 90]

    def __init__(self, call: EngramGateConvCall):
        super().__init__(device_index=call.device_index)
        self.d = call.d
        self.dtype = call.dtype
        self.d_padded = align_up(call.d, ALIGNMENT)
        self.kernel = _engram_gate_conv_fwd_kernel(
            call.m,
            call.seq_len,
            call.d,
            call.eps,
            self.dtype_str,
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"threads": 128}

    @property
    def autotune_configs(self) -> list[dict]:
        # A (1, d_padded) fragment has a layout only when threads divides d_padded.
        return [{"threads": t} for t in [128, 256, 512] if self.d_padded % t == 0]

    def forward(
        self,
        H: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rms_w_h: torch.Tensor,
        rms_w_v: torch.Tensor,
        conv_w: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the fused gate + conv forward pass, applying and trimming the alignment padding
        the prim_func requires."""
        inputs = pad_channels(self.d_padded - self.d, H, k, v, rms_w_h, rms_w_v, conv_w)
        results = self.program(self._compile)(*inputs)
        return (*trim_channels(self.d, *results[:2]), *results[2:])
