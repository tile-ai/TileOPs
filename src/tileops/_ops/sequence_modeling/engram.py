from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.engram import (
    EngramGateConvCall,
    EngramGateConvFwdInterface,
    EngramGateConvFwdKernel,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["EngramGateConvFwdOp"]


def _gate_conv_call(eps: float, x: torch.Tensor) -> EngramGateConvCall:
    """The facts of one call: *x*'s ``(M, seq_len, d)`` shape, dtype and device, and *eps*."""
    m, seq_len, d = x.shape
    return EngramGateConvCall(m=m, seq_len=seq_len, d=d, eps=eps, dtype=x.dtype, device=x.device)


class EngramGateConvFwdOp(Op):
    """Engram GateConv forward operator (post-projection fusion).

    Assumes k = E @ W_K and v = E @ W_V have been computed externally
    via standard GEMM. This op fuses the remaining memory-bound stages:
        RMSNorm gating -> causal DWConv1D -> SiLU + residual

    Returns Y plus saved intermediates for backward:
        vhat, alpha, rrms_h, rrms_k, rrms_v
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "engram_gate_conv_fwd": EngramGateConvFwdKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "engram_gate_conv_fwd": EngramGateConvFwdInterface
    }

    def __init__(
        self,
        eps: float = 1e-6,
        *,
        target: Target = None,
    ):
        """Build the op. The batch size, sequence length, hidden size and dtype come with
        each call.

        Args:
            eps: RMSNorm epsilon (default 1e-6).
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        super().__init__(target=target)

    def forward(
        self,
        H: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rms_w_h: torch.Tensor,
        rms_w_v: torch.Tensor,
        conv_w: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the fused gate and convolution.

        Args:
            H: (M, seq_len, d) — hidden states from preceding layers.
            k: (M, seq_len, d) — key projection output (E @ W_K).
            v: (M, seq_len, d) — value projection output (E @ W_V).
            rms_w_h: (d,) — RMSNorm weight for H and k.
            rms_w_v: (d,) — RMSNorm weight for gated value (conv input).
            conv_w: (4, d) — depthwise causal conv1d weights.

        Returns:
            Tuple ``(Y, vhat, alpha, rrms_h, rrms_k, rrms_v)``:
                Y:      (M, seq_len, d) — output to add as residual to H.
                vhat:   (M, seq_len, d) — saved for backward.
                alpha:  (M, seq_len) — scalar gate, saved for backward.
                rrms_h: (M, seq_len) — RMSNorm reciprocal rms of H.
                rrms_k: (M, seq_len) — RMSNorm reciprocal rms of k.
                rrms_v: (M, seq_len) — RMSNorm reciprocal rms of v_hat.
        """
        inputs = tuple(t.contiguous() for t in (H, k, v, rms_w_h, rms_w_v, conv_w))
        return self.kernel_for(
            "engram_gate_conv_fwd",
            lambda: _gate_conv_call(self.eps, inputs[0]),
        )(*inputs)
