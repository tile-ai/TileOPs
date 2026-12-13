"""The facts of one Engram call that its in-tree kernels select and build on, and the kernel
interfaces their implementations inherit."""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "CONV_KERNEL_SIZE",
    "EngramGateConvCall",
    "EngramGateConvFwdInterface",
]

# Taps of the depthwise gate convolution.
CONV_KERNEL_SIZE = 4


@dataclasses.dataclass(frozen=True)
class EngramGateConvCall(CallSpec):
    """One GateConv call, with the extents and epsilon the op fixed at construction."""

    m: int = 0
    seq_len: int = 0
    d: int = 0
    eps: float = 0.0
    dtype: torch.dtype | None = None


class EngramGateConvFwdInterface(KernelInterface):
    """Engram post-projection fusion: RMSNorm gating, causal depthwise conv, SiLU and residual."""

    request = EngramGateConvCall

    @abstractmethod
    def forward(
        self,
        H: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rms_w_h: torch.Tensor,
        rms_w_v: torch.Tensor,
        conv_w: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Gate, convolve and activate; nothing is written in place.

        Every tensor is contiguous on ``call.device`` in ``call.dtype``.

        Args:
            H: ``(m, seq_len, d)`` hidden states.
            k: ``(m, seq_len, d)`` key projection.
            v: ``(m, seq_len, d)`` value projection.
            rms_w_h: ``(d,)`` RMSNorm weight for *H* and *k*.
            rms_w_v: ``(d,)`` RMSNorm weight for the gated value.
            conv_w: ``(4, d)`` depthwise causal conv weights.

        Returns:
            New ``(Y, vhat, alpha, rrms_h, rrms_k, rrms_v)``: ``Y`` and ``vhat``
            ``(m, seq_len, d)`` in ``call.dtype``, then four ``float32`` ``(m, seq_len)``
            tensors the backward reads.
        """
