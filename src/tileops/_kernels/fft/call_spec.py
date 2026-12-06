"""The C2C FFT call spec and kernel interface."""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = ["FFTC2CCall", "FFTC2CFwdInterface"]


@dataclasses.dataclass(frozen=True)
class FFTC2CCall(CallSpec):
    """What selects the C2C kernel; the batch is symbolic in every kernel, so it is absent."""

    n: int = 0
    dtype: torch.dtype = torch.complex64


class FFTC2CFwdInterface(KernelInterface):
    """The 1D complex-to-complex transform of a tensor's last axis."""

    request = FFTC2CCall

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform each row of length ``call.n``.

        The transform is the unnormalized forward one ``torch.fft.fft`` computes: output
        element ``k`` sums ``x[j] * exp(-2j * pi * j * k / call.n)`` over ``j``. Leading
        axes are batched and keep their order, so a rank-1 input returns one transformed
        row. Nothing is written in place, and the output aliases no input.

        Args:
            x: The input, ``(..., call.n)`` in ``call.dtype`` on ``call.device``, with the
                transformed axis last. The op passes the caller's tensor as it is, so it
                may be non-contiguous or hold a lazy conjugate; an implementation that
                needs a dense layout makes one.

        Returns:
            A new contiguous tensor on ``call.device``, shaped and typed as *x*.
        """
