from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.contracts.fft import FFTC2CCall, FFTC2CFwdInterface

__all__ = ["FFTC2CFwdOp"]


class FFTC2CFwdOp(Op):
    """1D Complex-to-Complex Fast Fourier Transform (FFT), equivalent to ``torch.fft.fft``.

    Transforms the last axis; leading dimensions are batched. Every power-of-two length from 1
    to $2^{28}$ is served in complex64 and complex128 on sm_80, sm_86, sm_89 and sm_90. ``n = 1``
    returns a copy of the input. Up to 16384 (8192 at complex128), one launch holds a whole
    transform; with 99 KB of shared memory per block (sm_86, sm_89), 8192 (complex128) and
    16384 (complex64) take two launches instead. Longer lengths take two launches up to
    $2^{24}$ and three above, and each such call allocates one intermediate buffer the size of
    the input.

    Relative error ``max|got - ref| / max|ref|`` against a float64 reference is at most 9.8e-07
    (complex64) and 1.6e-15 (complex128).
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"fft_c2c": FFTC2CFwdInterface}

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute the 1D FFT of a complex input.

        Args:
            input: Input tensor of shape ``(..., n)`` with complex dtype.

        Returns:
            Output tensor of the shape of ``input``, transformed along the last
                dimension.
        """
        n = input.shape[-1]
        if n == 1:
            return input.clone()
        kernel = self.kernel_for(
            "fft_c2c", lambda: FFTC2CCall(n=n, dtype=input.dtype, device=input.device)
        )
        return kernel(input)
