"""The fft kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.fft.c2c import FFTC2CFourStepKernel, FFTC2COneCTAKernel

__all__ = ["KERNELS"]

KERNELS = {
    "FFTC2CFwdOp": {
        "fft_c2c_one_cta_kernel": FFTC2COneCTAKernel,
        "fft_c2c_decomposed_kernel": FFTC2CFourStepKernel,
    },
}
