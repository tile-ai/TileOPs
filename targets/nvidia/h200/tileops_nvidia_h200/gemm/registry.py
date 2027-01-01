"""The gemm kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.elementwise.activations import SiLUAndMulFwdKernel
from tileops_nvidia_h200.gemm.bmm import (
    BMMFP8Kernel,
    BMMFP8PersistentKernel,
    BMMFP8TransposeKernel,
    BMMFP8WSKernel,
    BMMKernel,
    BMMPersistentKernel,
    BMMPingPongKernel,
)
from tileops_nvidia_h200.gemm.dense import GEMMCpAsyncKernel, GEMMTMAKernel, GemvKernel
from tileops_nvidia_h200.gemm.fp8 import GEMMFP8BlockScaleKernel, GEMMFP8TensorScaleKernel
from tileops_nvidia_h200.gemm.fp8_1d2d import GEMMFP8Block128WaveFwdKernel, GEMMFP81D2DFwdKernel
from tileops_nvidia_h200.gemm.fp8_swap_ab import GEMMFP8SwapABKernel
from tileops_nvidia_h200.gemm.gated import GEMMSiLUAndMulKernel
from tileops_nvidia_h200.gemm.grouped.general import GroupedGEMMKernel
from tileops_nvidia_h200.gemm.grouped.persistent import GroupedGEMMPersistentKernel
from tileops_nvidia_h200.gemm.int8_w8a8 import (
    GEMMINT8W8A8Kernel,
    GEMMINT8W8A8PingPongKernel,
    GEMMINT8W8A8SimpleKernel,
)
from tileops_nvidia_h200.gemm.w4a8_decode import GEMMW4A8DecodeKernel
from tileops_nvidia_h200.gemm.w4a8_prefill import GEMMW4A8PrefillKernel
from tileops_nvidia_h200.gemm.w4a8_repack import W4A8RepackKernel
from tileops_nvidia_h200.gemm.w4a16 import (
    GEMMW4A16Kernel,
    GEMMW4A16MMAKernel,
    GEMMW4A16TwoGroupKernel,
)
from tileops_nvidia_h200.gemm.w4a16_repack import W4A16RepackKernel
from tileops_nvidia_h200.gemm.w8a16 import BMMW8A16Kernel

__all__ = ["KERNELS"]

KERNELS = {
    "BMMFP8FwdOp": {
        "bmm_fp8_ws": BMMFP8WSKernel,
        "bmm_fp8_persistent": BMMFP8PersistentKernel,
        "bmm_fp8": BMMFP8Kernel,
        "bmm_fp8_transpose": BMMFP8TransposeKernel,
    },
    "BMMFwdOp": {
        "bmm_pingpong": BMMPingPongKernel,
        "bmm_persistent": BMMPersistentKernel,
        "bmm": BMMKernel,
    },
    "BMMW8A16FwdOp": {"bmm_w8a16": BMMW8A16Kernel},
    "GEMMFP8FwdOp": {
        "gemm_fp8_tensor_scale": GEMMFP8TensorScaleKernel,
        "gemm_fp8_block_scale": GEMMFP8BlockScaleKernel,
        "gemm_fp8_1d2d": GEMMFP81D2DFwdKernel,
        "gemm_fp8_block128_wave": GEMMFP8Block128WaveFwdKernel,
        "gemm_fp8_swap_ab": GEMMFP8SwapABKernel,
    },
    "GEMMFwdOp": {
        "gemm_tma": GEMMTMAKernel,
        "gemm_cp_async": GEMMCpAsyncKernel,
        "gemv": GemvKernel,
        "gemm_silu_and_mul": GEMMSiLUAndMulKernel,
        "silu_and_mul": SiLUAndMulFwdKernel,
    },
    "GEMMINT8W8A8FwdOp": {
        "gemm_int8_w8a8": GEMMINT8W8A8Kernel,
        "gemm_int8_w8a8_pingpong": GEMMINT8W8A8PingPongKernel,
        "gemm_int8_w8a8_simple": GEMMINT8W8A8SimpleKernel,
    },
    "GEMMW4A16FwdOp": {
        "gemm_w4a16": GEMMW4A16Kernel,
        "gemm_w4a16_two_group": GEMMW4A16TwoGroupKernel,
        "gemm_w4a16_mma": GEMMW4A16MMAKernel,
        "w4a16_repack": W4A16RepackKernel,
    },
    "GEMMW4A8FwdOp": {
        "gemm_w4a8_decode": GEMMW4A8DecodeKernel,
        "gemm_w4a8_prefill": GEMMW4A8PrefillKernel,
        "w4a8_repack": W4A8RepackKernel,
    },
    # The SM90 template serves every layout whose extents TMA can address; the
    # general kernel takes what it refuses.
    "GroupedGEMMFwdOp": {
        "grouped_gemm": GroupedGEMMKernel,
        "grouped_gemm_persistent": GroupedGEMMPersistentKernel,
    },
}
