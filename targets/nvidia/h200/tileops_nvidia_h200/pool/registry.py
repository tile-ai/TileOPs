"""The pool kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.pool.adaptive_avg_pool2d import (
    AdaptiveAvgPool2dKernel,
    AdaptiveAvgPool2dLanesKernel,
)
from tileops_nvidia_h200.pool.adaptive_max_pool2d import (
    AdaptiveMaxPool2dKernel,
    AdaptiveMaxPool2dRegisterKernel,
    AdaptiveMaxPool2dWithIndicesKernel,
)
from tileops_nvidia_h200.pool.avg_pool1d import AvgPool1dKernel
from tileops_nvidia_h200.pool.avg_pool1d_register import AvgPool1dRegisterKernel
from tileops_nvidia_h200.pool.avg_pool2d import AvgPool2dKernel
from tileops_nvidia_h200.pool.avg_pool2d_register import AvgPool2dRegisterKernel
from tileops_nvidia_h200.pool.avg_pool3d import AvgPool3dKernel
from tileops_nvidia_h200.pool.max_pool1d import MaxPool1dKernel, MaxPool1dWithIndicesKernel
from tileops_nvidia_h200.pool.max_pool2d import (
    MaxPool2dKernel,
    MaxPool2dWarpKernel,
    MaxPool2dWithIndicesKernel,
)
from tileops_nvidia_h200.pool.max_pool2d_register import (
    MaxPool2dIndicesRegisterKernel,
    MaxPool2dRegisterKernel,
)
from tileops_nvidia_h200.pool.max_pool3d import MaxPool3dKernel, MaxPool3dWithIndicesKernel
from tileops_nvidia_h200.pool.mean_pooling import MeanPoolingFwdKernel

__all__ = ["KERNELS"]

KERNELS = {
    "AdaptiveAvgPool2dFwdOp": {
        "adaptive_avg_pool2d_kernel": AdaptiveAvgPool2dKernel,
        "adaptive_avg_pool2d_lanes": AdaptiveAvgPool2dLanesKernel,
    },
    "AdaptiveMaxPool2dFwdOp": {
        "adaptive_max_pool2d_kernel": AdaptiveMaxPool2dKernel,
        "adaptive_max_pool2d_register": AdaptiveMaxPool2dRegisterKernel,
    },
    "AdaptiveMaxPool2dIndicesFwdOp": {
        "adaptive_max_pool2d_with_indices_kernel": AdaptiveMaxPool2dWithIndicesKernel
    },
    "AvgPool1dFwdOp": {
        "avg_pool1d_kernel": AvgPool1dKernel,
        "avg_pool1d_register": AvgPool1dRegisterKernel,
    },
    "AvgPool2dFwdOp": {
        "avg_pool2d_kernel": AvgPool2dKernel,
        "avg_pool2d_register": AvgPool2dRegisterKernel,
    },
    "AvgPool3dFwdOp": {"avg_pool3d_kernel": AvgPool3dKernel},
    "MaxPool1dFwdOp": {"max_pool1d_kernel": MaxPool1dKernel},
    "MaxPool1dIndicesFwdOp": {"max_pool1d_with_indices_kernel": MaxPool1dWithIndicesKernel},
    "MaxPool2dFwdOp": {
        "max_pool2d_kernel": MaxPool2dKernel,
        "max_pool2d_register": MaxPool2dRegisterKernel,
        "max_pool2d_warp_kernel": MaxPool2dWarpKernel,
    },
    "MaxPool2dIndicesFwdOp": {
        "max_pool2d_with_indices_kernel": MaxPool2dWithIndicesKernel,
        "max_pool2d_indices_register": MaxPool2dIndicesRegisterKernel,
    },
    "MaxPool3dFwdOp": {"max_pool3d_kernel": MaxPool3dKernel},
    "MaxPool3dIndicesFwdOp": {"max_pool3d_with_indices_kernel": MaxPool3dWithIndicesKernel},
    "MeanPoolingFwdOp": {"mean_pooling_fwd_kernel": MeanPoolingFwdKernel},
}
