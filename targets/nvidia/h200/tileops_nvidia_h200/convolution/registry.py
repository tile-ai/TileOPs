"""The convolution kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.convolution.conv1d import (
    Conv1dDirectKernel,
    Conv1dKernel,
    Conv1dPointwiseKernel,
    Conv1dUnitStrideKernel,
    DepthwiseConv1dKernel,
    GroupConv1dKernel,
)
from tileops_nvidia_h200.convolution.conv2d import (
    Conv2d1x1Kernel,
    Conv2dKernel,
    Conv2dSymmetricKernel,
    DepthwiseConv2dKernel,
    DepthwiseConv2dWarpKernel,
    GroupConv2dKernel,
)
from tileops_nvidia_h200.convolution.conv3d import (
    Conv3dKernel,
    Conv3dNdhwcKernel,
    GroupConv3dKernel,
)

__all__ = ["KERNELS"]

KERNELS = {
    "Conv1dFwdOp": {
        "conv1d_pointwise": Conv1dPointwiseKernel,
        "conv1d_direct": Conv1dDirectKernel,
        "conv1d": Conv1dKernel,
        "conv1d_unit_stride": Conv1dUnitStrideKernel,
        "depthwise_conv1d": DepthwiseConv1dKernel,
        "group_conv1d": GroupConv1dKernel,
    },
    "Conv2dFwdOp": {
        "conv2d_1x1": Conv2d1x1Kernel,
        "conv2d_symmetric": Conv2dSymmetricKernel,
        "conv2d": Conv2dKernel,
        "depthwise_conv2d": DepthwiseConv2dKernel,
        "depthwise_conv2d_warp": DepthwiseConv2dWarpKernel,
        "group_conv2d": GroupConv2dKernel,
    },
    "Conv3dFwdOp": {
        "conv3d": Conv3dKernel,
        "conv3d_ndhwc": Conv3dNdhwcKernel,
        "group_conv3d": GroupConv3dKernel,
    },
}
