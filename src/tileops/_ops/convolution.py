"""Convolution operators (host-side Op layer).

Provides:
  - Conv1dFwdOp: torch.nn.functional.conv1d
  - Conv2dFwdOp: torch.nn.functional.conv2d
  - Conv3dFwdOp: torch.nn.functional.conv3d
"""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.convolution import (
    Conv1dCall,
    Conv1dDirectKernel,
    Conv1dFwdInterface,
    Conv1dKernel,
    Conv1dPointwiseKernel,
    Conv1dUnitStrideKernel,
    Conv2d1x1Kernel,
    Conv2dCall,
    Conv2dFwdInterface,
    Conv2dKernel,
    Conv2dSymmetricKernel,
    Conv3dCall,
    Conv3dFwdInterface,
    Conv3dKernel,
    Conv3dNdhwcKernel,
    DepthwiseConv1dKernel,
    DepthwiseConv2dKernel,
    DepthwiseConv2dWarpKernel,
    GroupConv1dKernel,
    GroupConv2dKernel,
    GroupConv3dKernel,
)
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops._spatial import per_axis_values
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = [
    "Conv1dFwdOp",
    "Conv2dFwdOp",
    "Conv3dFwdOp",
]


def _padding(
    padding: int | tuple[int, ...] | str,
    kernel: tuple[int, ...],
    dilation: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The padding before and after every spatial axis.

    ``padding='same'`` with an odd total puts the extra element after, as torch does.
    """
    if padding == "valid":
        zeros = (0,) * len(kernel)
        return zeros, zeros
    if padding == "same":
        total = tuple(d * (k - 1) for k, d in zip(kernel, dilation, strict=True))
        before = tuple(t // 2 for t in total)
        return before, tuple(t - b for t, b in zip(total, before, strict=True))
    before = per_axis_values(padding, len(kernel))
    return before, before


def _out_dim(size: int, kernel: int, stride: int, before: int, after: int, dilation: int) -> int:
    return (size + before + after - dilation * (kernel - 1) - 1) // stride + 1


class _ConvFwdOp(Op):
    """What the 1-D, 2-D and 3-D convolutions share: construction and pricing."""

    contraction_dtype_from = "T"

    def __init__(
        self,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] | str = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        *,
        target: Target = None,
    ) -> None:
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            stride: Stride, an int or one value per spatial axis (default 1).
            padding: Padding each side, an int or one value per spatial axis, or ``'valid'``
                / ``'same'`` (default 0). ``'same'`` puts the extra element of an odd total
                after.
            dilation: Dilation, an int or one value per spatial axis (default 1).
            groups: Number of channel groups (default 1).
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        super().__init__(target=target)

    def _geometry(
        self, size: tuple[int, ...], kernel: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        """Stride, padding before, padding after, dilation and output extent, one value per
        spatial axis of an input of spatial extents *size* under a *kernel*-sized window."""
        rank = len(kernel)
        stride = per_axis_values(self.stride, rank)
        dilation = per_axis_values(self.dilation, rank)
        padding, padding_end = _padding(self.padding, kernel, dilation)
        out = tuple(
            _out_dim(*axis)
            for axis in zip(size, kernel, stride, padding, padding_end, dilation, strict=True)
        )
        return stride, padding, padding_end, dilation, out

    @staticmethod
    def _contiguous(
        input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The operands as a kernel takes them: contiguous, in the manifest's
        ``signature.inputs`` order, with a bias this call did not pass left ``None``."""
        return input.contiguous(), weight.contiguous(), None if bias is None else bias.contiguous()


class Conv1dFwdOp(_ConvFwdOp):
    """1D convolution over an NCL input, as ``torch.nn.functional.conv1d``.

    Float32 operands multiply in TF32, as cuDNN does by default.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "conv1d_pointwise": Conv1dPointwiseKernel,
        "conv1d_direct": Conv1dDirectKernel,
        "conv1d": Conv1dKernel,
        "conv1d_unit_stride": Conv1dUnitStrideKernel,
        "depthwise_conv1d": DepthwiseConv1dKernel,
        "group_conv1d": GroupConv1dKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"conv1d": Conv1dFwdInterface}

    def forward(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the convolution.

        Args:
            input: Input, $[N \\times C_{in} \\times L]$.
            weight: Weight, $[C_{out} \\times C_{in}/\\text{groups} \\times k]$.
            bias: Per-output-channel bias, $[C_{out}]$, or ``None``.

        Returns:
            The convolution result, $[N \\times C_{out} \\times L_{out}]$.
        """
        n, c_in, l_in = input.shape
        c_out, c_in_g, kernel_l = weight.shape
        geometry = self._geometry((l_in,), (kernel_l,))
        (stride,), (pad_left,), (pad_right,), (dilation,), (out_l,) = geometry
        input, weight, bias = self._contiguous(input, weight, bias)
        kernel = self.kernel_for(
            "conv1d",
            lambda: Conv1dCall(
                n=n,
                c_in=c_in,
                c_out=c_out,
                c_in_g=c_in_g,
                l_in=l_in,
                kernel_l=kernel_l,
                stride_l=stride,
                pad_left=pad_left,
                pad_right=pad_right,
                dilation_l=dilation,
                groups=self.groups,
                out_l=out_l,
                dtype=input.dtype,
                has_bias=bias is not None,
                device=input.device,
            ),
        )
        return kernel(input, weight, bias)


class Conv2dFwdOp(_ConvFwdOp):
    """2D convolution over an NCHW input, as ``torch.nn.functional.conv2d``.

    Float32 operands multiply in TF32, as cuDNN does by default.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "conv2d_1x1": Conv2d1x1Kernel,
        "conv2d_symmetric": Conv2dSymmetricKernel,
        "conv2d": Conv2dKernel,
        "depthwise_conv2d": DepthwiseConv2dKernel,
        "depthwise_conv2d_warp": DepthwiseConv2dWarpKernel,
        "group_conv2d": GroupConv2dKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"conv2d": Conv2dFwdInterface}

    def forward(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the convolution.

        Args:
            input: Input, $[N \\times C_{in} \\times H \\times W]$.
            weight: Weight, $[C_{out} \\times C_{in}/\\text{groups} \\times k_H \\times k_W]$.
            bias: Per-output-channel bias, $[C_{out}]$, or ``None``.

        Returns:
            The convolution result, $[N \\times C_{out} \\times H_{out} \\times W_{out}]$.
        """
        n, c_in, h, w = input.shape
        c_out, c_in_g, kernel_h, kernel_w = weight.shape
        stride, padding, padding_end, dilation, (out_h, out_w) = self._geometry(
            (h, w), (kernel_h, kernel_w)
        )
        input, weight, bias = self._contiguous(input, weight, bias)
        kernel = self.kernel_for(
            "conv2d",
            lambda: Conv2dCall(
                n=n,
                c_in=c_in,
                c_out=c_out,
                c_in_g=c_in_g,
                h=h,
                w=w,
                kernel_h=kernel_h,
                kernel_w=kernel_w,
                stride=stride,
                padding=padding,
                padding_end=None if padding_end == padding else padding_end,
                dilation=dilation,
                groups=self.groups,
                out_h=out_h,
                out_w=out_w,
                dtype=input.dtype,
                has_bias=bias is not None,
                device=input.device,
            ),
        )
        return kernel(input, weight, bias)


class Conv3dFwdOp(_ConvFwdOp):
    """3D convolution over an NCDHW input, as ``torch.nn.functional.conv3d``.

    Float32 operands multiply in TF32, as cuDNN does by default.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "conv3d": Conv3dKernel,
        "conv3d_ndhwc": Conv3dNdhwcKernel,
        "group_conv3d": GroupConv3dKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"conv3d": Conv3dFwdInterface}

    def forward(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the convolution.

        Args:
            input: Input, $[N \\times C_{in} \\times D \\times H \\times W]$.
            weight: Weight, $[C_{out} \\times C_{in}/\\text{groups} \\times k_D \\times k_H
                \\times k_W]$.
            bias: Per-output-channel bias, $[C_{out}]$, or ``None``.

        Returns:
            The convolution result, $[N \\times C_{out} \\times D_{out} \\times H_{out}
            \\times W_{out}]$.
        """
        n, c_in, d, h, w = input.shape
        c_out, c_in_g, kernel_d, kernel_h, kernel_w = weight.shape
        stride, padding, padding_end, dilation, (out_d, out_h, out_w) = self._geometry(
            (d, h, w), (kernel_d, kernel_h, kernel_w)
        )
        input, weight, bias = self._contiguous(input, weight, bias)
        kernel = self.kernel_for(
            "conv3d",
            lambda: Conv3dCall(
                n=n,
                c_in=c_in,
                c_out=c_out,
                c_in_g=c_in_g,
                d=d,
                h=h,
                w=w,
                kernel_d=kernel_d,
                kernel_h=kernel_h,
                kernel_w=kernel_w,
                stride=stride,
                padding=padding,
                padding_end=None if padding_end == padding else padding_end,
                dilation=dilation,
                groups=self.groups,
                out_d=out_d,
                out_h=out_h,
                out_w=out_w,
                dtype=input.dtype,
                has_bias=bias is not None,
                device=input.device,
            ),
        )
        return kernel(input, weight, bias)
