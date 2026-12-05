from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.pool import (
    MaxPool1dFwdInterface,
    MaxPool1dIndicesFwdInterface,
    MaxPool1dKernel,
    MaxPool1dWithIndicesKernel,
    MaxPool2dFwdInterface,
    MaxPool2dIndicesFwdInterface,
    MaxPool2dIndicesRegisterKernel,
    MaxPool2dKernel,
    MaxPool2dRegisterKernel,
    MaxPool2dWarpKernel,
    MaxPool2dWithIndicesKernel,
    MaxPool3dFwdInterface,
    MaxPool3dIndicesFwdInterface,
    MaxPool3dKernel,
    MaxPool3dWithIndicesKernel,
    MaxPoolCall,
)
from tileops._ops._spatial import per_axis_values
from tileops._ops.pool._window_pool import _WindowPoolFwdOpBase
from tileops.backend import Target

__all__ = [
    "MaxPool1dFwdOp",
    "MaxPool1dIndicesFwdOp",
    "MaxPool2dFwdOp",
    "MaxPool2dIndicesFwdOp",
    "MaxPool3dFwdOp",
    "MaxPool3dIndicesFwdOp",
]


class _MaxPoolFwdOpBase(_WindowPoolFwdOpBase):
    """Generic max-pooling forward, parametrized by class attributes.

    Concrete subclasses set ``ndim``, ``kernel_types`` and ``interfaces`` and inherit this
    ``__init__``.
    """

    _call_type = MaxPoolCall

    def __init__(
        self,
        kernel_size: "int | tuple[int, ...]",
        stride: "int | tuple[int, ...] | None" = None,
        padding: "int | tuple[int, ...]" = 0,
        dilation: "int | tuple[int, ...]" = 1,
        ceil_mode: bool = False,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            kernel_size: Window extent, an int or one per spatial axis.
            stride: Window step, an int or one per spatial axis; ``None`` steps by
                ``kernel_size``.
            padding: Implicit ``-inf`` padding on both sides, an int or one per spatial
                axis, at most half the window.
            dilation: Spacing between window elements, an int or one per spatial axis.
            ceil_mode: Round each output extent up instead of down.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode
        super().__init__(target=target)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Pool ``input``.

        Args:
            input: Input, $[N \\times C]$ followed by ``ndim`` spatial axes.

        Returns:
            A new tensor of the pooled maximums, $[N \\times C]$ followed by the ``ndim``
            pooled extents, in the dtype of ``input``.
        """
        return self._pool(input)

    def _window_fields(self, ndim: int) -> dict[str, object]:
        return {"dilation": per_axis_values(self.dilation, ndim), "ceil_mode": self.ceil_mode}


class MaxPool1dFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCL inputs (return_indices=False)."""

    ndim = 1
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"max_pool1d_kernel": MaxPool1dKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"max_pool": MaxPool1dFwdInterface}


class MaxPool1dIndicesFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCL inputs (return_indices=True)."""

    ndim = 1
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "max_pool1d_with_indices_kernel": MaxPool1dWithIndicesKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "max_pool": MaxPool1dIndicesFwdInterface
    }

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``input`` and return where each maximum came from.

        Args:
            input: ``(N, C, L_in)``, float16, bfloat16 or float32.

        Returns:
            ``output`` ``(N, C, L_out)`` in the input dtype and ``indices``, int64 of the same
            shape: the flat position of each maximum within its ``(n, c)`` plane.
        """
        return super().forward(input)


class MaxPool2dFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCHW inputs (return_indices=False)."""

    ndim = 2
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "max_pool2d_kernel": MaxPool2dKernel,
        "max_pool2d_register": MaxPool2dRegisterKernel,
        "max_pool2d_warp_kernel": MaxPool2dWarpKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"max_pool": MaxPool2dFwdInterface}


class MaxPool2dIndicesFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCHW inputs (return_indices=True)."""

    ndim = 2
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "max_pool2d_with_indices_kernel": MaxPool2dWithIndicesKernel,
        "max_pool2d_indices_register": MaxPool2dIndicesRegisterKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "max_pool": MaxPool2dIndicesFwdInterface
    }

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``input`` and return where each maximum came from.

        Args:
            input: ``(N, C, H_in, W_in)``, float16, bfloat16 or float32.

        Returns:
            ``output`` ``(N, C, H_out, W_out)`` in the input dtype and ``indices``, int64 of the same
            shape: the flat position of each maximum within its ``(n, c)`` plane.
        """
        return super().forward(input)


class MaxPool3dFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCDHW inputs (return_indices=False)."""

    ndim = 3
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"max_pool3d_kernel": MaxPool3dKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"max_pool": MaxPool3dFwdInterface}


class MaxPool3dIndicesFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCDHW inputs (return_indices=True)."""

    ndim = 3
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "max_pool3d_with_indices_kernel": MaxPool3dWithIndicesKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "max_pool": MaxPool3dIndicesFwdInterface
    }

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``input`` and return where each maximum came from.

        Args:
            input: ``(N, C, D_in, H_in, W_in)``, float16, bfloat16 or float32.

        Returns:
            ``output`` ``(N, C, D_out, H_out, W_out)`` in the input dtype and ``indices``, int64 of the same
            shape: the flat position of each maximum within its ``(n, c)`` plane.
        """
        return super().forward(input)
