from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops._spatial import per_axis_values
from tileops._ops.pool._window_pool import _WindowPoolFwdOpBase
from tileops.backend import Target
from tileops.contracts.pool import (
    MaxPool1dFwdInterface,
    MaxPool1dIndicesFwdInterface,
    MaxPool2dFwdInterface,
    MaxPool2dIndicesFwdInterface,
    MaxPool3dFwdInterface,
    MaxPool3dIndicesFwdInterface,
    MaxPoolCall,
)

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

    Concrete subclasses set ``ndim`` and ``interfaces`` and inherit this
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
        """Build the op; shapes and dtypes arrive with each call.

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
        r"""Pool ``input``.

        Args:
            input: Input, $[N \times C]$ followed by ``ndim`` spatial axes.

        Returns:
            A new tensor of the pooled maximums, $[N \times C]$ followed by the ``ndim``
                pooled extents, in the dtype of ``input``.
        """
        return self._pool(input)

    def _window_fields(self) -> dict[str, object]:
        return {"dilation": per_axis_values(self.dilation, self.ndim), "ceil_mode": self.ceil_mode}


class _MaxPoolIndicesFwdOpBase(_MaxPoolFwdOpBase):
    """Max pooling that also returns where each maximum came from."""

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Pool ``input`` and return where each maximum came from.

        Args:
            input: Input, $[N \times C]$ followed by ``ndim`` spatial axes, float16,
                bfloat16 or float32.

        Returns:
            output: $[N \times C]$ followed by the ``ndim`` pooled extents, in the input
                dtype.
            indices: int64, shaped like ``output``: the flat position of each maximum within
                its ``(n, c)`` plane.
        """
        return super().forward(input)


class MaxPool1dFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCL inputs (return_indices=False)."""

    ndim = 1
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"max_pool": MaxPool1dFwdInterface}


class MaxPool1dIndicesFwdOp(_MaxPoolIndicesFwdOpBase):
    """Max pooling over PyTorch-compatible NCL inputs (return_indices=True)."""

    ndim = 1
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "max_pool": MaxPool1dIndicesFwdInterface
    }


class MaxPool2dFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCHW inputs (return_indices=False)."""

    ndim = 2
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"max_pool": MaxPool2dFwdInterface}


class MaxPool2dIndicesFwdOp(_MaxPoolIndicesFwdOpBase):
    """Max pooling over PyTorch-compatible NCHW inputs (return_indices=True)."""

    ndim = 2
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "max_pool": MaxPool2dIndicesFwdInterface
    }


class MaxPool3dFwdOp(_MaxPoolFwdOpBase):
    """Max pooling over PyTorch-compatible NCDHW inputs (return_indices=False)."""

    ndim = 3
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"max_pool": MaxPool3dFwdInterface}


class MaxPool3dIndicesFwdOp(_MaxPoolIndicesFwdOpBase):
    """Max pooling over PyTorch-compatible NCDHW inputs (return_indices=True)."""

    ndim = 3
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "max_pool": MaxPool3dIndicesFwdInterface
    }
