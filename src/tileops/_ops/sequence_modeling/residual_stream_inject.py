"""Weighted branch injection into residual streams."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.contracts.sequence_modeling import (
    ResidualStreamInjectCall,
    ResidualStreamInjectFwdInterface,
)

__all__ = ["ResidualStreamInjectFwdOp"]


class ResidualStreamInjectFwdOp(Op):
    """Add the weighted branch to each residual stream, rounding the product to BF16 first.

    Supports four streams with ``D`` a multiple of four.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "inject": ResidualStreamInjectFwdInterface
    }

    def forward(
        self, residual: torch.Tensor, branch: torch.Tensor, injection: torch.Tensor
    ) -> torch.Tensor:
        """Broadcast a branch over the residual streams.

        Args:
            residual: Contiguous BF16 residual ``[T, S, D]``.
            branch: Contiguous BF16 branch output ``[T, D]``.
            injection: Contiguous BF16 weights ``[T, S, 1]``.

        Returns:
            Updated BF16 residual ``[T, S, D]``.
        """
        return self.kernel_for(
            "inject",
            lambda: ResidualStreamInjectCall(
                device=residual.device,
                tokens=residual.shape[0],
                streams=residual.shape[1],
                hidden=residual.shape[2],
            ),
        )(residual, branch, injection)
