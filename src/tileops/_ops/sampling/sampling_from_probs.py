"""The categorical draw from probabilities op."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.sampling._base import _RowSamplingOp
from tileops.contracts.sampling import SamplingFromProbsFwdInterface

__all__ = ["SamplingFromProbsFwdOp"]


class SamplingFromProbsFwdOp(_RowSamplingOp):
    """Categorical draw: one index per row, with probability proportional to ``probs[b]``.

    The row need not sum to 1: the draw is scaled by the row's total. A zero-weight token is
    never drawn. Each row must be finite, non-negative and have a positive total.

    The draw is a function of the Philox state ``(seed, offset)``: the same pair and inputs give
    the same samples, whatever the batch. Other implementations need not draw the same samples
    from one pair.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "sampling_from_probs": SamplingFromProbsFwdInterface
    }

    def forward(
        self, probs: torch.Tensor, seed: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        """Draw one token per row of ``probs``.

        Args:
            probs: ``[B, V]`` float32 unnormalized probabilities.
            seed: ``[1]`` int64 Philox seed.
            offset: ``[1]`` int64 Philox offset.

        Returns:
            ``[B]`` int32 drawn indices.
        """
        return self._launch("sampling_from_probs", probs, seed, offset)
