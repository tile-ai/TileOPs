"""Sigmoid-gated mean across residual streams."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.call_spec import (
    GatedStreamMeanCall,
    GatedStreamMeanFwdInterface,
)
from tileops._kernels.sequence_modeling.gated_stream_mean import GatedStreamMeanKernel
from tileops._ops.op_base import Op

__all__ = ["GatedStreamMeanFwdOp"]


class GatedStreamMeanFwdOp(Op):
    """Mean of sigmoid(logits) * values across streams, rounding each stage to BF16.

    The kernel supports four streams with D divisible by four.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"gated_mean": GatedStreamMeanKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_mean": GatedStreamMeanFwdInterface
    }

    def forward(self, logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Apply per-element sigmoid gates, multiply and average in FP32.

        Args:
            logits: Contiguous BF16 gate logits [T,S,D].
            values: Contiguous BF16 stream values [T,S,D].

        Returns:
            BF16 stream means [T,D].
        """
        return self.kernel_for(
            "gated_mean",
            lambda: GatedStreamMeanCall(
                device=logits.device,
                tokens=logits.shape[0],
                streams=logits.shape[1],
                hidden=logits.shape[2],
            ),
        )(logits, values)
