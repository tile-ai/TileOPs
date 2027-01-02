from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.contracts.linear_attention import (
    DeltaNetDecodeCall,
    DeltaNetDecodeFwdInterface,
)

__all__ = ["DeltaNetRecurrentFwdOp"]


class DeltaNetRecurrentFwdOp(Op):
    """DeltaNet decode: one step of the ungated delta rule.

    Each step computes ``v_new = beta * (v - S @ k)``, ``o = S @ q + (q . k) * v_new`` and
    ``S_new = S + outer(k, v_new)``.

    Layout: BHD (batch, head, dim). Supports float32, float16 and bfloat16 with fp32
    accumulation; float32 input is computed without TF32 truncation. The read-only tensor
    inputs may be non-contiguous.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "deltanet_decode": DeltaNetDecodeFwdInterface
    }

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one decode step.

        Args:
            q: Query ``[B, H, DK]``.
            k: Key ``[B, H, DK]``.
            v: Value ``[B, H, DV]``.
            beta: Delta-rule step size ``[B, H]``.
            state: Recurrent state ``[B, H, DK, DV]``.

        Returns:
            o: Output ``[B, H, DV]`` in the input dtype.
            new_state: Updated state ``[B, H, DK, DV]`` in the input dtype.
        """
        batch, heads, dim_k = q.shape
        kernel = self.kernel_for(
            "deltanet_decode",
            lambda: DeltaNetDecodeCall(
                batch=batch,
                heads=heads,
                dim_k=dim_k,
                dim_v=v.shape[2],
                dtype=q.dtype,
                device=q.device,
            ),
        )
        return kernel(q, k, v, beta, state)
