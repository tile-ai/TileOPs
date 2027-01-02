from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.linear_attention import GLADecodeCall, GLADecodeFwdInterface

__all__ = ["GLARecurrentFwdOp"]


class GLARecurrentFwdOp(Op):
    """Gated Linear Attention (GLA) decode (single-step recurrence).

    Each step computes ``S_new = diag(exp(g)) @ S + outer(k, v)`` and
    ``o = scale * q^T @ S_new``.

    Layout: BHD (batch, head, dim). Supports float32, float16 and bfloat16 with fp32
    accumulation. The read-only tensor inputs may be non-contiguous.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gla_decode": GLADecodeFwdInterface
    }

    def __init__(
        self,
        scale: float | None = None,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            scale: Positive query scale, or ``None`` for ``DK ** -0.5`` (key head dim).
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.scale = scale
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one decode step.

        Args:
            q: Query ``[B, H, DK]``.
            k: Key ``[B, H, DK]``.
            v: Value ``[B, H, DV]``.
            g: Log-space key gate ``[B, H, DK]``.
            state: Recurrent state ``[B, H, DK, DV]``.

        Returns:
            o: Output ``[B, H, DV]``.
            new_state: Updated state ``[B, H, DK, DV]``.
        """
        batch, heads, dim_k = q.shape
        return self.kernel_for(
            "gla_decode",
            lambda: GLADecodeCall(
                batch=batch,
                heads=heads,
                dim_k=dim_k,
                dim_v=v.shape[2],
                scale=self.scale if self.scale is not None else dim_k**-0.5,
                dtype=q.dtype,
                device=q.device,
            ),
        )(q, k, v, g, state)
