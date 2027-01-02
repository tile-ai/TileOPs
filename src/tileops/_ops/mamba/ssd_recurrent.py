from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.contracts.mamba import SSDDecodeCall, SSDDecodeFwdInterface

__all__ = ["SSDRecurrentFwdOp"]


class SSDRecurrentFwdOp(Op):
    """Mamba-2 State-Space Dual (SSD) recurrent decode step; updates ``state`` in place.

    With ``g = h // (n_heads // n_groups)``, each step computes:

        state[b, h, p, n] <- exp(dt[b, h, p] * A[h, p, n]) * state[b, h, p, n]
                             + dt[b, h, p] * B[b, g, n] * x[b, h, p]
        y[b, h, p] = sum_n state[b, h, p, n] * C[b, g, n]

    The caller applies the skip connection (``D * x``) and the output gate (``z * silu``).
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "ssd_decode": SSDDecodeFwdInterface
    }

    def forward(
        self,
        A: torch.Tensor,
        dt: torch.Tensor,
        x: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Run a single Mamba-2 decode step.

        Args:
            A: ``float32`` decay ``(n_heads, d_head, d_state)``, ``A <= 0``.
            dt: ``float32`` discretization step ``(batch, n_heads, d_head)``, post-softplus.
            x: Input features ``(batch, n_heads, d_head)``.
            B: Per-group B matrix ``(batch, n_groups, d_state)`` in ``x``'s dtype.
            C: Per-group C matrix ``(batch, n_groups, d_state)`` in ``x``'s dtype.
            state: ``float32`` recurrent state ``(batch, n_heads, d_head, d_state)``,
                updated in place.

        Returns:
            ``float32`` output ``y`` ``(batch, n_heads, d_head)``.
        """
        batch, n_heads, d_head = x.shape
        d_state = state.shape[3]
        n_groups = B.shape[1]
        kernel = self.kernel_for(
            "ssd_decode",
            lambda: SSDDecodeCall(
                batch=batch,
                n_heads=n_heads,
                d_head=d_head,
                d_state=d_state,
                n_groups=n_groups,
                dtype=x.dtype,
                device=x.device,
            ),
        )
        return kernel(
            A.contiguous(),
            dt.contiguous(),
            x.contiguous(),
            B.contiguous(),
            C.contiguous(),
            state,
        )
