from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.linear_attention import (
    GLAChunkBwdInterface,
    GLAChunkCall,
    GLAChunkFwdInterface,
)

__all__ = ["GLAChunkBwdOp", "GLAChunkFwdOp"]


def _chunk_call(op, q: torch.Tensor, v: torch.Tensor, has_initial_state: bool) -> GLAChunkCall:
    """The facts of one call: the shapes read off the tensors and *op*'s own params."""
    batch, seq_len, heads, dim_k = q.shape
    return GLAChunkCall(
        batch=batch,
        seq_len=seq_len,
        heads=heads,
        dim_k=dim_k,
        dim_v=v.shape[3],
        chunk_size=op.chunk_size,
        scale=op.scale if op.scale is not None else dim_k**-0.5,
        dtype=q.dtype,
        has_initial_state=has_initial_state,
        device=q.device,
    )


class GLAChunkFwdOp(Op):
    """Gated Linear Attention (GLA) forward operator.

    Chunked GLA forward returning ``(o, final_state, h)``. ``h`` holds the states
    ``GLAChunkBwdOp`` reads, so a forward call's outputs feed the backward directly.

    Layout: BTHD (batch, seq_len, heads, dim). The read-only tensor inputs may be
    non-contiguous.
    """

    contraction_dtype_from = "q"

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gla_chunk_fwd": GLAChunkFwdInterface
    }

    def __init__(
        self,
        chunk_size: int = 64,
        scale: float | None = None,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            chunk_size: Chunk size for chunked linear attention.
            scale: Positive query scale, or ``None`` for ``K ** -0.5`` with ``K`` the key
                head dim.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.chunk_size = chunk_size
        self.scale = scale
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run GLA forward.

        Args:
            q: Queries ``[B, T, H, K]``.
            k: Keys ``[B, T, H, K]``.
            v: Values ``[B, T, H, V]``.
            g: Log-space forget gates ``[B, T, H, K]``.
            initial_state: Optional fp32 initial hidden state ``[B, H, K, V]``; absent
                starts the recurrence from zeros.

        Returns:
            o: Output ``[B, T, H, V]`` in the input dtype.
            final_state: fp32 final state ``[B, H, K, V]``.
            h: fp32 states ``[B, T // chunk_size + 1, H, K, V]``, the state entering each
                chunk followed by the final state, which ``GLAChunkBwdOp`` takes as ``h``.
        """
        kernel = self.kernel_for(
            "gla_chunk_fwd", lambda: _chunk_call(self, q, v, initial_state is not None)
        )
        return kernel(q, k, v, g, initial_state)


class GLAChunkBwdOp(Op):
    """Gated Linear Attention (GLA) backward operator.

    Computes ``(dq, dk, dv, dg, dinitial_state)`` from the ``h`` ``GLAChunkFwdOp`` returns.

    Layout: BTHD (batch, seq_len, heads, dim). The read-only tensor inputs may be
    non-contiguous.
    """

    contraction_dtype_from = "q"

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gla_chunk_bwd": GLAChunkBwdInterface
    }

    def __init__(
        self,
        chunk_size: int = 64,
        scale: float | None = None,
        has_initial_state: bool = False,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            chunk_size: Chunk size for chunked linear attention.
            scale: Positive query scale, or ``None`` for ``K ** -0.5`` with ``K`` the key
                head dim.
            has_initial_state: Whether the forward this backward pairs with was given
                an initial state; then the call also returns its gradient.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.chunk_size = chunk_size
        self.scale = scale
        self.has_initial_state = has_initial_state
        super().__init__(target=target)

    def forward(
        self,
        do: torch.Tensor,
        dfinal_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run GLA backward.

        Args:
            do: Output gradient ``[B, T, H, V]``.
            dfinal_state: Final-state gradient ``[B, H, K, V]``.
            q: Queries ``[B, T, H, K]``.
            k: Keys ``[B, T, H, K]``.
            v: Values ``[B, T, H, V]``.
            g: Log-space forget gates ``[B, T, H, K]``.
            h: The fp32 ``h`` ``GLAChunkFwdOp`` returns ``[B, T // chunk_size + 1, H, K, V]``.

        Returns:
            dq: fp32 gradient of ``q``, shaped like ``q``.
            dk: fp32 gradient of ``k``, shaped like ``k``.
            dv: fp32 gradient of ``v``, shaped like ``v``.
            dg: fp32 gradient of ``g``, shaped like ``g``.
            dinitial_state: fp32 gradient of the forward's ``initial_state``
                ``[B, H, K, V]`` with ``has_initial_state``, else ``None``.
        """
        inputs = (q, k, v, g, h, do, dfinal_state)
        kernel = self.kernel_for(
            "gla_chunk_bwd", lambda: _chunk_call(self, q, v, self.has_initial_state)
        )
        return kernel(*inputs, self.has_initial_state)
