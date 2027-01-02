from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.linear_attention import (
    DeltaNetChunkBwdInterface,
    DeltaNetChunkCall,
    DeltaNetChunkFwdInterface,
)

__all__ = ["DeltaNetChunkBwdOp", "DeltaNetChunkFwdOp"]


def _chunk_call(chunk_size: int, q: torch.Tensor, v: torch.Tensor) -> DeltaNetChunkCall:
    """The facts of one call: the shapes read off the tensors and the op's chunk length."""
    batch, heads, seq_len, dim_k = q.shape
    return DeltaNetChunkCall(
        batch=batch,
        heads=heads,
        seq_len=seq_len,
        chunk_size=chunk_size,
        dim_k=dim_k,
        dim_v=v.shape[3],
        dtype=q.dtype,
        device=q.device,
    )


class DeltaNetChunkFwdOp(Op):
    """Chunked ungated DeltaNet forward that also returns what ``DeltaNetChunkBwdOp`` reads.

    Layout: BHSD (batch, head, seq_len, dim), where FLA's ``chunk_delta_rule`` takes BTHD.
    """

    contraction_dtype_from = "q"

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "deltanet_chunk_fwd": DeltaNetChunkFwdInterface
    }

    def __init__(
        self,
        chunk_size: int = 64,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            chunk_size: Chunk size for chunked linear attention.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.chunk_size = chunk_size
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the chunked forward.

        Args:
            q: Queries ``[B, H, S, DK]``.
            k: Keys ``[B, H, S, DK]``.
            v: Values ``[B, H, S, DV]``.
            beta: Delta-rule step sizes ``[B, H, S]``.

        Returns:
            o (torch.Tensor): Output ``[B, H, S, DV]`` in the input dtype.
            h (torch.Tensor): ``float32`` chunk boundary states ``[B, H, NC + 1, DK, DV]``,
                ``NC`` the chunk count.
            Aw (torch.Tensor): Inverse matrix ``[B, H, S, chunk_size]`` in the input dtype.
            Au (torch.Tensor): Inverse matrix ``[B, H, S, chunk_size]`` in the input dtype.
            w (torch.Tensor): WY vectors ``[B, H, S, DK]`` in the input dtype.
            u (torch.Tensor): WY vectors ``[B, H, S, DV]`` in the input dtype.
        """
        kernel = self.kernel_for("deltanet_chunk_fwd", lambda: _chunk_call(self.chunk_size, q, v))
        return kernel(q, k, v, beta)


class DeltaNetChunkBwdOp(Op):
    """Chunked ungated DeltaNet backward from the output gradient and the forward's outputs.

    Layout: BHSD (batch, head, seq_len, dim).
    """

    contraction_dtype_from = "q"

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "deltanet_chunk_bwd": DeltaNetChunkBwdInterface
    }

    def __init__(
        self,
        chunk_size: int = 64,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            chunk_size: Chunk size for chunked linear attention.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.chunk_size = chunk_size
        super().__init__(target=target)

    def forward(
        self,
        do: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        h: torch.Tensor,
        Aw: torch.Tensor,
        Au: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the chunked backward.

        Args:
            do: Gradient of the output ``[B, H, S, DV]``.
            q: Queries ``[B, H, S, DK]``.
            k: Keys ``[B, H, S, DK]``.
            v: Values ``[B, H, S, DV]``.
            beta: Delta-rule step sizes ``[B, H, S]``.
            h: The forward's ``float32`` chunk boundary states ``[B, H, NC + 1, DK, DV]``.
            Aw: The forward's ``Aw`` ``[B, H, S, chunk_size]``.
            Au: The forward's ``Au`` ``[B, H, S, chunk_size]``.
            w: The forward's ``w`` ``[B, H, S, DK]``.
            u: The forward's ``u`` ``[B, H, S, DV]``.

        Returns:
            dq: Gradient of ``q``, shaped like ``q``.
            dk: Gradient of ``k``, shaped like ``k``.
            dv: Gradient of ``v``, shaped like ``v``.
            dbeta: Gradient of ``beta``, shaped like ``beta``.
        """
        inputs = (do, q, k, v, beta, h, Aw, Au, w, u)
        kernel = self.kernel_for("deltanet_chunk_bwd", lambda: _chunk_call(self.chunk_size, q, v))
        return kernel(*inputs)
