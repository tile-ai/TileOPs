"""One-token preparation for an unquantized block indexer."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.attention import (
    BlockIndexPrepareCall,
    BlockIndexPrepareFwdInterface,
)

__all__ = ["BlockIndexPrepareFwdOp"]


class BlockIndexPrepareFwdOp(Op):
    """Normalize and rotate queries, updating a raw-key ring and completed block keys in place.

    Request ``b`` contributes one token at device-resident ``positions[b]``. Its raw key
    replaces ring slot ``position % C``. Only the final token of a ``C``-token block emits a
    block key, before this call returns; an incomplete block is never normalized or scored
    here. The caller supplies the preceding tokens in their ring slots and valid positions
    smaller than both the rotary table and ``C * (N + 1) - 1``.

    Queries and pooled keys use zero-centered RMSNorm (``1 + weight``), rounded to BF16,
    then partial NeoX RoPE. Cosines and sines, both products, and their sum each round
    to BF16. Pooling accumulates in FP32 and rounds its mean to BF16 before RMSNorm.
    Four-token pooling sums ``(token0 + token2) + (token1 + token3)``.
    Cache rows outside the current raw slot and newly completed block are untouched.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "prepare": BlockIndexPrepareFwdInterface
    }

    def __init__(self, eps: float = 1e-6, *, target: Target = None) -> None:
        """Set the RMSNorm epsilon; shapes arrive with each call.

        Args:
            eps: Positive epsilon added to the mean square.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        super().__init__(target=target)

    def roofline_written_bytes(self) -> dict[str, int]:
        from tileops._perf.formulas import block_index_prepare_writes

        return block_index_prepare_writes(self.last_call)

    def forward(
        self,
        q: torch.Tensor,
        raw_key: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        raw_ring: torch.Tensor,
        block_keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the prepared queries and each request's block window and tail ID.

        Outputs have fixed shapes, for CUDA Graph capture.

        Args:
            q: BF16 queries ``[B, H, D]``.
            raw_key: BF16 current raw keys ``[B, D]``.
            q_weight: BF16 zero-centered query norm weights ``[D]``.
            k_weight: BF16 zero-centered pooled-key norm weights ``[D]``.
            positions: Int64 token positions ``[B]``, read on device.
            cos_sin: FP16, BF16 or FP32 table ``[P, R]``, cosines then sines; ``R <= D``.
            raw_ring: Contiguous BF16 ``[B, C, D]``, updated in place.
            block_keys: Contiguous BF16 ``[B, N, D]``, updated in place.

        Returns:
            query: Normalized, rotated BF16 queries ``[B, H, D]``.
            starts: ``int32`` ``[B, 1]``, all zero.
            ends: ``int32`` ``[B, 1]``, the exclusive end of the complete blocks.
            tail: ``int32`` ``[B, 1]`` incomplete-tail IDs, -1 when the token closes its
                block.
        """
        kernel = self.kernel_for(
            "prepare",
            lambda: BlockIndexPrepareCall(
                device=q.device,
                heads=q.shape[1],
                dim=q.shape[2],
                ratio=raw_ring.shape[1],
                rotary_dim=cos_sin.shape[1],
                table_dtype=cos_sin.dtype,
                eps=self.eps,
            ),
        )
        return kernel(
            q.contiguous(),
            raw_key.contiguous(),
            q_weight.contiguous(),
            k_weight.contiguous(),
            positions.contiguous(),
            cos_sin.contiguous(),
            raw_ring,
            block_keys,
        )
