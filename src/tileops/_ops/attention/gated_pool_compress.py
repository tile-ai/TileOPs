from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.attention import (
    GatedPoolCompressCall,
    GatedPoolCompressFwdInterface,
)

__all__ = ["GatedPoolCompressFwdOp"]


class GatedPoolCompressFwdOp(Op):
    """Pool every ``ratio`` positions of each request into one entry, advancing its ring in place.

    Per channel, a window's entry is the float32 softmax over its positions of ``score + ape``,
    weighting ``kv``. The weights and their products round to ``kv``'s dtype, sum in float32 and
    round once to bfloat16. A window of more than 16 positions with bfloat16 ``kv`` sums unrounded
    float32 products instead, within the entry's bfloat16 tolerance. Float32 subnormals flush to
    zero. With ``overlap`` (``C = 2``, else ``C = 1``) a window also pools the first ``D`` channels
    of the previous window's positions, its own giving the last ``D``; the first window has no
    previous one.

    The token at position ``p`` with ``(p + 1) % ratio == 0`` closes a window. Positions
    before a request's ``start_pos`` come from its ring, and the call writes the ring rows
    of its last ``C * ratio`` positions. Results do not depend on how a request's
    tokens split across calls. Distinct ``state_slots`` are the caller's obligation, and so
    are well-formed ``cu_seqlens`` and slots in ``[0, NS)`` unless ``validate_inputs=True``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_pool_compress": GatedPoolCompressFwdInterface
    }

    def __init__(
        self,
        ratio: int,
        overlap: bool = False,
        *,
        validate_inputs: bool = False,
        target: Target = None,
    ) -> None:
        """Build the op.

        Args:
            ratio: The positions a window pools.
            overlap: Whether a window also pools the previous window's first ``D`` channels,
                ``kv`` and ``score`` then holding ``2 * D`` channels.
            validate_inputs: Check ``cu_seqlens`` and the ``state_slots`` range on the CPU
                before each call.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.ratio = ratio
        self.overlap = overlap
        self.validate_inputs = validate_inputs
        super().__init__(target=target)

    def roofline_written_bytes(self) -> dict[str, int]:
        from tileops._perf.formulas import gated_pool_compress_writes

        return gated_pool_compress_writes(self.last_call)

    def forward(
        self,
        kv: torch.Tensor,
        score: torch.Tensor,
        ape: torch.Tensor,
        kv_state: torch.Tensor,
        score_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        start_pos: torch.Tensor,
        state_slots: torch.Tensor,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Pool the windows the tokens close and write their ring rows.

        Args:
            kv: Values ``[T_q, C * D]``, ``float32`` or ``bfloat16``; ``C`` is 2 with
                ``overlap``, else 1. Any strides: the column halves of one
                ``[T_q, 2 * C * D]`` projection are read where they lie.
            score: Gate logits, as ``kv``.
            ape: Per-slot gate bias ``[ratio, C * D]``, ``kv``'s dtype.
            kv_state: Ring of ``kv`` rows ``[NS, C * ratio, C * D]``, ``float32``; position
                ``p`` of request ``i`` is row ``p % (C * ratio)`` of slot ``state_slots[i]``.
                Written.
            score_state: Ring of ``score + ape`` rows, as ``kv_state``; written.
            cu_seqlens: Packed offsets of the requests ``[N + 1]``, ``int32``.
            start_pos: Position of each request's first token ``[N]``, ``int32``: 0 for a
                fresh request, else the end of its last call or one position before it,
                which rolls back the last token passed.
            state_slots: Ring slot of each request ``[N]``, ``int32``.

        Returns:
            entries: ``[T_q, D]`` ``bfloat16`` window entries, defined only at the tokens
                that close a window.
            valid: ``[T_q]`` ``bool``, true at the tokens that close a window.
        """
        dim = kv.shape[1] // (2 if self.overlap else 1)
        kernel = self.kernel_for(
            "gated_pool_compress",
            lambda: GatedPoolCompressCall(
                ratio=self.ratio,
                overlap=self.overlap,
                dim=dim,
                dtype=kv.dtype,
                device=kv.device,
            ),
        )
        return kernel(
            kv if kv.stride(-1) == 1 else kv.contiguous(),
            score if score.stride(-1) == 1 else score.contiguous(),
            ape.contiguous(),
            kv_state,
            score_state,
            cu_seqlens.contiguous(),
            start_pos.contiguous(),
            state_slots.contiguous(),
        )
