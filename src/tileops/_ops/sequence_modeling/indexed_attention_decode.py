"""Indexed single-token attention with a gated output."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.call_spec import (
    IndexedAttentionDecodeCall,
    IndexedAttentionDecodeFwdInterface,
)
from tileops._kernels.sequence_modeling.indexed_attention_decode import IndexedAttentionDecodeKernel
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["IndexedAttentionDecodeFwdOp"]


class IndexedAttentionDecodeFwdOp(Op):
    """Update KV in place, attend to selected four-token blocks and apply a sigmoid gate.

    The selection is shared across heads. -1 slots and keys past the current position are
    ignored; a repeated slot contributes once per occurrence. The attention and sigmoid
    outputs each round to BF16 before the multiply. The SM90 path serves one request,
    24 query and 2 KV heads of width 256, and 17 to 513 selection slots.
    """

    contraction_dtype_from = "q"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"indexed": IndexedAttentionDecodeKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "indexed": IndexedAttentionDecodeFwdInterface
    }

    def __init__(self, *, target: Target = None):
        """Build the decoder attention operator.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def roofline_written_bytes(self) -> dict[str, int]:
        return {"k_cache": self.last_call.bytes("k"), "v_cache": self.last_call.bytes("v")}

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        blocks: torch.Tensor,
        position: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Decode one token per request with inverse square root head scaling.

        Args:
            q: BF16 queries [B,H,D].
            k: BF16 new keys [B,H_kv,D].
            v: BF16 new values [B,H_kv,D].
            gate: BF16 gate logits [B,H,D].
            blocks: Int32 block ids [B,K], with -1 for padding.
            position: Int64 cache positions [B] in [0,C).
            k_cache: Writable BF16 keys [B,C,H_kv,D].
            v_cache: Writable BF16 values [B,C,H_kv,D].

        Returns:
            Gated BF16 attention [B,H,D], zero for an empty selection.
        """
        return self.kernel_for(
            "indexed",
            lambda: IndexedAttentionDecodeCall(
                device=q.device,
                batch=q.shape[0],
                heads=q.shape[1],
                kv_heads=k.shape[1],
                dim=q.shape[2],
                slots=blocks.shape[1],
                capacity=k_cache.shape[1],
            ),
        )(q, k, v, gate, blocks, position, k_cache, v_cache)
