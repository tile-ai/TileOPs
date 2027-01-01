"""Call records and interfaces of the rotary position embedding kernels."""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "RoPECall",
    "RoPECosSinCall",
    "RoPECosSinFwdInterface",
    "RoPENeoxPositionIdsFwdInterface",
    "RoPENonNeoxFwdInterface",
    "RoPEPositionsFwdInterface",
]


@dataclasses.dataclass(frozen=True)
class RoPECall(CallSpec):
    """One rotation of a query and a key whose heads are flattened, at each token's row.

    The token count is not a fact of the call: a kernel serves any. ``key_heads`` is 0 for a
    call without a key.
    """

    query_heads: int = 0
    key_heads: int = 0
    head_size: int = 0
    rotary_dim: int = 0
    max_position: int = 0
    dtype: torch.dtype | None = None
    position_dtype: torch.dtype = torch.int64
    # None for a call without offsets.
    offset_dtype: torch.dtype | None = None
    # In place, the elements from one token's query row to the next and from one key row to
    # the next (0 without a key); None for a call that writes new tensors.
    row_strides: tuple[int, int] | None = None


class RoPEPositionsFwdInterface(KernelInterface):
    """The contract both rotation conventions share; only the pairing differs."""

    request = RoPECall

    @abstractmethod
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Rotate each token's leading rotary columns, in place where ``call.row_strides`` is set.

        Token ``t`` reads table row ``positions[t] + offsets[t]`` (``positions[t]`` without
        offsets) and rotates the first
        ``call.rotary_dim`` columns of each head of ``call.head_size`` columns; the remaining
        columns are copied, or in place left as they are. A position outside
        ``[0, call.max_position)`` is clamped to the table rather than read out of bounds.

        Args:
            positions: ``[*S]`` in ``call.position_dtype``, ``int32`` or ``int64``, on
                ``call.device``, contiguous.
            query: ``[*S, call.query_heads * call.head_size]`` in ``call.dtype`` on
                ``call.device``; contiguous, or in place viewable as rows
                ``call.row_strides[0]`` elements apart of contiguous columns.
            key: ``[*S, call.key_heads * call.head_size]`` in the same dtype and device, laid
                out as ``query`` with rows ``call.row_strides[1]`` apart in place, or None;
                with ``call.key_heads`` 0 it may still be present, and empty.
            offsets: ``[*S]`` in ``call.offset_dtype``, ``int32`` or ``int64``, on
                ``call.device``, contiguous, or None where ``call.offset_dtype`` is. A call
                with offsets has a key.
            cos: The cosine table, ``(call.max_position, call.rotary_dim // 2)`` in
                ``call.dtype`` on ``call.device``, contiguous, row-major.
            sin: The sine table, in the same shape, dtype, device and layout.

        Returns:
            ``(query_out, key_out)``: ``query`` and ``key`` themselves in place, otherwise new
            contiguous tensors on ``call.device`` shaped and typed as them; ``key_out`` is None
            where ``key`` is.
        """


class RoPENeoxPositionIdsFwdInterface(RoPEPositionsFwdInterface):
    """The GPT-NeoX rotation: column ``k`` of a head pairs with ``k + rotary_dim / 2``.

    Pair ``k`` becomes ``(x[k] * cos[k] - x[k + h] * sin[k], x[k + h] * cos[k] + x[k] *
    sin[k])`` with ``h = rotary_dim / 2``.
    """


class RoPENonNeoxFwdInterface(RoPEPositionsFwdInterface):
    """The RoFormer (GPT-J) rotation: columns ``2k`` and ``2k + 1`` of a head pair up.

    Pair ``k`` becomes ``(x[2k] * cos[k] - x[2k + 1] * sin[k], x[2k + 1] * cos[k] + x[2k] *
    sin[k])``.
    """


@dataclasses.dataclass(frozen=True)
class RoPECosSinCall(CallSpec):
    """One rotation of ``x`` by caller-given per-row ``cos`` and ``sin`` tables.

    The token count, the batch and the strides of ``x`` are not facts of the call: a kernel
    serves any. ``seqlens_dtype`` is None for dense ``x``; ``offset_dtype`` is None where
    ``seqlen_offsets`` is an int.
    """

    heads: int = 0
    head_dim: int = 0
    rotary_half: int = 0
    interleaved: bool = False
    inplace: bool = False
    dtype: torch.dtype | None = None
    cos_dtype: torch.dtype | None = None
    sin_dtype: torch.dtype | None = None
    seqlens_dtype: torch.dtype | None = None
    offset_dtype: torch.dtype | None = None


class RoPECosSinFwdInterface(KernelInterface):
    """The rotation of each token's heads by the table row its sequence position names.

    Pair ``k`` of a head's first ``2 * call.rotary_half`` columns is ``(x[k], x[k + Rh])``
    (NeoX) or ``(x[2k], x[2k + 1])`` (interleaved) and becomes ``(a * c - b * s,
    b * c + a * s)`` with ``c, s = cos[row, k], sin[row, k]``.
    """

    request = RoPECosSinCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        seqlen_offsets: int | torch.Tensor,
    ) -> torch.Tensor:
        """Rotate the leading ``2 * call.rotary_half`` columns of each head of ``x``.

        Token ``s`` of sequence ``b`` reads row ``s + seqlen_offsets[b]`` of the tables, an
        int offset serving every sequence; a row outside ``[0, P)`` is clamped to the
        tables rather than read out of bounds.

        Args:
            x: ``[B, S, call.heads, call.head_dim]`` dense, or ``[Tt, call.heads,
                call.head_dim]`` packed, in ``call.dtype`` on ``call.device``, at any
                strides. Written in place where ``call.inplace``.
            cos: ``[P, call.rotary_half]`` in ``call.cos_dtype``, contiguous.
            sin: ``[P, call.rotary_half]`` in ``call.sin_dtype``, contiguous.
            cu_seqlens: ``[B + 1]`` sequence starts in ``call.seqlens_dtype``, contiguous,
                for packed ``x``; None for dense.
            seqlen_offsets: An int, or ``[B]`` in ``call.offset_dtype``, contiguous.

        Returns:
            ``x`` itself where ``call.inplace``, its untouched columns as they were; else a
            new contiguous tensor shaped and typed as ``x``.
        """
