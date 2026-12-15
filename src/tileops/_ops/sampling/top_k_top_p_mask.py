"""The top-k and top-p logit filter op."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sampling import (
    TopKMaskFwdInterface,
    TopKMaskFwdKernel,
    TopKTopPMaskFwdInterface,
    TopKTopPMaskFwdKernel,
    TopPMaskFwdInterface,
    TopPMaskFwdKernel,
)
from tileops._ops.sampling._base import _RowSamplingOp

__all__ = ["TopKTopPMaskFwdOp"]


class TopKTopPMaskFwdOp(_RowSamplingOp):
    """Top-k then top-p logit filter, either filter off when its argument is ``None``, as in
    vLLM's ``apply_top_k_top_p``.

    The output has the shape and dtype of ``logits``; masked logits become ``-inf`` and each
    kept logit is passed through bit for bit. NaN ranks above every number, as ``torch.sort``
    places it. A call with a filter runs one kernel, chosen by the filters it passes; a call
    with neither returns a contiguous copy of ``logits``.

    ``top_k`` alone keeps the ``top_k[b]`` largest logits of row ``b``, and every logit equal
    to the ``top_k[b]``-th largest, so a tie at the threshold keeps more than ``top_k[b]``. A
    NaN is masked wherever the row is filtered; a row with ``top_k[b] >= V`` is returned
    unchanged, NaNs included, as FlashInfer's ``top_k_mask_logits`` does.

    ``top_p`` alone keeps a token while the total probability of the tokens strictly more
    probable than it is below ``top_p[b]``, so tokens tied at the boundary are kept together,
    as FlashInfer's ``top_p_renorm_probs`` keeps them. ``0 <= top_p <= 1`` is the caller's
    obligation: ``top_p = 0`` masks the row whole, and ``top_p = 1`` passes it through whole,
    including tokens whose probability the row's float32 sum rounds away. A row whose maximum
    is not finite has an all-NaN softmax and passes through whole. A row the kernel splits
    across thread blocks, as a small batch's rows are, sums its weights exactly in fixed point
    when the totals fit (fewer than 2^20 logits, and bins that fit the device's shared
    memory), so its mask repeats from call to call.

    Both run top-k first; top-p's probabilities are then the softmax over the tokens it kept,
    with ties at either boundary kept together. ``0 < top_p < 1`` is the caller's obligation:
    the pair has its own kernel, which does not pass a row through at ``top_p = 1`` and may
    mask a kept token whose probability the float32 sum rounds away. A kept NaN comes back as
    a quiet NaN rather than its own payload. A row whose largest surviving logit is NaN or
    ``+inf`` has no finite probability to compare, so top-p removes nothing from it. The bound
    is settled from float32 weights summed in bin order, where the reference sums them in
    sorted order, so the two can disagree only on a token whose exclusive probability sits
    within a few rounding steps of ``top_p``.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "top_k_mask_fwd": TopKMaskFwdKernel,
        "top_p_mask_fwd": TopPMaskFwdKernel,
        "top_k_top_p_mask_fwd": TopKTopPMaskFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "top_k_mask_fwd": TopKMaskFwdInterface,
        "top_p_mask_fwd": TopPMaskFwdInterface,
        "top_k_top_p_mask_fwd": TopKTopPMaskFwdInterface,
    }

    def forward(
        self,
        logits: torch.Tensor,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mask each row of ``logits`` to its ``top_k`` largest, then to their ``top_p`` nucleus.

        Args:
            logits: ``[B, V]`` logits, float16, bfloat16 or float32.
            top_k: ``[B]`` int32 number of logits each row keeps, at least 1, or ``None`` for
                no top-k filter.
            top_p: ``[B]`` float32 probability mass each row keeps among the tokens ``top_k``
                keeps, or all of them, or ``None`` for no top-p filter.

        Returns:
            ``[B, V]`` logits of ``logits``' dtype, ``-inf`` where masked.
        """
        if top_p is None:
            if top_k is None:
                return logits.clone(memory_format=torch.contiguous_format)
            return self._launch("top_k_mask_fwd", logits, top_k)
        if top_k is None:
            return self._launch("top_p_mask_fwd", logits, top_p)
        return self._launch("top_k_top_p_mask_fwd", logits, top_k, top_p)
