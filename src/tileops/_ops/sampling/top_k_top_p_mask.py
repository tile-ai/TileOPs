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

    Masked logits become ``-inf``; the output has the shape and dtype of ``logits``. A call
    with a filter runs one kernel, chosen by the filters it passes; a call with neither
    returns a contiguous copy of ``logits``.

    ``top_k`` alone keeps the ``top_k[b]`` largest logits of row ``b``. Every logit equal to
    the ``top_k[b]``-th largest is kept, so a tie at the threshold keeps more than
    ``top_k[b]``, and a row with ``top_k[b] >= V`` is returned unchanged, as FlashInfer's
    ``top_k_mask_logits`` does. Each kept logit is passed through bit for bit. NaN ranks
    above every number, as ``torch.sort`` places it, and is masked wherever the row is
    filtered, as ``logits >= kth`` is false at a NaN; a row with ``top_k[b] >= V`` keeps its
    NaNs.

    ``top_p`` alone keeps row ``b``'s most probable tokens until they hold ``top_p[b]``. With
    ``prob = softmax(logits[b])``, a token survives while the total probability of the tokens
    strictly more probable than it is below ``top_p[b]``, so tokens tied at the boundary are
    kept together, as FlashInfer's ``top_p_renorm_probs`` keeps them. Kept logits pass through
    bit for bit. ``0 <= top_p <= 1`` is the caller's obligation. ``top_p = 0`` masks the row
    whole. ``top_p = 1`` keeps every token of positive probability, which is every token whose
    logit is not ``-inf``, so the row passes through whole, including the tokens whose
    probability the row's float32 sum rounds away. A row whose maximum is not finite, a NaN or
    an infinity among its logits, has an all-NaN softmax, so nothing in it is masked and it
    passes through whole. A row the kernel splits across thread blocks, as a small batch's
    rows are, sums its probability weights exactly in fixed point before rounding the totals
    to float32 when its fixed-point totals fit: fewer than 2^20 logits, and bins that fit the
    device's shared memory. Its mask then does not depend on the order the blocks add in and
    repeats from call to call.

    Both run the top-k filter first; top-p's probabilities are then the softmax over the
    tokens it kept, with ties at either boundary kept together. ``0 < top_p < 1`` is the
    caller's obligation. ``top_p = 1`` lies outside it: this pair has its own kernel, which
    does not pass a row through at 1 as ``top_p`` alone does, and may mask a kept token whose
    probability the row's float32 sum rounds away. Each kept logit is passed through bit for
    bit, except a NaN, which comes back as a quiet NaN rather than its own payload. A NaN is
    masked wherever ``top_k`` filters the row; a row with ``top_k[b] >= V`` keeps its NaNs,
    and a row whose largest surviving logit is NaN or ``+inf`` has no finite probability for
    top-p to compare, so top-p removes nothing from it. The top-p bound is settled from
    float32 weights summed in bin order, where the reference sums them in sorted order, so the
    two can disagree only on a token whose exclusive probability sits within a few rounding
    steps of ``top_p``.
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
            top_p: ``[B]`` float32 probability mass each row keeps among its top ``top_k``, or
                ``None`` for no top-p filter.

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
