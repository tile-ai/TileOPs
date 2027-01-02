"""The min-p logit filter op."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.sampling._base import _RowSamplingOp
from tileops.contracts.sampling import MinPMaskFwdInterface

__all__ = ["MinPMaskFwdOp"]


class MinPMaskFwdOp(_RowSamplingOp):
    """Min-p logit filter: masks every token less probable than ``min_p[b]`` times row ``b``'s top.

    Logits below ``max_logit + log(min_p[b])`` become ``-inf``; the rest pass through bit for
    bit. ``min_p`` must lie in ``[0, 1]``. ``min_p = 0`` masks nothing (vLLM's value for a
    request without min-p); ``min_p = 1`` keeps only the logits equal to the row max. A row
    holding a NaN passes through whole.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "min_p_mask_fwd": MinPMaskFwdInterface
    }

    def forward(self, logits: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
        """Mask the tokens of each row of ``logits`` below its ``min_p`` threshold.

        Args:
            logits: ``[B, V]`` logits, float16, bfloat16 or float32.
            min_p: ``[B]`` float32 fraction of the row's top probability a token must reach.

        Returns:
            ``[B, V]`` logits of ``logits``' dtype, ``-inf`` where masked.
        """
        return self._launch("min_p_mask_fwd", logits, min_p)
