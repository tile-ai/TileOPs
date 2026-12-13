"""The mHC seam type of the models whose blocks mix into hyper-connection streams."""

from __future__ import annotations

from typing import NamedTuple

import torch

__all__ = ["MixedLater"]


class MixedLater(NamedTuple):
    """A block's output not yet mixed into the mHC streams: the arguments of
    ``HyperConnectionPostFwdOp``, which the next block's pre step can take in one seam op."""

    x: torch.Tensor
    residual: torch.Tensor
    post_layer_mix: torch.Tensor
    comb_res_mix: torch.Tensor
