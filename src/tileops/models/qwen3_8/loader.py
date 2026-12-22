"""Load a Qwen3.8-27B layer's MLP into the layout its ops read."""

from __future__ import annotations

import torch

from tileops.models.qwen3_8.layers import SwiGLU

__all__ = ["load_mlp"]


def load_mlp(mlp: SwiGLU, t: dict[str, torch.Tensor]) -> None:
    """Pop the MLP's tensors from its layer's ``t``, named relative to ``layers.<i>.``."""
    mlp.gate_up_proj = torch.cat([t.pop("mlp.gate_proj.weight"), t.pop("mlp.up_proj.weight")])
    mlp.down_proj = t.pop("mlp.down_proj.weight")
