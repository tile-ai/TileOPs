"""Load a Qwen3.6-35B-A3B layer's sparse MoE block into the layout its ops read."""

from __future__ import annotations

import torch

from tileops.models._components.moe import MoE, load_moe

__all__ = ["load_mlp"]


def load_mlp(mlp: MoE, t: dict[str, torch.Tensor]) -> None:
    """Pop the MoE block's tensors from its layer's ``t``, named relative to ``layers.<i>.``:
    HF's fused expert tensors ``mlp.experts.gate_up_proj`` and ``mlp.experts.down_proj``."""
    load_moe(mlp, {n.removeprefix("mlp."): t.pop(n) for n in list(t) if n.startswith("mlp.")})
