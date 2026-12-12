"""Load a Qwen3.6-35B-A3B checkpoint's text decoder into the layouts its ops read."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from models.loader import load_outside, outside_names, read_checkpoint
from models.qwen3_5_moe.layers import DecoderLayer
from models.qwen3_8.loader import load_mixer
from models.qwen3_8_flash_next.loader import load_moe

if TYPE_CHECKING:
    from models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM

__all__ = ["load_layer", "load_weights"]

_PREFIX = "model.language_model."


def load_weights(model: Qwen3_5MoeForCausalLM, path: Path) -> None:
    """Read the text decoder's tensors of the checkpoint at ``path`` onto the model's device,
    as :func:`read_checkpoint` does. The vision tower's and the MTP layer's tensors are not
    read."""
    tensors = read_checkpoint(
        model,
        path,
        prefix=_PREFIX,
        skipped=("model.visual.", "mtp."),
        outside=outside_names(_PREFIX),
        load_layer=lambda i, t: load_layer(model.layers[i], t),
    )
    load_outside(model, tensors, _PREFIX)


def load_layer(layer: DecoderLayer, t: dict[str, torch.Tensor]) -> None:
    """Fill one layer from its tensors, named relative to ``layers.<i>.``; the MoE block's
    are HF's fused expert tensors ``mlp.experts.gate_up_proj`` and ``mlp.experts.down_proj``."""
    layer.input_norm = t.pop("input_layernorm.weight")
    layer.post_norm = t.pop("post_attention_layernorm.weight")
    load_moe(layer.mlp, {n.removeprefix("mlp."): t.pop(n) for n in list(t) if n.startswith("mlp.")})
    load_mixer(layer.mixer, t)
    if t:
        raise ValueError(f"layer {layer.layer_id}: unused tensors {sorted(t)[:8]}")
