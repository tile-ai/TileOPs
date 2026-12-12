"""Load a Qwen3.8-27B checkpoint's text decoder into the layouts its ops read."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from models.loader import load_outside, outside_names, read_checkpoint
from models.qwen3_8.layers import DecoderLayer, GatedAttention, GatedDeltaNet

if TYPE_CHECKING:
    from models.qwen3_8.model import Qwen3_8ForCausalLM

__all__ = [
    "GATED_DELTA_NET_TENSORS",
    "load_gated_delta_net",
    "load_layer",
    "load_mixer",
    "load_outside",
    "load_weights",
    "stack_gated_attention",
]

_PREFIX = "model.language_model."

# The tensor names load_gated_delta_net reads; a loader checking its input exactly uses them too.
GATED_DELTA_NET_TENSORS = (
    "in_proj_qkv.weight",
    "in_proj_z.weight",
    "in_proj_b.weight",
    "in_proj_a.weight",
    "conv1d.weight",
    "A_log",
    "dt_bias",
    "norm.weight",
    "out_proj.weight",
)


def load_weights(model: Qwen3_8ForCausalLM, path: Path) -> None:
    """Read the text decoder's tensors of the checkpoint at ``path`` onto their layers' devices,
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
    """Fill one layer from its tensors, named relative to ``layers.<i>.``."""
    layer.input_norm = t.pop("input_layernorm.weight")
    layer.post_norm = t.pop("post_attention_layernorm.weight")
    layer.gate_up_proj = torch.cat([t.pop("mlp.gate_proj.weight"), t.pop("mlp.up_proj.weight")])
    layer.down_proj = t.pop("mlp.down_proj.weight")
    load_mixer(layer.mixer, t)
    if t:
        raise ValueError(f"layer {layer.layer_id}: unused tensors {sorted(t)[:8]}")


def load_mixer(mixer: GatedDeltaNet | GatedAttention, t: dict[str, torch.Tensor]) -> None:
    """Fill a layer's token mixer from the layer's ``linear_attn.`` or ``self_attn.`` tensors."""
    if isinstance(mixer, GatedDeltaNet):
        load_gated_delta_net(mixer, t, "linear_attn.")
    else:
        mixer.qkv_gate_proj = stack_gated_attention(
            t.pop("self_attn.q_proj.weight"),
            t.pop("self_attn.k_proj.weight"),
            t.pop("self_attn.v_proj.weight"),
            mixer.heads,
            mixer.head_dim,
        )
        mixer.q_norm = t.pop("self_attn.q_norm.weight")
        mixer.k_norm = t.pop("self_attn.k_norm.weight")
        mixer.o_proj = t.pop("self_attn.o_proj.weight")


def load_gated_delta_net(
    layer: GatedDeltaNet, t: dict[str, torch.Tensor], prefix: str = ""
) -> None:
    """Fill a Gated DeltaNet layer from HF's tensors named ``<prefix><name>``: stack the four
    input projections, keep the decay parameters float32 and repeat the per-head norm weight."""
    w = {name: t.pop(f"{prefix}{name}") for name in GATED_DELTA_NET_TENSORS}
    layer.in_proj = torch.cat([w[f"in_proj_{p}.weight"] for p in ("qkv", "z", "b", "a")])
    layer.conv_weight = w["conv1d.weight"].squeeze(1)
    layer.A_log = w["A_log"].float()
    layer.dt_bias = w["dt_bias"].float()
    layer.norm = w["norm.weight"].repeat(layer.value_heads)
    layer.out_proj = w["out_proj.weight"]


def stack_gated_attention(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    heads: int,
    head_dim: int,
    *rest: torch.Tensor,
) -> torch.Tensor:
    """Stack HF's gated-attention projections as the q, k, v, then gate rows, then ``rest``."""
    # Each head's q_proj rows are its query, then its output gate.
    q, gate = q_proj.view(heads, 2, head_dim, -1).unbind(1)
    return torch.cat([q.flatten(0, 1), k_proj, v_proj, gate.flatten(0, 1), *rest])
