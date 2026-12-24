"""Load an HF text checkpoint, or fill components from tensors already on their devices.

Each helper consumes a component-local dictionary, rejecting missing or unused keys.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from tileops.models._components.gated_attention import stack_gated_attention
from tileops.models._components.gated_delta_net import GATED_DELTA_NET_TENSORS, load_gated_delta_net
from tileops.models._components.moe import load_moe
from tileops.models._loader import load_layers
from tileops.models.qwen3_8_flash_next.layers import (
    PLE,
    DecoderLayer,
    GatedDeltaNet,
    GatedResidual,
    QwenAtten,
)

if TYPE_CHECKING:
    from tileops.models.qwen3_8_flash_next.model import Qwen3_8FlashNextForCausalLM

__all__ = [
    "load_gated_residual",
    "load_gdn",
    "load_layer",
    "load_outside",
    "load_ple",
    "load_qwen_atten",
    "load_weights",
]

_PREFIX = "model.language_model."


def _take(t: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {n.removeprefix(prefix): t.pop(n) for n in list(t) if n.startswith(prefix)}


def load_layer(layer: DecoderLayer, t: dict[str, torch.Tensor]) -> None:
    """Consume exactly the HF weights of one decoder layer."""
    if layer.ple is not None:
        load_ple(layer.ple, _take(t, "ple."))
    if isinstance(layer.mixer, GatedDeltaNet):
        load_gdn(layer.mixer, _take(t, "linear_attn."))
    else:
        load_qwen_atten(layer.mixer, _take(t, "self_attn."))
    load_moe(layer.mlp, _take(t, "mlp."))
    if layer.pack_experts:
        _pack_experts(layer)
    load_gated_residual(layer.attn_residual, _take(t, "attn_hyper_connection."))
    load_gated_residual(layer.mlp_residual, _take(t, "mlp_hyper_connection."))
    if t:
        raise ValueError(f"layer {layer.layer_id}: unused tensors {sorted(t)[:8]}")


def _pack_experts(layer: DecoderLayer) -> None:
    """Append the shared expert once. Prefill uses views of the same storage."""
    moe = layer.mlp
    layer.joint_router = torch.cat((moe.gate, moe.shared_gate))
    moe.gate, moe.shared_gate = layer.joint_router[:-1], layer.joint_router[-1:]
    layer.joint_gate_up = torch.cat((moe.gate_up, moe.shared_gate_up.unsqueeze(0)))
    moe.gate_up, moe.shared_gate_up = layer.joint_gate_up[:-1], layer.joint_gate_up[-1]
    layer.joint_down = torch.cat((moe.down, moe.shared_down.unsqueeze(0)))
    moe.down, moe.shared_down = layer.joint_down[:-1], layer.joint_down[-1]


def load_outside(model: Qwen3_8FlashNextForCausalLM, t: dict[str, torch.Tensor]) -> None:
    """Consume embedding, final gated residual mixer and untied LM head."""
    model._embed = t.pop(_PREFIX + "embed_tokens.weight")
    model._lm_head = t.pop("lm_head.weight")
    load_gated_residual(model._final_mixer, _take(t, _PREFIX + "hyper_connection_mixer."))
    if t:
        raise ValueError(f"unused outside tensors {sorted(t)[:8]}")


def load_weights(
    model: Qwen3_8FlashNextForCausalLM, weights: Iterable[tuple[str, torch.Tensor]]
) -> None:
    """Fill the text decoder from the checkpoint tensors ``weights`` yields, as
    :func:`load_layers` does; the vision and MTP tensors are dropped."""
    t = load_layers(
        model,
        weights,
        prefix=_PREFIX,
        skipped=("model.visual.", "mtp."),
        outside=(_PREFIX + "embed_tokens.weight", "lm_head.weight"),
        kept=(_PREFIX + "hyper_connection_mixer.",),
        load_layer=lambda i, tensors: load_layer(model._layers[i], tensors),
    )
    load_outside(model, t)


def _check_keys(t: dict[str, torch.Tensor], expected: set[str]) -> None:
    missing, unused = expected - t.keys(), t.keys() - expected
    if missing or unused:
        raise ValueError(
            f"component tensors: missing {sorted(missing)}, unused {sorted(unused)[:8]}"
        )


def load_gdn(component: GatedDeltaNet, t: dict[str, torch.Tensor]) -> None:
    """Load the shared GDN from its HF tensors."""
    _check_keys(t, set(GATED_DELTA_NET_TENSORS))
    load_gated_delta_net(component, t)


def load_gated_residual(component: GatedResidual, t: dict[str, torch.Tensor]) -> None:
    """Load a branch's GR, or a final read-only mixer constructed with use_combine=False."""
    expected = {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"}
    if component.use_combine:
        expected.add("block_inject_weight.weight")
    _check_keys(t, expected)
    hc_count = component.cfg.hc_count
    component.hc_norm = t.pop("hc_norm.weight")
    component.mix_down = t.pop("input_mix_weight_down.weight") / hc_count
    component.mix_up = t.pop("input_mix_weight_up.weight")
    if component.use_combine:
        component.inject = t.pop("block_inject_weight.weight") / hc_count
        component.mix_joint = torch.cat((component.mix_down, component.inject), dim=0)
        component.mix_down = component.mix_joint[:-hc_count]
        component.inject = component.mix_joint[-hc_count:]


def load_ple(component: PLE, t: dict[str, torch.Tensor]) -> None:
    """Load hash buffers, embedding, projections and convolution; prepare its layout once."""
    names = {
        "multipliers": "ple_embedding.layer_multipliers",
        "vocab_sizes": "ple_embedding.ngram_heads_vocab_sizes",
        "offsets": "ple_embedding.ngram_heads_offsets",
        "embedding": "ple_embedding.ngram_embedding.weight",
        **{
            name: f"{name}.weight"
            for name in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv")
        },
    }
    _check_keys(t, set(names.values()) | {"conv1d.weight"})
    for attr, key in names.items():
        setattr(component, attr, t.pop(key))
    component.conv_weight = t.pop("conv1d.weight").squeeze(1)


def load_qwen_atten(component: QwenAtten, t: dict[str, torch.Tensor]) -> None:
    """Load the QwenAtten projections, stacked into ``proj``, and its indexer's norms."""
    _check_keys(
        t,
        {f"{n}.weight" for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
        | {f"indexer.{n}.weight" for n in ("index_qk_proj", "q_layernorm", "k_layernorm")},
    )
    cfg = component.cfg
    component.proj = stack_gated_attention(
        t.pop("q_proj.weight"),
        t.pop("k_proj.weight"),
        t.pop("v_proj.weight"),
        cfg.num_attention_heads,
        cfg.head_dim,
        t.pop("indexer.index_qk_proj.weight"),
    )
    component.o_proj = t.pop("o_proj.weight")
    component.q_norm = t.pop("q_norm.weight")
    component.k_norm = t.pop("k_norm.weight")
    component.indexer.q_norm = t.pop("indexer.q_layernorm.weight")
    component.indexer.k_norm = t.pop("indexer.k_layernorm.weight")
