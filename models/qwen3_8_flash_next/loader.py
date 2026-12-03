"""Fill constructed components from HF tensors already placed on their devices.

Each helper consumes a component-local dictionary, rejecting missing or unused keys.
Checkpoint file reading and full decoder-layer dispatch belong to model assembly.
"""

import torch

from models.qwen3_8.loader import GATED_DELTA_NET_TENSORS, load_gated_delta_net
from models.qwen3_8_flash_next.layers import PLE, GatedDeltaNet, GatedResidual, MoE, QwenAtten

__all__ = ["load_gated_residual", "load_gdn", "load_moe", "load_ple", "load_qwen_atten"]


def _check_keys(t: dict[str, torch.Tensor], expected: set[str]) -> None:
    missing, unused = expected - t.keys(), t.keys() - expected
    if missing or unused:
        raise ValueError(f"component tensors: missing {sorted(missing)}, unused {sorted(unused)}")


def load_moe(component: MoE, t: dict[str, torch.Tensor]) -> None:
    """Load HF's packed experts and pack the shared gate/up projections once."""
    names = {
        "gate": "gate.weight",
        "gate_up": "experts.gate_up_proj",
        "down": "experts.down_proj",
        "shared_down": "shared_expert.down_proj.weight",
        "shared_gate": "shared_expert_gate.weight",
    }
    shared = ("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight")
    _check_keys(t, set(names.values()) | set(shared))
    component.shared_gate_up = torch.cat([t.pop(name) for name in shared])
    for attr, key in names.items():
        setattr(component, attr, t.pop(key))


def load_gdn(component: GatedDeltaNet, t: dict[str, torch.Tensor]) -> None:
    """Load the GDN as Qwen3.8 does."""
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
    # Each head's q_proj rows are its query, then its output gate.
    q, gate = t.pop("q_proj.weight").view(cfg.num_attention_heads, 2, cfg.head_dim, -1).unbind(1)
    component.proj = torch.cat(
        [
            q.flatten(0, 1),
            t.pop("k_proj.weight"),
            t.pop("v_proj.weight"),
            gate.flatten(0, 1),
            t.pop("indexer.index_qk_proj.weight"),
        ]
    )
    component.o_proj = t.pop("o_proj.weight")
    component.q_norm = t.pop("q_norm.weight")
    component.k_norm = t.pop("k_norm.weight")
    component.indexer.q_norm = t.pop("indexer.q_layernorm.weight")
    component.indexer.k_norm = t.pop("indexer.k_layernorm.weight")
