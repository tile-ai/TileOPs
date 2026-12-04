"""Fill constructed components from HF tensors already placed on their devices.

Each helper consumes a component-local dictionary, rejecting missing or unused keys.
Checkpoint file reading and full decoder-layer dispatch belong to model assembly.
"""

import torch

from models.qwen3_8_flash_next.layers import (
    PLE,
    GatedDeltaNet,
    GatedResidual,
    MoE,
    QwenAtten,
    QwenAttenIndexer,
)

__all__ = [
    "load_gated_residual",
    "load_gdn",
    "load_indexer",
    "load_moe",
    "load_ple",
    "load_qwen_atten",
]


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
    """Pack projections once; keep decay parameters float32 and repeat the per-head norm."""
    projections = tuple(f"in_proj_{p}.weight" for p in ("qkv", "z", "b", "a"))
    _check_keys(
        t,
        set(projections) | {"conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"},
    )
    component.in_proj = torch.cat([t.pop(name) for name in projections])
    component.conv_weight = t.pop("conv1d.weight").squeeze(1)
    component.A_log = t.pop("A_log").float()
    component.dt_bias = t.pop("dt_bias").float()
    component.norm = t.pop("norm.weight").repeat(component.cfg.linear_num_value_heads)
    component.out_proj = t.pop("out_proj.weight")


def load_gated_residual(component: GatedResidual, t: dict[str, torch.Tensor]) -> None:
    """Load a branch's GR, or a final read-only mixer constructed with use_combine=False."""
    expected = {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"}
    if component.use_combine:
        expected.add("block_inject_weight.weight")
    _check_keys(t, expected)
    component.hc_norm = t.pop("hc_norm.weight")
    component.mix_down = t.pop("input_mix_weight_down.weight")
    component.mix_up = t.pop("input_mix_weight_up.weight")
    if component.use_combine:
        component.inject = t.pop("block_inject_weight.weight")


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


_INDEXER_KEYS = {"index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"}


def load_indexer(component: QwenAttenIndexer, t: dict[str, torch.Tensor]) -> None:
    """Load a standalone bf16 indexer."""
    _check_keys(t, _INDEXER_KEYS)
    component.qk_proj = t.pop("index_qk_proj.weight")
    component.q_norm = t.pop("q_layernorm.weight")
    component.k_norm = t.pop("k_layernorm.weight")


def load_qwen_atten(component: QwenAtten, t: dict[str, torch.Tensor]) -> None:
    """Load the QwenAtten projections and its nested indexer."""
    names = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
    _check_keys(t, {f"{n}.weight" for n in names} | {f"indexer.{k}" for k in _INDEXER_KEYS})
    load_indexer(component.indexer, {k: t.pop(f"indexer.{k}") for k in _INDEXER_KEYS})
    for name in names:
        setattr(component, name, t.pop(f"{name}.weight"))
