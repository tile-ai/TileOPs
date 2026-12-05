"""Unmodified Transformers qwen4_exp components on random weights, without TileOPs.

The runner's transformers package supplies the reference. Only the n-gram vocabulary
is reduced at the published widths, so PLE tests need no 102 GB embedding allocation.
"""

from __future__ import annotations

import contextlib
import copy
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from workloads.models.torch_paths import torch_paths as shared_torch_paths

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

__all__ = [
    "ComponentCase",
    "gdn_torch_paths",
    "inject_residual",
    "make_case",
    "selection_mask",
]


def gdn_torch_paths() -> contextlib.AbstractContextManager[Counter]:
    """Use HF's unmodified torch recurrence and convolution, even with FLA installed."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m

    return shared_torch_paths(
        m,
        (
            "torch_chunk_gated_delta_rule",
            "torch_recurrent_gated_delta_rule",
            "causal_conv1d_fn",
            "causal_conv1d_update",
        ),
    )


@dataclass
class ComponentCase:
    """The same rounded weights and inputs for a bf16 run and a float32 reference.

    ``cos`` and ``sin`` are HF's bf16 tables over the rotary half; ``cos_sin`` concatenates
    them, the layout the components' Step takes.
    """

    config: Qwen4ExpTextConfig
    rounded: torch.nn.Module
    reference: torch.nn.Module
    x: torch.Tensor
    tokens: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    cos_sin: torch.Tensor

    def cache(self) -> DynamicCache:
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=self.config)

    def attention_call(self, module, x, start, cache):
        end = start + x.shape[0]
        positions = torch.arange(start, end, device=x.device)
        keys = torch.arange(end, device=x.device)
        visible = keys[None, :] <= positions[:, None]
        mask = torch.zeros((1, 1, x.shape[0], end), dtype=x.dtype, device=x.device)
        mask.masked_fill_(~visible, torch.finfo(x.dtype).min)
        cos = torch.cat((self.cos[:end], self.cos[:end]), dim=-1).unsqueeze(0).to(x.dtype)
        sin = torch.cat((self.sin[:end], self.sin[:end]), dim=-1).unsqueeze(0).to(x.dtype)
        return module(x.unsqueeze(0), (cos, sin), mask, past_key_values=cache)[0].squeeze(0)

    def block_keys(self, module, cache):
        """Rebuild complete-block keys with the official indexer's norm and rotation."""
        from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

        raw = cache.layers[1].indexer_keys[0]
        ratio = self.config.indexer_compress_ratio
        count = raw.shape[0] // ratio
        groups = raw[: count * ratio].view(count, ratio, raw.shape[-1])
        pooled = module.indexer.k_layernorm(groups.float().mean(1).to(raw.dtype))
        cos = self.cos[: count * ratio : ratio].to(raw.dtype)
        sin = self.sin[: count * ratio : ratio].to(raw.dtype)
        return apply_rotary_pos_emb(
            pooled.unsqueeze(1),
            cos=torch.cat((cos, cos), dim=-1),
            sin=torch.cat((sin, sin), dim=-1),
        ).squeeze(1)


def make_case(kind: str, parameters: dict, length: int, device: torch.device) -> ComponentCase:
    """Construct a deterministic component and independent fp32 copy of its bf16 weights."""
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention,
        Qwen4ExpTextGatedDeltaNet,
        Qwen4ExpTextGatedResidual,
        Qwen4ExpTextPLELayer,
        Qwen4ExpTextRotaryEmbedding,
        Qwen4ExpTextSparseMoeBlock,
    )

    weights_rng = torch.Generator().manual_seed(20261129)
    inputs_rng = torch.Generator(device=device).manual_seed(20261129)
    cfg = Qwen4ExpTextConfig(
        **{k: v for k, v in parameters.items() if k != "rotary_dim"},
        vocab_size=max(parameters["eos_token_id"] + 1, 257),
        num_hidden_layers=2,
        layer_types=["linear_attention", "indexed_attention"],
        indexer_kv_heads=1,
        ple_layer_ids=[1],
        heads_per_ngram=8,
        ngram_vocab_size_base=67,
        split_ngram_parts=1,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": parameters["rotary_dim"] / parameters["head_dim"],
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    cfg._attn_implementation = "eager"
    # HF constructors initialize CPU parameters before we replace their values.
    with torch.random.fork_rng(devices=[]):
        if kind == "moe":
            module = Qwen4ExpTextSparseMoeBlock(cfg)
            width = cfg.hidden_size
        elif kind == "gdn":
            module = Qwen4ExpTextGatedDeltaNet(cfg, 0)
            width = cfg.hidden_size
        elif kind == "qwen_atten":
            module = Qwen4ExpTextAttention(cfg, 1)
            width = cfg.hidden_size
        elif kind == "ple":
            module = Qwen4ExpTextPLELayer(cfg, 0, 0)
            width = cfg.hidden_size * cfg.hc_count
        else:
            module = Qwen4ExpTextGatedResidual(cfg, use_combine=kind != "final")
            width = cfg.hidden_size * cfg.hc_count
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if kind == "moe":
                parameter.normal_(0, parameter.shape[-1] ** -0.5, generator=weights_rng)
            elif kind == "gdn":
                # Unit-size projected activations, nonuniform per-head scales, and
                # decay rates exp(A_log) spanning slow and fast recurrent memory.
                if name == "A_log":
                    parameter.uniform_(-4, 2, generator=weights_rng)
                elif name == "dt_bias":
                    parameter.normal_(0, 0.5, generator=weights_rng)
                elif name == "norm.weight":
                    parameter.normal_(1, 0.1, generator=weights_rng)
                else:
                    parameter.normal_(0, parameter.shape[-1] ** -0.5, generator=weights_rng)
            else:
                parameter.normal_(0, 0.1 if "norm" in name else 0.02, generator=weights_rng)
    rounded = module.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    reference = copy.deepcopy(rounded).float()
    x = torch.randn(length, width, device=device, dtype=torch.bfloat16, generator=inputs_rng)
    tokens = torch.randint(
        0, 256, (length,), device=device, dtype=torch.int64, generator=inputs_rng
    )
    # EOS at the beginning, inside a short chunk and on both sides of a chunk boundary.
    for position in (0, 2, 8, 9):
        if position < length:
            tokens[position] = cfg.eos_token_id
    rotary = Qwen4ExpTextRotaryEmbedding(cfg).to(device)
    pos = torch.arange(length, device=device).view(1, 1, -1)
    cos, sin = rotary(x, pos)
    cos, sin = (
        cos[0, :, : parameters["rotary_dim"] // 2],
        sin[0, :, : parameters["rotary_dim"] // 2],
    )
    return ComponentCase(
        cfg, rounded, reference, x, tokens, cos, sin, torch.cat((cos, sin), dim=-1)
    )


def selection_mask(blocks: torch.Tensor, start: int, end: int, ratio: int) -> torch.Tensor:
    """Expand block ids to a causal token mask, independently of the attention kernel."""
    offsets = torch.arange(ratio, device=blocks.device)
    tokens = (blocks[..., None] * ratio + offsets).flatten(1).long()
    positions = torch.arange(start, end, device=blocks.device).unsqueeze(1)
    valid = (tokens >= 0) & (tokens <= positions)
    indices = torch.where(valid, tokens, end)
    mask = torch.zeros(end - start, end + 1, dtype=torch.bool, device=blocks.device)
    mask.scatter_(1, indices, True)
    return mask[:, :end]


def inject_residual(residual, branch, injection):
    """The decoder's residual addition around an independently supplied branch output."""
    streams = injection.shape[-1]
    return (
        residual.unflatten(-1, (streams, branch.shape[-1]))
        + injection.unsqueeze(-1) * branch.unsqueeze(1)
    ).flatten(1)
