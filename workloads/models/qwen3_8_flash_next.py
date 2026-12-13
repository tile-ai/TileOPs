"""Unmodified Transformers qwen4_exp text model and components, without TileOPs.

The runner's transformers package supplies the reference. Component cases reduce the
n-gram vocabulary; model fixtures choose their sizes through the HF configuration.
"""

from __future__ import annotations

import contextlib
import copy
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from workloads.device import run_device
from workloads.models.checkpoint import read_tensors
from workloads.models.reference_request import ReferenceRequest
from workloads.models.torch_paths import torch_paths as shared_torch_paths

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

__all__ = [
    "QWEN3_8_FLASH_NEXT_CONFIG",
    "ComponentCase",
    "ReferenceRequest",
    "decoder_inputs",
    "gdn_torch_paths",
    "inject_residual",
    "make_case",
    "random_checkpoint",
    "random_layer",
    "random_outside",
    "reference_model",
    "selection_mask",
]

# The published text configuration; no checkpoint or network is needed by model tests.
QWEN3_8_FLASH_NEXT_CONFIG = {
    "model_type": "qwen4_exp",
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen4_exp_text",
        "dtype": "bfloat16",
        "vocab_size": 248320,
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hc_count": 4,
        "hc_lowrank": 320,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "output_gate_type": "sigmoid",
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hidden_act": "silu",
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20000000,
        "make_ngram_vocab_size_divisible_by": 128,
        "split_ngram_parts": 128,
        "eos_token_id": 248044,
        "bos_token_id": 248044,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "max_position_embeddings": 262144,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    },
}

_PREFIX = "model.language_model."


def _config(config: dict):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    cfg = Qwen4ExpTextConfig(**config["text_config"])
    cfg._attn_implementation = "eager"
    return cfg


def _random_tensors(module, seed: int, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Materialize HF's meta parameter shapes directly in bf16, including the full PLE table.

    No float32 table or second copy is allocated. Hash buffers use HF's construction rules.
    """
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m

    g = torch.Generator(device=device).manual_seed(seed)
    tensors = {}
    for name, p in module.named_parameters():
        value = torch.empty(p.shape, dtype=torch.bfloat16, device=device)
        if name.endswith("A_log"):
            value.uniform_(-4, 2, generator=g)
        elif name.endswith("dt_bias"):
            value.normal_(0, 0.5, generator=g)
        elif name.endswith("linear_attn.norm.weight"):
            value.normal_(1, 0.1, generator=g)
        elif "norm" in name:
            value.normal_(0, 0.1, generator=g)
        else:
            value.normal_(0, p.shape[-1] ** -0.5, generator=g)
        tensors[name] = value
    for name, emb in module.named_modules():
        if isinstance(emb, m.Qwen4ExpTextNGramEmbedding):
            tensors[name + ".layer_multipliers"] = m._build_layer_multipliers(
                emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed
            ).to(device)
            tensors[name + ".ngram_heads_vocab_sizes"] = torch.tensor(
                emb.head_vocab_sizes, device=device
            )
            tensors[name + ".ngram_heads_offsets"] = torch.tensor(emb.head_offsets, device=device)
    return tensors


def random_layer(
    config: dict, layer_id: int, seed: int, device: torch.device | str = "cpu"
) -> dict:
    """One layer's random weights at exactly the HF configuration's sizes."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer

    with torch.device("meta"):
        layer = Qwen4ExpTextDecoderLayer(_config(config), layer_id)
    return _random_tensors(layer, seed, device)


def random_outside(config: dict, seed: int, device: torch.device | str = "cpu") -> dict:
    """Random embedding, final mixer and LM head, without allocating decoder weights."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

    cfg = _config(config)
    with torch.device("meta"):
        parts = torch.nn.ModuleDict(
            {
                "embed_tokens": torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size),
                "hyper_connection_mixer": Qwen4ExpTextGatedResidual(cfg, use_combine=False),
                "lm_head": torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False),
            }
        )
    return {
        (name if name.startswith("lm_head.") else _PREFIX + name): t
        for name, t in _random_tensors(parts, seed, device).items()
    }


def random_checkpoint(config: dict, seed: int) -> dict[str, torch.Tensor]:
    """Small random HF checkpoint, including the buffers PLE's hash reads."""
    tensors = random_outside(config, seed)
    for i in range(config["text_config"]["num_hidden_layers"]):
        tensors.update(
            {
                _PREFIX + f"layers.{i}." + n: t
                for n, t in random_layer(config, i, seed + i + 1).items()
            }
        )
    tensors.update({"model.visual.unused": torch.zeros(1), "mtp.unused": torch.zeros(1)})
    return tensors


def decoder_inputs(seed, context=64, steps=16):
    """Independent residual streams and token IDs at the published dimensions."""
    device = run_device()
    rng = torch.Generator(device=device).manual_seed(seed)
    inputs = (
        torch.randn(context + steps, 10240, device=device, dtype=torch.bfloat16, generator=rng)
        * 0.02
    )
    tokens = torch.zeros((1, context + steps), dtype=torch.int64, device=device)
    return inputs, tokens


def reference_model(path: str | Path, dtype: torch.dtype, device: torch.device | str):
    """The unmodified HF text model, with eager attention and the checkpoint's rounded weights."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as m

    path = Path(path)
    cfg = _config(json.loads((path / "config.json").read_text()))
    with torch.device("meta"):
        model = m.Qwen4ExpForCausalLM(cfg)
    tensors = read_tensors(path, device, ("model.visual.", "mtp."))
    state = {
        n.replace(_PREFIX, "model."): t.to(dtype) if t.is_floating_point() else t
        for n, t in tensors.items()
    }
    model.load_state_dict(state, strict=True, assign=True)
    model.model.rotary_emb = m.Qwen4ExpTextRotaryEmbedding(cfg).to(device)
    return model.eval()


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
    eos = parameters["eos_token_id"]
    eos_ids = (eos,) if isinstance(eos, int) else eos
    cfg = Qwen4ExpTextConfig(
        **{
            k: v
            for k, v in parameters.items()
            if k
            not in {
                "eos_token_id",
                "rotary_dim",
                "vocab_size",
                "num_hidden_layers",
                "layer_types",
                "ple_layer_ids",
            }
        },
        eos_token_id=eos if isinstance(eos, int) else list(eos),
        vocab_size=max(max(eos_ids) + 1, 257),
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
            tokens[position] = eos_ids[0]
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
