"""Hugging Face transformers' ``qwen3_5_moe`` text model, the reference for ``models/qwen3_5_moe``.

The model runs on its pure-torch paths only: ``torch_paths`` swaps the GDN, causal-conv1d and
attention functions of ``modeling_qwen3_5_moe`` for the torch implementations they decorate, and
counts the calls each takes; the experts run HF's eager per-expert loop. Needs ``transformers``
and ``safetensors``.
"""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from pathlib import Path

import torch

from workloads.models.checkpoint import random_weights, read_tensors
from workloads.models.reference_request import ReferenceRequest
from workloads.models.torch_paths import torch_paths as shared_torch_paths

__all__ = [
    "QWEN3_6_35B_A3B_CONFIG",
    "ReferenceRequest",
    "qwen3_5_mixer",
    "random_checkpoint",
    "reference_model",
    "torch_paths",
]

# Qwen3.6-35B-A3B's published ``config.json``, its vision part left out.
QWEN3_6_35B_A3B_CONFIG = {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "tie_word_embeddings": False,
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "initializer_range": 0.02,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "model_type": "qwen3_5_moe_text",
        "moe_intermediate_size": 512,
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_router_logits": False,
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 512,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 248320,
    },
}

_PREFIX = "model.language_model."


def qwen3_5_mixer(c: dict, kind: str, g: torch.Generator) -> dict[str, torch.Tensor]:
    """Random bfloat16 tensors of the mixer of one ``qwen3_5`` text layer of ``kind`` under the
    ``text_config`` ``c``, drawn from ``g`` and named from the layer: ``linear_attn.*`` for
    ``linear_attention``, ``self_attn.*`` otherwise."""
    randn, linear = random_weights(g)
    hidden, heads, kv_heads, head_dim = (
        c["hidden_size"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
    )
    if kind != "linear_attention":
        return {
            "self_attn.q_proj.weight": linear(2 * heads * head_dim, hidden),
            "self_attn.k_proj.weight": linear(kv_heads * head_dim, hidden),
            "self_attn.v_proj.weight": linear(kv_heads * head_dim, hidden),
            "self_attn.q_norm.weight": randn(head_dim, std=0.1),
            "self_attn.k_norm.weight": randn(head_dim, std=0.1),
            "self_attn.o_proj.weight": linear(hidden, heads * head_dim),
        }
    hk, hv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    key_dim, value_dim = hk * c["linear_key_head_dim"], hv * c["linear_value_head_dim"]
    conv_dim, width = 2 * key_dim + value_dim, c["linear_conv_kernel_dim"]
    return {
        "linear_attn.in_proj_qkv.weight": linear(conv_dim, hidden),
        "linear_attn.in_proj_z.weight": linear(value_dim, hidden),
        "linear_attn.in_proj_b.weight": linear(hv, hidden),
        "linear_attn.in_proj_a.weight": linear(hv, hidden),
        "linear_attn.conv1d.weight": randn(conv_dim, 1, width, std=width**-0.5),
        "linear_attn.A_log": (torch.rand(hv, generator=g) * 6 - 4).to(torch.bfloat16),
        "linear_attn.dt_bias": randn(hv, std=0.5),
        "linear_attn.norm.weight": randn(c["linear_value_head_dim"], std=0.1, mean=1.0),
        "linear_attn.out_proj.weight": linear(hidden, value_dim),
    }


def random_checkpoint(config: dict, seed: int) -> dict[str, torch.Tensor]:
    """Random bfloat16 tensors under the names and shapes of a ``qwen3_5_moe`` checkpoint.

    Projections, the router and the fused expert weights are scaled by ``fan_in ** -0.5`` so
    activations and router logits stay of unit size; ``1 + w`` norm weights are
    ``N(0, 0.1)``, the gated norm's ``w`` is ``1 + N(0, 0.1)``, ``A_log`` spans decay rates
    from about 0.02 to 7. One ``model.visual.`` and one ``mtp.`` tensor stand in for the parts
    the text decoder skips.
    """
    c = config["text_config"]
    g = torch.Generator().manual_seed(seed)
    hidden = c["hidden_size"]
    experts, ffn, shared = (
        c["num_experts"],
        c["moe_intermediate_size"],
        c["shared_expert_intermediate_size"],
    )

    randn, linear = random_weights(g)
    t = {
        f"{_PREFIX}embed_tokens.weight": randn(c["vocab_size"], hidden),
        f"{_PREFIX}norm.weight": randn(hidden, std=0.1),
        "lm_head.weight": linear(c["vocab_size"], hidden),
        "model.visual.patch_embed.proj.weight": randn(1),
        "mtp.fc.weight": randn(1),
    }
    for i, kind in enumerate(c["layer_types"]):
        p = f"{_PREFIX}layers.{i}."
        t[p + "input_layernorm.weight"] = randn(hidden, std=0.1)
        t[p + "post_attention_layernorm.weight"] = randn(hidden, std=0.1)
        m = p + "mlp."
        t[m + "gate.weight"] = linear(experts, hidden)
        t[m + "experts.gate_up_proj"] = randn(experts, 2 * ffn, hidden, std=hidden**-0.5)
        t[m + "experts.down_proj"] = randn(experts, hidden, ffn, std=ffn**-0.5)
        t[m + "shared_expert.gate_proj.weight"] = linear(shared, hidden)
        t[m + "shared_expert.up_proj.weight"] = linear(shared, hidden)
        t[m + "shared_expert.down_proj.weight"] = linear(hidden, shared)
        t[m + "shared_expert_gate.weight"] = linear(1, hidden)
        t |= {p + name: w for name, w in qwen3_5_mixer(c, kind, g).items()}
    return t


def torch_paths() -> contextlib.AbstractContextManager[Counter]:
    """Run ``modeling_qwen3_5_moe``'s GDN, conv1d and attention functions as pure torch within
    the block; yield a counter of the calls each takes, by function name."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m

    return shared_torch_paths(
        m,
        (
            "torch_chunk_gated_delta_rule",
            "torch_recurrent_gated_delta_rule",
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "eager_attention_forward",
        ),
    )


def reference_model(path: str | Path, dtype: torch.dtype, device: torch.device | str):
    """HF's ``Qwen3_5MoeForCausalLM`` with eager attention and eager experts, holding the text
    decoder of the ``qwen3_5_moe`` checkpoint at ``path`` in ``dtype`` on ``device``."""
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding

    path = Path(path)
    config = Qwen3_5MoeTextConfig(**json.loads((path / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(config)
    # The vision tower and the MTP layer, which the text model does not read.
    tensors = read_tensors(path, device, ("model.visual.", "mtp."), dtype)
    state = {name.replace(_PREFIX, "model."): t for name, t in tensors.items()}
    model.load_state_dict(state, strict=True, assign=True)
    # The rotary frequencies are a buffer no checkpoint holds; build them on the device.
    model.model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config).to(device)
    return model.eval()
