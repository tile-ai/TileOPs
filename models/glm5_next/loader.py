"""Load a GLM-5.3-Flash checkpoint's text decoder and vision encoder into the layouts their ops
read."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from models.causal_lm import FP8Linear
from models.glm5_next.layers import (
    DecoderLayer,
    KimiDeltaAttention,
    MoE,
    MTPLayer,
    SparseAttention,
    SwiGLU,
)
from models.glm5_next.vision import VisionEncoder
from models.loader import read_checkpoint

if TYPE_CHECKING:
    from models.glm5_next.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration

__all__ = [
    "load_layer",
    "load_mtp",
    "load_multimodal_weights",
    "load_outside",
    "load_vision",
    "load_weights",
]

_PREFIX = "model.language_model."
_VISION = "model.visual."


def load_weights(model: Glm5NextForCausalLM, path: Path) -> None:
    """Read the text decoder's tensors of the checkpoint at ``path`` onto the model's device,
    as :func:`read_checkpoint` does, and the MTP layer's, numbered after the decoder's
    layers, if the model builds it. The vision tower's tensors are not read, nor the MTP
    layer's otherwise."""
    layers = model.config.num_hidden_layers
    mtp = model.mtp

    def fill(i: int, t: dict[str, torch.Tensor]) -> None:
        if i < layers:
            load_layer(model.layers[i], t)
        else:
            assert mtp is not None
            load_mtp(mtp, t)

    tensors = read_checkpoint(
        model,
        path,
        prefix=_PREFIX,
        skipped=(_VISION,) if mtp is not None else (_VISION, f"{_PREFIX}layers.{layers}."),
        outside=(f"{_PREFIX}embed_tokens.weight", f"{_PREFIX}norm.weight", "lm_head.weight"),
        load_layer=fill,
        layers=layers + (mtp is not None),
    )
    load_outside(model, tensors)


def load_multimodal_weights(model: Glm5NextForConditionalGeneration, path: Path) -> None:
    """Read the text decoder's tensors as :func:`load_weights` does, then the vision
    encoder's."""
    load_weights(model, path)
    load_vision(model.visual, _read_vision(path, model.device))


def _read_vision(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    """The vision encoder's tensors of the checkpoint at ``path``, named relative to
    ``model.visual.``, on ``device``."""
    from safetensors import safe_open

    with open(path / "model.safetensors.index.json") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in weight_map.items():
        if name.startswith(_VISION):
            by_shard[shard].append(name)
    tensors = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(path / shard), framework="pt", device=str(device)) as f:
            for name in names:
                tensors[name.removeprefix(_VISION)] = f.get_tensor(name)
    return tensors


def load_vision(encoder: VisionEncoder, t: dict[str, torch.Tensor]) -> None:
    """Fill the vision encoder from its tensors, named relative to ``model.visual.``.

    Raises ``ValueError`` on a tensor it does not read or one it does not find."""
    t = dict(t)
    try:
        _fill_vision(encoder, t)
    except KeyError as missing:
        raise ValueError(f"vision encoder: missing tensor {missing}") from None
    if t:
        raise ValueError(f"vision encoder: unused tensors {sorted(t)[:8]}")


def _fill_vision(encoder: VisionEncoder, t: dict[str, torch.Tensor]) -> None:
    hidden = encoder.config.hidden_size
    encoder.patch_embed = t.pop("patch_embed.proj.weight").reshape(hidden, -1).contiguous()
    encoder.patch_bias = t.pop("patch_embed.proj.bias")
    for i, block in enumerate(encoder.blocks):
        p = f"blocks.{i}."
        block.norm1 = t.pop(p + "norm1.weight")
        block.norm2 = t.pop(p + "norm2.weight")
        attn = block.attn
        attn.qkv = t.pop(p + "attn.qkv.weight")
        attn.qkv_bias = t.pop(p + "attn.qkv.bias")
        attn.q_norm = t.pop(p + "attn.q_norm.weight")
        attn.k_norm = t.pop(p + "attn.k_norm.weight")
        attn.proj = t.pop(p + "attn.proj.weight")
        attn.proj_bias = t.pop(p + "attn.proj.bias")
        m = p + "mlp."
        block.gate_up = torch.cat([t.pop(m + "gate_proj.weight"), t.pop(m + "up_proj.weight")])
        block.gate_up_bias = torch.cat([t.pop(m + "gate_proj.bias"), t.pop(m + "up_proj.bias")])
        block.down = t.pop(m + "down_proj.weight")
        block.down_bias = t.pop(m + "down_proj.bias")
    encoder.post_norm = t.pop("post_layernorm.weight")
    # HF's Conv2d weight is [out, channel, block row, block column]; a merge block's input row
    # is its patches in row-major order, each of ``hidden`` channels.
    weight = t.pop("downsample.weight")
    encoder.downsample = weight.permute(0, 2, 3, 1).reshape(weight.shape[0], -1).contiguous()
    encoder.downsample_bias = t.pop("downsample.bias")
    encoder.merger_proj = t.pop("merger.proj.weight")
    encoder.merger_norm = t.pop("merger.post_projection_norm.weight")
    encoder.merger_norm_bias = t.pop("merger.post_projection_norm.bias")
    encoder.merger_gate_up = torch.cat(
        [t.pop("merger.gate_proj.weight"), t.pop("merger.up_proj.weight")]
    )
    encoder.merger_down = t.pop("merger.down_proj.weight")


def load_outside(model: Glm5NextForCausalLM, t: dict[str, torch.Tensor]) -> None:
    """Fill the embedding, the final norm and the LM head from their tensors."""
    model.embed = t.pop(f"{_PREFIX}embed_tokens.weight")
    model.norm = t.pop(f"{_PREFIX}norm.weight")
    model.lm_head = t.pop("lm_head.weight")


def load_layer(layer: DecoderLayer, t: dict[str, torch.Tensor]) -> None:
    """Fill one layer from its tensors, named relative to ``layers.<i>.``."""
    layer.hc_attn, layer.hc_ffn = (
        tuple(t.pop(f"hc_{block}_{part}").float() for part in ("fn", "scale", "base"))
        for block in ("attn", "ffn")
    )
    _fill_blocks(layer, t)


def load_mtp(layer: MTPLayer, t: dict[str, torch.Tensor]) -> None:
    """Fill the MTP layer from its tensors, named relative to ``layers.<num_hidden_layers>.``."""
    layer.enorm = t.pop("enorm.weight")
    layer.hnorm = t.pop("hnorm.weight")
    layer.eh_proj = t.pop("eh_proj.weight")
    layer.head_norm = t.pop("shared_head.norm.weight")
    _fill_blocks(layer, t)


def _fill_blocks(layer: DecoderLayer | MTPLayer, t: dict[str, torch.Tensor]) -> None:
    """Fill a layer's token mixer, MLP and their norms, then refuse the tensors left."""

    def fp8(*names: str) -> FP8Linear:
        """The FP8 layer stacking the rows of the projections ``names``, each a whole number of
        128-row scale blocks."""
        return FP8Linear(
            torch.cat([t.pop(f"{n}.weight") for n in names]),
            torch.cat([t.pop(f"{n}.weight_scale_inv") for n in names]),
        )

    def swiglu(mlp: SwiGLU, prefix: str) -> None:
        mlp.gate_up = fp8(f"{prefix}gate_proj", f"{prefix}up_proj")
        mlp.down = fp8(f"{prefix}down_proj")

    layer.input_norm = t.pop("input_layernorm.weight")
    layer.post_norm = t.pop("post_attention_layernorm.weight")
    mixer = layer.mixer
    a = "self_attn."
    if isinstance(mixer, KimiDeltaAttention):
        mixer.in_proj = torch.cat(
            [t.pop(f"{a}{p}_proj.weight") for p in ("q", "k", "v", "f_a", "g_a", "b")]
        )
        mixer.conv_weight = (
            torch.cat([t.pop(f"{a}{p}_conv1d.weight") for p in ("q", "k", "v")]).squeeze(1).float()
        )
        mixer.f_b_proj = t.pop(a + "f_b_proj.weight")
        mixer.g_b_proj = t.pop(a + "g_b_proj.weight")
        mixer.A_log = t.pop(a + "A_log").float()
        mixer.dt_bias = t.pop(a + "dt_bias").float()
        mixer.norm = t.pop(a + "o_norm.weight").repeat(mixer.heads)
        mixer.o_proj = t.pop(a + "o_proj.weight")
    else:
        assert isinstance(mixer, SparseAttention)
        mixer.wq_a_kv = fp8(a + "q_a_proj", a + "kv_a_proj_with_mqa")
        mixer.q_norm = t.pop(a + "q_a_layernorm.weight")
        mixer.kv_norm = t.pop(a + "kv_a_layernorm.weight")
        mixer.wq_b = fp8(a + "q_b_proj")
        # Each head's kv_b_proj rows are its key, then its value, both over the latent.
        uk, uv = (
            t.pop(a + "kv_b_proj.weight")
            .view(mixer.heads, mixer.nope_dim + mixer.v_dim, mixer.kv_rank)
            .split([mixer.nope_dim, mixer.v_dim], dim=1)
        )
        mixer.w_uk = uk.contiguous()
        mixer.w_uv = uv.transpose(1, 2).contiguous()
        mixer.o_proj = fp8(a + "o_proj")
        x = a + "indexer."
        indexer = mixer.indexer
        indexer.wq_b = t.pop(x + "wq_b.weight")
        indexer.proj = torch.cat(
            [
                t.pop(x + "wk.weight"),
                t.pop(x + "index_kpool_compress_gate"),
                t.pop(x + "weights_proj.weight"),
            ]
        )
        indexer.key_norm = t.pop(x + "k_norm.weight")
        indexer.key_bias = t.pop(x + "k_norm.bias")
        indexer.ape = t.pop(x + "index_kpool_compress_ape")
    mlp = layer.mlp
    if isinstance(mlp, MoE):
        mlp.gate = t.pop("mlp.gate.weight")
        mlp.bias = t.pop("mlp.gate.e_score_correction_bias").float()
        experts = range(mlp.gate.shape[0])
        w13 = [fp8(f"mlp.experts.{e}.gate_proj", f"mlp.experts.{e}.up_proj") for e in experts]
        w2 = [fp8(f"mlp.experts.{e}.down_proj") for e in experts]
        mlp.w13 = torch.stack([w.weight for w in w13])
        mlp.w13_scale = torch.stack([w.scale for w in w13])
        mlp.w2 = torch.stack([w.weight for w in w2])
        mlp.w2_scale = torch.stack([w.scale for w in w2])
        swiglu(mlp.shared, "mlp.shared_experts.")
    else:
        swiglu(mlp, "mlp.")
    if t:
        raise ValueError(f"layer {layer.layer_id}: unused tensors {sorted(t)[:8]}")
