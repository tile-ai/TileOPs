"""Load a GLM-5.3-Flash checkpoint's text decoder and vision encoder into the layouts their ops
read."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from tileops.models._components.fp8_linear import FP8Linear
from tileops.models._loader import load_layers, load_outside, outside_names
from tileops.models.glm5_next.layers import (
    DecoderLayer,
    KimiDeltaAttention,
    MoE,
    MTPLayer,
    SparseAttention,
    SwiGLU,
)
from tileops.models.glm5_next.vision import VisionEncoder
from tileops.quantization import FP8QuantPerBlockFwdOp

if TYPE_CHECKING:
    from tileops.models.glm5_next.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration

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


def load_weights(model: Glm5NextForCausalLM, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Fill the text decoder from the checkpoint tensors ``weights`` yields, as
    :func:`load_layers` does, and the MTP layer, numbered after the decoder's layers, if the
    model builds it. The vision tower's tensors are dropped."""
    load_outside(model, _read(model, weights, vision=False), _PREFIX)


def load_multimodal_weights(
    model: Glm5NextForConditionalGeneration, weights: Iterable[tuple[str, torch.Tensor]]
) -> None:
    """Fill the text decoder as :func:`load_weights` does, and the vision encoder."""
    tensors = _read(model, weights, vision=True)
    load_outside(model, tensors, _PREFIX)
    load_vision(model._visual, {n.removeprefix(_VISION): tensors.pop(n) for n in list(tensors)})


def _read(
    model: Glm5NextForCausalLM, weights: Iterable[tuple[str, torch.Tensor]], *, vision: bool
) -> dict[str, torch.Tensor]:
    """Load the layers, the MTP layer's if the model builds it, and return the tensors outside
    them, with the vision tower's if ``vision``."""
    return load_layers(
        model,
        weights,
        prefix=_PREFIX,
        skipped=() if vision else (_VISION,),
        outside=outside_names(_PREFIX),
        load_layer=lambda i, t: load_layer(model._layers[i], t),
        kept=(_VISION,) if vision else (),
        mtp=(
            f"{_PREFIX}layers.{model.config.num_hidden_layers}.",
            lambda t: load_mtp(model._mtp, t),
        ),
    )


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
        in_proj = torch.cat(
            [t.pop(f"{a}{p}_proj.weight") for p in ("q", "k", "v", "f_a", "g_a", "b")]
        )
        # The checkpoint keeps it bfloat16. Quantized as its FP8 projections are, the rows
        # past the last multiple of 128 share a partial scale block, which gemm_fp8 reads.
        mixer.in_proj = (
            FP8Linear(*FP8QuantPerBlockFwdOp()(in_proj)) if mixer.fp8_in_proj else in_proj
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
