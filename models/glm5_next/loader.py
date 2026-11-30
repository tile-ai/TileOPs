"""Load a GLM-5.3-Flash checkpoint's text decoder into the layouts its ops read."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from models.glm5_next.layers import (
    DecoderLayer,
    FP8Linear,
    KimiDeltaAttention,
    MoE,
    SparseAttention,
    SwiGLU,
)
from models.loader import read_checkpoint

if TYPE_CHECKING:
    from models.glm5_next.model import Glm5NextForCausalLM

__all__ = ["load_layer", "load_outside", "load_weights"]

_PREFIX = "model.language_model."


def load_weights(model: Glm5NextForCausalLM, path: Path) -> None:
    """Read the text decoder's tensors of the checkpoint at ``path`` onto the model's device,
    as :func:`read_checkpoint` does. The vision tower's and the MTP layer's tensors, the
    latter numbered after the decoder's layers, are not read."""
    tensors = read_checkpoint(
        model,
        path,
        prefix=_PREFIX,
        skipped=("model.visual.", f"{_PREFIX}layers.{model.config.num_hidden_layers}."),
        outside=(f"{_PREFIX}embed_tokens.weight", f"{_PREFIX}norm.weight", "lm_head.weight"),
        load_layer=lambda i, t: load_layer(model.layers[i], t),
    )
    load_outside(model, tensors)


def load_outside(model: Glm5NextForCausalLM, t: dict[str, torch.Tensor]) -> None:
    """Fill the embedding, the final norm and the LM head from their tensors."""
    model.embed = t.pop(f"{_PREFIX}embed_tokens.weight")
    model.norm = t.pop(f"{_PREFIX}norm.weight")
    model.lm_head = t.pop("lm_head.weight")


def load_layer(layer: DecoderLayer, t: dict[str, torch.Tensor]) -> None:
    """Fill one layer from its tensors, named relative to ``layers.<i>.``."""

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
    layer.hc_attn, layer.hc_ffn = (
        tuple(t.pop(f"hc_{block}_{part}").float() for part in ("fn", "scale", "base"))
        for block in ("attn", "ffn")
    )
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
        experts = sorted({int(n.split(".")[2]) for n in t if n.startswith("mlp.experts.")})
        w13 = [fp8(f"mlp.experts.{e}.gate_proj", f"mlp.experts.{e}.up_proj") for e in experts]
        w2 = [fp8(f"mlp.experts.{e}.down_proj") for e in experts]
        mlp.w13 = torch.stack([w.weight for w in w13])
        mlp.w13_scale = torch.stack([w.scale for w in w13])
        mlp.w2 = torch.stack([w.weight for w in w2])
        mlp.w2_scale = torch.stack([w.scale for w in w2])
        if experts != list(range(mlp.gate.shape[0])):
            raise ValueError(
                f"layer {layer.layer_id}: experts {experts[:8]} do not match the router's "
                f"{mlp.gate.shape[0]}"
            )
        swiglu(mlp.shared, "mlp.shared_experts.")
    else:
        swiglu(mlp, "mlp.")
    if t:
        raise ValueError(f"layer {layer.layer_id}: unused tensors {sorted(t)[:8]}")
