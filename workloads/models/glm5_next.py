"""Hugging Face transformers' ``glm5_next`` model, the reference for
``tileops.models.glm5_next``: its text model, its vision encoder, and the two together.

The model runs on its pure-torch paths only (``torch_paths``): ``modeling_glm5_next`` imports
fla and causal_conv1d kernels when those packages are installed. The checkpoint's FP8 projections
run as transformers runs them on SM90 through DeepGEMM (``fp8_fake_quant``). Needs
``transformers`` and ``safetensors``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import weakref
from collections import Counter
from pathlib import Path

import torch

from workloads.models.checkpoint import dequant_blocks, random_weights, read_tensors
from workloads.models.torch_paths import torch_paths as shared_torch_paths

__all__ = [
    "GLM5_3_FLASH_CONFIG",
    "GLM5_3_FLASH_VISION_CONFIG",
    "ReferenceDraft",
    "ReferenceRequest",
    "mtp_reference_model",
    "multimodal_reference_model",
    "random_checkpoint",
    "random_vision_checkpoint",
    "reference_model",
    "torch_paths",
    "vision_reference_model",
]

_LAYERS = 45
_DSA_LAYERS = tuple(range(3, _LAYERS, 4))

# GLM-5.3-Flash's published ``config.json``, its vision part (``GLM5_3_FLASH_VISION_CONFIG``) and
# the quantization config's list of unquantized modules left out: the checkpoint's
# ``weight_scale_inv`` tensors name the quantized ones.
GLM5_3_FLASH_CONFIG = {
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "tie_word_embeddings": False,
    "image_token_id": 154854,
    "video_token_id": 154855,
    "image_start_token_id": 154830,
    "image_end_token_id": 154831,
    "video_start_token_id": 154832,
    "video_end_token_id": 154833,
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    },
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "eos_token_id": [154820, 154827, 154829],
        "first_k_dense_replace": 3,
        "hc_eps": 1e-06,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "head_dim": 0,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "index_head_dim": 128,
        "index_kpool": 4,
        "index_kpool_always_select_tail": True,
        "index_kpool_compress": True,
        "index_n_heads": 32,
        "index_share_for_mtp_iteration": True,
        "index_topk": 2048,
        "indexer_rope_interleave": True,
        "indexer_types": ["full"] * _LAYERS,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "kv_lora_rank": 512,
        "layer_types": [
            "deepseek_sparse_attention" if i in _DSA_LAYERS else "linear_attention"
            for i in range(_LAYERS)
        ],
        "linear_attn_config": {
            "num_heads": 64,
            "gate_lower_bound": -5.0,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "kda_layers": [i for i in range(_LAYERS) if i not in _DSA_LAYERS],
            "full_attn_layers": list(_DSA_LAYERS),
        },
        "max_position_embeddings": 1048576,
        "mhc": True,
        "mla_use_nope": True,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * (_LAYERS - 3),
        "model_type": "glm5_next_text",
        "moe_intermediate_size": 2048,
        "moe_router_dtype": "float32",
        "n_group": 1,
        "n_routed_experts": 288,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts_per_tok": 8,
        "num_hidden_layers": _LAYERS,
        "num_key_value_heads": 64,
        "num_nextn_predict_layers": 1,
        "output_router_logits": False,
        "pad_token_id": 154820,
        "q_lora_rank": 1536,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 256,
        "qk_rope_head_dim": 0,
        "rms_norm_eps": 1e-05,
        "routed_scaling_factor": 2.5,
        "router_aux_loss_coef": 0.001,
        "scoring_func": "sigmoid",
        "swiglu_limit": 10.0,
        "tie_word_embeddings": False,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "use_cache": True,
        "v_head_dim": 256,
        "vocab_size": 154880,
    },
}

# The published config's ``vision_config``.
GLM5_3_FLASH_VISION_CONFIG = {
    "attention_bias": True,
    "attention_dropout": 0.0,
    "depth": 24,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "image_size": 448,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4096,
    "model_type": "glm5_next_vision",
    "num_heads": 16,
    "out_hidden_size": 4096,
    "patch_size": 14,
    "projection_intermediate_size": 10240,
    "rms_norm_eps": 1e-05,
    "spatial_merge_size": 2,
    "swiglu_limit": 10.0,
    "temporal_patch_size": 2,
}

_PREFIX = "model.language_model."
_VISION = "model.visual."


def random_checkpoint(config: dict, seed: int, *, mtp: bool = False) -> dict[str, torch.Tensor]:
    """Random tensors under the names, shapes and dtypes of a GLM-5.3-Flash checkpoint.

    The projections the published checkpoint quantizes hold ``float8_e4m3fn`` codes and
    float32 128 x 128 block scales (``weight_scale_inv``); the others are bfloat16, and
    ``A_log``, ``dt_bias``, the mHC ``base`` and ``scale`` and the router bias float32.
    Projections are scaled by ``fan_in ** -0.5`` so activations stay of unit size; norm
    weights are ``1 + N(0, 0.1)``. One ``model.visual.`` tensor stands in for the vision
    tower, and one ``layers.<num_hidden_layers>.`` tensor for the MTP layer unless ``mtp``
    asks for the whole of it: a sparse-attention, routed-experts layer without mHC, plus its
    ``enorm``, ``hnorm``, ``eh_proj`` and ``shared_head.norm``, drawn after the decoder's.
    """
    from workloads.quantization.quantize import fp8_quant_per_block

    c = config["text_config"]
    lin = c["linear_attn_config"]
    g = torch.Generator().manual_seed(seed)
    hidden, hc = c["hidden_size"], c["hc_mult"]
    kda_dim = lin["num_heads"] * lin["head_dim"]
    heads, index_heads = c["num_attention_heads"], c["index_n_heads"]

    randn, linear = random_weights(g)

    def norm(dim: int) -> torch.Tensor:
        return randn(dim, std=0.1, mean=1.0)

    t = {
        f"{_PREFIX}embed_tokens.weight": randn(c["vocab_size"], hidden),
        f"{_PREFIX}norm.weight": norm(hidden),
        "lm_head.weight": linear(c["vocab_size"], hidden),
        "model.visual.patch_embed.proj.weight": randn(1),
    }
    mtp_prefix = f"{_PREFIX}layers.{c['num_hidden_layers']}."
    if not mtp:
        t[mtp_prefix + "eh_proj.weight"] = randn(1)

    def fp8(name: str, out_features: int, in_features: int) -> None:
        codes, scale = fp8_quant_per_block(linear(out_features, in_features))
        t[name + ".weight"], t[name + ".weight_scale_inv"] = codes, scale

    def layer(p: str, kind: str, mlp: str, mhc: bool = True) -> None:
        if mhc:
            for block in ("attn", "ffn"):
                t[f"{p}hc_{block}_fn"] = linear((2 + hc) * hc, hc * hidden)
                t[f"{p}hc_{block}_base"] = randn((2 + hc) * hc, std=0.5, dtype=torch.float32)
                t[f"{p}hc_{block}_scale"] = randn(3, std=0.1, mean=1.0, dtype=torch.float32)
        t[p + "input_layernorm.weight"] = norm(hidden)
        t[p + "post_attention_layernorm.weight"] = norm(hidden)
        a = p + "self_attn."
        if kind == "linear_attention":
            head_dim, width = lin["head_dim"], lin["short_conv_kernel_size"]
            for x in "qkv":
                t[f"{a}{x}_proj.weight"] = linear(kda_dim, hidden)
                t[f"{a}{x}_conv1d.weight"] = randn(kda_dim, 1, width, std=width**-0.5)
            t[a + "f_a_proj.weight"] = linear(head_dim, hidden)
            t[a + "f_b_proj.weight"] = linear(kda_dim, head_dim)
            t[a + "dt_bias"] = randn(kda_dim, std=0.5, dtype=torch.float32)
            t[a + "A_log"] = torch.rand(lin["num_heads"], generator=g) * 4 - 3
            t[a + "b_proj.weight"] = linear(lin["num_heads"], hidden)
            t[a + "g_a_proj.weight"] = linear(head_dim, hidden)
            t[a + "g_b_proj.weight"] = linear(kda_dim, head_dim)
            t[a + "o_norm.weight"] = norm(head_dim)
            t[a + "o_proj.weight"] = linear(hidden, kda_dim)
        else:
            q_rank, kv_rank = c["q_lora_rank"], c["kv_lora_rank"]
            nope, v_dim, index_dim = c["qk_nope_head_dim"], c["v_head_dim"], c["index_head_dim"]
            fp8(a + "q_a_proj", q_rank, hidden)
            t[a + "q_a_layernorm.weight"] = norm(q_rank)
            fp8(a + "q_b_proj", heads * nope, q_rank)
            fp8(a + "kv_a_proj_with_mqa", kv_rank, hidden)
            t[a + "kv_a_layernorm.weight"] = norm(kv_rank)
            t[a + "kv_b_proj.weight"] = linear(heads * (nope + v_dim), kv_rank)
            fp8(a + "o_proj", hidden, heads * v_dim)
            x = a + "indexer."
            t[x + "wq_b.weight"] = linear(index_heads * index_dim, q_rank)
            t[x + "wk.weight"] = linear(index_dim, hidden)
            t[x + "k_norm.weight"] = norm(index_dim)
            t[x + "k_norm.bias"] = randn(index_dim, std=0.1)
            t[x + "weights_proj.weight"] = linear(index_heads, hidden)
            t[x + "index_kpool_compress_ape"] = randn(c["index_kpool"], index_dim, std=0.5)
            t[x + "index_kpool_compress_gate"] = linear(index_dim, hidden)
        m = p + "mlp."
        if mlp == "dense":
            fp8(m + "gate_proj", c["intermediate_size"], hidden)
            fp8(m + "up_proj", c["intermediate_size"], hidden)
            fp8(m + "down_proj", hidden, c["intermediate_size"])
        else:
            inter = c["moe_intermediate_size"]
            t[m + "gate.weight"] = linear(c["n_routed_experts"], hidden)
            t[m + "gate.e_score_correction_bias"] = randn(
                c["n_routed_experts"], std=0.1, dtype=torch.float32
            )
            for e in range(c["n_routed_experts"]):
                fp8(f"{m}experts.{e}.gate_proj", inter, hidden)
                fp8(f"{m}experts.{e}.up_proj", inter, hidden)
                fp8(f"{m}experts.{e}.down_proj", hidden, inter)
            shared = inter * c["n_shared_experts"]
            fp8(m + "shared_experts.gate_proj", shared, hidden)
            fp8(m + "shared_experts.up_proj", shared, hidden)
            fp8(m + "shared_experts.down_proj", hidden, shared)

    for i, kind in enumerate(c["layer_types"]):
        layer(f"{_PREFIX}layers.{i}.", kind, c["mlp_layer_types"][i])
    if mtp:
        t[mtp_prefix + "enorm.weight"] = norm(hidden)
        t[mtp_prefix + "hnorm.weight"] = norm(hidden)
        t[mtp_prefix + "eh_proj.weight"] = linear(hidden, 2 * hidden)
        t[mtp_prefix + "shared_head.norm.weight"] = norm(hidden)
        layer(mtp_prefix, "deepseek_sparse_attention", "sparse", mhc=False)
    return t


def random_vision_checkpoint(config: dict, seed: int) -> dict[str, torch.Tensor]:
    """Random bfloat16 tensors under the names and shapes of a GLM-5.3-Flash checkpoint's vision
    encoder, for the ``vision_config`` ``config``. Weights are scaled by ``fan_in ** -0.5``,
    biases are ``N(0, 0.1)`` and norm weights ``1 + N(0, 0.1)``."""
    g = torch.Generator().manual_seed(seed)
    dim, inter = config["hidden_size"], config["intermediate_size"]
    out, proj_inter = config["out_hidden_size"], config["projection_intermediate_size"]
    merge = config["spatial_merge_size"]
    patch = (config["in_channels"], config["temporal_patch_size"], *[config["patch_size"]] * 2)
    head_dim = dim // config["num_heads"]

    randn, weight = random_weights(g)
    t = {}

    def linear(name: str, out_features: int, *in_shape: int, bias: bool = True) -> None:
        t[f"{_VISION}{name}.weight"] = weight(out_features, *in_shape)
        if bias:
            t[f"{_VISION}{name}.bias"] = randn(out_features, std=0.1)

    def norm(name: str, size: int) -> None:
        t[f"{_VISION}{name}.weight"] = randn(size, std=0.1, mean=1.0)

    linear("patch_embed.proj", dim, *patch)
    for i in range(config["depth"]):
        p = f"blocks.{i}."
        norm(p + "norm1", dim)
        norm(p + "norm2", dim)
        linear(p + "attn.qkv", 3 * dim, dim)
        norm(p + "attn.q_norm", head_dim)
        norm(p + "attn.k_norm", head_dim)
        linear(p + "attn.proj", dim, dim)
        linear(p + "mlp.gate_proj", inter, dim)
        linear(p + "mlp.up_proj", inter, dim)
        linear(p + "mlp.down_proj", dim, inter)
    norm("post_layernorm", dim)
    linear("downsample", out, dim, merge, merge)
    linear("merger.proj", out, out, bias=False)
    norm("merger.post_projection_norm", out)
    t[f"{_VISION}merger.post_projection_norm.bias"] = randn(out, std=0.1)
    linear("merger.gate_proj", proj_inter, out, bias=False)
    linear("merger.up_proj", proj_inter, out, bias=False)
    linear("merger.down_proj", out, proj_inter, bias=False)
    return t


def fp8_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """``x`` quantized per row and 128 columns as DeepGEMM's ``per_token_cast_to_fp8`` does
    with float32 scales, and dequantized, in ``x``'s dtype."""
    groups = x.unflatten(-1, (-1, 128))
    # The largest finite float8_e4m3fn magnitude.
    scale = groups.abs().float().amax(dim=-1, keepdim=True).clamp(min=1e-4) / 448.0
    codes = (groups * (1.0 / scale)).to(torch.float8_e4m3fn)
    return (codes.float() * scale).to(x.dtype).flatten(-2)


def torch_paths() -> contextlib.AbstractContextManager[Counter]:
    """Run ``modeling_glm5_next``'s KDA, conv1d and attention functions as pure torch within
    the block; yield a counter of the calls each takes, by function name."""
    from transformers.models.glm5_next import modeling_glm5_next as m

    return shared_torch_paths(
        m,
        (
            "chunk_kimi_delta_attention",
            "recurrent_kimi_delta_attention",
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "eager_attention_forward",
        ),
    )


def _read(path: Path, device: torch.device | str) -> dict[str, torch.Tensor]:
    """The text decoder's tensors of the checkpoint at ``path``, named relative to
    ``model.language_model.``; ``lm_head.weight`` keeps its name."""
    config = json.loads((path / "config.json").read_text())["text_config"]
    # The vision tower and the MTP layer, which the text model does not read.
    mtp = f"{_PREFIX}layers.{config['num_hidden_layers']}."
    tensors = read_tensors(path, device, (_VISION, mtp))
    return {name.removeprefix(_PREFIX): t for name, t in tensors.items()}


def _state(tensors: dict[str, torch.Tensor], config, dtype: torch.dtype) -> dict:
    """``Glm5NextTextModel``'s state dict and the LM head's weight from the checkpoint's
    tensors: conv1d weights concatenated, experts stacked. FP8 weights are dequantized to
    float32 and stay so, as a block-scaled FP8 GEMM computes with them, and so do the
    parameters the model computes with in float32; the others take ``dtype``. Also returns
    the FP8 projections' names, as stored and as the model's modules."""
    # Checkpoint names to the names of ``Glm5NextTextModel``'s parameters, as transformers'
    # ``conversion_mapping`` renames them for ``glm5_next``.
    renames = (
        ("self_attn.f_a_proj.", "self_attn.forget_gate.f_a_proj."),
        ("self_attn.f_b_proj.", "self_attn.forget_gate.f_b_proj."),
        ("self_attn.dt_bias", "self_attn.forget_gate.dt_bias"),
        ("self_attn.A_log", "self_attn.forget_gate.A_log"),
        ("hc_attn_fn", "attn_hc.fn"),
        ("hc_attn_base", "attn_hc.base"),
        ("hc_attn_scale", "attn_hc.scale"),
        ("hc_ffn_fn", "ffn_hc.fn"),
        ("hc_ffn_base", "ffn_hc.base"),
        ("hc_ffn_scale", "ffn_hc.scale"),
    )
    float32 = ("A_log", "dt_bias", "hc.base", "hc.scale", "e_score_correction_bias", "gate.weight")
    fp8 = {n.removesuffix(".weight_scale_inv") for n in tensors if n.endswith("weight_scale_inv")}
    weights = {}
    for name, x in tensors.items():
        if name.endswith("weight_scale_inv"):
            continue
        base = name.removesuffix(".weight")
        weights[name] = dequant_blocks(x, tensors[base + ".weight_scale_inv"]) if base in fp8 else x
    state, renamed = {}, set()
    for i in range(config.num_hidden_layers):
        p = f"layers.{i}."
        if config.layer_types[i] == "linear_attention":
            convs = [weights.pop(f"{p}self_attn.{x}_conv1d.weight") for x in "qkv"]
            state[p + "self_attn.conv1d.weight"] = torch.cat(convs).float()
        if config.mlp_layer_types[i] == "sparse":
            e = range(config.n_routed_experts)
            gate, up, down = (
                torch.stack([weights.pop(f"{p}mlp.experts.{j}.{w}_proj.weight") for j in e])
                for w in ("gate", "up", "down")
            )
            state[p + "mlp.experts.gate_up_proj"] = torch.cat([gate, up], dim=1)
            state[p + "mlp.experts.down_proj"] = down
    for name, x in weights.items():
        quantized = name.removesuffix(".weight") in fp8
        for old, new in renames:
            name = name.replace(old, new)
        if quantized:
            renamed.add(name.removesuffix(".weight"))
        state[name] = x.float() if quantized or name.endswith(float32) else x.to(dtype)
    return state, fp8 | renamed


def _quantized_gate(apply_gate, experts, dtype: torch.dtype, gate_up: torch.Tensor):
    """The experts' gated activation of their float32 gate-up output, each rounded to
    ``dtype`` as the model rounds them, quantized as the input of their down projection."""
    gated = apply_gate(experts, gate_up.to(dtype).float()).to(dtype)
    return fp8_fake_quant(gated.float())


def _quantize_activations(model, fp8: set[str], dtype: torch.dtype) -> None:
    """Run each FP8 projection of ``model`` (named as its module) as a block-scaled FP8
    GEMM does in a model of ``dtype``: its input quantized as DeepGEMM quantizes it, the
    product in float32 with the float32 weight, the output rounded to ``dtype``; the routed
    experts' gate-up and down projections included."""
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextExperts

    def quantize_input(_module, args):
        return (fp8_fake_quant(args[0].float()), *args[1:])

    def round_output(_module, _args, out):
        return out.to(dtype)

    for name, module in model.named_modules():
        if name in fp8 or isinstance(module, Glm5NextTextExperts):
            module.register_forward_pre_hook(quantize_input)
            module.register_forward_hook(round_output)
        if isinstance(module, Glm5NextTextExperts):
            # Through a weak reference: the module holding a closure over itself would keep
            # its weights alive past the last reference to the model.
            module._apply_gate = functools.partial(
                _quantized_gate, type(module)._apply_gate, weakref.proxy(module), dtype
            )


def reference_model(
    path: str | Path,
    dtype: torch.dtype,
    device: torch.device | str,
    *,
    fp8_kda_in_proj: bool = False,
):
    """HF's ``Glm5NextTextModel`` with eager attention and its LM head, holding the text
    decoder of the GLM-5.3-Flash checkpoint at ``path`` in ``dtype`` on ``device``; its FP8
    projections run as block-scaled FP8 GEMMs do. With ``fp8_kda_in_proj``, so do the KDA
    layers' q, k, v, f_a, g_a and b projections, which the checkpoint keeps bfloat16, their
    weights quantized per 128 x 128 block first. Returns ``(model, lm_head)``."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

    path = Path(path)
    config = Glm5NextTextConfig(**json.loads((path / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Glm5NextTextModel(config)
        lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    tensors = _read(path, device)
    if fp8_kda_in_proj:
        _quantize_kda_in_proj(tensors)
    state, fp8 = _state(tensors, config, dtype)
    lm_head.load_state_dict({"weight": state.pop("lm_head.weight")}, assign=True)
    model.load_state_dict(state, strict=True, assign=True)
    _quantize_activations(model, fp8, dtype)
    return model.eval(), lm_head.eval()


def _quantize_kda_in_proj(tensors: dict[str, torch.Tensor]) -> None:
    """Replace the KDA input projections' weights in ``tensors`` by their FP8 codes and 128 x 128
    block scales, as the checkpoint stores its FP8 projections. Where each projection before
    ``b_proj`` holds whole 128-row blocks, as GLM-5.3-Flash's do, these are the blocks of
    ``Glm5NextForCausalLM(fp8_kda_in_proj=True)``'s stacked weight."""
    from workloads.quantization.quantize import fp8_quant_per_block

    projections = tuple(f"self_attn.{p}_proj.weight" for p in ("q", "k", "v", "f_a", "g_a", "b"))
    for name in [n for n in tensors if n.endswith(projections)]:
        codes, scale = fp8_quant_per_block(tensors[name])
        tensors[name], tensors[name.removesuffix("weight") + "weight_scale_inv"] = codes, scale


def vision_reference_model(path: str | Path, dtype: torch.dtype, device: torch.device | str):
    """HF's ``Glm5NextVisionModel`` with eager attention, holding the vision encoder of the
    GLM-5.3-Flash checkpoint at ``path`` in ``dtype`` on ``device``."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

    path = Path(path)
    config = Glm5NextVisionConfig(**json.loads((path / "config.json").read_text())["vision_config"])
    config._attn_implementation = "eager"
    state = read_tensors(path, device, dtype=dtype, prefix=_VISION)
    # Built on the device, not on meta: the rotary frequencies are a buffer no state dict holds.
    with torch.device(device):
        model = Glm5NextVisionModel(config).to(dtype)
    model.load_state_dict(state, strict=True)
    return model.eval()


def multimodal_reference_model(path: str | Path, dtype: torch.dtype, device: torch.device | str):
    """HF's ``Glm5NextModel``, its text model and vision encoder those of
    :func:`reference_model` and :func:`vision_reference_model`, and the LM head. Returns
    ``(model, lm_head)``."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextModel

    config = Glm5NextConfig(**json.loads((Path(path) / "config.json").read_text()))
    with torch.device("meta"):
        model = Glm5NextModel(config)
    model.language_model, lm_head = reference_model(path, dtype, device)
    model.visual = vision_reference_model(path, dtype, device)
    return model.eval(), lm_head


def mtp_reference_model(path: str | Path, dtype: torch.dtype, device: torch.device | str):
    """The MTP layer of the GLM-5.3-Flash checkpoint at ``path``, in ``dtype`` on ``device``,
    composed of HF's ``glm5_next`` modules as SGLang's and vLLM's ``DeepseekModelNextN``
    compose it (transformers has no MTP layer), with the checkpoint's embedding and LM head:
    ``layers[0]`` holds the ``enorm``, ``hnorm`` and ``eh_proj`` of the input, a sparse
    attention (``self_attn``) and routed experts (``mlp``) after their norms, without mHC, and
    ``shared_head.norm``. Its FP8 projections run as :func:`reference_model`'s do."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextAttention,
        Glm5NextTextMoE,
        Glm5NextTextRMSNorm,
    )

    path = Path(path)
    text = json.loads((path / "config.json").read_text())["text_config"]
    layer = f"{_PREFIX}layers.{text['num_hidden_layers']}."
    # The MTP layer alone, as a one-layer model's sparse attention with routed experts.
    config = Glm5NextTextConfig(
        **{
            **text,
            "num_hidden_layers": 1,
            "layer_types": ["deepseek_sparse_attention"],
            "mlp_layer_types": ["sparse"],
            "indexer_types": ["full"],
            "linear_attn_config": {
                **text["linear_attn_config"],
                "kda_layers": [],
                "full_attn_layers": [0],
            },
        }
    )
    config._attn_implementation = "eager"
    hidden, eps = config.hidden_size, config.rms_norm_eps
    with torch.device("meta"):
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(config.vocab_size, hidden)
        model.lm_head = torch.nn.Linear(hidden, config.vocab_size, bias=False)
        block = torch.nn.Module()
        for name in ("enorm", "hnorm", "input_layernorm", "post_attention_layernorm"):
            setattr(block, name, Glm5NextTextRMSNorm(hidden, eps))
        block.eh_proj = torch.nn.Linear(2 * hidden, hidden, bias=False)
        block.self_attn = Glm5NextTextAttention(config, 0)
        block.mlp = Glm5NextTextMoE(config)
        block.shared_head = torch.nn.ModuleDict({"norm": Glm5NextTextRMSNorm(hidden, eps)})
        model.layers = torch.nn.ModuleList([block])
    tensors = read_tensors(path, device, prefix=layer)
    tensors = {"layers.0." + name: t for name, t in tensors.items()}
    for name in (f"{_PREFIX}embed_tokens.weight", "lm_head.weight"):
        tensors[name.removeprefix(_PREFIX)] = read_tensors(path, device, prefix=name)[""]
    state, fp8 = _state(tensors, config, dtype)
    model.load_state_dict(state, strict=True, assign=True)
    _quantize_activations(model, fp8, dtype)
    model.config = config
    return model.eval()


class ReferenceDraft:
    """One request's drafts through an ``mtp_reference_model``, call by call, as
    ``Glm5NextForCausalLM.draft`` takes them; records the MTP layer's normalized output
    ``[1, S, hidden]`` of the last call in ``hidden``."""

    def __init__(self, model) -> None:
        self.model = model
        self.cache = None
        self.hidden: torch.Tensor | None = None

    @torch.inference_mode()
    def __call__(
        self,
        next_ids: torch.Tensor,
        hidden: torch.Tensor,
        start_pos: int,
        embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the positions from ``start_pos`` on the tokens after them, ``next_ids``
        ``[1, S]``, and the decoder's normalized hidden states at them, ``[1, S, hidden]``;
        return the float32 logits of the last, ``[1, vocab_size]``. ``embeds`` (``[1, S,
        hidden]``) replaces the tokens' embeddings, as a multimodal model's merged ones do."""
        from transformers.cache_utils import DynamicCache

        if start_pos == 0:
            self.cache = DynamicCache(config=self.model.config)
        assert start_pos == self.cache.get_seq_length()
        block = self.model.layers[0]
        device = block.eh_proj.weight.device
        if embeds is None:
            embeds = self.model.embed_tokens(next_ids.to(device))
        x = block.eh_proj(
            torch.cat([block.enorm(embeds), block.hnorm(hidden.to(embeds.dtype))], dim=-1)
        )
        from transformers.masking_utils import create_compression_mask

        h = block.input_layernorm(x)
        mask = create_compression_mask(
            config=self.model.config, inputs_embeds=h, attention_mask=None, cache=self.cache
        )
        x = x + block.self_attn(h, attention_mask=mask, cache=self.cache)[0]
        x = x + block.mlp(block.post_attention_layernorm(x))
        self.hidden = block.shared_head["norm"](x)
        return self.model.lm_head(self.hidden[:, -1]).float()


class ReferenceRequest:
    """One request through a ``reference_model`` or a ``multimodal_reference_model``, call by
    call, as ``Glm5NextForCausalLM`` takes it; records each decoder layer's output streams
    ``[1, S, hc_mult, hidden]``, each indexer's selected token indices and the normalized last
    hidden states ``[1, S, hidden]`` of the last call in ``layers``, ``selections`` and
    ``hidden``, and a multimodal model's input embeddings, merged tokens placed, in
    ``embeds``."""

    def __init__(self, reference) -> None:
        self.model, self.lm_head = reference
        self.cache = None
        self.hidden: torch.Tensor | None = None
        self.embeds: torch.Tensor | None = None
        self.layers: list[torch.Tensor] = []
        self.selections: dict[int, torch.Tensor] = {}
        text = getattr(self.model, "language_model", self.model)
        if text is not self.model:
            text.register_forward_pre_hook(
                lambda _m, _args, kwargs: setattr(self, "embeds", kwargs["inputs_embeds"]),
                with_kwargs=True,
            )
        for i, layer in enumerate(text.layers):
            layer.register_forward_hook(lambda _m, _args, out: self.layers.append(out[0]))
            indexer = getattr(layer.self_attn, "indexer", None)
            if indexer is not None:
                indexer.register_forward_hook(
                    lambda _m, _args, out, i=i: self.selections.__setitem__(i, out)
                )

    @torch.inference_mode()
    def __call__(self, input_ids: torch.Tensor, start_pos: int, **inputs) -> torch.Tensor:
        """Run ``input_ids`` ``[1, S]`` from ``start_pos``, with a multimodal model's
        ``inputs`` (pixel values and grids); return the float32 logits of its last token,
        ``[1, vocab_size]``."""
        if start_pos == 0:
            self.cache = None
        assert start_pos == (self.cache.get_seq_length() if self.cache is not None else 0)
        device = self.lm_head.weight.device
        self.layers, self.selections = [], {}
        out = self.model(
            input_ids=input_ids.to(device), past_key_values=self.cache, use_cache=True, **inputs
        )
        self.cache = out.past_key_values
        self.hidden = out.last_hidden_state
        return self.lm_head(self.hidden[:, -1]).float()
