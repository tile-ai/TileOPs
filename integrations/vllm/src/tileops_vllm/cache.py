"""vLLM cache declarations for the TileOPs Qwen3.8-27B decoder."""

import torch
from torch import nn
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.qwen3_5.nvidia.model import Qwen3_5ForConditionalGeneration as NativeQwen
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from tileops.models._components.hybrid_decoder import FULL_ATTENTION, LINEAR_ATTENTION

__all__ = ["GDNCache", "build_cache_layers"]


class GDNCache(nn.Module, MambaBase):
    """Expose Qwen's state spec without constructing its projections or convolution."""

    def __init__(self, config: VllmConfig, prefix: str):
        super().__init__()
        self.prefix = prefix
        self._shapes = NativeQwen.get_mamba_state_shape_from_config(config)
        self._dtypes = NativeQwen.get_mamba_state_dtype_from_config(config)
        if self._dtypes != (torch.bfloat16, torch.float32):
            raise ValueError(
                "Expected BF16 convolution and FP32 GDN state, set mamba_ssm_cache_dtype=float32"
            )

    @property
    def mamba_type(self):
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_shape(self):
        return self._shapes

    def get_state_dtype(self):
        return self._dtypes


def build_cache_layers(config: VllmConfig) -> dict[str, Attention | GDNCache]:
    """Return references in decoder order. Read layer.kv_cache only after binding."""
    if config is not get_current_vllm_config():
        raise ValueError("Attention must register with the active vLLM config")
    mc, pc, cc = config.model_config, config.parallel_config, config.cache_config
    text = mc.hf_text_config
    if (pc.tensor_parallel_size, pc.pipeline_parallel_size) != (1, 1):
        raise ValueError("tileops-vllm requires TP1/PP1")
    if mc.quantization or config.speculative_config or cc.use_replayssm:
        raise ValueError("Quantization, speculation and ReplaySSM are unsupported")
    if cc.enable_prefix_caching:
        raise ValueError("Disable prefix caching: the decoder does not export GDN checkpoints")
    if not is_conv_state_dim_first():
        raise ValueError("Set VLLM_SSM_CONV_STATE_LAYOUT=DS for contiguous convolution history")
    if cc.kv_cache_memory_bytes is None:
        raise ValueError("Specify kv_cache_memory_bytes: profiling runs without GDN state")
    if cc.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("Only BF16 KV cache is supported")

    prefix = "language_model.model.layers"
    suffixes = {FULL_ATTENTION: "self_attn.attn", LINEAR_ATTENTION: "linear_attn"}
    context = config.compilation_config.static_forward_context
    names = []
    for i, kind in enumerate(text.layer_types):
        name = f"{prefix}.{i}.{suffixes[kind]}"
        if name in context:
            raise ValueError(f"Duplicate layer name: {name}")
        names.append(name)

    layers: dict[str, Attention | GDNCache] = {}
    try:
        for name, kind in zip(names, text.layer_types, strict=True):
            if kind == LINEAR_ATTENTION:
                layers[name] = context[name] = GDNCache(config, name)
            else:
                # Attention registers itself. Only its cache and metadata are used.
                layers[name] = Attention(
                    num_heads=text.num_attention_heads,
                    head_size=text.head_dim,
                    scale=text.head_dim**-0.5,
                    num_kv_heads=text.num_key_value_heads,
                    cache_config=cc,
                    prefix=name,
                )
                if layers[name].get_attn_backend().get_name() != "FLASH_ATTN":
                    raise ValueError("Select FLASH_ATTN for the interleaved KV layout")
    except Exception:
        for name in names:
            context.pop(name, None)
        raise
    return layers
