"""Serve the TileOPs Qwen3.8-27B text decoder on vLLM's cache allocation."""

import json
from collections.abc import Iterable

import torch
from torch import nn
from transformers.utils import cached_file
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE
from vllm.models.qwen3_5.nvidia.model import Qwen3_5ForConditionalGeneration as NativeQwen

from tileops.models._components.hybrid_decoder import FULL_ATTENTION, LINEAR_ATTENTION
from tileops.models.qwen3_8 import Qwen3_8Config, Qwen3_8ForCausalLM
from tileops_vllm.batch import hybrid_step, make_kv_writer
from tileops_vllm.cache import build_cache_layers

__all__ = ["TileOpsQwen3_8ForCausalLM"]


class TileOpsQwen3_8ForCausalLM(nn.Module, IsHybrid, SupportsMRoPE):
    """A text-only hybrid model. vLLM owns the cache, scheduler and sampling."""

    get_mamba_state_shape_from_config = NativeQwen.get_mamba_state_shape_from_config
    get_mamba_state_dtype_from_config = NativeQwen.get_mamba_state_dtype_from_config
    get_mamba_state_copy_func = NativeQwen.get_mamba_state_copy_func

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        mc = vllm_config.model_config
        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise ValueError("tileops-vllm requires max_num_seqs=1")
        if not mc.enforce_eager:
            cc = vllm_config.compilation_config
            if (
                cc.mode != CompilationMode.NONE
                or cc.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            ):
                raise ValueError("Use enforce_eager=True or mode=0 with FULL_DECODE_ONLY")
        if mc.dtype != torch.bfloat16 or vllm_config.lora_config or mc.enable_prompt_embeds:
            raise ValueError("tileops-vllm requires BF16 text tokens without LoRA")
        if callable(mc.hf_overrides) or set(mc.hf_overrides) - {"architectures", "head_dtype"}:
            raise ValueError("Only architectures and head_dtype may be set in hf_overrides")
        self._head_dtype = mc.head_dtype
        if self._head_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("tileops-vllm requires BF16 or FP32 head_dtype")
        # The original text config retains M-RoPE fields normalized by transformers.
        with open(cached_file(mc.model, "config.json", revision=mc.revision)) as f:
            config = Qwen3_8Config.from_hf(json.load(f))
        text = mc.hf_text_config
        block = (LINEAR_ATTENTION,) * 3 + (FULL_ATTENTION,)
        if (config.hidden_size, config.intermediate_size) != (
            5120,
            17408,
        ) or config.layer_types != block * 16:
            raise ValueError("Expected the dense Qwen3.8-27B text decoder")
        if tuple(text.layer_types) != config.layer_types or any(
            getattr(text, field) != getattr(config, field)
            for field in (
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            )
        ):
            raise ValueError("The runtime cache dimensions must match the checkpoint")
        self._model = Qwen3_8ForCausalLM(
            config, device="cuda", max_seq_len=mc.max_model_len, cuda_graph=False
        )
        self._model._ops.kv_write = make_kv_writer(self._model._cos_sin.device)
        self._cache_layers = build_cache_layers(vllm_config)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        self._model.load_weights(weights)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("tileops-vllm serves text only")
        return torch.arange(len(input_tokens), device="cpu").expand(3, -1), 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._model._ops.embedding(input_ids, self._model._embed)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise ValueError("tileops-vllm serves input IDs only")
        ctx = get_forward_context()
        batch = None
        if ctx.attn_metadata:
            batch = hybrid_step(ctx, positions, self._cache_layers, self._model._cos_sin)
        if batch is None:
            # Sampler and FlashInfer warmup have no request or writable slots.
            return self._model._embed.new_zeros((input_ids.numel(), self._model.config.hidden_size))
        step, states = batch
        return self._model._hidden_states(input_ids.long(), step, states)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ops = self._model._ops
        project = ops.gemm_f32 if self._head_dtype == torch.float32 else ops.gemm
        return project(hidden_states, self._model._lm_head)
