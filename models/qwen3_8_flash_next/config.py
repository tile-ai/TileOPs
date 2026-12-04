"""Qwen3.8-Flash-Next text component dimensions."""

from dataclasses import dataclass

__all__ = ["Qwen3_8FlashNextConfig"]


@dataclass(frozen=True)
class Qwen3_8FlashNextConfig:
    """Dimensions of the text components, defaulting to the published Flash-Next model."""

    hidden_size: int = 2560
    hc_count: int = 4
    hc_lowrank: int = 320
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048
    rms_norm_eps: float = 1e-6
    ple_embed_dim: int = 2560
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    eos_token_id: int = 248044
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
