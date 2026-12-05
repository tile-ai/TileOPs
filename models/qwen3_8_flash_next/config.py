"""Qwen3.8-Flash-Next text component dimensions."""

from dataclasses import dataclass

__all__ = ["Qwen3_8FlashNextConfig"]


@dataclass(frozen=True)
class Qwen3_8FlashNextConfig:
    """Dimensions of the text components, defaulting to the published Flash-Next model.

    Field names are the Hugging Face ``qwen4_exp_text`` keys; ``output_gate_type`` is the
    Gated DeltaNet output norm's gate activation.
    """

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
    output_gate_type: str = "sigmoid"

    def __post_init__(self) -> None:
        # The loader folds 1 / hc_count into the gated residual's weights; for a power of two
        # that leaves every product as HF's division of it, unless a value leaves the normal
        # range of its dtype.
        if self.hc_count <= 0 or self.hc_count & (self.hc_count - 1):
            raise ValueError(f"hc_count must be a positive power of two, got {self.hc_count}")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        if self.indexer_budget % self.indexer_compress_ratio:
            raise ValueError("indexer_budget must be a multiple of indexer_compress_ratio")
        # The indexer rotates its own heads with the same table.
        if self.rotary_dim % 2 or not 0 < self.rotary_dim <= min(
            self.head_dim, self.indexer_head_dim
        ):
            raise ValueError(
                f"rotary_dim {self.rotary_dim} must be even and within head_dim and"
                " indexer_head_dim"
            )
        if self.output_gate_type not in ("sigmoid", "silu"):
            raise ValueError(f"unsupported output_gate_type {self.output_gate_type!r}")
