"""Qwen3.8-Flash-Next text decoder configuration and component dimensions."""

from __future__ import annotations

from dataclasses import dataclass, fields

from tileops.models._hf_config import refuse, text_config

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
    eos_token_id: int | tuple[int, ...] = 248044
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
    vocab_size: int = 248320
    num_hidden_layers: int = 48
    layer_types: tuple[str, ...] = (("linear_attention",) * 3 + ("full_attention",)) * 12
    ple_layer_ids: tuple[int, ...] = (2,)
    rope_theta: float = 10000000
    mrope_section: tuple[int, ...] = (11, 11, 10)

    def __post_init__(self) -> None:
        if not isinstance(self.eos_token_id, int) and not self.eos_token_id:
            raise ValueError("eos_token_id must contain at least one token for PLE")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must name every decoder layer")
        if set(self.layer_types) - {"linear_attention", "full_attention", "indexed_attention"}:
            raise ValueError("unsupported layer_types")
        if len(set(self.ple_layer_ids)) != len(self.ple_layer_ids) or any(
            not 1 <= i <= self.num_hidden_layers for i in self.ple_layer_ids
        ):
            raise ValueError("ple_layer_ids must be unique one-based decoder layer indices")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be within num_experts")
        if any(self.layer_types[i - 1] != "linear_attention" for i in self.ple_layer_ids):
            raise ValueError("PLE is only supported on linear_attention layers")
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

    @property
    def ple_eos_token_id(self) -> int:
        """HF uses only the first EOS for PLE history; generation retains all EOS IDs."""
        eos = self.eos_token_id
        return eos if isinstance(eos, int) else eos[0]

    @classmethod
    def from_hf(cls, config: dict) -> Qwen3_8FlashNextConfig:
        """Read the text part of a Hugging Face ``qwen4_exp`` config.

        Args:
            config: The Hugging Face ``config.json`` contents.

        Returns:
            The model config.

        Raises:
            ValueError: The config has another model type or a setting this model does not compute.
        """
        c = text_config(config, "qwen4_exp")
        rope = c["rope_parameters"]
        refuse(
            {
                "attention_bias": c.get("attention_bias", False) is not False,
                "hidden_act": c.get("hidden_act", "silu") != "silu",
                "output_gate_type": (c.get("output_gate_type") or c.get("hidden_act", "silu"))
                != "sigmoid",
                "indexer_kv_heads": c.get("indexer_kv_heads", 1) != 1,
                "norm_topk_prob": c.get("norm_topk_prob", True) is not True,
                "tie_word_embeddings": c.get("tie_word_embeddings", False) is not False,
                "dtype": c.get("dtype", "bfloat16") != "bfloat16",
                "mamba_ssm_dtype": c.get("mamba_ssm_dtype", "float32") != "float32",
                "rope_type": rope.get("rope_type", "default") != "default",
                "mrope_interleaved": rope.get("mrope_interleaved", False) is not True,
                "quantization_config": config.get("quantization_config") is not None,
            }
        )
        args = {f.name: c[f.name] for f in fields(cls) if f.name in c}
        if isinstance(args.get("eos_token_id"), list):
            args["eos_token_id"] = tuple(args["eos_token_id"])
        args.update(
            layer_types=tuple(c["layer_types"]),
            ple_layer_ids=tuple(c["ple_layer_ids"]),
            rope_theta=rope["rope_theta"],
            mrope_section=tuple(rope["mrope_section"]),
            rotary_dim=int(c["head_dim"] * rope["partial_rotary_factor"]),
        )
        cfg = cls(**args)
        if 2 * sum(cfg.mrope_section) != cfg.rotary_dim:
            raise ValueError("mrope_section must cover rotary_dim")
        if cfg.linear_key_head_dim != cfg.linear_value_head_dim:
            raise ValueError("GDN key and value head dimensions must be equal")
        return cfg
