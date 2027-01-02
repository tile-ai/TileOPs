"""Qwen3.6-35B-A3B text decoder hyperparameters, read from a Hugging Face ``config.json``."""

from __future__ import annotations

import dataclasses

from tileops.models._components.hybrid_decoder import (
    check_hybrid_config,
    hybrid_fields,
    hybrid_refusals,
)
from tileops.models._hf_config import refuse, text_config

__all__ = ["Qwen3_5MoEConfig"]


@dataclasses.dataclass(frozen=True)
class Qwen3_5MoEConfig:
    """The Qwen3.6-35B-A3B text decoder, read from a Hugging Face ``qwen3_5_moe`` config.

    Field names are the Hugging Face ``qwen3_5_moe_text`` keys. The token mixers are
    Qwen3.8-27B's: ``layer_types[i]`` is ``"linear_attention"`` (Gated DeltaNet) or
    ``"full_attention"`` (gated GQA with interleaved MRoPE on the first ``rotary_dim`` values
    of each q and k head). Every layer's MLP is a sparse MoE block: a softmax router picks
    ``num_experts_per_tok`` of ``num_experts`` SwiGLU experts and renormalizes their weights,
    and a SwiGLU shared expert is added, scaled by ``sigmoid`` of a per-token gate.
    """

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    rotary_dim: int
    mrope_section: tuple[int, ...]
    eos_token_id: int

    def __post_init__(self) -> None:
        check_hybrid_config(self)
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError(
                f"num_experts_per_tok {self.num_experts_per_tok} is not within the "
                f"{self.num_experts} experts"
            )

    @classmethod
    def from_hf(cls, config: dict) -> Qwen3_5MoEConfig:
        """Read a ``qwen3_5_moe`` config (its ``text_config``) or a bare ``qwen3_5_moe_text`` one.

        Args:
            config: The Hugging Face ``config.json`` contents.

        Returns:
            The model config.

        Raises:
            ValueError: The config has another model type or a setting this model does not compute:
                those ``hybrid_refusals`` names, dense-MLP layers, and quantized weights.
        """
        quant = config.get("quantization_config")
        config = text_config(config, "qwen3_5_moe")
        refuse(
            {
                **hybrid_refusals(config),
                "quantization_config": quant is not None,
                "mlp_only_layers": bool(config.get("mlp_only_layers")),
            }
        )
        return cls(
            **hybrid_fields(config),
            num_experts=config["num_experts"],
            num_experts_per_tok=config["num_experts_per_tok"],
            moe_intermediate_size=config["moe_intermediate_size"],
            shared_expert_intermediate_size=config["shared_expert_intermediate_size"],
        )
