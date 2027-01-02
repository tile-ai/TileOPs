"""Qwen3.8-27B text decoder hyperparameters, read from a Hugging Face ``config.json``."""

from __future__ import annotations

import dataclasses

from tileops.models._components.hybrid_decoder import (
    check_hybrid_config,
    hybrid_fields,
    hybrid_refusals,
)
from tileops.models._hf_config import refuse, text_config

__all__ = ["Qwen3_8Config"]


@dataclasses.dataclass(frozen=True)
class Qwen3_8Config:
    """The Qwen3.8-27B text decoder, read from a Hugging Face ``qwen3_5`` config.

    Field names are the Hugging Face ``qwen3_5_text`` keys. ``layer_types[i]`` is
    ``"linear_attention"`` (Gated DeltaNet) or ``"full_attention"`` (gated GQA). The full
    attention rotates the first ``rotary_dim`` values of each q and k head with interleaved
    MRoPE over ``mrope_section`` frequencies.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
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
    rms_norm_eps: float
    rope_theta: float
    rotary_dim: int
    mrope_section: tuple[int, ...]
    eos_token_id: int

    def __post_init__(self) -> None:
        check_hybrid_config(self)

    @classmethod
    def from_hf(cls, config: dict) -> Qwen3_8Config:
        """Read a ``qwen3_5`` config (its ``text_config``) or a bare ``qwen3_5_text`` one.

        Args:
            config: The Hugging Face ``config.json`` contents.

        Returns:
            The model config.

        Raises:
            ValueError: The config has another model type or a setting this model does not compute:
                those ``hybrid_refusals`` names, an output gate other than SiLU, and quantized
                weights.
        """
        quant = config.get("quantization_config")
        config = text_config(config, "qwen3_5")
        refuse(
            {
                **hybrid_refusals(config),
                "quantization_config": quant is not None,
                "output_gate_type": config.get("output_gate_type", "swish") != "swish",
            }
        )
        return cls(**hybrid_fields(config), intermediate_size=config["intermediate_size"])
