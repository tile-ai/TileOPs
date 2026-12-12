"""The Qwen3.6-35B-A3B text decoder composed from TileOPs ops.

Qwen3.6-35B-A3B ships as Hugging Face ``model_type`` ``qwen3_5_moe``. Qwen3.5-35B-A3B has the
same config values and the same text decoder tensor names, so its checkpoint loads as well.
"""

from models.qwen3_5_moe.config import Qwen3_5MoeConfig
from models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM

__all__ = ["Qwen3_5MoeConfig", "Qwen3_5MoeForCausalLM"]
