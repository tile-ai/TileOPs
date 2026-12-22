"""Qwen3.8-Flash-Next text model and components composed from public TileOPs ops."""

from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.models.qwen3_8_flash_next.model import Qwen3_8FlashNextForCausalLM

__all__ = ["Qwen3_8FlashNextConfig", "Qwen3_8FlashNextForCausalLM"]
