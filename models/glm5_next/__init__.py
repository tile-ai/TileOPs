"""The GLM-5.3-Flash text decoder composed from TileOPs ops.

GLM-5.3-Flash ships as Hugging Face ``model_type`` ``glm5_next``.
"""

from models.glm5_next.config import Glm5NextConfig
from models.glm5_next.model import Glm5NextForCausalLM

__all__ = ["Glm5NextConfig", "Glm5NextForCausalLM"]
