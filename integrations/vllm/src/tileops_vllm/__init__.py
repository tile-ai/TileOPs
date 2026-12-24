"""Register the TileOPs architecture without changing native checkpoint defaults."""

from importlib.metadata import version

__all__ = ["register"]


def register() -> None:
    """Load the implementation lazily in workers that select this architecture."""
    from vllm import ModelRegistry

    if version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError("tileops-vllm requires vLLM 0.35.0")
    ModelRegistry.register_model(
        "TileOpsQwen3_8ForCausalLM", "tileops_vllm.models.qwen3_8:TileOpsQwen3_8ForCausalLM"
    )
