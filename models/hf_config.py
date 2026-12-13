"""Checks shared by the models' readers of a Hugging Face ``config.json``."""

from __future__ import annotations

__all__ = ["FULL_ATTENTION", "LINEAR_ATTENTION", "check_model_type", "refuse", "text_config"]

# The ``layer_types`` values of a hybrid model's softmax and linear attention layers.
FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"


def check_model_type(config: dict, model_type: str) -> None:
    """Raise ``ValueError`` unless ``config`` is a ``model_type`` config."""
    if config.get("model_type") != model_type:
        raise ValueError(f"model_type {config.get('model_type')!r} is not {model_type}")


def text_config(config: dict, model_type: str) -> dict:
    """The ``text_config`` of a ``model_type`` config, or a bare ``<model_type>_text`` config.

    Raises ``ValueError`` on any other model type.
    """
    found = config.get("model_type")
    if found == model_type:
        config = config["text_config"]
        found = config.get("model_type")
    if found != f"{model_type}_text":
        raise ValueError(f"model_type {found!r} is not {model_type} or {model_type}_text")
    return config


def refuse(refused: dict[str, bool], what: str = "config") -> None:
    """Raise ``ValueError`` naming every key of ``refused`` whose value is true."""
    if any(refused.values()):
        raise ValueError(f"unsupported {what}: {[k for k, v in refused.items() if v]}")
