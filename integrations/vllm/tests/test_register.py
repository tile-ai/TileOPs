"""Check the plugin entry point and architecture isolation."""

from importlib.metadata import distribution

import pytest
from vllm import ModelRegistry

import tileops_vllm


def test_register_preserves_native_model():
    native = "Qwen3_5ForConditionalGeneration"
    original = ModelRegistry.models[native]
    (entry,) = [
        ep for ep in distribution("tileops-vllm").entry_points if ep.group == "vllm.general_plugins"
    ]
    entry.load()()
    assert ModelRegistry.models[native] is original
    from tileops_vllm.models.qwen3_8 import TileOpsQwen3_8ForCausalLM

    cls = ModelRegistry.models["TileOpsQwen3_8ForCausalLM"].load_model_cls()
    assert cls is TileOpsQwen3_8ForCausalLM


def test_other_vllm_version(monkeypatch):
    monkeypatch.setattr(tileops_vllm, "version", lambda name: "0.34.0")
    with pytest.raises(RuntimeError, match="0.35.0"):
        tileops_vllm.register()
