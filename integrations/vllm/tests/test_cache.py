"""Exercise the real binding methods over small CPU allocations."""

from types import SimpleNamespace

import pytest
import torch

from tileops_vllm import cache


@pytest.fixture
def config(monkeypatch):
    text = SimpleNamespace(
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=8,
        head_dim=64,
        num_key_value_heads=2,
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, quantization=None),
        cache_config=SimpleNamespace(
            use_replayssm=False,
            enable_prefix_caching=False,
            kv_cache_memory_bytes=2**30,
            cache_dtype="auto",
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        speculative_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(cache, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(cache, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(
        cache.NativeQwen, "get_mamba_state_shape_from_config", lambda cfg: ((4, 3), (2, 2, 2))
    )
    monkeypatch.setattr(
        cache.NativeQwen,
        "get_mamba_state_dtype_from_config",
        lambda cfg: (torch.bfloat16, torch.float32),
    )
    return cfg


@pytest.fixture
def attention(monkeypatch, config):
    class Attention:
        backend = "FLASH_ATTN"

        def __init__(self, *, prefix, **kwargs):
            config.compilation_config.static_forward_context[prefix] = self

        def get_attn_backend(self):
            return SimpleNamespace(get_name=lambda: self.backend)

    monkeypatch.setattr(cache, "Attention", Attention)
    return Attention


def test_build_registers_layers_in_decoder_order(config, attention):
    layers = cache.build_cache_layers(config)
    gdn = "language_model.model.layers.0.linear_attn"
    gqa = "language_model.model.layers.1.self_attn.attn"
    assert list(layers) == [gdn, gqa]
    assert isinstance(layers[gdn], cache.GDNCache)
    assert isinstance(layers[gqa], attention)
    assert config.compilation_config.static_forward_context == layers


def test_wrong_backend_rolls_back_registration(config, attention):
    attention.backend = "TRITON_ATTN"
    with pytest.raises(ValueError, match="FLASH_ATTN"):
        cache.build_cache_layers(config)
    assert not config.compilation_config.static_forward_context


def test_gdn_bind_uses_original_pages(config):
    layer = cache.GDNCache(config, "language_model.model.layers.0.linear_attn")
    raw = torch.zeros(3, 1, 1, 64, dtype=torch.int8)
    layer.bind_kv_cache(raw)
    conv, state = layer.kv_cache
    assert conv.shape == (3, 4, 3)
    assert state.shape == (3, 2, 2, 2)
    conv[1].fill_(1)
    state[1].fill_(2)
    assert (raw[1, ..., :24].view(torch.bfloat16) == 1).all()
    assert (raw[1, ..., 24:56].view(torch.float32) == 2).all()
    assert not raw[1, ..., 56:].count_nonzero()
    assert not raw[0].count_nonzero()
    assert not list(layer.parameters())


@pytest.mark.parametrize(
    "part, field, value, match",
    [
        ("parallel_config", "tensor_parallel_size", 2, "TP1"),
        ("parallel_config", "pipeline_parallel_size", 2, "PP1"),
        ("cache_config", "enable_prefix_caching", True, "prefix caching"),
        ("cache_config", "cache_dtype", "fp8", "BF16"),
        ("cache_config", "use_replayssm", True, "ReplaySSM"),
        ("cache_config", "kv_cache_memory_bytes", None, "kv_cache_memory_bytes"),
        ("model_config", "quantization", "awq", "Quantization"),
    ],
)
def test_unsupported_settings(config, part, field, value, match):
    setattr(getattr(config, part), field, value)
    with pytest.raises(ValueError, match=match):
        cache.build_cache_layers(config)
    assert not config.compilation_config.static_forward_context


def test_wrong_conv_layout_is_refused(config, monkeypatch):
    monkeypatch.setattr(cache, "is_conv_state_dim_first", lambda: False)
    with pytest.raises(ValueError, match="VLLM_SSM_CONV_STATE_LAYOUT=DS"):
        cache.build_cache_layers(config)


def test_speculation_is_refused(config):
    config.speculative_config = object()
    with pytest.raises(ValueError, match="speculation"):
        cache.build_cache_layers(config)


def test_bf16_recurrent_state_is_refused(config, monkeypatch):
    monkeypatch.setattr(
        cache.NativeQwen,
        "get_mamba_state_dtype_from_config",
        lambda cfg: (torch.bfloat16, torch.bfloat16),
    )
    with pytest.raises(ValueError, match="mamba_ssm_cache_dtype=float32"):
        cache.build_cache_layers(config)


def test_duplicate_name_preserves_context(config):
    existing = object()
    name = "language_model.model.layers.1.self_attn.attn"
    ctx = config.compilation_config.static_forward_context
    ctx[name] = existing
    with pytest.raises(ValueError, match="Duplicate"):
        cache.build_cache_layers(config)
    assert ctx == {name: existing}
