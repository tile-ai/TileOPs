"""Exercise the vLLM model adapter on CPU without loading decoder weights."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tileops_vllm.models import qwen3_8
from tileops_vllm.models.qwen3_8 import TileOpsQwen3_8ForCausalLM


@pytest.fixture
def config(tmp_path, monkeypatch):
    text = dict(
        model_type="qwen3_5_text",
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        vocab_size=248320,
        eos_token_id=248044,
        rope_parameters=dict(
            mrope_interleaved=True,
            mrope_section=[11, 11, 10],
            partial_rotary_factor=0.25,
            rope_theta=10000000,
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(text))

    def decoder(config, **kwargs):
        assert kwargs["cuda_graph"] is False
        return SimpleNamespace(
            config=config,
            _ops=SimpleNamespace(),
            _embed=torch.empty(0, dtype=torch.bfloat16),
            _cos_sin=torch.empty(0),
        )

    monkeypatch.setattr(qwen3_8, "Qwen3_8ForCausalLM", decoder)
    monkeypatch.setattr(qwen3_8, "build_cache_layers", lambda cfg: {})
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(tmp_path),
            revision=None,
            enforce_eager=True,
            dtype=torch.bfloat16,
            head_dtype=torch.bfloat16,
            enable_prompt_embeds=False,
            max_model_len=2048,
            hf_overrides={"architectures": ["TileOpsQwen3_8ForCausalLM"]},
            hf_text_config=SimpleNamespace(**text),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        lora_config=None,
    )


@pytest.mark.parametrize(
    "part, field, value, match",
    [
        ("scheduler_config", "max_num_seqs", 2, "max_num_seqs"),
        ("model_config", "dtype", torch.float16, "BF16"),
        ("model_config", "enable_prompt_embeds", True, "text tokens"),
        ("model_config", "head_dtype", torch.float16, "head_dtype"),
        ("model_config", "hf_overrides", lambda cfg: cfg, "hf_overrides"),
    ],
)
def test_unsupported_settings(config, part, field, value, match):
    setattr(getattr(config, part), field, value)
    with pytest.raises(ValueError, match=match):
        TileOpsQwen3_8ForCausalLM(vllm_config=config)


@pytest.mark.parametrize("mode,graph", [(1, "FULL_DECODE_ONLY"), (0, "FULL"), (0, "NONE")])
def test_unsupported_graph_modes(config, mode, graph):
    config.model_config.enforce_eager = False
    config.compilation_config = SimpleNamespace(
        mode=mode, cudagraph_mode=qwen3_8.CUDAGraphMode[graph]
    )
    with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
        TileOpsQwen3_8ForCausalLM(vllm_config=config)


def test_lora_is_refused(config):
    config.lora_config = object()
    with pytest.raises(ValueError, match="LoRA"):
        TileOpsQwen3_8ForCausalLM(vllm_config=config)


def test_rope_override_is_refused(config):
    config.model_config.hf_overrides["text_config"] = {"rope_parameters": {"rope_theta": 1e6}}
    with pytest.raises(ValueError, match="hf_overrides"):
        TileOpsQwen3_8ForCausalLM(vllm_config=config)


def test_wrong_decoder_is_refused(config, tmp_path):
    path = tmp_path / "config.json"
    text = json.loads(path.read_text())
    text["hidden_size"] = 4096
    path.write_text(json.dumps(text))
    with pytest.raises(ValueError, match="dense Qwen3.8-27B"):
        TileOpsQwen3_8ForCausalLM(vllm_config=config)


@pytest.mark.parametrize("field, value", [("num_key_value_heads", 8), ("layer_types", [])])
def test_cache_mismatch_is_refused(config, field, value):
    setattr(config.model_config.hf_text_config, field, value)
    with pytest.raises(ValueError, match="cache dimensions"):
        TileOpsQwen3_8ForCausalLM(vllm_config=config)


@pytest.fixture
def model(config):
    return TileOpsQwen3_8ForCausalLM(vllm_config=config)


@pytest.mark.parametrize("name", ["intermediate_tensors", "inputs_embeds"])
def test_forward_requires_token_ids(model, name):
    with pytest.raises(ValueError, match="input IDs"):
        model(torch.tensor([1]), torch.zeros(3, 1), **{name: torch.empty(0)})


@pytest.mark.parametrize("eager", [True, False])
def test_serving_uses_interleaved_writer_decoder_and_lm_head(config, monkeypatch, eager):
    config.model_config.enforce_eager = eager
    config.compilation_config = SimpleNamespace(
        mode=qwen3_8.CompilationMode.NONE,
        cudagraph_mode=qwen3_8.CUDAGraphMode.FULL_DECODE_ONLY,
    )
    model = TileOpsQwen3_8ForCausalLM(vllm_config=config)
    decoder = model._model
    assert callable(decoder._ops.kv_write)
    ctx = SimpleNamespace(attn_metadata={"attn": object()})
    step, states = object(), [object()]
    hybrid_step = Mock(return_value=(step, states))
    monkeypatch.setattr(qwen3_8, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(qwen3_8, "hybrid_step", hybrid_step)
    hidden = torch.ones(2, 4, dtype=torch.bfloat16)
    decoder._hidden_states = Mock(return_value=hidden)
    ids = torch.tensor([7, 9], dtype=torch.int32)
    positions, _ = model.get_mrope_input_positions(ids.tolist(), [])
    assert model(ids, positions) is hidden
    hybrid_step.assert_called_once_with(ctx, positions, model._cache_layers, decoder._cos_sin)
    decoder._hidden_states.assert_called_once()
    tokens, actual_step, actual_states = decoder._hidden_states.call_args.args
    torch.testing.assert_close(tokens, ids.long())
    assert actual_step is step and actual_states is states

    decoder._lm_head = torch.empty(8, 4, dtype=torch.bfloat16)
    logits = torch.ones(2, 8, dtype=torch.bfloat16)
    decoder._ops.gemm = Mock(return_value=logits)
    assert model.compute_logits(hidden) is logits
    decoder._ops.gemm.assert_called_once_with(hidden, decoder._lm_head)


def test_fp32_head_override(config):
    config.model_config.hf_overrides["head_dtype"] = "float32"
    config.model_config.head_dtype = torch.float32
    model = TileOpsQwen3_8ForCausalLM(vllm_config=config)
    decoder = model._model
    decoder._lm_head = torch.empty(8, 4, dtype=torch.bfloat16)
    hidden = torch.ones(2, 4, dtype=torch.bfloat16)
    logits = torch.ones(2, 8, dtype=torch.float32)
    decoder._ops.gemm_f32 = Mock(return_value=logits)
    assert model.compute_logits(hidden) is logits
    decoder._ops.gemm_f32.assert_called_once_with(hidden, decoder._lm_head)


def test_multimodal_features_are_refused(model):
    with pytest.raises(ValueError, match="text only"):
        model.get_mrope_input_positions([1], [object()])


@pytest.mark.parametrize("metadata", [None, {"attn": object()}])
def test_warmup_returns_zero_hidden_states(model, monkeypatch, metadata):
    ctx = SimpleNamespace(attn_metadata=metadata)
    monkeypatch.setattr(qwen3_8, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(qwen3_8, "hybrid_step", lambda *args, **kwargs: None)
    positions, delta = model.get_mrope_input_positions([1, 2], [])
    assert delta == 0
    torch.testing.assert_close(positions, torch.arange(2).expand(3, -1))
    out = model(torch.tensor([1, 2]), positions)
    torch.testing.assert_close(out, torch.zeros(2, 5120, dtype=torch.bfloat16))
