"""Plugin registration and the settings and requests it refuses."""

from types import SimpleNamespace

import pytest
import sglang
import torch
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models.registry import ModelRegistry

import tileops_sglang
from tileops_sglang import _refuse_request
from tileops_sglang.models.deepseek_v4_flash import DeepseekV4ForCausalLM
from tileops_sglang.models.qwen3_8 import Qwen3_5ForConditionalGeneration, _check_server_args


def test_register_puts_the_tileops_models_in_the_registry():
    tileops_sglang.register()
    assert ModelRegistry.models["DeepseekV4ForCausalLM"] is DeepseekV4ForCausalLM
    assert ModelRegistry.models["Qwen3_5ForConditionalGeneration"] is (
        Qwen3_5ForConditionalGeneration
    )


def test_register_ends_the_process_under_another_sglang(monkeypatch):
    monkeypatch.setattr(sglang, "__version__", "1.0.2")
    with pytest.raises(SystemExit, match="1.0.1"):
        tileops_sglang.register()


_SERVED = {
    "tp_size": 1,
    "pp_size": 1,
    "page_size": 64,
    "max_running_requests": 1,
    "disable_radix_cache": True,
    "enable_unified_memory": False,
    "enable_mis": False,
    "is_embedding": False,
    "speculative_algorithm": None,
    "json_model_override_args": '{"language_model_only": true}',
}


_SERVED_GRAPHS = CudaGraphConfig(
    decode=PhaseConfig(backend=Backend.FULL), prefill=PhaseConfig(backend=Backend.DISABLED)
)


def test_an_override_of_a_checkpoint_field_is_refused():
    """The model reads the checkpoint's own config, so SGLang alone would apply the override."""
    _check_server_args(SimpleNamespace(**_SERVED), _SERVED_GRAPHS)
    override = {"json_model_override_args": '{"rms_norm_eps": 1e-5}'}
    with pytest.raises(ValueError, match="rms_norm_eps"):
        _check_server_args(SimpleNamespace(**{**_SERVED, **override}), _SERVED_GRAPHS)


def _manager(architecture):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture]))
    )


def test_a_request_the_model_would_compute_wrongly_is_refused():
    plain = {"input_embeds": None, "bidir_prefix_len": None}
    served = _manager("Qwen3_5ForConditionalGeneration")
    _refuse_request(served, SimpleNamespace(**plain), [1])
    for change, named in (
        ({"input_embeds": [[0.0]]}, "input embeddings"),
        ({"positional_embed_overrides": object()}, "input embeddings"),
        ({"bidir_prefix_len": 4}, "causal"),
    ):
        request = SimpleNamespace(**{**plain, **change})
        _refuse_request(_manager("LlamaForCausalLM"), request, [1])
        with pytest.raises(ValueError, match=named):
            _refuse_request(served, request, [1])


def test_deepseek_refuses_what_it_does_not_compute_of_a_prompt():
    """In a session ``logprob_start_len`` counts from the first prompt, so 2 may lie before the
    end."""
    served, qwen = _manager("DeepseekV4ForCausalLM"), _manager("Qwen3_5ForConditionalGeneration")
    for taken in (
        {"return_logprob": True, "logprob_start_len": -1},
        {"return_logprob": False, "logprob_start_len": 0},
        {"token_indices_to_pool": None},
    ):
        _refuse_request(served, SimpleNamespace(**taken), [1, 2])
    for asked, named in (
        ({"return_logprob": True, "logprob_start_len": 0}, "prompt tokens"),
        ({"return_logprob": True, "logprob_start_len": 2}, "prompt tokens"),
        ({"token_indices_to_pool": [0]}, "positions"),
        ({"multi_item_delimiter_indices": [0]}, "positions"),
    ):
        _refuse_request(qwen, SimpleNamespace(**asked), [1, 2])
        with pytest.raises(ValueError, match=named):
            _refuse_request(served, SimpleNamespace(**asked), [1, 2])


def test_sglang_refuses_to_update_the_weights():
    """Decode graphs captured before a load keep the old tensors' addresses."""
    for adapter in (Qwen3_5ForConditionalGeneration, DeepseekV4ForCausalLM):
        served = adapter.__new__(adapter)
        torch.nn.Module.__init__(served)
        assert "does not update" in _unsupported_derived_weight_cache_error(served)
