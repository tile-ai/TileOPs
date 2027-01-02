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


def _graphs(decode: str, prefill: str) -> CudaGraphConfig:
    return CudaGraphConfig(decode=PhaseConfig(backend=decode), prefill=PhaseConfig(backend=prefill))


_SERVED_GRAPHS = _graphs(Backend.FULL, Backend.DISABLED)


@pytest.mark.parametrize(
    "change, named",
    [
        ({"tp_size": 2}, "tp_size"),
        ({"pp_size": 2}, "pp_size"),
        ({"page_size": 1}, "page_size"),
        ({"graphs": _graphs(Backend.FULL, Backend.BREAKABLE)}, "prefill CUDA graph"),
        ({"graphs": _graphs(Backend.BREAKABLE, Backend.DISABLED)}, "breakable decode"),
        ({"disable_radix_cache": False}, "radix cache"),
        ({"enable_unified_memory": True}, "unified memory"),
        ({"max_running_requests": 2}, "max_running_requests"),
        ({"enable_mis": True}, "multi-item scoring"),
        ({"is_embedding": True}, "embedding server"),
        ({"speculative_algorithm": "NGRAM"}, "speculative decoding"),
        ({"json_model_override_args": '{"rms_norm_eps": 1e-5}'}, "rms_norm_eps"),
    ],
)
def test_a_setting_the_model_would_compute_wrongly_under_is_refused(change, named):
    change = dict(change)
    graphs = change.pop("graphs", _SERVED_GRAPHS)
    _check_server_args(SimpleNamespace(**_SERVED), _SERVED_GRAPHS)
    with pytest.raises(ValueError, match=named):
        _check_server_args(SimpleNamespace(**{**_SERVED, **change}), graphs)


def test_the_rust_server_is_refused_with_qwen(monkeypatch):
    monkeypatch.setenv("SGLANG_RUST_SERVER", "1")
    with pytest.raises(ValueError, match="Rust server"):
        _check_server_args(SimpleNamespace(**_SERVED), _SERVED_GRAPHS)


def _manager(architecture):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture]))
    )


@pytest.mark.parametrize(
    "request_, named",
    [
        ({"input_embeds": [[0.0]]}, "input embeddings"),
        ({"positional_embed_overrides": object()}, "input embeddings"),
        ({"bidir_prefix_len": 4}, "causal"),
    ],
)
def test_a_request_the_model_would_compute_wrongly_is_refused(request_, named):
    plain = {"input_embeds": None, "bidir_prefix_len": None}
    served = _manager("Qwen3_5ForConditionalGeneration")
    _refuse_request(served, SimpleNamespace(**plain), [1])
    _refuse_request(_manager("LlamaForCausalLM"), SimpleNamespace(**{**plain, **request_}), [1])
    with pytest.raises(ValueError, match=named):
        _refuse_request(served, SimpleNamespace(**{**plain, **request_}), [1])


@pytest.mark.parametrize("start", [0, 2])
def test_deepseek_refuses_logprobs_from_a_position_on(start):
    """In a session the position counts from its first prompt, so 2 may lie before the end."""
    served, request = _manager("DeepseekV4ForCausalLM"), {"return_logprob": True}
    _refuse_request(served, SimpleNamespace(**request, logprob_start_len=-1), [1, 2])
    _refuse_request(served, SimpleNamespace(return_logprob=False, logprob_start_len=start), [1, 2])
    request = SimpleNamespace(**request, logprob_start_len=start)
    _refuse_request(_manager("Qwen3_5ForConditionalGeneration"), request, [1, 2])
    with pytest.raises(ValueError, match="prompt tokens"):
        _refuse_request(served, request, [1, 2])


@pytest.mark.parametrize("readout", ["token_indices_to_pool", "multi_item_delimiter_indices"])
def test_deepseek_refuses_logits_at_prompt_positions(readout):
    served = _manager("DeepseekV4ForCausalLM")
    asked = SimpleNamespace(**{readout: [0]})
    _refuse_request(served, SimpleNamespace(**{readout: None}), [1, 2])
    _refuse_request(_manager("Qwen3_5ForConditionalGeneration"), asked, [1, 2])
    with pytest.raises(ValueError, match="positions"):
        _refuse_request(served, asked, [1, 2])


@pytest.mark.parametrize("adapter", [Qwen3_5ForConditionalGeneration, DeepseekV4ForCausalLM])
def test_sglang_refuses_to_update_the_weights(adapter):
    """A load binds new tensors, and decode graphs captured before it keep the old ones'
    addresses."""
    served = adapter.__new__(adapter)
    torch.nn.Module.__init__(served)
    assert "does not update" in _unsupported_derived_weight_cache_error(served)
