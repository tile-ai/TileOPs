"""The plugin's entry point and the server settings it refuses; run where SGLang is installed."""

from types import SimpleNamespace

import pytest
import sglang
from sglang.srt.models.registry import ModelRegistry

import tileops_sglang
from tileops_sglang.models.qwen3_5 import Qwen3_5ForConditionalGeneration, _check_server_args


def test_register_puts_the_tileops_model_in_the_registry():
    tileops_sglang.register()
    assert ModelRegistry.models["Qwen3_5ForConditionalGeneration"] is (
        Qwen3_5ForConditionalGeneration
    )


def test_register_ends_the_process_under_another_sglang(monkeypatch):
    """SGLang logs an ordinary exception from a plugin and serves its own model."""
    monkeypatch.setattr(sglang, "__version__", "1.0.2")
    with pytest.raises(SystemExit, match="1.0.1"):
        tileops_sglang.register()


_SERVED = {
    "tp_size": 1,
    "pp_size": 1,
    "page_size": 1,
    "max_running_requests": 1,
    "disable_decode_cuda_graph": True,
    "disable_prefill_cuda_graph": True,
    "disable_radix_cache": True,
    "enable_unified_memory": False,
    "enable_mis": False,
    "is_embedding": False,
    "json_model_override_args": '{"language_model_only": true}',
}


@pytest.mark.parametrize(
    "change, named",
    [
        ({"tp_size": 2}, "tp_size"),
        ({"disable_decode_cuda_graph": False}, "CUDA graph"),
        ({"disable_radix_cache": False}, "radix cache"),
        ({"enable_unified_memory": True}, "unified memory"),
        ({"max_running_requests": 2}, "max_running_requests"),
        ({"json_model_override_args": '{"rms_norm_eps": 1e-5}'}, "rms_norm_eps"),
    ],
)
def test_a_setting_the_model_would_compute_wrongly_under_is_refused(change, named):
    _check_server_args(SimpleNamespace(**_SERVED))
    with pytest.raises(ValueError, match=named):
        _check_server_args(SimpleNamespace(**{**_SERVED, **change}))
