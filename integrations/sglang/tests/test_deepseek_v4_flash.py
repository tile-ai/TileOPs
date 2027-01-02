"""The DeepSeek-V4-Flash adapter, built as SGLang builds it, over a stub of the model."""

import json
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.server_args import ServerArgs

from tests.models.references.deepseek_v4_flash import DEEPSEEK_V4_FLASH_CONFIG
from tileops.models.deepseek_v4_flash import DeepseekV4FlashForCausalLM
from tileops_sglang.models import deepseek_v4_flash

_VOCAB = 997


def _next(tokens: list[int]) -> int:
    """The stub's greedy token after ``tokens``, which depends on each and on its position."""
    return sum((i + 1) * (t + 1) for i, t in enumerate(tokens)) % _VOCAB


class _Model:
    """Keeps each slot's tokens, refuses the calls the model refuses, and answers ``_next``."""

    def __init__(self, config, *, device, max_seq_len):
        self.config, self.max_seq_len, self.device = config, max_seq_len, torch.device("cpu")
        self._ratios = sorted(set(config.compress_ratios) - {0})
        self.tokens, self.loaded, self.built_on = {}, [], torch.get_default_device()

    def load_weights(self, weights):
        self.loaded += [name for name, _ in weights]

    @torch.inference_mode()
    def prefill_batch(self, ids, positions, slots, cache):
        lengths = [len(t) for t in ids]
        DeepseekV4FlashForCausalLM._check_requests(self, lengths, positions, slots, cache)
        for tokens, start, slot in zip(ids, positions, slots, strict=True):
            self.tokens[slot] = self.tokens.get(slot, [])[:start] + tokens.tolist()
            cache.passed[slot] = len(self.tokens[slot])
        answers = torch.tensor([_next(self.tokens[slot]) for slot in slots])
        return torch.nn.functional.one_hot(answers, _VOCAB).float()

    def decode_batch(self, ids, positions, slots, cache):
        return self.prefill_batch(ids.split(1), positions, slots, cache)


@pytest.fixture
def build(monkeypatch, tmp_path):
    """Build the adapter of three rows for the checkpoint's first four layers, some of SGLang's
    settings changed."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(DEEPSEEK_V4_FLASH_CONFIG))
    monkeypatch.setattr(deepseek_v4_flash, "DeepseekV4FlashForCausalLM", _Model)
    monkeypatch.setattr(deepseek_v4_flash, "cached_file", lambda *args, **kwargs: path)

    def build(decode=Backend.DISABLED, prefill=Backend.DISABLED, context_len=256, **settings):
        graphs = CudaGraphConfig(
            decode=PhaseConfig(backend=decode), prefill=PhaseConfig(backend=prefill)
        )
        served = {
            "disable_flashinfer_autotune": True,
            "disable_radix_cache": True,
            "json_model_override_args": '{"num_hidden_layers": 4}',
        }
        args = ServerArgs(model_path="m", **served | settings)
        for name, value in {
            "get_server_args": args,
            "get_exec": SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=graphs)),
            "get_schedule": SimpleNamespace(max_running_requests=3),
        }.items():
            monkeypatch.setattr(deepseek_v4_flash, name, lambda value=value: value)
        return deepseek_v4_flash.DeepseekV4ForCausalLM(
            SimpleNamespace(name_or_path="", num_hidden_layers=4, context_len=context_len)
        )

    return build


def _extend(served, *requests, **logprobs):
    """Run a prefill batch of requests ``(rid, row, prefix, tokens up to the chunk's end)``."""
    rids, rows, prefixes, tokens = zip(*requests, strict=True)
    chunks = [t[prefix:] for t, prefix in zip(tokens, prefixes, strict=True)]
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        bidir_blocks=None,
        rids=list(rids),
        req_pool_indices_cpu=torch.tensor(rows),
        extend_prefix_lens_cpu=list(prefixes),
        extend_seq_lens_cpu=[len(chunk) for chunk in chunks],
        **{"return_logprob": False} | logprobs,
    )
    return _answers(served, sum(chunks, []), batch, tokens)


def _decode(served, *requests):
    """Run a decode batch of requests ``(rid, tokens with the newest)``."""
    rids, tokens = zip(*requests, strict=True)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        bidir_blocks=None,
        rids=list(rids),
        seq_lens_cpu=torch.tensor([len(t) for t in tokens]),
    )
    return _answers(served, [t[-1] for t in tokens], batch, tokens)


def _answers(served, ids, batch, tokens):
    """Check that the logits of ``batch`` are those after ``tokens`` and may be written in place."""
    out = served(torch.tensor(ids), None, batch)
    assert out.next_token_logits.div_(2).argmax(-1).tolist() == [_next(t) for t in tokens]
    return out


def test_each_request_continues_its_own_tokens_whoever_held_its_row(build):
    """Chunks beside other requests, decode steps in any order, a row taken over from a request
    that ended, and a retracted request that restarts in another row before its own is taken.
    Batches of another kind are refused."""
    served = build()
    a, b, c = list(range(10, 30)), [7, 8], [3]
    _extend(served, ("a", 3, 0, a[:12]))
    _extend(served, ("a", 3, 12, a), ("b", 1, 0, b))
    _decode(served, ("b", [*b, 4]), ("a", [*a, 5]))
    _extend(served, ("c", 1, 0, c))
    _decode(served, ("a", [*a, 5, 6]), ("c", [*c, 9]))
    _extend(served, ("a", 2, 0, [*a, 5, 6, 2]))
    _decode(served, ("a", [*a, 5, 6, 2, 1]), ("c", [*c, 9, 8]))
    _extend(served, ("d", 3, 0, b))
    _decode(served, ("c", [*c, 9, 8, 7]), ("d", [*b, 1]), ("a", [*a, 5, 6, 2, 1, 1]))
    verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, bidir_blocks=None)
    with pytest.raises(ValueError, match="TARGET_VERIFY"):
        served(torch.tensor([1]), None, verify)


def test_only_a_retracted_request_gets_logprobs_before_its_last_token(build):
    """They are NaN, which SGLang drops: it has those of the tokens the request put out before."""
    served, logprobs = build(), {"return_logprob": True, "extend_logprob_start_lens_cpu": [2]}
    out = _extend(served, ("a", 1, 0, [1, 2]), **logprobs)
    assert out.input_token_logprobs is None
    out = _extend(served, ("a", 2, 0, [1, 2, 3, 4]), **logprobs)
    assert out.input_token_logprobs.shape == (4,) and out.input_token_logprobs.isnan().all()


def test_sglang_plans_no_attention_of_its_own(build):
    row = torch.zeros(1, dtype=torch.int32)
    batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=1,
        input_ids=row,
        req_pool_indices=row,
        seq_lens=row,
        out_cache_loc=row,
        seq_lens_sum=0,
    )
    assert batch.needs_forward_metadata_init()
    build().prepare_for_forward(batch)
    assert not batch.needs_forward_metadata_init()


def test_the_model_is_the_checkpoints_first_layers(build):
    """It is built on the CPU, whatever the default device is."""
    with torch.device("meta"):
        served = build()
    assert served._model.built_on == torch.device("cpu")
    config = served._model.config
    assert (config.n_layers, config.n_mtp_layers) == (4, 0)
    assert config.compress_ratios == tuple(DEEPSEEK_V4_FLASH_CONFIG["compress_ratios"][:4])
    names = ["embed.weight", "layers.3.x", "layers.4.x", "layers.30.x"]
    served.load_weights((name, torch.zeros(1)) for name in names)
    assert served._model.loaded == names[:2]


def test_settings_the_engine_carries_out_itself_are_served(build):
    build(tool_call_parser="deepseekv4", mem_fraction_static=0.8, enable_lora=False)
    assert ServerArgs._NS_BY_FIELD.keys() >= deepseek_v4_flash._REFUSED | deepseek_v4_flash._SERVED


def test_the_rust_server_is_refused(build, monkeypatch):
    """It does not run the tokenizer manager, where the plugin refuses requests."""
    monkeypatch.setenv("SGLANG_RUST_SERVER", "1")
    with pytest.raises(ValueError, match="Rust server"):
        build()


@pytest.mark.parametrize(
    "change, named",
    [
        ({"decode": Backend.FULL}, "decode CUDA graph"),
        ({"prefill": Backend.BREAKABLE}, "prefill CUDA graph"),
        ({"disable_flashinfer_autotune": False}, "autotuning"),
        ({"disable_radix_cache": False}, "radix cache"),
        ({"context_len": 200}, "multiple of 128"),
        ({"json_model_override_args": '{"rms_norm_eps": 1e-5}'}, "rms_norm_eps"),
        ({"tp_size": 2}, "tp_size"),
        ({"speculative_algorithm": "EAGLE"}, "speculative_algorithm"),
        ({"lora_paths": ["a=b"]}, "lora_paths"),
        ({"tokenizer_worker_num": 2}, "tokenizer_worker_num"),
    ],
)
def test_a_setting_the_model_would_fail_under_is_refused(build, change, named):
    with pytest.raises(ValueError, match=named):
        build(**change)
