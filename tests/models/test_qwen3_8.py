"""Qwen3_8ForCausalLM against Hugging Face transformers' ``qwen3_5`` text model run on torch only.

A four-layer model (three Gated DeltaNet layers, then a full-attention layer) at Qwen3.8-27B's
widths, on random weights, is loaded by both. HF runs in float32, the truth, and in bfloat16;
``check_within_rounding`` bounds this model's L2 distance from HF float32 over all calls by
twice HF bfloat16's.
"""

import pytest
import torch

from tests.models.conftest import (
    check_generate_takes_the_hf_argmax,
    check_request_after_another,
    check_request_logits_match,
)
from tests.models.hybrid_decoder_checks import REQUESTS, check_layers_logits_and_state_match_hf
from tileops.models._components.gated_attention import AttentionState
from tileops.models._components.gated_delta_net import GatedDeltaNet, GatedDeltaNetState
from tileops.models._components.step import Step
from tileops.models.qwen3_8 import Qwen3_8Config, Qwen3_8ForCausalLM
from workloads.device import run_device
from workloads.models.checkpoint import write_checkpoint
from workloads.models.qwen3_8 import (
    QWEN3_8_27B_CONFIG,
    ReferenceRequest,
    random_checkpoint,
    reference_model,
    torch_paths,
)

pytestmark = pytest.mark.nightly

_TEXT = QWEN3_8_27B_CONFIG["text_config"]


def _config(**text_changes) -> dict:
    return {**QWEN3_8_27B_CONFIG, "text_config": {**_TEXT, **text_changes}}


_SMALL = _config(num_hidden_layers=4, layer_types=_TEXT["layer_types"][:4], vocab_size=1024)
# Two layers at narrow widths, for the loader's refusals; no kernel runs on them.
_TINY = _config(
    num_hidden_layers=2,
    layer_types=_TEXT["layer_types"][2:4],
    vocab_size=64,
    hidden_size=64,
    intermediate_size=64,
    num_attention_heads=2,
    num_key_value_heads=1,
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
)


def test_config_reads_the_published_config():
    cfg = Qwen3_8Config.from_hf(QWEN3_8_27B_CONFIG)
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size) == (64, 5120, 248320)
    assert cfg.layer_types.count("full_attention") == 16
    assert cfg.layer_types[3] == "full_attention"
    assert (cfg.rotary_dim, cfg.mrope_section, cfg.rope_theta) == (64, (11, 11, 10), 1e7)
    assert Qwen3_8Config.from_hf(_TEXT) == cfg


@pytest.mark.parametrize(
    ("config", "match"),
    [
        pytest.param({**QWEN3_8_27B_CONFIG, "model_type": "qwen3"}, "model_type", id="model-type"),
        pytest.param(_config(model_type="qwen3_next"), "model_type", id="text-model-type"),
        pytest.param(_config(attention_bias=True), "attention_bias", id="attention-bias"),
        pytest.param(_config(attn_output_gate=False), "attn_output_gate", id="ungated"),
        pytest.param(_config(tie_word_embeddings=True), "tie_word_embeddings", id="tied"),
        pytest.param(_config(dtype="float16"), "dtype", id="dtype"),
        pytest.param(
            _config(rope_parameters={**_TEXT["rope_parameters"], "mrope_interleaved": False}),
            "mrope_interleaved",
            id="consecutive-mrope",
        ),
        pytest.param(
            _config(rope_parameters={**_TEXT["rope_parameters"], "rope_type": "yarn"}),
            "rope_type",
            id="rope-type",
        ),
        pytest.param(_config(num_hidden_layers=63), "layer_types", id="layer-count"),
        pytest.param(
            _config(layer_types=["sliding_attention"] * 64), "layer_types", id="layer-type"
        ),
        pytest.param(_config(linear_value_head_dim=64), "square", id="non-square-state"),
        pytest.param(_config(hidden_act="gelu"), "hidden_act", id="activation"),
        pytest.param(_config(output_gate_type="sigmoid"), "output_gate_type", id="gdn-gate"),
        pytest.param(_config(mamba_ssm_dtype="bfloat16"), "mamba_ssm_dtype", id="state-dtype"),
        pytest.param(
            {**_config(), "quantization_config": {}}, "quantization_config", id="quantized"
        ),
        pytest.param(_config(num_key_value_heads=5), "num_key_value_heads", id="gqa-heads"),
        pytest.param(_config(linear_num_key_heads=20), "linear_num_key_heads", id="gdn-heads"),
        pytest.param(
            _config(rope_parameters={**_TEXT["rope_parameters"], "mrope_section": [11, 11, 11]}),
            "does not cover",
            id="mrope-section",
        ),
    ],
)
def test_config_refuses_what_the_model_does_not_compute(config, match):
    with pytest.raises(ValueError, match=match):
        Qwen3_8Config.from_hf(config)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """The small model's checkpoint directory."""
    path = tmp_path_factory.mktemp("qwen3_8-small")
    write_checkpoint(path, _SMALL, random_checkpoint(_SMALL, seed=0))
    return path


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        pytest.param("model.language_model.rotary_emb.inv_freq", "unused checkpoint", id="model"),
        pytest.param("model.language_model.layers.2.mlp.bias", "unused checkpoint", id="layer-2"),
        pytest.param("model.language_model.layers.1.mlp.bias", "layer 1: unused", id="in-layer"),
    ],
)
def test_from_pretrained_refuses_a_tensor_it_does_not_read(tmp_path, extra, match):
    """A tensor the text decoder has no place for is refused, not dropped; the vision and MTP
    tensors every checkpoint carries are skipped."""
    tensors = random_checkpoint(_TINY, seed=0)
    tensors[extra] = torch.zeros(1, dtype=torch.bfloat16)
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Qwen3_8ForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_refuses_a_checkpoint_missing_a_layer(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    layer = "model.language_model.layers.1."
    write_checkpoint(tmp_path, _TINY, {n: t for n, t in tensors.items() if not n.startswith(layer)})
    with pytest.raises(ValueError, match="holds no tensors of layers \\[1\\]"):
        Qwen3_8ForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_refuses_a_layer_missing_some_tensors(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    del tensors["model.language_model.layers.1.self_attn.k_norm.weight"]
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match="layer 1: missing tensor 'self_attn.k_norm.weight'"):
        Qwen3_8ForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_skips_the_vision_and_mtp_tensors(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    assert any(n.startswith("model.visual.") for n in tensors)
    assert any(n.startswith("mtp.") for n in tensors)
    write_checkpoint(tmp_path, _TINY, tensors)
    model = Qwen3_8ForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)
    assert model._lm_head.shape == (64, 64)


def test_load_weights_takes_the_tensors_in_any_order_once(tmp_path):
    """Tensors given in any order, the layers' interleaved, fill the model as the checkpoint
    read in its own order does; a tensor given twice is refused."""

    def weights(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from weights(item)
        elif hasattr(value, "__dict__"):
            for item in vars(value).values():
                yield from weights(item)

    tensors = random_checkpoint(_TINY, seed=0)
    write_checkpoint(tmp_path, _TINY, tensors)
    ordered = Qwen3_8ForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)
    shuffled, twice = (
        Qwen3_8ForCausalLM(ordered.config, device=run_device(), max_seq_len=64) for _ in range(2)
    )
    items = list(tensors.items())
    shuffled.load_weights(items[1::2] + items[::2][::-1])
    parts = [(m._embed, m._norm, m._lm_head, m._layers) for m in (ordered, shuffled)]
    for a, b in zip(*(weights(list(p)) for p in parts), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="given twice"):
        twice.load_weights(items + items[-1:])


@pytest.mark.sm90
@pytest.mark.parametrize(("chunks", "decode_steps"), list(REQUESTS.values()), ids=list(REQUESTS))
def test_layers_logits_and_state_match_hf(checkpoint, chunks, decode_steps):
    """Every layer's output and the logits over every call, then the decoding state."""
    check_layers_logits_and_state_match_hf(
        Qwen3_8ForCausalLM,
        checkpoint,
        _SMALL["text_config"]["vocab_size"],
        ReferenceRequest,
        reference_model,
        torch_paths,
        chunks,
        decode_steps,
    )


@pytest.mark.sm90
def test_generate_takes_the_hf_argmax(checkpoint):
    """``generate`` from a three-token prompt: each token's HF float32 logit, given the tokens
    before it, is the HF float32 maximum to within twice HF bfloat16's largest logit error."""
    check_generate_takes_the_hf_argmax(
        Qwen3_8ForCausalLM,
        checkpoint,
        _SMALL["text_config"]["vocab_size"],
        ReferenceRequest,
        reference_model,
        torch_paths,
    )


@pytest.mark.sm90
def test_decode_replays_the_eager_step_bitwise(checkpoint, graph_calls):
    """Decode steps replayed from one CUDA graph return the eager step's logits bitwise, each
    kept past the steps after it, over two requests: the first crosses a KV-cache page, the
    second, started by one token and then a chunked prefill, replays the graph the first
    captured. The first continuing decode step captures the graph and every later one replays
    it."""
    eager, graph = (
        Qwen3_8ForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=256, cuda_graph=cuda_graph
        )
        for cuda_graph in (False, True)
    )
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, 256), generator=g)
    ids = ids.to(run_device())
    requests = ([3] + [1] * 70, [1, 69, 60] + [1] * 6)
    for lengths in requests:
        check_request_logits_match(eager, graph, ids, lengths)
    decode_steps = sum(lengths[1:].count(1) for lengths in requests)
    assert graph_calls == {"capture_end": 1, "replay": decode_steps - 1}


@pytest.mark.sm90
def test_a_request_starts_from_cleared_states(checkpoint):
    """A request after another on the same model returns, call by call, the logits a fresh
    model returns for it, bitwise: its start clears the Gated DeltaNet states the request
    before it left."""
    used, fresh = (
        Qwen3_8ForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=64, cuda_graph=False
        )
        for _ in range(2)
    )
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (2, 9), generator=g)
    first, second = ids.to(run_device()).split(1)
    check_request_after_another(used, fresh, (first, [8, 1]), (second, [8, 1]))


@pytest.mark.sm90
def test_the_decoder_runs_over_the_states_its_caller_passes(checkpoint):
    """Two requests interleaved over a caller's pools, in GDN slots 2 and 0 and on KV pages 3
    and 1, the second starting with one token, take the hidden states of each request run
    alone, bitwise, and two decode steps of both, in either order, take them within rounding;
    the slots and pages no request uses stay zero, and the model allocates no states of its
    own. A call that is not a decode step refuses two requests before it writes a state. A
    model resets after a forward."""
    alone, shared = (
        Qwen3_8ForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=64, cuda_graph=False
        )
        for _ in range(2)
    )
    assert shared._layer_states is None and shared._gdn_pools == ()
    cfg, device = shared.config, run_device()
    pages, page_size = 4, 64
    kv_shape = (pages, page_size, cfg.num_key_value_heads, cfg.head_dim)
    caches = {
        i: tuple(torch.zeros(kv_shape, dtype=torch.bfloat16, device=device) for _ in "kv")
        for i, kind in enumerate(cfg.layer_types)
        if kind == "full_attention"
    }
    gdn_layers = cfg.layer_types.count("linear_attention")
    conv_pool, state_pool = (
        pool.expand(gdn_layers, 3, *pool.shape[2:]).clone()
        for pool in GatedDeltaNet.states(cfg, gdn_layers, device)
    )

    def states(step, slots, pages):
        """Each layer's state for requests in GDN ``slots``, request ``i`` on KV page
        ``pages[i]``."""
        out, rank = [], 0
        table = torch.tensor(pages, dtype=torch.int32, device=device).view(-1, 1)
        request = torch.repeat_interleave(step.cu_seqlens.diff().long())
        rows = step.positions[0] + table[request, 0] * page_size
        state_slots = torch.tensor(slots, dtype=torch.int32, device=device)
        continues = torch.ones(len(slots), dtype=torch.bool, device=device)
        for i, kind in enumerate(cfg.layer_types):
            if kind == "linear_attention":
                out.append(
                    GatedDeltaNetState(conv_pool[rank], state_pool[rank], state_slots, continues)
                )
                rank += 1
            else:
                out.append(AttentionState(*caches[i], table, rows))
        return out

    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, cfg.vocab_size, (2, 12), generator=g).to(device)
    requests = {0: (2, 3, [8, 1, 1]), 1: (0, 1, [1, 1, 1])}
    starts = {0: 0, 1: 0}
    ours = {0: [], 1: []}
    shared.reset()
    assert shared._layer_states is None and shared._gdn_pools == ()
    for r in (0, 1, 0, 1, 0, 1):
        slot, page, lengths = requests[r]
        n, start = lengths.pop(0), starts[r]
        step = Step.build(start, n, shared._cos_sin)
        ours[r].append(
            shared._hidden_states(ids[r, start : start + n], step, states(step, [slot], [page]))
        )
        starts[r] += n
    batched = {0: [], 1: []}
    for order in ((0, 1), (1, 0)):
        at = [starts[r] for r in order]
        both = Step(
            positions=torch.tensor([at] * 3, device=device),
            cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            cache_seqlens=torch.tensor(at, dtype=torch.int32, device=device) + 1,
            decode=True,
            cos_sin=shared._cos_sin,
        )
        rows = shared._hidden_states(
            ids[list(order), at],
            both,
            states(both, [requests[r][0] for r in order], [requests[r][1] for r in order]),
        )
        for i, r in enumerate(order):
            batched[r].append(rows[i : i + 1])
            starts[r] += 1
    alone(ids[:1, :2], 0)
    for r in requests:
        alone.reset()
        start = 0
        for k, expected_rows in enumerate([*ours[r], *batched[r]]):
            n = expected_rows.shape[0]
            step = Step.build(start, n, alone._cos_sin)
            rows = alone._hidden_states(
                ids[r, start : start + n], step, alone._request_states(step)
            )
            start += n
            if k < len(ours[r]):
                assert torch.equal(rows, expected_rows)
            else:
                # Two requests run other GEMM and attention kernels than one.
                error = (rows.float() - expected_rows.float()).norm() / rows.float().norm()
                assert error < 2e-2, f"request {r}: relative L2 error {error.item():.3g}"
    assert shared._layer_states is None and shared._gdn_pools == ()
    assert torch.count_nonzero(conv_pool[:, 1]) == torch.count_nonzero(state_pool[:, 1]) == 0
    for k_cache, v_cache in caches.values():
        assert torch.count_nonzero(k_cache[[0, 2]]) == torch.count_nonzero(v_cache[[0, 2]]) == 0
    two = Step(
        positions=torch.arange(2, device=device).repeat(3, 2),
        cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        cache_seqlens=torch.full((2,), 2, dtype=torch.int32, device=device),
        decode=False,
        cos_sin=shared._cos_sin,
    )
    pools = [state_pool, conv_pool, *(c for kv in caches.values() for c in kv)]
    before = [pool.clone() for pool in pools]
    with pytest.raises(ValueError, match="runs one request"):
        shared._hidden_states(ids[:, :2].flatten(), two, states(two, [2, 0], [3, 1]))
    assert all(torch.equal(a, b) for a, b in zip(before, pools, strict=True))
