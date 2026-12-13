"""Qwen3_5MoeForCausalLM against Hugging Face transformers' ``qwen3_5_moe`` text model run on
torch only.

A four-layer model (three Gated DeltaNet layers, then a full-attention layer) at
Qwen3.6-35B-A3B's widths, with sixteen experts (top eight) and a small vocabulary, on random
weights, is loaded by both. HF runs in float32, the truth, and in bfloat16;
``check_within_rounding`` bounds this model's L2 distance from HF float32 over all calls by
twice HF bfloat16's.
"""

import pytest
import torch

from models.components.gated_delta_net import GatedDeltaNet
from models.qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeForCausalLM
from tests.models.conftest import Recorded, check_generate_takes_the_hf_argmax
from workloads.device import run_device
from workloads.models.checkpoint import write_checkpoint
from workloads.models.qwen3_5_moe import (
    QWEN3_6_35B_A3B_CONFIG,
    ReferenceRequest,
    random_checkpoint,
    reference_model,
    torch_paths,
)
from workloads.models.rounding import check_within_rounding

pytestmark = pytest.mark.nightly

_TEXT = QWEN3_6_35B_A3B_CONFIG["text_config"]


def _config(**text_changes) -> dict:
    return {**QWEN3_6_35B_A3B_CONFIG, "text_config": {**_TEXT, **text_changes}}


_SMALL = _config(
    num_hidden_layers=4, layer_types=_TEXT["layer_types"][:4], vocab_size=1024, num_experts=16
)
# Two layers at narrow widths, for the loader's refusals; no kernel runs on them.
_TINY = _config(
    num_hidden_layers=2,
    layer_types=_TEXT["layer_types"][2:4],
    vocab_size=64,
    hidden_size=64,
    num_attention_heads=2,
    num_key_value_heads=1,
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    num_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)


def test_config_reads_the_published_config():
    cfg = Qwen3_5MoeConfig.from_hf(QWEN3_6_35B_A3B_CONFIG)
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size) == (40, 2048, 248320)
    assert cfg.layer_types.count("full_attention") == 10
    assert cfg.layer_types[3] == "full_attention"
    assert (cfg.num_experts, cfg.num_experts_per_tok) == (256, 8)
    assert (cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size) == (512, 512)
    assert (cfg.rotary_dim, cfg.mrope_section, cfg.rope_theta) == (64, (11, 11, 10), 1e7)
    assert Qwen3_5MoeConfig.from_hf(_TEXT) == cfg
    # Qwen3.5-35B-A3B's config carries an empty mlp_only_layers.
    assert Qwen3_5MoeConfig.from_hf(_config(mlp_only_layers=[])) == cfg


@pytest.mark.parametrize(
    ("config", "match"),
    [
        pytest.param({**QWEN3_6_35B_A3B_CONFIG, "model_type": "qwen3_5"}, "model_type", id="type"),
        pytest.param(_config(model_type="qwen3_5_text"), "model_type", id="text-model-type"),
        pytest.param(_config(attention_bias=True), "attention_bias", id="attention-bias"),
        pytest.param(_config(attn_output_gate=False), "attn_output_gate", id="ungated"),
        pytest.param(_config(mlp_only_layers=[0]), "mlp_only_layers", id="dense-layers"),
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
        pytest.param(_config(num_hidden_layers=39), "layer_types", id="layer-count"),
        pytest.param(
            _config(layer_types=["sliding_attention"] * 40), "layer_types", id="layer-type"
        ),
        pytest.param(_config(linear_value_head_dim=64), "square", id="non-square-state"),
        pytest.param(_config(hidden_act="gelu"), "hidden_act", id="activation"),
        pytest.param(_config(mamba_ssm_dtype="bfloat16"), "mamba_ssm_dtype", id="state-dtype"),
        pytest.param(
            {**_config(), "quantization_config": {}}, "quantization_config", id="quantized"
        ),
        pytest.param(_config(num_key_value_heads=3), "num_key_value_heads", id="gqa-heads"),
        pytest.param(_config(linear_num_key_heads=20), "linear_num_key_heads", id="gdn-heads"),
        pytest.param(_config(num_experts_per_tok=257), "num_experts_per_tok", id="top-k"),
        pytest.param(
            _config(rope_parameters={**_TEXT["rope_parameters"], "mrope_section": [11, 11, 11]}),
            "does not cover",
            id="mrope-section",
        ),
    ],
)
def test_config_refuses_what_the_model_does_not_compute(config, match):
    with pytest.raises(ValueError, match=match):
        Qwen3_5MoeConfig.from_hf(config)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """The small model's checkpoint directory."""
    path = tmp_path_factory.mktemp("qwen3_5_moe-small")
    write_checkpoint(path, _SMALL, random_checkpoint(_SMALL, seed=0))
    return path


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        pytest.param("model.language_model.rotary_emb.inv_freq", "unused checkpoint", id="model"),
        pytest.param("model.language_model.layers.2.mlp.bias", "unused checkpoint", id="layer-2"),
        pytest.param("model.language_model.layers.1.mlp.bias", "unused", id="in-moe"),
        pytest.param("model.language_model.layers.1.self_attn.bias", "layer 1: unused", id="attn"),
    ],
)
def test_from_pretrained_refuses_a_tensor_it_does_not_read(tmp_path, extra, match):
    """A tensor the text decoder has no place for is refused, not dropped; the vision and MTP
    tensors every checkpoint carries are skipped."""
    tensors = random_checkpoint(_TINY, seed=0)
    tensors[extra] = torch.zeros(1, dtype=torch.bfloat16)
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Qwen3_5MoeForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_refuses_a_checkpoint_missing_a_layer(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    layer = "model.language_model.layers.1."
    write_checkpoint(tmp_path, _TINY, {n: t for n, t in tensors.items() if not n.startswith(layer)})
    with pytest.raises(ValueError, match="holds no tensors of layers \\[1\\]"):
        Qwen3_5MoeForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


@pytest.mark.parametrize(
    ("missing", "match"),
    [
        pytest.param("self_attn.k_norm.weight", "layer 1: missing tensor", id="attention"),
        pytest.param("mlp.experts.down_proj", "missing \\['experts.down_proj'\\]", id="experts"),
    ],
)
def test_from_pretrained_refuses_a_layer_missing_some_tensors(tmp_path, missing, match):
    tensors = random_checkpoint(_TINY, seed=0)
    del tensors[f"model.language_model.layers.1.{missing}"]
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Qwen3_5MoeForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_skips_the_vision_and_mtp_tensors(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    assert any(n.startswith("model.visual.") for n in tensors)
    assert any(n.startswith("mtp.") for n in tensors)
    write_checkpoint(tmp_path, _TINY, tensors)
    model = Qwen3_5MoeForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)
    assert model.lm_head.shape == (64, 64)
    assert model.layers[0].mlp.gate_up.shape == (2, 128, 64)


# Per request: the lengths of the calls that prefill it, then the decode steps. GDNFwdOp splits
# each call into 64-token chunks from its first token: 130 is 64 + 64 + 2, 67 is 64 + 3, and 64 is
# one whole chunk. The 64-row KV-cache pages count from position 0, so the 67- and 64-token calls
# start mid-page, at 130 and 197. The 2100-token prefill runs 32 whole chunks and a 52-token tail,
# so the recurrent state's rounding builds up over a long walk.
_REQUESTS = {
    "short": ([5], 6),
    "chunked-prefill": ([130, 67, 64], 4),
    "long": ([2100], 3),
}


@pytest.mark.sm90
@pytest.mark.parametrize(("chunks", "decode_steps"), list(_REQUESTS.values()), ids=list(_REQUESTS))
def test_layers_logits_and_state_match_hf(checkpoint, chunks, decode_steps):
    """Every layer's output and the logits over every call, then the decoding state."""
    # Holds the longest request, 2103 tokens: the 2100-token prefill and three decode steps.
    mine = Qwen3_5MoeForCausalLM.from_pretrained(
        checkpoint, device=run_device(), max_seq_len=2304, cuda_graph=False
    )
    records = [[] for _ in mine.layers]
    mine.layers = [
        Recorded(layer, lambda out, *_, r=r: r.append(out[0].float() + out[1].float()))
        for layer, r in zip(mine.layers, records, strict=True)
    ]
    lengths = chunks + [1] * decode_steps
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, sum(lengths)), generator=g)
    ids = ids.to(run_device())
    with torch_paths() as ran:
        exact, rounded = (
            ReferenceRequest(reference_model(checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        logits = ([], [], [])
        layers = [([], [], []) for _ in mine.layers]
        start = 0
        for n in lengths:
            step = ids[:, start : start + n]
            for out, model in zip(logits, (mine, exact, rounded), strict=True):
                out.append(model(step, start))
            for i, (actual, expected, rnd) in enumerate(layers):
                actual.append(records[i].pop())
                expected.append(exact.layers[i][0])
                rnd.append(rounded.layers[i][0])
            start += n
    assert ran["torch_chunk_gated_delta_rule"] == 2 * 3 * len(chunks)
    assert ran["torch_recurrent_gated_delta_rule"] == 2 * 3 * decode_steps
    assert ran["causal_conv1d_fn"] == 2 * 3 * len(chunks)
    assert ran["causal_conv1d_update"] == 2 * 3 * decode_steps
    assert ran["eager_attention_forward"] == 2 * len(lengths)
    for i, outs in enumerate(layers):
        check_within_rounding(*outs, f"layer {i} outputs")
    check_within_rounding(*logits, "logits")
    for i, layer in enumerate(mine.layers):
        mixer = layer.mixer
        states = [ref.cache.layers[i] for ref in (exact, rounded)]
        if isinstance(mixer, GatedDeltaNet):
            width = mixer.conv_state.shape[-1]
            check_within_rounding(
                [mixer.state], *([s.recurrent_states[0]] for s in states), f"layer {i} GDN state"
            )
            check_within_rounding(
                [mixer.conv_state],
                *([s.conv_states[0][..., -width:]] for s in states),
                f"layer {i} conv state",
            )
        else:
            for name, cache in (("keys", mixer.k_cache), ("values", mixer.v_cache)):
                ours = cache.flatten(0, 1)[:start].permute(1, 0, 2)
                check_within_rounding(
                    [ours], *([getattr(s, name)[0]] for s in states), f"layer {i} cached {name}"
                )


@pytest.mark.sm90
def test_generate_takes_the_hf_argmax(checkpoint):
    """``generate`` from a three-token prompt: each token's HF float32 logit, given the tokens
    before it, is the HF float32 maximum to within twice HF bfloat16's largest logit error."""
    check_generate_takes_the_hf_argmax(
        Qwen3_5MoeForCausalLM,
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
    second, after a chunked prefill, replays the graph the first captured. The first decode
    step captures the graph and every later one replays it."""
    eager, graph = (
        Qwen3_5MoeForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=256, cuda_graph=cuda_graph
        )
        for cuda_graph in (False, True)
    )
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, 256), generator=g)
    ids = ids.to(run_device())
    requests = ([3] + [1] * 70, [70, 60] + [1] * 6)
    for lengths in requests:
        logits, start = {}, 0
        for n in lengths:
            step = ids[:, start : start + n]
            logits[start] = eager(step, start), graph(step, start)
            start += n
        for start, (expected, actual) in logits.items():
            assert torch.equal(actual, expected), f"call at position {start}"
    decode_steps = sum(lengths.count(1) for lengths in requests)
    assert graph_calls == {"capture_end": 1, "replay": decode_steps - 1}


@pytest.mark.sm90
def test_a_request_starts_from_cleared_states(checkpoint):
    """A request after another on the same model returns, call by call, the logits a fresh
    model returns for it, bitwise: its start clears the Gated DeltaNet states the request
    before it left."""
    used, fresh = (
        Qwen3_5MoeForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=64, cuda_graph=False
        )
        for _ in range(2)
    )
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (2, 9), generator=g)
    first, second = ids.to(run_device()).split(1)
    used(first[:, :8], 0)
    used(first[:, 8:], 8)
    for step, start in ((second[:, :8], 0), (second[:, 8:], 8)):
        assert torch.equal(used(step, start), fresh(step, start)), f"call at position {start}"


@pytest.mark.sm90
def test_the_throughput_row_times_the_small_model():
    """The nightly's whole-model row, which Qwen3.8-27B shares, runs on a small config and
    reports a positive rate for each prefill length and each decode context."""
    from models.causal_lm import indexed_device
    from scripts.model_throughput_rows.common import RunSizes
    from scripts.model_throughput_rows.qwen3_5_moe import ROWS

    device = indexed_device(run_device())
    with torch.inference_mode(), torch.accelerator.device_index(device.index):
        result = ROWS["qwen3_5_moe"](
            device, RunSizes(prefill_lengths=(3, 5), decode_steps=2), published=_SMALL
        )
    assert result["run"] == "whole model"
    assert set(result["prefill_tokens_per_s"]) == {"3", "5"}
    assert set(result["decode_tokens_per_s"]) == {"3", "5"}
    assert (
        min(*result["prefill_tokens_per_s"].values(), *result["decode_tokens_per_s"].values()) > 0
    )
