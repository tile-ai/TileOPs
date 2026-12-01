"""Glm5NextForCausalLM against Hugging Face transformers' ``glm5_next`` text model run on torch only.

A four-layer model at GLM-5.3-Flash's widths, on random weights, is loaded by both: KDA with a
dense MLP, then sparse attention, KDA and sparse attention again, each with routed experts.
HF runs in float32, the truth, and in bfloat16; ``check_within_rounding`` bounds this model's
L2 distance from HF float32 over all calls by twice HF bfloat16's.
"""

import pytest
import torch

from models.glm5_next import Glm5NextConfig, Glm5NextForCausalLM
from models.glm5_next.layers import Indexer, KimiDeltaAttention
from tests.models.conftest import Recorded
from workloads.device import run_device
from workloads.models.checkpoint import write_checkpoint
from workloads.models.glm5_next import (
    GLM5_3_FLASH_CONFIG,
    ReferenceRequest,
    random_checkpoint,
    reference_model,
    torch_paths,
)
from workloads.models.rounding import check_argmax_within_rounding, check_within_rounding

pytestmark = pytest.mark.nightly

_TEXT = GLM5_3_FLASH_CONFIG["text_config"]
_KDA, _DSA = "linear_attention", "deepseek_sparse_attention"


def _config(**text_changes) -> dict:
    return {**GLM5_3_FLASH_CONFIG, "text_config": {**_TEXT, **text_changes}}


def _layers(types: list[str], mlps: list[str], linear: dict | None = None, **text_changes) -> dict:
    """A config of the layers ``types`` with the MLPs ``mlps``; ``linear`` changes the
    ``linear_attn_config``."""
    linear = {
        **_TEXT["linear_attn_config"],
        **(linear or {}),
        "kda_layers": [i for i, t in enumerate(types) if t == _KDA],
        "full_attn_layers": [i for i, t in enumerate(types) if t == _DSA],
    }
    return _config(
        num_hidden_layers=len(types),
        layer_types=types,
        indexer_types=["full"] * len(types),
        mlp_layer_types=mlps,
        linear_attn_config=linear,
        pad_token_id=0,
        eos_token_id=[1],
        **text_changes,
    )


# Sixteen experts, eight of them routed to: every expert GEMM serves several tokens' rows.
_SMALL = _layers(
    [_KDA, _DSA, _KDA, _DSA],
    ["dense", "sparse", "sparse", "sparse"],
    vocab_size=1024,
    n_routed_experts=16,
)
# Two layers at narrow widths, for the loader's refusals; no kernel runs on them. Each FP8
# projection keeps whole 128 x 128 scale blocks, the four heads' 32-wide rows filling one.
_TINY = _layers(
    [_KDA, _DSA],
    ["dense", "sparse"],
    vocab_size=64,
    hidden_size=128,
    intermediate_size=128,
    moe_intermediate_size=128,
    q_lora_rank=128,
    kv_lora_rank=128,
    num_attention_heads=4,
    num_key_value_heads=4,
    qk_nope_head_dim=32,
    qk_head_dim=32,
    v_head_dim=32,
    index_n_heads=2,
    index_head_dim=32,
    n_routed_experts=2,
    num_experts_per_tok=1,
    linear={"num_heads": 2, "head_dim": 32},
)


def test_config_reads_the_published_config():
    cfg = Glm5NextConfig.from_hf(GLM5_3_FLASH_CONFIG)
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size) == (45, 4096, 154880)
    assert cfg.layer_types.count(_DSA) == 11
    assert cfg.layer_types[3] == _DSA
    assert cfg.mlp_layer_types.count("dense") == 3
    assert (cfg.index_topk, cfg.index_kpool, cfg.linear_lower_bound) == (2048, 4, -5.0)
    assert cfg.eos_token_id == (154820, 154827, 154829)
    all_kda = _config(
        layer_types=[_KDA] * cfg.num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        v_head_dim=48,
    )
    assert Glm5NextConfig.from_hf(all_kda).v_head_dim == 48
    assert Glm5NextConfig.from_hf(_TEXT) == cfg
    # transformers' own spellings of the sparse layers, its default forget-gate bound and an
    # index_topk_pattern of full layers only.
    spellings = iter(["indexed_attention", "full_attention"] * 6)
    hf_spelling = [t if t == _KDA else next(spellings) for t in _TEXT["layer_types"]]
    linear = {k: v for k, v in _TEXT["linear_attn_config"].items() if k != "gate_lower_bound"}
    assert (
        Glm5NextConfig.from_hf(_config(layer_types=hf_spelling, linear_attn_config=linear)) == cfg
    )
    assert Glm5NextConfig.from_hf(_config(indexer_types=None, index_topk_pattern="F" * 45)) == cfg
    # With the default offset, frequency two shares top-k only on KDA layers.
    assert Glm5NextConfig.from_hf(_config(indexer_types=None, index_topk_freq=2)) == cfg
    late = _config(indexer_types=None, index_topk_freq=2, index_skip_topk_offset=100)
    assert Glm5NextConfig.from_hf(late) == cfg
    lower = Glm5NextConfig.from_hf(_config(linear_attn_config=linear, linear_lower_bound=-3.0))
    assert lower.linear_lower_bound == -3.0
    safe_gate = {**linear, "gate_lower_bound": None}
    assert Glm5NextConfig.from_hf(_config(linear_attn_config=safe_gate)).linear_lower_bound == -5.0


@pytest.mark.parametrize(
    ("config", "match"),
    [
        pytest.param({**GLM5_3_FLASH_CONFIG, "model_type": "glm5"}, "model_type", id="model-type"),
        pytest.param(_config(model_type="glm4_moe"), "model_type", id="text-model-type"),
        pytest.param(
            {**GLM5_3_FLASH_CONFIG, "quantization_config": {"quant_method": "fp8", "fmt": "e5m2"}},
            "quantization_config",
            id="fp8-format",
        ),
        pytest.param(
            {
                **GLM5_3_FLASH_CONFIG,
                "quantization_config": {
                    **GLM5_3_FLASH_CONFIG["quantization_config"],
                    "weight_block_size": [1, 128],
                },
            },
            "quantization_config",
            id="fp8-blocks",
        ),
        pytest.param(_config(attention_bias=True), "attention_bias", id="attention-bias"),
        pytest.param(_config(hidden_act="gelu"), "hidden_act", id="activation"),
        pytest.param(_config(tie_word_embeddings=True), "tie_word_embeddings", id="tied"),
        pytest.param(_config(dtype="float16"), "dtype", id="dtype"),
        pytest.param(_config(mhc=False), "mhc", id="no-mhc"),
        pytest.param(_config(qk_rope_head_dim=64), "qk_rope_head_dim", id="rope"),
        pytest.param(
            _config(indexer_types=["full", "shared"] * 22 + ["full"]),
            "indexer_types",
            id="shared-top-k",
        ),
        pytest.param(
            _config(indexer_types=["shared"]),
            "indexer_types",
            id="missing-sparse-indexer-types",
        ),
        pytest.param(_config(index_kpool_compress=False), "index_kpool_compress", id="no-pool"),
        pytest.param(
            _config(index_kpool_always_select_tail=False),
            "index_kpool_always_select_tail",
            id="no-tail",
        ),
        pytest.param(_config(scoring_func="softmax"), "scoring_func", id="router-scores"),
        pytest.param(_config(n_group=8, topk_group=4), "n_group", id="grouped-router"),
        pytest.param(_config(norm_topk_prob=False), "norm_topk_prob", id="unnormalized"),
        pytest.param(_config(moe_router_dtype="bfloat16"), "moe_router_dtype", id="router-dtype"),
        pytest.param(_config(num_key_value_heads=8), "num_key_value_heads", id="gqa"),
        pytest.param(
            _config(
                linear_attn_config={
                    **_TEXT["linear_attn_config"],
                    "gate_lower_bound": None,
                    "safe_gate": False,
                }
            ),
            "gate_lower_bound",
            id="unbounded-gate",
        ),
        pytest.param(
            _config(indexer_types=None, index_topk_freq=2, index_skip_topk_offset=1),
            "indexer_types",
            id="top-k-freq",
        ),
        pytest.param(
            _config(
                layer_types=["indexed_attention" if t == _DSA else t for t in _TEXT["layer_types"]],
                indexer_types=None,
                index_topk_pattern="FS" * 22 + "F",
            ),
            "indexer_types",
            id="top-k-pattern",
        ),
        pytest.param(
            _config(
                indexer_types=None, index_topk_pattern=["full"] * 3 + ["shared"] + ["full"] * 41
            ),
            "indexer_types",
            id="top-k-pattern-list",
        ),
        pytest.param(_config(topk_method="greedy"), "topk_method", id="router-method"),
        pytest.param(
            {
                **GLM5_3_FLASH_CONFIG,
                "quantization_config": {
                    **GLM5_3_FLASH_CONFIG["quantization_config"],
                    "quant_method": "awq",
                },
            },
            "quantization_config",
            id="quant-method",
        ),
        pytest.param(
            {
                **GLM5_3_FLASH_CONFIG,
                "quantization_config": {
                    **GLM5_3_FLASH_CONFIG["quantization_config"],
                    "activation_scheme": "static",
                },
            },
            "quantization_config",
            id="static-activations",
        ),
        pytest.param(
            _config(mlp_layer_types=["dense"] * 3 + ["parallel"] * 42), "layer_types", id="mlp-type"
        ),
        pytest.param(_config(num_experts_per_tok=289), "num_experts_per_tok", id="top-k-experts"),
        pytest.param(_config(num_hidden_layers=44), "layer_types", id="layer-count"),
        pytest.param(
            _config(layer_types=["sliding_attention"] * 45), "layer_types", id="layer-type"
        ),
        pytest.param(_config(index_topk=2050), "pools", id="ragged-top-k"),
        pytest.param(_config(q_lora_rank=1500), "multiples", id="ragged-fp8"),
        pytest.param(
            _config(num_attention_heads=4, num_key_value_heads=4, v_head_dim=48),
            "o_proj input width",
            id="ragged-fp8-o-proj",
        ),
    ],
)
def test_config_refuses_what_the_model_does_not_compute(config, match):
    with pytest.raises(ValueError, match=match):
        Glm5NextConfig.from_hf(config)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """The small model's checkpoint directory."""
    path = tmp_path_factory.mktemp("glm5_next-small")
    write_checkpoint(path, _SMALL, random_checkpoint(_SMALL, seed=0))
    return path


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        pytest.param("model.language_model.layers.3.mlp.bias", "unused checkpoint", id="layer-3"),
        pytest.param("model.language_model.layers.1.mlp.bias", "layer 1: unused", id="in-layer"),
    ],
)
def test_from_pretrained_refuses_a_tensor_it_does_not_read(tmp_path, extra, match):
    """A tensor the text decoder has no place for is refused, not dropped; the vision tensors
    and the MTP layer's, numbered after the decoder's layers, are skipped."""
    tensors = random_checkpoint(_TINY, seed=0)
    tensors[extra] = torch.zeros(1, dtype=torch.bfloat16)
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


@pytest.mark.parametrize(
    ("missing", "match"),
    [
        pytest.param(
            "self_attn.indexer.k_norm.bias",
            "layer 1: missing tensor 'self_attn.indexer.k_norm.bias'",
            id="tensor",
        ),
        pytest.param("mlp.experts.1.gate_proj.weight", "layer 1: missing tensor", id="expert"),
    ],
)
def test_from_pretrained_refuses_a_layer_missing_some_tensors(tmp_path, missing, match):
    tensors = random_checkpoint(_TINY, seed=0)
    del tensors[f"model.language_model.layers.1.{missing}"]
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_refuses_experts_the_router_does_not_name(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    expert = "model.language_model.layers.1.mlp.experts.1."
    write_checkpoint(
        tmp_path, _TINY, {n: t for n, t in tensors.items() if not n.startswith(expert)}
    )
    with pytest.raises(ValueError, match="do not match the router"):
        Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_skips_the_vision_and_mtp_tensors(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    assert any(n.startswith("model.visual.") for n in tensors)
    assert any(n.startswith("model.language_model.layers.2.") for n in tensors)
    write_checkpoint(tmp_path, _TINY, tensors)
    model = Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)
    assert model.lm_head.shape == (64, 128)


# Per request: the lengths of the calls that prefill it, then the decode steps. The indexer
# pools every 4 positions: the 130- and 67-token chunks end mid-pool, at 130 and 197, so the
# pooling ring carries partial pools across calls, and the 63-token chunk ends at 260 on a pool boundary.
# The 2100-token prefill closes 525 pools: from position 2051 on, a query sees more than the 512
# pools it selects; its fourth decode step, at 2103, closes a pool.
_REQUESTS = {
    "short": ([5], 6),
    "chunked-prefill": ([130, 67, 63], 4),
    "long": ([2100], 4),
}


def _selected(indices: torch.Tensor) -> list[set[int]]:
    """Each query's selected key positions, from ``[1, T, (1,) W]`` -1-padded indices."""
    rows = indices.reshape(indices.shape[1], -1).tolist()
    return [{i for i in row if i >= 0} for row in rows]


def _check_selections(mine: list, theirs: list, starts: list[int], kpool: int, pools: int) -> None:
    """Assert each query's selected positions equal HF's where the query sees at most
    ``pools`` closed pools, and differ by at most two pools per query on average where it
    chooses among more: near ties in the float32 scores may cross the cut."""
    differing = choosing = 0
    for ours, ref, start in zip(mine, theirs, starts, strict=True):
        for t, (a, b) in enumerate(zip(_selected(ours), _selected(ref), strict=True)):
            if (start + t + 1) // kpool <= pools:
                assert a == b, f"position {start + t}: selections differ"
            else:
                choosing += 1
                differing += len(a - b)
    assert differing <= 2 * kpool * choosing, (
        f"{differing / kpool:.1f} selected pools over {choosing} choosing queries differ "
        "from HF's, bound 2 per query"
    )


@pytest.mark.sm90
@pytest.mark.parametrize(("chunks", "decode_steps"), list(_REQUESTS.values()), ids=list(_REQUESTS))
def test_layers_logits_and_state_match_hf(checkpoint, chunks, decode_steps, monkeypatch):
    """Every layer's output streams and the logits over every call, the indexers' selections,
    then the decoding state. The indexers score at most 2^22 values at once, so the 2100-token
    prefill's 525 pools take its queries in chunks of 249."""
    monkeypatch.setattr(Indexer, "score_elements", 1 << 22)
    # Holds the longest request, 2104 tokens: the 2100-token prefill and four decode steps.
    mine = Glm5NextForCausalLM.from_pretrained(
        checkpoint, device=run_device(), max_seq_len=2304, cuda_graph=False
    )
    records = [[] for _ in mine.layers]
    mine.layers = [
        Recorded(layer, lambda out, *_, r=r: r.append(out.unsqueeze(0).float()))
        for layer, r in zip(mine.layers, records, strict=True)
    ]
    selections = {i: [] for i, layer in enumerate(mine.layers) if hasattr(layer.mixer, "indexer")}
    for i, record in selections.items():
        mixer = mine.layers[i].mixer
        mixer.indexer = Recorded(mixer.indexer, lambda out, *_, r=record: r.append(out))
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
        hf_selections = {i: [] for i in selections}
        starts = []
        start = 0
        for n in lengths:
            step = ids[:, start : start + n]
            for out, model in zip(logits, (mine, exact, rounded), strict=True):
                out.append(model(step, start))
            for i, (actual, expected, rnd) in enumerate(layers):
                actual.append(records[i].pop())
                expected.append(exact.layers[i])
                rnd.append(rounded.layers[i])
            for i, record in hf_selections.items():
                record.append(exact.selections[i])
            starts.append(start)
            start += n
    kda_layers = sum(isinstance(layer.mixer, KimiDeltaAttention) for layer in mine.layers)
    assert ran["chunk_kimi_delta_attention"] == 2 * kda_layers * len(chunks)
    assert ran["recurrent_kimi_delta_attention"] == 2 * kda_layers * decode_steps
    assert ran["causal_conv1d_fn"] == 2 * kda_layers * len(chunks)
    assert ran["causal_conv1d_update"] == 2 * kda_layers * decode_steps
    assert ran["eager_attention_forward"] == 2 * len(selections) * len(lengths)
    for i, outs in enumerate(layers):
        check_within_rounding(*outs, f"layer {i} outputs")
    check_within_rounding(*logits, "logits")
    cfg = mine.config
    for i, record in selections.items():
        _check_selections(
            record, hf_selections[i], starts, cfg.index_kpool, cfg.index_topk // cfg.index_kpool
        )
    for i, layer in enumerate(mine.layers):
        mixer = layer.mixer
        states = [ref.cache.layers[i] for ref in (exact, rounded)]
        if isinstance(mixer, KimiDeltaAttention):
            width = mixer.conv_state.shape[-1]
            check_within_rounding(
                [mixer.state], *([s.recurrent_states[0]] for s in states), f"layer {i} KDA state"
            )
            check_within_rounding(
                [mixer.conv_state],
                *([s.conv_states[0][..., -width:]] for s in states),
                f"layer {i} conv state",
            )
        else:
            check_within_rounding(
                [mixer.cache[:start]],
                *([s.keys[0, 0, :start]] for s in states),
                f"layer {i} cached latents",
            )


@pytest.mark.sm90
def test_generate_takes_the_hf_argmax(checkpoint):
    """``generate`` from a three-token prompt: each token's HF float32 logit, given the tokens
    before it, is the HF float32 maximum to within twice HF bfloat16's largest logit error."""
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(0, _SMALL["text_config"]["vocab_size"], (3,), generator=g).tolist()
    mine = Glm5NextForCausalLM.from_pretrained(checkpoint, device=run_device(), max_seq_len=64)
    out = mine.generate(prompt, 12, eos_token_id=-1)
    with torch_paths():
        exact, rounded = (
            ReferenceRequest(reference_model(checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        ids = torch.tensor([prompt + out[:-1]], device=run_device())
        steps = [(ids[:, : len(prompt)], 0)]
        steps += [(ids[:, pos : pos + 1], pos) for pos in range(len(prompt), ids.shape[1])]
        for token, (step, pos) in zip(out, steps, strict=True):
            check_argmax_within_rounding(
                token, exact(step, pos)[0], rounded(step, pos)[0], f"position {pos}"
            )


@pytest.mark.sm90
def test_decode_replays_the_eager_step_bitwise(checkpoint, graph_calls):
    """Decode steps replayed from CUDA graphs return the eager step's logits bitwise, each kept
    past the steps after it, over two requests: the first, from a one-token prompt, decodes
    before any pool closes, as a step that closes one and as one that does not; the second,
    after a chunked prefill, replays the graphs the first captured. Each of the three phases
    is captured once, by its first decode step, and replayed by every later one."""
    eager, graph = (
        Glm5NextForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=256, cuda_graph=cuda_graph
        )
        for cuda_graph in (False, True)
    )
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, 256), generator=g)
    ids = ids.to(run_device())
    requests = ([1] + [1] * 70, [70, 61] + [1] * 6)
    for lengths in requests:
        logits, start = {}, 0
        for n in lengths:
            step = ids[:, start : start + n]
            logits[start] = eager(step, start), graph(step, start)
            start += n
        for start, (expected, actual) in logits.items():
            assert torch.equal(actual, expected), f"call at position {start}"
    decode_steps = sum(lengths.count(1) for lengths in requests) - 1
    assert graph_calls == {"capture_end": 3, "replay": decode_steps - 3}


@pytest.mark.sm90
def test_a_layer_by_layer_run_gives_the_forward_logits(checkpoint):
    """The nightly's layer-by-layer timing (``scripts/model_throughput.py``) runs what
    ``forward`` runs: with each layer filled, run over the prefills and decode steps, and dropped
    before the next, its logits of each prefill length and of every decode step equal
    ``forward``'s."""
    from safetensors.torch import load_file

    from models.glm5_next.loader import load_outside
    from scripts.model_throughput import _sample_layer, _sample_outside, glm_layer_by_layer

    lengths, decode_steps = (5, 12), 6
    max_seq_len = lengths[-1] + decode_steps
    whole = Glm5NextForCausalLM.from_pretrained(
        checkpoint, device=run_device(), max_seq_len=max_seq_len, cuda_graph=False
    )
    alone = Glm5NextForCausalLM(whole.config, device=whole.device, max_seq_len=max_seq_len)
    tensors = {
        name: value
        for shard in checkpoint.glob("*.safetensors")
        for name, value in load_file(shard).items()
    }
    load_outside(alone, _sample_outside(tensors, alone.device))
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(whole.config.vocab_size, (1, max_seq_len), generator=generator).to(
        alone.device
    )
    prompt, tokens = ids[:, : lengths[-1]], ids[:, lengths[-1] :].split(1, dim=1)
    with torch.accelerator.device_index(alone.device.index), torch.inference_mode():
        prefill, decode, prefill_logits, decode_logits = glm_layer_by_layer(
            alone, lambda i: _sample_layer(tensors, i, alone.device), prompt, tokens, lengths
        )
    assert set(prefill_logits) == set(lengths)
    for n in lengths:
        torch.testing.assert_close(prefill_logits[n], whole(prompt[:, :n], 0), atol=0, rtol=0)
    expected = [whole(token, lengths[-1] + i) for i, token in enumerate(tokens)]
    for actual, reference in zip(decode_logits, expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert alone.layers == [None] * whole.config.num_hidden_layers
    assert set(prefill) == set(lengths) and min(prefill.values()) > 0 and decode > 0
