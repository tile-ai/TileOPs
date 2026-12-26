"""Glm5NextForCausalLM and Glm5NextForConditionalGeneration against Hugging Face transformers'
``glm5_next`` model run on torch only.

A four-layer text model at GLM-5.3-Flash's widths, on random weights, is loaded by both: KDA with
a dense MLP, then sparse attention, KDA and sparse attention again, each with routed experts; the
multimodal model adds the published vision encoder, also on random weights. HF runs in float32,
the truth, and in bfloat16; ``check_within_rounding`` bounds this model's L2 distance from HF
float32 over all calls by twice HF bfloat16's.
"""

import itertools

import pytest
import torch

from tests.models.conftest import (
    Recorded,
    assisted_draft,
    check_generate_takes_the_hf_argmax,
    check_request_after_another,
    delay_side_streams,
    verified,
)
from tileops.models.glm5_next import (
    Glm5NextConfig,
    Glm5NextForCausalLM,
    Glm5NextForConditionalGeneration,
    Glm5NextMultimodalConfig,
)
from tileops.models.glm5_next.layers import Indexer, KimiDeltaAttention, Step
from workloads.device import run_device
from workloads.models.checkpoint import dequant_blocks, read_tensors, write_checkpoint
from workloads.models.glm5_next import (
    GLM5_3_FLASH_CONFIG,
    GLM5_3_FLASH_VISION_CONFIG,
    ReferenceDraft,
    ReferenceRequest,
    mtp_reference_model,
    multimodal_reference_model,
    random_checkpoint,
    random_vision_checkpoint,
    reference_model,
    torch_paths,
    vision_reference_model,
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
    assert cfg.num_nextn_predict_layers == 1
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
        pytest.param("mlp.experts.1.", "layer 1: missing tensor 'mlp.experts.1.", id="expert"),
    ],
)
def test_from_pretrained_refuses_a_layer_missing_some_tensors(tmp_path, missing, match):
    prefix = f"model.language_model.layers.1.{missing}"
    tensors = {
        n: t for n, t in random_checkpoint(_TINY, seed=0).items() if not n.startswith(prefix)
    }
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)


def test_from_pretrained_skips_the_vision_and_mtp_tensors(tmp_path):
    tensors = random_checkpoint(_TINY, seed=0)
    assert any(n.startswith("model.visual.") for n in tensors)
    assert any(n.startswith("model.language_model.layers.2.") for n in tensors)
    write_checkpoint(tmp_path, _TINY, tensors)
    model = Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)
    assert model._lm_head.shape == (64, 128)


@pytest.mark.parametrize(
    ("mtp_tensors", "extra", "match"),
    [
        pytest.param(False, None, "layer 2: missing tensor 'enorm.weight'", id="no-mtp-layer"),
        pytest.param(True, "mlp.bias", "layer 2: unused", id="unused"),
    ],
)
def test_from_pretrained_refuses_an_mtp_layer_it_cannot_fill(tmp_path, mtp_tensors, extra, match):
    """With ``mtp``, the MTP layer's tensors are read as a layer's: the stand-in of a checkpoint
    without them, and a tensor the layer has no place for, are refused."""
    tensors = random_checkpoint(_TINY, seed=0, mtp=mtp_tensors)
    if extra:
        tensors[f"model.language_model.layers.2.{extra}"] = torch.zeros(1, dtype=torch.bfloat16)
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64, mtp=True)


def test_from_pretrained_reads_the_mtp_layer_on_request(tmp_path):
    """The MTP layer is built and read with ``mtp`` only, and only for a config that has one."""
    write_checkpoint(tmp_path, _TINY, random_checkpoint(_TINY, seed=0, mtp=True))
    with_mtp = Glm5NextForCausalLM.from_pretrained(
        tmp_path, device=run_device(), max_seq_len=64, mtp=True
    )
    assert with_mtp._mtp.eh_proj.shape == (128, 256)
    assert with_mtp._mtp.mlp.w13.shape[0] == 2
    without = Glm5NextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=64)
    assert without._mtp is None
    none = Glm5NextConfig.from_hf(
        _layers([_KDA, _DSA], ["dense", "sparse"], num_nextn_predict_layers=0)
    )
    with pytest.raises(ValueError, match="one MTP layer, the config has 0"):
        Glm5NextForCausalLM(none, device=run_device(), max_seq_len=64, mtp=True)


# Per request: the lengths of the calls that prefill it, then the decode steps. The indexer
# pools every 4 positions: the 130- and 67-token chunks end mid-pool, at 130 and 197, so the
# pooling ring carries partial pools across calls; the 63-token chunk ends on a pool boundary.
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
    then the decoding state. The indexers score at most 2^17 values at once, so the 2100-token
    prefill's 525 pools take its queries in chunks of 249."""
    monkeypatch.setattr(Indexer, "score_elements", 1 << 17)
    # Holds the longest request, 2104 tokens: the 2100-token prefill and four decode steps.
    mine = Glm5NextForCausalLM.from_pretrained(
        checkpoint, device=run_device(), max_seq_len=2304, cuda_graph=False
    )
    records = [[] for _ in mine._layers]
    mine._layers = [
        Recorded(layer, lambda out, ops, *_, r=r: r.append(ops.hc_post(*out).unsqueeze(0).float()))
        for layer, r in zip(mine._layers, records, strict=True)
    ]
    selections = {i: [] for i, layer in enumerate(mine._layers) if hasattr(layer.mixer, "indexer")}
    for i, record in selections.items():
        mixer = mine._layers[i].mixer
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
        layers = [([], [], []) for _ in mine._layers]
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
    kda_layers = sum(isinstance(layer.mixer, KimiDeltaAttention) for layer in mine._layers)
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
    for i, layer in enumerate(mine._layers):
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
    check_generate_takes_the_hf_argmax(
        Glm5NextForCausalLM,
        checkpoint,
        _SMALL["text_config"]["vocab_size"],
        ReferenceRequest,
        reference_model,
        torch_paths,
    )


def test_a_step_moves_under_another_default_device():
    """A step moved to a later position rewrites its tensors on their device whatever torch's
    default device is, as when an earlier test in the process left it on the CPU."""
    device = torch.device(run_device())
    step = Step.build(5, 2, 4, device)
    with torch.device("cpu"):
        moved = step.moved_to(7)
    assert moved.positions is step.positions and moved.positions.device.type == device.type
    assert moved.positions.tolist() == [7, 8] and moved.starts.tolist() == [7]
    assert moved.pools_seen.tolist() == [[2, 2]]


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("mtp", "delayed"),
    [(False, None), (True, None), (False, 0), (False, 1), (False, 2)],
    ids=["decoder", "mtp", "late-side-0", "late-side-1", "late-side-2"],
)
def test_decode_replays_the_eager_step_bitwise(request, mtp, delayed, graph_calls, monkeypatch):
    """Decode steps replayed from CUDA graphs return the eager step's logits bitwise, each kept
    past the steps after it, over two requests: the first, from a one-token prompt, decodes
    before any pool closes, as a step that closes one and as one that does not; the second,
    after a chunked prefill, replays the graphs the first captured. Each of the three phases
    is captured once, by its first decode step, and replayed by every later one. With the MTP
    layer, the decode steps are incremental, whose two phases are before and after the first
    pool closes, and the replayed steps also keep the hidden states it reads: the draft after
    every call equals the eager model's bitwise, a draft after a decode step replaying a graph
    of its own phase. Delaying the blocks of any one side stream changes no result, so the
    current stream waits for each block it reads."""
    if delayed is not None:
        # The longest stretch runs from the sparse attention's first fork, through its
        # low-rank projections and the indexer's selection, to its last joins.
        delay_side_streams(monkeypatch, delayed)
    checkpoint = request.getfixturevalue("mtp_checkpoint" if mtp else "checkpoint")
    eager, graph = (
        Glm5NextForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=256, cuda_graph=cuda_graph, mtp=mtp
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
            if mtp:
                after = ids[:, start + 1 : start + n + 1]
                expected, actual = eager.draft(after, start), graph.draft(after, start)
                assert torch.equal(actual, expected), f"draft after the call at {start}"
            start += n
        for start, (expected, actual) in logits.items():
            assert torch.equal(actual, expected), f"call at position {start}"
    decode_steps = sum(lengths.count(1) for lengths in requests) - 1
    runs = 2 if mtp else 1
    phases = 4 if mtp else 3
    assert graph_calls == {"capture_end": phases, "replay": runs * decode_steps - phases}


@pytest.mark.sm90
@pytest.mark.parametrize("mtp", [False, True], ids=["decoder", "mtp"])
def test_a_request_after_another_matches_a_fresh_model(request, mtp):
    """A request after another on the same model returns, call by call, the logits and drafts a
    fresh model returns for it, bitwise. The first request leaves KDA states and KV and indexer
    pools behind; the second closes several pools again. With its MTP layer the model decodes
    through incremental calls, which the model without it does not make."""
    checkpoint = request.getfixturevalue("mtp_checkpoint" if mtp else "checkpoint")
    used, fresh = (
        Glm5NextForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=32, cuda_graph=False, mtp=mtp
        )
        for _ in range(2)
    )
    g = torch.Generator().manual_seed(4)
    vocab_size = _SMALL["text_config"]["vocab_size"]
    ids = torch.randint(0, vocab_size, (2, 13), generator=g).to(run_device())
    check_request_after_another(
        used, fresh, (ids[:1], [11, 1]), (ids[1:, :10], [3, 1, 1, 1, 1, 1, 1]), draft=mtp
    )


@pytest.mark.sm90
def test_a_layer_by_layer_run_gives_the_forward_logits(checkpoint):
    """The nightly's layer-by-layer timing (``scripts/model_throughput_rows``) runs what
    ``forward`` runs: with each layer filled, run over the prefills and decode steps, and dropped
    before the next, its logits of each prefill length and of every decode step equal
    ``forward``'s."""
    from scripts.model_throughput_rows.common import sample_layer, sample_outside
    from scripts.model_throughput_rows.glm5_next import glm_layer_by_layer
    from tileops.models.glm5_next.loader import load_outside

    lengths, decode_steps = (5, 12), 6
    max_seq_len = lengths[-1] + decode_steps
    whole = Glm5NextForCausalLM.from_pretrained(
        checkpoint, device=run_device(), max_seq_len=max_seq_len, cuda_graph=False
    )
    alone = Glm5NextForCausalLM(whole.config, device=whole.device, max_seq_len=max_seq_len)
    tensors = read_tensors(checkpoint, "cpu", ())
    load_outside(alone, sample_outside(tensors, alone.device))
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(whole.config.vocab_size, (1, max_seq_len), generator=generator).to(
        alone.device
    )
    prompt, tokens = ids[:, : lengths[-1]], ids[:, lengths[-1] :].split(1, dim=1)
    with torch.accelerator.device_index(alone.device.index), torch.inference_mode():
        prefill, decode, prefill_logits, decode_logits = glm_layer_by_layer(
            alone, lambda i: sample_layer(tensors, i, alone.device), prompt, tokens, lengths
        )
    assert set(prefill_logits) == set(lengths)
    for n in lengths:
        torch.testing.assert_close(prefill_logits[n], whole(prompt[:, :n], 0), atol=0, rtol=0)
    expected = [whole(token, lengths[-1] + i) for i, token in enumerate(tokens)]
    for actual, reference in zip(decode_logits, expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert alone._layers == [None] * whole.config.num_hidden_layers
    assert set(prefill) == set(lengths) and min(prefill.values()) > 0 and decode > 0


@pytest.mark.sm90
def test_fp8_kda_in_proj_matches_hf_with_those_projections_in_fp8(checkpoint, graph_calls):
    """With ``fp8_kda_in_proj``, the KDA input projections hold FP8 weights, which the default
    model keeps bfloat16, and the logits of a chunked prefill and of decode steps replayed from
    CUDA graphs are within rounding of HF's with those projections run as FP8 ones: HF's six
    projections hold the model's dequantized weight and quantize their inputs."""
    default, mine = (
        Glm5NextForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=160, fp8_kda_in_proj=fp8
        )
        for fp8 in (False, True)
    )
    for plain, layer in zip(default._layers, mine._layers, strict=True):
        if isinstance(layer.mixer, KimiDeltaAttention):
            assert plain.mixer.in_proj.dtype == torch.bfloat16
            assert layer.mixer.in_proj.weight.dtype == torch.float8_e4m3fn
    del default
    lengths = [70, 61] + [1] * 6
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, sum(lengths)), generator=g)
    ids = ids.to(run_device())
    with torch_paths():
        exact, rounded = (
            ReferenceRequest(reference_model(checkpoint, dtype, run_device(), fp8_kda_in_proj=True))
            for dtype in (torch.float32, torch.bfloat16)
        )
        names = ("q_proj", "k_proj", "v_proj", "forget_gate.f_a_proj", "g_a_proj", "b_proj")
        for layer, hf in zip(mine._layers, exact.model.layers, strict=True):
            if isinstance(layer.mixer, KimiDeltaAttention):
                projections = [hf.self_attn.get_submodule(name) for name in names]
                in_proj = layer.mixer.in_proj
                torch.testing.assert_close(
                    torch.cat([p.weight for p in projections]),
                    dequant_blocks(in_proj.weight, in_proj.scale),
                    atol=0,
                    rtol=0,
                )
                for name, p in zip(names, projections, strict=True):
                    hooks = [h.__name__ for h in p._forward_pre_hooks.values()]
                    assert "quantize_input" in hooks, f"{name} reads unquantized inputs"
        logits, start = ([], [], []), 0
        for n in lengths:
            step = ids[:, start : start + n]
            for out, model in zip(logits, (mine, exact, rounded), strict=True):
                out.append(model(step, start))
            start += n
    check_within_rounding(*logits, "logits")
    assert graph_calls["replay"] > 0


@pytest.fixture(scope="module")
def mtp_checkpoint(tmp_path_factory):
    """The small model's checkpoint directory, with its MTP layer."""
    path = tmp_path_factory.mktemp("glm5_next-small-mtp")
    write_checkpoint(path, _SMALL, random_checkpoint(_SMALL, seed=0, mtp=True))
    return path


# ``_REQUESTS`` without the long one: the MTP layer's indexer is a decoder layer's, whose chunked
# scoring of a long prefill ``test_layers_logits_and_state_match_hf`` checks.
_MTP_REQUESTS = {name: _REQUESTS[name] for name in ("short", "chunked-prefill")}


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("chunks", "decode_steps"), list(_MTP_REQUESTS.values()), ids=list(_MTP_REQUESTS)
)
def test_mtp_drafts_and_state_match_hf(mtp_checkpoint, chunks, decode_steps):
    """After every call, the MTP layer drafts over the call's positions from the tokens after
    them, a call of several tokens in two drafts: the decoder's logits, the MTP layer's
    normalized output and its draft logits over all calls, then its cached latents, against
    HF's modules composed as the MTP layer, each fed its own decoder's hidden states."""
    mine = Glm5NextForCausalLM.from_pretrained(
        mtp_checkpoint, device=run_device(), max_seq_len=512, cuda_graph=False, mtp=True
    )
    outputs = []
    mine._mtp = Recorded(mine._mtp, lambda out, *_: outputs.append(out.unsqueeze(0).float()))
    lengths = chunks + [1] * decode_steps
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, sum(lengths) + 1), generator=g)
    ids = ids.to(run_device())
    with torch_paths() as ran:
        exact, rounded = (
            ReferenceRequest(reference_model(mtp_checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        drafts = [
            ReferenceDraft(mtp_reference_model(mtp_checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        ]
        decoded = ([], [], [])
        logits = ([], [], [])
        hidden = ([], [], [])
        start = 0
        for n in lengths:
            step = ids[:, start : start + n]
            decoded[0].append(mine(step, start).float())
            for i, request in enumerate((exact, rounded), 1):
                decoded[i].append(request(step, start))
            at = start
            for m in (n // 2, n - n // 2) if n > 1 else (n,):
                after = ids[:, at + 1 : at + m + 1]
                logits[0].append(mine.draft(after, at))
                hidden[0].append(outputs.pop())
                for i, (request, draft) in enumerate(zip((exact, rounded), drafts, strict=True), 1):
                    rows = request.hidden[:, at - start : at - start + m]
                    logits[i].append(draft(after, rows, at))
                    hidden[i].append(draft.hidden.float())
                at += m
            start += n
    assert ran["eager_attention_forward"] >= 2 * len(lengths)
    check_within_rounding(*decoded, "decoder logits")
    check_within_rounding(*hidden, "MTP outputs")
    check_within_rounding(*logits, "draft logits")
    check_within_rounding(
        [mine._mtp.mixer.cache[:start]],
        *([d.cache.layers[0].keys[0, 0, :start]] for d in drafts),
        "MTP cached latents",
    )


# A request from a one-token prompt continued call by call: "a" verifies a token and a draft
# that is accepted, "r" one that is rejected, "d" is a decode step and a number a prefill chunk
# of that many tokens. Pools close at every fourth position, so drafts on both sides of the
# first pool, drafts that close a pool and drafts that do not are accepted and rejected, and the
# chunk and a decode step follow an accepted draft.
_VERIFIED = ["a", "r", "a", "d", "r", "r", "a", "a", 7, "a", "r", "a", "a", "r", "a", "d", "r"]


def _verified_calls(ids: torch.Tensor):
    """Yield each call of ``_VERIFIED`` over the tokens ``ids`` (``[1, S]``): its tokens, its
    start and how many of its tokens the next call starts after. A rejected draft is the next
    token plus one."""
    pos, vocab = 1, _SMALL["text_config"]["vocab_size"]
    for call in _VERIFIED:
        if call in ("a", "r"):
            draft = ids[:, pos + 1 : pos + 2]
            draft = draft if call == "a" else (draft + 1) % vocab
            yield torch.cat([ids[:, pos : pos + 1], draft], 1), pos, 2 if call == "a" else 1
        else:
            n = 1 if call == "d" else call
            yield ids[:, pos : pos + n], pos, n
        pos += 2 if call == "a" else 1 if call in ("r", "d") else call


@pytest.mark.sm90
def test_verify_gives_hf_logits_at_the_accepted_tokens(mtp_checkpoint, monkeypatch):
    """Over the calls of ``_VERIFIED``, the logits of every token the next call starts after
    match HF's, which runs those tokens alone, as if no rejected draft was ever passed."""
    monkeypatch.setattr(Indexer, "score_elements", 1 << 17)
    mine = Glm5NextForCausalLM.from_pretrained(
        mtp_checkpoint, device=run_device(), max_seq_len=64, cuda_graph=False, mtp=True
    )
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, 64), generator=g)
    ids = ids.to(run_device())
    with torch_paths():
        references = [
            ReferenceRequest(reference_model(mtp_checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        ]
        logits = ([], [], [])
        mine(ids[:, :1], 0)
        for reference in references:
            reference(ids[:, :1], 0)
        for tokens, start, kept in _verified_calls(ids):
            rows = verified(mine, tokens, start)
            logits[0].append(rows[:kept] if tokens.shape[1] == 2 else rows)
            for i, reference in enumerate(references, 1):
                reference(tokens[:, :kept], start)
                with torch.inference_mode():
                    rows = reference.lm_head(reference.hidden[0]).float()
                logits[i].append(rows if tokens.shape[1] == 2 else rows[-1:])
    check_within_rounding(*logits, "logits of the accepted tokens")


@pytest.mark.sm90
@pytest.mark.parametrize(
    "delayed", [None, 0, 1, 2], ids=["in-order", "late-side-0", "late-side-1", "late-side-2"]
)
def test_verify_replays_the_eager_call_bitwise(mtp_checkpoint, graph_calls, monkeypatch, delayed):
    """Verified calls and decode steps of a model with its MTP layer, replayed from CUDA
    graphs, return the eager calls' logits bitwise over the calls of ``_VERIFIED``, and so do
    the drafts after them, with the blocks of one side stream delayed or none. Each call and
    draft length is captured once before the first pool closes and once after, and replayed by
    every later call or draft of its length and phase."""
    if delayed is not None:
        delay_side_streams(monkeypatch, delayed)
    eager, graph = (
        Glm5NextForCausalLM.from_pretrained(
            mtp_checkpoint, device=run_device(), max_seq_len=64, cuda_graph=cuda_graph, mtp=True
        )
        for cuda_graph in (False, True)
    )
    g = torch.Generator().manual_seed(6)
    ids = torch.randint(0, _SMALL["text_config"]["vocab_size"], (1, 64), generator=g)
    ids = ids.to(run_device())
    for model in (eager, graph):
        model(ids[:, :1], 0)
        model.draft(ids[:, 1:2], 0)
    phases = []
    for tokens, start, kept in _verified_calls(ids):
        expected, actual = (verified(model, tokens, start) for model in (eager, graph))
        assert torch.equal(actual, expected), f"call at position {start}"
        after = ids[:, start + 1 : start + kept + 1]
        expected, actual = (model.draft(after, start) for model in (eager, graph))
        assert torch.equal(actual, expected), f"draft after the call at {start}"
        if tokens.shape[1] <= 2:
            kpool = eager.config.index_kpool
            phases.append(("call", tokens.shape[1], start + tokens.shape[1] >= kpool))
            phases.append(("draft", kept, start + kept >= kpool))
    assert graph_calls == {
        "capture_end": len(set(phases)),
        "replay": len(phases) - len(set(phases)),
    }


@pytest.mark.sm90
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "graph"])
def test_speculate_takes_the_hf_argmax(mtp_checkpoint, cuda_graph):
    """``speculate`` from prompts before and after the first pool closes, every other draft
    replaced by the token ``generate`` takes there, so drafts are both accepted and rejected:
    each token's HF float32 logit, given the tokens before it, is the HF float32 maximum to
    within twice HF bfloat16's largest logit error; it stops at an EOS token and at
    ``max_seq_len``."""
    mine = Glm5NextForCausalLM.from_pretrained(
        mtp_checkpoint, device=run_device(), max_seq_len=96, cuda_graph=cuda_graph, mtp=True
    )
    vocab = _SMALL["text_config"]["vocab_size"]
    g = torch.Generator().manual_seed(7)
    drafted = mine.draft
    with torch_paths():
        exact, rounded = (
            ReferenceRequest(reference_model(mtp_checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        for n in (1, 6, 40):
            prompt = torch.randint(0, vocab, (n,), generator=g).tolist()
            greedy = mine.generate(prompt, 64, eos_token_id=-1)
            mine.draft = assisted_draft(drafted, n, greedy)
            out, accepted = mine.speculate(prompt, 64, eos_token_id=-1)
            assert len(out) == min(64, 96 - n) and 0 < accepted < len(out), f"prompt of {n} tokens"
            ids = torch.tensor([prompt + out[:-1]], device=run_device())
            steps = [(ids[:, :n], 0)] + [(ids[:, p : p + 1], p) for p in range(n, ids.shape[1])]
            for token, (step, pos) in zip(out, steps, strict=True):
                check_argmax_within_rounding(
                    token, exact(step, pos)[0], rounded(step, pos)[0], f"position {pos}"
                )
            eos = out[len(out) // 2]
            stop = out.index(eos) + 1
            mine.draft = assisted_draft(drafted, n, greedy)
            assert mine.speculate(prompt, 64, eos_token_id=eos)[0] == out[:stop]
    assert mine.speculate(prompt, 0)[0] == []


# The multimodal model: the small text model with the published vision encoder. Its placeholder
# and span tokens are moved into the small vocabulary.
_VISION = GLM5_3_FLASH_VISION_CONFIG
_IMAGE, _VIDEO_START, _VIDEO_END, _IMAGE_START, _IMAGE_END = 1000, 1001, 1002, 1003, 1004
_MULTIMODAL = {
    **_SMALL,
    "vision_config": _VISION,
    "image_token_id": _IMAGE,
    "video_token_id": 1005,
    "image_start_token_id": _IMAGE_START,
    "image_end_token_id": _IMAGE_END,
    "video_start_token_id": _VIDEO_START,
    "video_end_token_id": _VIDEO_END,
}
# Two images of other sizes and a two-frame video, as (t, h, w) patches.
_IMAGES, _VIDEOS = [[1, 16, 20], [1, 8, 12]], [[2, 8, 8]]


def _vision(**changes) -> dict:
    return {**GLM5_3_FLASH_CONFIG, "vision_config": {**_VISION, **changes}}


def test_multimodal_config_reads_the_published_config():
    cfg = Glm5NextMultimodalConfig.from_hf(_vision())
    assert cfg.text == Glm5NextConfig.from_hf(GLM5_3_FLASH_CONFIG)
    v = cfg.vision
    assert (v.depth, v.hidden_size, v.head_dim, v.intermediate_size) == (24, 1024, 64, 4096)
    assert (v.out_hidden_size, v.projection_intermediate_size, v.patch_dim) == (4096, 10240, 1176)
    assert (v.spatial_merge_size, v.swiglu_limit, v.rope_theta) == (2, 10.0, 10000.0)
    assert (cfg.image_token_id, cfg.video_start_token_id, cfg.video_end_token_id) == (
        154854,
        154832,
        154833,
    )
    axial = _vision(rope_parameters={"rope_type": "axial", "rope_theta": 500.0})
    assert Glm5NextMultimodalConfig.from_hf(axial).vision.rope_theta == 500.0


@pytest.mark.parametrize(
    ("config", "match"),
    [
        pytest.param(GLM5_3_FLASH_CONFIG["text_config"], "model_type", id="text-only"),
        pytest.param(_vision(model_type="glm4v"), "model_type", id="vision-model-type"),
        pytest.param(_vision(hidden_act="gelu"), "hidden_act", id="activation"),
        pytest.param(_vision(attention_bias=False), "attention_bias", id="no-bias"),
        pytest.param(
            _vision(rope_parameters={"rope_type": "default"}), "rope_parameters", id="rope"
        ),
        pytest.param(_vision(out_hidden_size=1536), "out_hidden_size", id="out-width"),
        pytest.param(_vision(num_heads=512), "multiple of 4", id="head-dim"),
        pytest.param(_vision(num_heads=3), "whole number of heads", id="ragged-heads"),
    ],
)
def test_multimodal_config_refuses_what_the_model_does_not_compute(config, match):
    with pytest.raises(ValueError, match=match):
        Glm5NextMultimodalConfig.from_hf(config)


# The tiny text model with a one-block vision encoder narrow enough to feed it; no kernel runs.
_TINY_MULTIMODAL = {
    **_TINY,
    "vision_config": {
        **_VISION,
        "depth": 1,
        "hidden_size": 64,
        "num_heads": 4,
        "intermediate_size": 64,
        "out_hidden_size": 128,
        "projection_intermediate_size": 128,
    },
}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        pytest.param("extra", "vision encoder: unused tensors", id="extra"),
        pytest.param(
            "missing", "vision encoder: missing tensor 'blocks.0.attn.qkv.bias'", id="missing"
        ),
    ],
)
def test_from_pretrained_refuses_a_vision_tensor_it_does_not_read_or_find(tmp_path, change, match):
    tensors = {
        **random_checkpoint(_TINY_MULTIMODAL, seed=0),
        **random_vision_checkpoint(_TINY_MULTIMODAL["vision_config"], seed=1),
    }
    if change == "extra":
        tensors["model.visual.merger.proj.bias"] = torch.zeros(128, dtype=torch.bfloat16)
    else:
        del tensors["model.visual.blocks.0.attn.qkv.bias"]
    write_checkpoint(tmp_path, _TINY_MULTIMODAL, tensors)
    with pytest.raises(ValueError, match=match):
        Glm5NextForConditionalGeneration.from_pretrained(
            tmp_path, device=run_device(), max_seq_len=64
        )


def _write_multimodal(path, mtp: bool):
    """Write the multimodal model's checkpoint to ``path``, with its MTP layer if ``mtp``."""
    tensors = {
        **random_checkpoint(_MULTIMODAL, seed=0, mtp=mtp),
        **random_vision_checkpoint(_VISION, seed=1),
    }
    write_checkpoint(path, _MULTIMODAL, tensors)
    return path


@pytest.fixture(scope="module")
def multimodal_checkpoint(tmp_path_factory):
    """The multimodal model's checkpoint directory."""
    return _write_multimodal(tmp_path_factory.mktemp("glm5_next-multimodal"), mtp=False)


@pytest.fixture(scope="module")
def multimodal_mtp_checkpoint(tmp_path_factory):
    """The multimodal model's checkpoint directory, with its MTP layer."""
    return _write_multimodal(tmp_path_factory.mktemp("glm5_next-multimodal-mtp"), mtp=True)


def _pixels(grids: list[list[int]], seed: int) -> torch.Tensor:
    """Normalized pixel values of the patches of ``grids``, float32 as the processor gives."""
    patches = sum(t * h * w for t, h, w in grids)
    g = torch.Generator().manual_seed(seed)
    return torch.randn(patches, _VISION["in_channels"] * 2 * 14 * 14, generator=g)


def _inputs() -> dict:
    """The pixel values and grids of ``_IMAGES`` and ``_VIDEOS``, on the run device."""
    device = run_device()
    return {
        "pixel_values": _pixels(_IMAGES, seed=4).to(device),
        "image_grid_thw": torch.tensor(_IMAGES, device=device),
        "pixel_values_videos": _pixels(_VIDEOS, seed=5).to(device),
        "video_grid_thw": torch.tensor(_VIDEOS, device=device),
    }


def _prompt(seed: int) -> list[int]:
    """Text, the first image, text, the video, text, the second image and text, written as the
    processor writes them: each image or frame a run of one placeholder per merged token
    between its start and end tokens, the video's frames, each followed by its timestamp's
    text, between the video's start and end tokens."""
    g = torch.Generator().manual_seed(seed)

    def text(n: int) -> list[int]:
        return torch.randint(0, _IMAGE, (n,), generator=g).tolist()

    def image(h: int, w: int) -> list[int]:
        return [_IMAGE_START] + [_IMAGE] * (h * w // 4) + [_IMAGE_END]

    (_, h, w), (_, h2, w2) = _IMAGES
    frames, vh, vw = _VIDEOS[0]
    video = [_VIDEO_START]
    for _ in range(frames):
        video += image(vh, vw) + text(3)
    video.append(_VIDEO_END)
    return text(9) + image(h, w) + text(5) + video + text(4) + image(h2, w2) + text(6)


@pytest.mark.sm90
def test_vision_blocks_and_tokens_match_hf(multimodal_checkpoint):
    """The two images and the video's two frames in one call, each frame attending to its own
    patches: every block's output stream and the merged tokens."""
    mine = Glm5NextForConditionalGeneration.from_pretrained(
        multimodal_checkpoint, device=run_device(), max_seq_len=64
    )
    encoder = mine._visual
    streams = []
    encoder.blocks = [
        Recorded(block, lambda out, *_: streams.append(out[0].float() + out[1].float()))
        for block in encoder.blocks
    ]
    grids = _IMAGES + _VIDEOS
    pixels = _pixels(grids, seed=6).to(run_device())
    with torch.inference_mode(), torch.accelerator.device_index(mine.device.index):
        tokens = encoder(pixels, encoder.patches(pixels, grids))
    assert tokens.shape == (sum(t * h * w for t, h, w in grids) // 4, 4096)
    refs = []
    for dtype in (torch.float32, torch.bfloat16):
        ref = vision_reference_model(multimodal_checkpoint, dtype, run_device())
        blocks = []
        for block in ref.blocks:
            block.register_forward_hook(lambda _m, _a, out, r=blocks: r.append(out.float()))
        with torch.inference_mode():
            out = ref(pixels.to(dtype), grid_thw=torch.tensor(grids, device=run_device()))
        refs.append((blocks, out.pooler_output.float()))
        del ref
    (exact_blocks, exact), (rounded_blocks, rounded) = refs
    for i, block_out in enumerate(streams):
        check_within_rounding(
            [block_out], [exact_blocks[i]], [rounded_blocks[i]], f"vision block {i} outputs"
        )
    check_within_rounding([tokens], [exact], [rounded], "merged tokens")


# The prompt's 176 tokens: the first image's placeholders are positions 10 to 89, the video's
# frames' 98 to 113 and 119 to 134. The first chunk ends inside the first image, the second
# between the video's frames: each kind of token is placed over two calls, and the video's span
# stays open across a call.
_MULTIMODAL_CHUNKS = [40, 76, 60]


@pytest.mark.sm90
@pytest.mark.parametrize(
    "kinds", [("image", "video"), ("image",)], ids=["images-and-video", "images-only"]
)
def test_multimodal_layers_and_logits_match_hf(multimodal_checkpoint, kinds):
    """A prompt of two images and a two-frame video, prefilled in three chunks, then decode
    steps: every text layer's output streams and the logits of the prompt's last token and of
    every decode step, each call checked on its own, against HF's ``Glm5NextModel`` taking the
    prompt in one call. Given the images only, the video's placeholders keep their token's embedding."""
    prompt = _prompt(seed=7)
    decode_steps = 4
    assert sum(_MULTIMODAL_CHUNKS) == len(prompt)
    g = torch.Generator().manual_seed(8)
    tokens = torch.randint(0, _IMAGE, (1, decode_steps), generator=g).to(run_device())
    ids = torch.tensor([prompt], device=run_device())
    inputs = {
        name: v
        for name, v in _inputs().items()
        if ("video" if "video" in name else "image") in kinds
    }
    mine = Glm5NextForConditionalGeneration.from_pretrained(
        multimodal_checkpoint, device=run_device(), max_seq_len=256, cuda_graph=False
    )
    records = [[] for _ in mine._layers]
    mine._layers = [
        Recorded(layer, lambda out, ops, *_, r=r: r.append(ops.hc_post(*out).unsqueeze(0).float()))
        for layer, r in zip(mine._layers, records, strict=True)
    ]
    start, logits = 0, []
    for i, n in enumerate(_MULTIMODAL_CHUNKS):
        out = mine(ids[:, start : start + n], start, **(inputs if i == 0 else {}))
        start += n
    logits.append(out)
    for t in range(decode_steps):
        logits.append(mine(tokens[:, t : t + 1], start + t))
    refs = []
    with torch_paths():
        for dtype in (torch.float32, torch.bfloat16):
            ref = ReferenceRequest(
                multimodal_reference_model(multimodal_checkpoint, dtype, run_device())
            )
            ref_logits = [ref(ids, 0, **inputs)]
            ref_layers = [list(layer.split(_MULTIMODAL_CHUNKS, dim=1)) for layer in ref.layers]
            for t in range(decode_steps):
                ref_logits.append(ref(tokens[:, t : t + 1], len(prompt) + t))
                for record, layer in zip(ref_layers, ref.layers, strict=True):
                    record.append(layer)
            refs.append((ref_logits, ref_layers))
            del ref
    (exact_logits, exact_layers), (rounded_logits, rounded_layers) = refs
    for i, outs in enumerate(records):
        for t, out in enumerate(outs):
            check_within_rounding(
                [out], [exact_layers[i][t]], [rounded_layers[i][t]], f"layer {i} call {t} outputs"
            )
    for t, out in enumerate(logits):
        check_within_rounding([out], [exact_logits[t]], [rounded_logits[t]], f"logits {t}")


@pytest.mark.sm90
def test_multimodal_generate_takes_the_hf_argmax(multimodal_checkpoint):
    """``generate`` from the prompt with its images and video: each token's HF float32 logit,
    given the tokens before it, is the HF float32 maximum to within twice HF bfloat16's largest
    logit error."""
    prompt = _prompt(seed=9)
    inputs = _inputs()
    mine = Glm5NextForConditionalGeneration.from_pretrained(
        multimodal_checkpoint, device=run_device(), max_seq_len=256
    )
    out = mine.generate(prompt, 6, eos_token_id=-1, **inputs)
    with torch_paths():
        exact, rounded = (
            ReferenceRequest(multimodal_reference_model(multimodal_checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        ids = torch.tensor([prompt + out[:-1]], device=run_device())
        steps = [(ids[:, : len(prompt)], 0, inputs)]
        steps += [(ids[:, pos : pos + 1], pos, {}) for pos in range(len(prompt), ids.shape[1])]
        for token, (step, pos, given) in zip(out, steps, strict=True):
            check_argmax_within_rounding(
                token,
                exact(step, pos, **given)[0],
                rounded(step, pos, **given)[0],
                f"position {pos}",
            )


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("chunks", "kind"),
    [([40, 76, 60], "image"), ([40, 58, 78], "video")],
    ids=["chunk-ends-before-an-image", "chunk-ends-inside-the-video"],
)
def test_multimodal_drafts_read_the_merged_tokens(multimodal_mtp_checkpoint, chunks, kind):
    """The prompt of two images and a video, prefilled in three chunks, each drafted over once
    it runs: the MTP layer's normalized output and its draft logits match HF's modules
    composed as the MTP layer, fed the embeddings HF's model reads, merged tokens placed, and
    its decoder's hidden states. A chunk ends right before a placeholder of ``kind``, so its
    last draft reads the merged token the next chunk places there."""
    prompt = _prompt(seed=7)
    ends = list(itertools.accumulate(chunks[:-1]))
    in_video = [prompt[:e].count(_VIDEO_START) > prompt[:e].count(_VIDEO_END) for e in ends]
    assert any(
        prompt[e] == _IMAGE and v == (kind == "video") for e, v in zip(ends, in_video, strict=True)
    )
    ids = torch.tensor([prompt + [5]], device=run_device())
    inputs = _inputs()
    mine = Glm5NextForConditionalGeneration.from_pretrained(
        multimodal_mtp_checkpoint, device=run_device(), max_seq_len=256, cuda_graph=False, mtp=True
    )
    outputs = []
    mine._mtp = Recorded(mine._mtp, lambda out, *_: outputs.append(out.unsqueeze(0).float()))
    logits, hidden, start = ([], [], []), ([], [], []), 0
    for i, n in enumerate(chunks):
        mine(ids[:, start : start + n], start, **(inputs if i == 0 else {}))
        logits[0].append(mine.draft(ids[:, start + 1 : start + n + 1], start))
        hidden[0].append(outputs.pop())
        start += n
    with torch_paths():
        for i, dtype in enumerate((torch.float32, torch.bfloat16), 1):
            request = ReferenceRequest(
                multimodal_reference_model(multimodal_mtp_checkpoint, dtype, run_device())
            )
            draft = ReferenceDraft(
                mtp_reference_model(multimodal_mtp_checkpoint, dtype, run_device())
            )
            request(ids[:, :-1], 0, **inputs)
            with torch.inference_mode():
                last = draft.model.embed_tokens(ids[:, -1:])
            embeds = torch.cat([request.embeds[:, 1:], last], dim=1)
            start = 0
            for n in chunks:
                rows = slice(start, start + n)
                after = ids[:, start + 1 : start + n + 1]
                logits[i].append(draft(after, request.hidden[:, rows], start, embeds[:, rows]))
                hidden[i].append(draft.hidden.float())
                start += n
            del request, draft
    check_within_rounding(*hidden, "MTP outputs")
    check_within_rounding(*logits, "draft logits")


@pytest.mark.sm90
def test_a_refused_call_after_verify_leaves_the_request(multimodal_mtp_checkpoint):
    """With the MTP layer, calls that would roll a verified call back and are refused, one
    giving images and a chunk of more placeholders than the image's tokens, leave the request
    as it was: the call after them, accepting the whole verified call, gives, bitwise, the
    logits it gives without the refused calls. A call of two tokens before every image token
    is placed is incremental, refused as a decode step is."""
    refused, clean = (
        Glm5NextForConditionalGeneration.from_pretrained(
            multimodal_mtp_checkpoint,
            device=run_device(),
            max_seq_len=64,
            cuda_graph=False,
            mtp=True,
        )
        for _ in range(2)
    )
    one = {"pixel_values": _pixels([[1, 2, 2]], seed=10).to(run_device())}
    one["image_grid_thw"] = [[1, 2, 2]]
    image = [_IMAGE_START, _IMAGE, _IMAGE_END]
    ids = torch.tensor([[7, *image, 8, 9, 10, 11, 12, *image, 13]], device=run_device())
    for model in (refused, clean):
        model(ids[:, :6], 0, **one)
        model.verify(ids[:, 6:8], 6)
    with pytest.raises(ValueError, match="first call"):
        refused(ids[:, 7:8], 7, **one)
    with pytest.raises(ValueError, match="more image placeholders than the 1 image tokens"):
        refused(ids[:, 7:11], 7)
    assert torch.equal(refused(ids[:, 8:9], 8), clean(ids[:, 8:9], 8))
    refused(ids[:, :2], 0, **one)
    with pytest.raises(ValueError, match="decode step before"):
        refused(ids[:, 2:4], 2)


@pytest.mark.sm90
def test_forward_refuses_images_it_cannot_place(multimodal_checkpoint):
    """Pixel values without their grid, a grid of no frames, other than the pixel values' or of
    a ragged merge block, images after the first call, more placeholders than tokens in one call
    or over two, and a decode step before every token is placed. A refused call, a batch or an
    image and video chunk with too many video placeholders, leaves the request's placement as it
    was; reset frees the request's merged tokens."""
    mine = Glm5NextForConditionalGeneration.from_pretrained(
        multimodal_checkpoint, device=run_device(), max_seq_len=64
    )
    one = _pixels([[1, 2, 2]], seed=10).to(run_device())
    image = [_IMAGE_START, _IMAGE, _IMAGE_END]
    ids = torch.tensor([[7, *image, 8]], device=run_device())
    with pytest.raises(ValueError, match="come together"):
        mine(ids, 0, pixel_values=one)
    with pytest.raises(ValueError, match="names no frames"):
        mine(ids, 0, pixel_values=one, image_grid_thw=[[0, 2, 2]])
    with pytest.raises(ValueError, match="are not the 8 x 1176 patches"):
        mine(ids, 0, pixel_values=one, image_grid_thw=[[2, 2, 2]])
    with pytest.raises(ValueError, match="not whole 2 x 2 merge blocks"):
        mine(ids, 0, pixel_values=_pixels([[1, 2, 3]], seed=10), image_grid_thw=[[1, 2, 3]])
    mine(ids, 0)
    with pytest.raises(ValueError, match="first call"):
        mine(ids[:, :1], ids.shape[1], pixel_values=one, image_grid_thw=[[1, 2, 2]])
    two = torch.tensor([[7, *image, *image]], device=run_device())
    with pytest.raises(ValueError, match="more image placeholders than the 1 image tokens"):
        mine(two, 0, pixel_values=one, image_grid_thw=[[1, 2, 2]])
    mine(two[:, :3], 0, pixel_values=one, image_grid_thw=[[1, 2, 2]])
    with pytest.raises(ValueError, match="more image placeholders than the 1 image tokens"):
        mine(two[:, 3:], 3)
    mine(two[:, :3], 0, pixel_values=_pixels([[1, 2, 4]], seed=10), image_grid_thw=[[1, 2, 4]])
    with pytest.raises(ValueError, match="decode step before"):
        mine(two[:, 3:4], 3)
    with pytest.raises(ValueError, match="one request"):
        mine(two.expand(2, -1), 0)
    with pytest.raises(ValueError, match="decode step before"):
        mine(two[:, 3:4], 3)
    mine.reset()
    assert mine._tokens == {} and mine._placement is None
    both = {"pixel_values": one, "image_grid_thw": [[1, 2, 2]]}
    both |= {"pixel_values_videos": one, "video_grid_thw": [[1, 2, 2]]}
    mine(ids[:, :1], 0, **both)
    video = [_VIDEO_START, _IMAGE_START, _IMAGE, _IMAGE, _IMAGE_END, _VIDEO_END]
    with pytest.raises(ValueError, match="more video placeholders than the 1 video tokens"):
        mine(torch.tensor([[*image, *video]], device=run_device()), 1)
    mine(torch.tensor([[*image, _VIDEO_START, *image, _VIDEO_END]], device=run_device()), 1)


@pytest.mark.sm90
def test_the_vision_timing_row_times_images_of_its_token_counts():
    """The nightly's vision row (``scripts/model_throughput_rows``) times the encoder on one image
    of each of its image sizes in merged tokens, and names the tests that gate its numbers; a
    two-block encoder keeps the run short."""
    from scripts.model_throughput_rows import glm5_next as rows
    from scripts.model_throughput_rows.common import RunSizes
    from tileops.models._causal_lm import indexed_device

    image_tokens = (256, 1024, 4096)
    device = indexed_device(run_device())
    with torch.inference_mode(), torch.accelerator.device_index(device.index):
        row = rows.time_vision(
            device,
            RunSizes(prefill_lengths=(), decode_steps=0, image_tokens=image_tokens),
            published={**_VISION, "depth": 2},
        )
    assert (row["run"], row["test_suite"]) == ("component (whole encoder)", "glm5_next")
    rates = row["image_tokens_per_s"]
    assert set(rates) == {str(n) for n in image_tokens}
    assert min(rates.values()) > 0
