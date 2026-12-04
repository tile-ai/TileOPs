"""DeepseekV4FlashForCausalLM against DeepSeek's official ``inference/model.py`` run on torch kernels.

A three-layer model (sliding window with hash routing, ratio-4 compressed attention with the
indexer, ratio-128 compressed attention) at DeepSeek-V4-Flash's widths, on random weights in the
checkpoint's formats, is loaded by both. The rounded reference is the official model with its
attention probabilities rounded to bfloat16, as its TileLang kernel rounds them.
"""

import contextlib
import importlib.util
import json
import time
from pathlib import Path

import pytest
import torch

from models.deepseek_v4_flash import DeepseekV4FlashConfig, DeepseekV4FlashForCausalLM
from models.deepseek_v4_flash.layers import Step
from models.deepseek_v4_flash.loader import load_outside, load_weights
from models.deepseek_v4_flash.ops import RoPETable, SideStreams
from tests.models.conftest import Recorded
from workloads.device import run_device
from workloads.models.checkpoint import write_checkpoint
from workloads.models.deepseek_v4_flash import (
    DEEPSEEK_V4_FLASH_CONFIG,
    check_index_selection,
    check_selection_agreement,
    official_defaults,
    official_model,
    random_checkpoint,
)
from workloads.models.rounding import check_argmax_within_rounding, check_within_rounding

pytestmark = pytest.mark.nightly

_SMALL = {
    **DEEPSEEK_V4_FLASH_CONFIG,
    "num_hidden_layers": 3,
    "num_hash_layers": 1,
    "compress_ratios": [0, 4, 128, 0],
    "n_routed_experts": 8,
    "vocab_size": 1024,
}
_TINY = {
    **_SMALL,
    "num_hidden_layers": 1,
    "compress_ratios": [0, 0],
    "vocab_size": 64,
    "hidden_size": 256,
    "moe_intermediate_size": 256,
    "num_attention_heads": 2,
    "head_dim": 128,
    "q_lora_rank": 128,
    "o_groups": 1,
    "o_lora_rank": 128,
}


def test_config_reads_the_published_flash_config():
    cfg = DeepseekV4FlashConfig.from_hf(DEEPSEEK_V4_FLASH_CONFIG)
    assert (cfg.n_layers, cfg.n_hash_layers, cfg.n_routed_experts) == (43, 3, 256)
    assert cfg.compress_ratios[:4] == (0, 0, 4, 128)
    assert (cfg.rope_factor, cfg.original_seq_len, cfg.route_scale) == (16, 65536, 1.5)


def test_rope_table_takes_a_zero_width_yarn_range():
    """A YaRN setting whose interpolated dimensions span no width, here an original length of six
    positions, still gives finite cosines and sines."""
    rope = {**DEEPSEEK_V4_FLASH_CONFIG["rope_scaling"], "original_max_position_embeddings": 6}
    cfg = DeepseekV4FlashConfig.from_hf({**DEEPSEEK_V4_FLASH_CONFIG, "rope_scaling": rope})
    table = RoPETable(cfg, cfg.compress_rope_theta, True, 16, torch.device(run_device()))
    assert torch.isfinite(table.cos).all() and torch.isfinite(table.sin).all()


def _quantized(**changes) -> dict:
    return {
        **DEEPSEEK_V4_FLASH_CONFIG,
        "quantization_config": {**DEEPSEEK_V4_FLASH_CONFIG["quantization_config"], **changes},
    }


@pytest.mark.parametrize(
    ("config", "match"),
    [
        pytest.param({"model_type": "llama"}, "model_type", id="model-type"),
        pytest.param({"compress_ratios": [0] * 43}, "compress_ratios", id="ratio-list-length"),
        pytest.param({"n_shared_experts": 2}, "shared expert", id="shared-experts"),
        pytest.param({"attention_bias": True}, "attention_bias", id="attention-bias"),
        pytest.param({"num_key_value_heads": 8}, "num_key_value_heads", id="kv-heads"),
        pytest.param({"hidden_act": "gelu"}, "hidden_act", id="activation"),
        pytest.param(
            {"rope_scaling": {**DEEPSEEK_V4_FLASH_CONFIG["rope_scaling"], "type": "linear"}},
            "rope_scaling",
            id="rope-scaling",
        ),
        pytest.param({"tie_word_embeddings": True}, "tie_word_embeddings", id="tied"),
        pytest.param({"torch_dtype": "float16"}, "torch_dtype", id="dtype"),
        pytest.param({"expert_dtype": "fp8"}, "expert_dtype", id="expert-dtype"),
        pytest.param(_quantized(quant_method="int8"), "quantization_config", id="quant-method"),
        pytest.param(_quantized(fmt="e5m2"), "quantization_config", id="quant-fmt"),
        pytest.param(_quantized(scale_fmt=None), "quantization_config", id="quant-scale-fmt"),
        pytest.param(
            _quantized(weight_block_size=[64, 64]), "quantization_config", id="quant-block"
        ),
    ],
)
def test_config_refuses_what_the_model_does_not_compute(config, match):
    with pytest.raises(ValueError, match=match):
        DeepseekV4FlashConfig.from_hf({**DEEPSEEK_V4_FLASH_CONFIG, **config})


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """The small model's checkpoint directory, with its MTP layer, and its tensors."""
    path = tmp_path_factory.mktemp("dsv4-small")
    tensors = random_checkpoint(_SMALL, seed=0, mtp=True)
    write_checkpoint(path, _SMALL, tensors)
    return path, tensors


@pytest.mark.parametrize(
    ("change", "extra", "match"),
    [
        pytest.param({}, "layers.0.attn.bias", "layer 0: unused tensors", id="in-layer"),
        pytest.param({"moe_intermediate_size": 64}, None, "128-row blocks", id="partial-block"),
        pytest.param({"q_lora_rank": 192}, None, "128-row blocks", id="low-rank-partial-block"),
    ],
)
def test_from_pretrained_refuses_a_checkpoint_it_cannot_read_whole(tmp_path, change, extra, match):
    """A tensor the model has no place for, and a stacked FP8 weight whose first part ends
    inside a scale block, are refused rather than dropped or misaligned."""
    config = {**_TINY, **change}
    tensors = random_checkpoint(config, seed=0)
    if extra is not None:
        tensors[extra] = torch.zeros(1)
    write_checkpoint(tmp_path, config, tensors)
    with pytest.raises(ValueError, match=match):
        DeepseekV4FlashForCausalLM.from_pretrained(tmp_path, device=run_device())


def test_from_pretrained_reads_the_mtp_layer_on_request(tmp_path):
    """The MTP layer is built and read with ``mtp`` only, and only for a config that has one."""
    write_checkpoint(tmp_path, _TINY, random_checkpoint(_TINY, seed=0, mtp=True))
    with_mtp = DeepseekV4FlashForCausalLM.from_pretrained(tmp_path, device=run_device(), mtp=True)
    dim = _TINY["hidden_size"]
    assert with_mtp.mtp.h_proj.weight.shape == (dim, dim)
    assert with_mtp.mtp.block.ffn.w13.shape[0] == _TINY["n_routed_experts"]
    without = DeepseekV4FlashForCausalLM.from_pretrained(tmp_path, device=run_device())
    assert without.mtp is None
    none = DeepseekV4FlashConfig.from_hf(
        {**_TINY, "num_nextn_predict_layers": 0, "compress_ratios": [0]}
    )
    with pytest.raises(ValueError, match="one MTP layer, the config has 0"):
        DeepseekV4FlashForCausalLM(none, device=run_device(), mtp=True)
    compressed = DeepseekV4FlashConfig.from_hf({**_TINY, "compress_ratios": [0, 4]})
    with pytest.raises(ValueError, match="sliding window only, its compress ratio is 4"):
        DeepseekV4FlashForCausalLM(compressed, device=run_device(), mtp=True)


@pytest.mark.parametrize(
    ("mtp_tensors", "extra", "match"),
    [
        pytest.param(False, None, r"no tensors of layers \['mtp\.0\.'\]", id="no-mtp-layer"),
        pytest.param(True, "mtp.0.attn.bias", "layer 1: unused tensors", id="in-mtp-layer"),
        pytest.param(True, "mtp.1.norm.weight", "unused checkpoint tensors", id="second-mtp"),
    ],
)
def test_from_pretrained_refuses_an_mtp_layer_it_cannot_fill(tmp_path, mtp_tensors, extra, match):
    """With ``mtp``, the MTP layer's tensors are read as layer ``n_layers``'s: a checkpoint
    without them, and a tensor the model has no place for, are refused."""
    tensors = random_checkpoint(_TINY, seed=0, mtp=mtp_tensors)
    if extra is not None:
        tensors[extra] = torch.zeros(1)
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match=match):
        DeepseekV4FlashForCausalLM.from_pretrained(tmp_path, device=run_device(), mtp=True)


def _check_decode_state(block, official_block, positions: int, fp8_tol: float = 1e-2) -> None:
    """Assert a TileOPs layer's decoding state matches the official block's after both took the
    same inputs over ``positions`` tokens; entries are compared once a window has closed.

    The bounds admit FP8 and FP4 codes flipped by bfloat16 rounding of the inputs, ``fp8_tol``
    raised for a layer whose own input is rounded apart; a wrong position, rotation or slot
    moves the state by order one.
    """
    fp4_tol = 2e-2
    attn, official = block.attn, official_block.attn
    ring = slice(0, attn.window)
    pairs = [("window ring", attn.kv_cache[:, ring], official.kv_cache[:, ring], fp8_tol)]
    if attn.ratio and positions >= attn.ratio:
        entries = slice(attn.window, attn.window + positions // attn.ratio)
        pairs.append(("entries", attn.kv_cache[:, entries], official.kv_cache[:, entries], fp8_tol))
    if attn.indexer is not None and positions >= attn.indexer.ratio:
        n = positions // attn.indexer.ratio
        actual = attn.indexer.cache[:, :n, 0].float() * attn.indexer.cache_scale[:, :n]
        expected = official.indexer.kv_cache[:, :n]
        pairs.append(("indexer entries", actual, expected, fp4_tol))
    for name, actual, expected, tol in pairs:
        rel = ((actual.float() - expected.float()).norm() / expected.float().norm()).item()
        assert rel <= tol, f"{name}: {rel:.3e} relative L2 from the official state, bound {tol:.0e}"


def test_official_defaults_leave_no_default_device_behind():
    """``official_defaults`` makes bfloat16 and the run device torch's defaults only inside it:
    after it, a factory call writes into an ``out`` on the run device, as it does where no
    default device was ever set, and the default dtype is the one before it."""
    dtype, out = torch.get_default_dtype(), torch.empty(2, dtype=torch.long, device=run_device())
    with official_defaults(run_device()):
        assert torch.get_default_dtype() == torch.bfloat16
        assert torch.empty(1).device.type == out.device.type
    assert torch.get_default_dtype() == dtype
    assert torch.arange(3, 5, out=out).tolist() == [3, 4]


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("prompt_len", "decode_steps"),
    [
        # Over four times the top-k: the indexer drops entries; decode closes both ratios.
        pytest.param(2170, 8, id="long-prompt"),
        # Closes no window; the decode steps close the first.
        pytest.param(3, 6, id="short-prompt"),
        # Twice the sliding window: the prefill writes the whole ring from its first slot.
        pytest.param(256, 2, id="two-windows-prompt"),
    ],
)
def test_layers_and_logits_match_the_official_model(checkpoint, prompt_len, decode_steps):
    """Each layer, fed the official model's input to it, against that layer of the official model,
    over the prefill and over the decode steps, and its decoding state at the end; the entries
    the indexer selects, against the official indexer's; and the logits of the whole model.
    ``max_seq_len`` 2304 holds the long request's 2178 tokens in whole ratio-128 windows."""
    path, tensors = checkpoint
    max_seq_len = 2304
    mine, mine_tf = (
        DeepseekV4FlashForCausalLM.from_pretrained(
            path, device=run_device(), max_seq_len=max_seq_len
        )
        for _ in range(2)
    )
    with official_defaults(run_device()):
        on_device = {k: v.to(run_device()) for k, v in tensors.items()}
        ref = official_model(on_device, _SMALL, max_seq_len)
        rounded, rounded_tf = (
            official_model(on_device, _SMALL, max_seq_len, rounded=True) for _ in range(2)
        )
        trace, official_selections = [], []
        for i, layer in enumerate(ref.layers):
            layer.register_forward_hook(
                lambda _m, args, out, i=i: trace.append((i, args[0].clone(), out.clone()))
            )
        for layer in rounded_tf.layers:
            if getattr(layer.attn, "indexer", None) is not None:
                layer.attn.indexer.register_forward_hook(
                    lambda _m, _args, out: official_selections.append(out)
                )
        g = torch.Generator().manual_seed(1)
        shape = (1, prompt_len + decode_steps)
        ids = torch.randint(0, _SMALL["vocab_size"], shape, generator=g, device="cpu")
        ids = ids.to(run_device())
        phases = {"prefill": [0], "decode": list(range(prompt_len, prompt_len + decode_steps))}
        selections = []
        for layer in mine_tf.layers:
            if layer.attn.indexer is not None:
                indexer = layer.attn.indexer
                layer.attn.indexer = Recorded(
                    indexer,
                    lambda idx, ops, rope, q, weights, step, ratio=indexer.ratio: selections.append(
                        (idx, step.start_pos, step.offset, ratio)
                    ),
                )
        with torch.inference_mode():
            for phase, positions in phases.items():
                logits = ([], [], [])
                layers = {i: ([], [], []) for i in range(len(ref.layers))}
                for pos in positions:
                    tokens = ids[:, :prompt_len] if pos == 0 else ids[:, pos : pos + 1]
                    trace.clear()
                    for out, model in zip(logits, (mine, ref, rounded), strict=True):
                        out.append(model(tokens, pos))
                    step = Step.build(mine_tf.config, pos, tokens.shape[1], mine_tf.device)
                    for i, h_in, h_out in trace:
                        actual, expected, rnd = layers[i]
                        layer = mine_tf.layers[i]
                        actual.append(layer(mine_tf.ops, h_in.contiguous(), tokens, step))
                        expected.append(h_out)
                        rnd.append(rounded_tf.layers[i](h_in.clone(), pos, tokens))
                for i, outs in layers.items():
                    check_within_rounding(*outs, f"{phase} layer {i} outputs")
                check_within_rounding(*logits, f"{phase} logits")
            for layer, official in zip(mine_tf.layers, ref.layers, strict=True):
                _check_decode_state(layer, official, prompt_len + decode_steps)
    top_k = _SMALL["index_topk"]
    assert len(selections) == 1 + decode_steps
    for indices, start_pos, offset, ratio in selections:
        check_index_selection(indices, start_pos, offset, ratio, top_k)
    check_selection_agreement(selections, official_selections, top_k)


@pytest.mark.sm90
def test_forward_refuses_a_decode_step_of_more_than_one_token(checkpoint):
    """A call at ``start_pos > 0`` is a decode step of one token; a refused one leaves the
    request where it was."""
    path, _ = checkpoint
    model = DeepseekV4FlashForCausalLM.from_pretrained(path, device=run_device(), max_seq_len=18)
    ids = torch.zeros(1, 18, dtype=torch.long, device=run_device())
    model(ids[:, :16], 0)
    with pytest.raises(ValueError, match="one token"):
        model(ids[:, :2], 16)
    model(ids[:, :1], 16)


@pytest.mark.sm90
def test_generate_takes_the_official_argmax(checkpoint):
    """``generate`` from a three-token prompt: each token's official logit, given the tokens
    before it, is the official maximum to within twice the reference's own bfloat16 rounding of
    the logits."""
    path, tensors = checkpoint
    max_seq_len = 64
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(0, _SMALL["vocab_size"], (3,), generator=g).tolist()
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len
    )
    out = mine.generate(prompt, 12, eos_token_id=-1)
    with official_defaults(run_device()), torch.inference_mode():
        on_device = {k: v.to(run_device()) for k, v in tensors.items()}
        ref, rounded = (
            official_model(on_device, _SMALL, max_seq_len, rounded=r) for r in (False, True)
        )
        ids = torch.tensor([prompt + out[:-1]])
        steps = [(ids[:, : len(prompt)], 0)]
        steps += [(ids[:, pos : pos + 1], pos) for pos in range(len(prompt), ids.shape[1])]
        for token, (step, pos) in zip(out, steps, strict=True):
            check_argmax_within_rounding(
                token, ref(step, pos)[0].float(), rounded(step, pos)[0].float(), f"position {pos}"
            )


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("prompt_len", "decode_steps"),
    [
        pytest.param(3, 6, id="short-prompt"),
        # Twice the sliding window: the decode steps overwrite the ring's first slots.
        pytest.param(256, 2, id="two-windows-prompt"),
    ],
)
def test_mtp_drafts_match_the_official_mtp_block(checkpoint, prompt_len, decode_steps):
    """After every call, the MTP layer drafts over the call's positions from the tokens after
    them, the prefill's in two drafts, the second of its last position: the MTP layer's output
    streams, its draft logits over all calls and its window ring, against the official
    ``MTPBlock``, all fed the unrounded official decoder's last-layer streams, against which
    the streams the model keeps for the draft are checked first. The decoder layer
    inside takes its input rounded apart, through ``h_proj`` and ``e_proj``, so its window
    ring flips more FP8 codes than a decoder layer fed the official input."""
    path, tensors = checkpoint
    max_seq_len = 264
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len, cuda_graph=False, mtp=True
    )
    outputs = []
    mine.mtp = Recorded(mine.mtp, lambda out, *_: outputs.append(out))
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, prompt_len + decode_steps + 1), generator=g)
    ids = ids.to(run_device())
    calls = [(0, prompt_len)] + [(pos, 1) for pos in range(prompt_len, prompt_len + decode_steps)]
    with official_defaults(run_device()), torch.inference_mode():
        on_device = {k: v.to(run_device()) for k, v in tensors.items()}
        refs = [
            official_model(on_device, _SMALL, max_seq_len, rounded=r, mtp=True)
            for r in (False, True)
        ]
        last, streams = [None, None], [None, None]
        for i, ref in enumerate(refs):
            ref.layers[-1].register_forward_hook(
                lambda _m, _args, out, i=i: last.__setitem__(i, out)
            )
            ref.mtp[0].head.register_forward_pre_hook(
                lambda _m, args, i=i: streams.__setitem__(i, args[0])
            )
        drafts, hidden, kept = ([], [], []), ([], [], []), ([], [], [])
        for start, n in calls:
            mine(ids[:, start : start + n], start)
            for ref in refs:
                ref(ids[:, start : start + n], start)
            for i, x in enumerate((mine.hidden, last[0][0], last[1][0])):
                kept[i].append(x.clone())
            mine.hidden.copy_(last[0][0])
            at = start
            for m in (n - 1, 1) if n > 1 else (1,):
                after = ids[:, at + 1 : at + m + 1]
                drafts[0].append(mine.draft(after, at))
                hidden[0].append(outputs.pop())
                rows = last[0][:, at - start : at - start + m]
                for i, ref in enumerate(refs):
                    drafts[i + 1].append(ref.mtp[0](rows, at, after).float())
                    hidden[i + 1].append(streams[i])
                at += m
        check_within_rounding(*kept, "kept last-layer streams")
        check_within_rounding(*hidden, "MTP output streams")
        check_within_rounding(*drafts, "draft logits")
        _check_decode_state(mine.mtp.block, refs[0].mtp[0], prompt_len + decode_steps, 3e-2)


@pytest.mark.sm90
def test_draft_refuses_positions_it_cannot_run(checkpoint):
    """``draft`` runs a request's positions in order, each once, within the last call, one
    position after position 0, on a model built with its MTP layer."""
    path, _ = checkpoint
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=64, mtp=True
    )
    ids = torch.arange(2, 12, device=run_device()).view(1, -1)
    with pytest.raises(ValueError, match="follows a call"):
        mine.draft(ids[:, :1], 0)
    mine(ids[:, :5], 0)
    with pytest.raises(ValueError, match="continues at position 0, got 1"):
        mine.draft(ids[:, 2:3], 1)
    with pytest.raises(ValueError, match="last call ran positions 0 to 4"):
        mine.draft(ids[:, 1:7], 0)
    with pytest.raises(ValueError, match="one request's tokens"):
        mine.draft(ids[:, :0], 0)
    mine.draft(ids[:, 1:3], 0)
    with pytest.raises(ValueError, match="runs one position, got 2"):
        mine.draft(ids[:, 3:5], 2)
    mine(ids[:, 5:6], 5)
    with pytest.raises(ValueError, match="last call ran positions 5 to 5"):
        mine.draft(ids[:, 3:4], 2)
    without = DeepseekV4FlashForCausalLM.from_pretrained(path, device=run_device(), max_seq_len=64)
    without(ids[:, :5], 0)
    with pytest.raises(ValueError, match="without its MTP layer"):
        without.draft(ids[:, 1:6], 0)


def _delay_side_streams(monkeypatch) -> None:
    """Queue a sleep at the head of every side-stream block of the graphs captured from here on,
    so the current stream, reading a block's result without waiting for it, reads it
    unfinished. The sleep must outlast, at the fastest clock the test runs at, the longest
    stretch of current-stream work between a fork and a join of one of its blocks: from the
    attention's first fork, through both query projections and the indexer's selection, to
    its last joins."""
    on = SideStreams.on

    @contextlib.contextmanager
    def delayed_on(self, i):
        with on(self, i) as ops:
            if self._mark is not None:
                torch.cuda._sleep(400_000)
            yield ops

    monkeypatch.setattr(SideStreams, "on", delayed_on)


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("delayed", "mtp"),
    [(False, False), (True, False), (False, True)],
    ids=["in-order", "late-side", "mtp"],
)
def test_decode_replays_the_eager_step_bitwise_in_every_phase(
    checkpoint, graph_calls, monkeypatch, delayed, mtp
):
    """Decode steps replayed from CUDA graphs return the eager step's logits bitwise and leave
    the same KV and indexer caches, over two requests: the first, from a one-token prompt, takes
    each of the four phases at least twice; the second replays the graphs the first captured.
    An indexer top-k of 8 lets its scores reach the logits. Delayed side-stream blocks change
    no result, so the current stream waits for each block it reads. With the MTP layer, the
    replayed steps also keep the streams it reads: the draft after every call equals the eager
    model's bitwise."""
    if delayed:
        _delay_side_streams(monkeypatch)
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    eager, graph = (
        DeepseekV4FlashForCausalLM(
            config, device=run_device(), max_seq_len=264, cuda_graph=cuda_graph, mtp=mtp
        )
        for cuda_graph in (False, True)
    )
    for model in (eager, graph):
        load_weights(model, path)
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, 265), generator=g).to(run_device())
    requests = ((1, 264), (130, 140))
    for prompt_len, end in requests:
        logits = {}
        for pos in [0, *range(prompt_len, end)]:
            n = prompt_len if pos == 0 else 1
            tokens = ids[:, pos : pos + n]
            logits[pos] = eager(tokens, pos), graph(tokens, pos)
            if mtp:
                after = ids[:, pos + 1 : pos + n + 1]
                expected, actual = eager.draft(after, pos), graph.draft(after, pos)
                assert torch.equal(actual, expected), f"draft after the call at {pos}"
        for pos, (expected, actual) in logits.items():
            assert torch.equal(actual, expected), f"request of {prompt_len}, position {pos}"
        for i, (mine, ref) in enumerate(zip(graph.layers, eager.layers, strict=True)):
            assert torch.equal(mine.attn.kv_cache, ref.attn.kv_cache), f"layer {i} KV cache"
            if ref.attn.indexer is not None:
                for name in ("cache", "cache_scale"):
                    state = getattr(mine.attn.indexer, name), getattr(ref.attn.indexer, name)
                    assert torch.equal(*state), f"layer {i} indexer {name}"
    decode_steps = sum(end - prompt_len for prompt_len, end in requests)
    assert graph_calls == {"capture_end": 4, "replay": decode_steps - 4}


def _throughput_script():
    """``scripts/model_throughput.py`` as a module."""
    script = Path(__file__).resolve().parents[2] / "scripts" / "model_throughput.py"
    spec = importlib.util.spec_from_file_location("model_throughput", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_throughput_run_samples_the_first_layer_of_each_kind():
    """The throughput run gives every layer the weights of the first sampled layer of its kind,
    and refuses a sample that leaves a kind out."""
    throughput = _throughput_script()
    kinds = ["window", "window", "ratio-4", "ratio-128", "ratio-4"]
    assert throughput._first_of_each_kind(kinds, 4) == {"window": 0, "ratio-4": 2, "ratio-128": 3}
    with pytest.raises(ValueError, match="ratio-128"):
        throughput._first_of_each_kind(kinds, 3)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_the_throughput_run_refuses_non_finite_logits(bad):
    """A run whose logits overflowed reports an error, not its tokens/s."""
    throughput = _throughput_script()
    throughput._check_finite([torch.zeros(2), torch.ones(2)])
    with pytest.raises(ValueError, match="non-finite"):
        throughput._check_finite([torch.zeros(2), torch.tensor([0.0, bad])])


def test_a_layer_call_counts_the_seconds_one_more_call_adds(monkeypatch):
    """Two calls less one reads one call and leaves out the start from an idle device: a call
    that takes 20 ms, and 10 ms more when a synchronize has left the device idle, reads 20 ms."""
    throughput = _throughput_script()
    idle = [True]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: idle.__setitem__(0, True))

    def call():
        time.sleep(0.03 if idle[0] else 0.02)
        idle[0] = False

    assert throughput._layer_call_seconds(call) == pytest.approx(0.02, abs=0.004)


def test_a_throughput_run_killed_mid_model_leaves_that_model_an_error(monkeypatch, tmp_path):
    """While each model is timed, the JSON on disk already holds the finished models' results
    and an error for every other model, so a run killed there, even by SIGKILL, leaves the report
    a row for each."""
    throughput = _throughput_script()
    output = tmp_path / "throughput.json"
    on_disk = []

    def done(device):
        on_disk.append(json.loads(output.read_text()))
        return {"run": "x"}

    def killed(device):
        on_disk.append(json.loads(output.read_text()))
        raise KeyboardInterrupt

    monkeypatch.setattr(throughput, "_MODELS", {"done": done, "killed": killed})
    monkeypatch.setattr(throughput, "indexed_device", lambda device: torch.device("cpu"))
    monkeypatch.setattr("sys.argv", ["model_throughput.py", "--output", str(output)])
    with pytest.raises(KeyboardInterrupt):
        throughput.main()
    unfinished = {"error": "the run did not finish"}
    assert on_disk == [
        {"done": unfinished, "killed": unfinished},
        {"done": {"run": "x"}, "killed": unfinished},
    ]


@pytest.mark.sm90
def test_a_layer_by_layer_run_gives_the_forward_logits(checkpoint):
    """The nightly's layer-by-layer timing (``scripts/model_throughput.py``) runs what
    ``forward`` runs: with each layer filled, run over the prefills and decode steps, and dropped
    before the next, its logits of the prompt and of every decode step equal ``forward``'s."""
    path, tensors = checkpoint
    throughput = _throughput_script()
    lengths, steps = (130, 260), 6
    max_seq_len = lengths[-1] + steps
    whole = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len
    )
    alone = DeepseekV4FlashForCausalLM(
        DeepseekV4FlashConfig.from_hf(_SMALL), device=run_device(), max_seq_len=max_seq_len
    )
    device = alone.device
    load_outside(alone, throughput._sample_outside(tensors, device))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(_SMALL["vocab_size"], (1, lengths[-1]), generator=g).to(device)
    tokens = [
        torch.randint(_SMALL["vocab_size"], (1, 1), generator=g).to(device) for _ in range(steps)
    ]
    with torch.accelerator.device_index(device.index), torch.inference_mode():
        prefill, decode, logits = throughput.deepseek_layer_by_layer(
            alone, lambda i: throughput._sample_layer(tensors, i, device), prompt, tokens, lengths
        )
    expected = [whole(prompt, 0)]
    expected += [whole(token, lengths[-1] + t) for t, token in enumerate(tokens)]
    for got, want in zip(logits, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert alone.layers == [None] * len(alone.layers)
    assert min(prefill.values()) > 0 and decode > 0
