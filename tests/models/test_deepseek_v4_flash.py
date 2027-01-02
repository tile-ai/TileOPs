"""DeepseekV4FlashForCausalLM against DeepSeek's official ``inference/model.py`` run on torch kernels.

A three-layer model (sliding window with hash routing, ratio-4 compressed attention with the
indexer, ratio-128 compressed attention) at DeepSeek-V4-Flash's widths, on random weights in the
checkpoint's formats, is loaded by both. The rounded reference is the official model with its
attention probabilities rounded to bfloat16, as its TileLang kernel rounds them.
"""

import itertools
import json
import random
import time
import weakref
from collections.abc import Container, Iterator
from unittest import mock

import pytest
import torch

from tests.models.conftest import (
    Recorded,
    assisted_draft,
    check_request_after_another,
    delay_side_streams,
    verified,
)
from tests.models.references.checkpoint import write_checkpoint
from tests.models.references.deepseek_v4_flash import (
    DEEPSEEK_V4_FLASH_CONFIG,
    check_index_selection,
    check_selection_agreement,
    official_defaults,
    official_model,
    random_checkpoint,
)
from tests.models.references.rounding import check_argmax_within_rounding, check_within_rounding
from tileops.models._loader import read_checkpoint
from tileops.models.deepseek_v4_flash import DeepseekV4FlashConfig, DeepseekV4FlashForCausalLM
from tileops.models.deepseek_v4_flash.cache import RequestCache
from tileops.models.deepseek_v4_flash.layers import Step
from tileops.models.deepseek_v4_flash.loader import load_outside
from tileops.models.deepseek_v4_flash.ops import RoPETable
from tileops.validation.workloads.device import run_device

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
    assert with_mtp._mtp.h_proj.weight.shape == (dim, dim)
    assert with_mtp._mtp.block.ffn.w13.shape[0] == _TINY["n_routed_experts"]
    without = DeepseekV4FlashForCausalLM.from_pretrained(tmp_path, device=run_device())
    assert without._mtp is None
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
        pytest.param(True, "mtp.1.norm.weight", "unused checkpoint tensor", id="second-mtp"),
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


def _check_decode_state(
    block, state, official_block, positions: int, fp8_tol: float = 1e-2
) -> None:
    """Assert a TileOPs layer's decoding ``state`` matches the official block's after both took the
    same inputs over ``positions`` tokens; entries are compared once a window has closed.

    The bounds admit FP8 and FP4 codes flipped by bfloat16 rounding of the inputs, ``fp8_tol``
    raised for a layer whose own input is rounded apart; a wrong position, rotation or slot
    moves the state by order one.
    """
    fp4_tol = 2e-2
    attn, official = block.attn, official_block.attn
    ring = slice(0, attn.window)
    pairs = [("window ring", state.kv[:, ring], official.kv_cache[:, ring], fp8_tol)]
    if attn.ratio and positions >= attn.ratio:
        n = positions // attn.ratio
        actual = state.kv[:, attn.window + 1 : attn.window + 1 + n]
        pairs.append(
            ("entries", actual, official.kv_cache[:, attn.window : attn.window + n], fp8_tol)
        )
    if attn.indexer is not None and positions >= attn.indexer.ratio:
        n = positions // attn.indexer.ratio
        actual = state.index.codes[:, :n, 0].float() * state.index.scales[:, :n]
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
        for layer in mine_tf._layers:
            if layer.attn.indexer is not None:
                indexer = layer.attn.indexer
                layer.attn.indexer = Recorded(
                    indexer,
                    lambda idx, *call, ratio=indexer.ratio: selections.append(
                        (idx, call[4].start_pos, call[4].offset, ratio)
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
                        layer = mine_tf._layers[i]
                        out = layer(
                            mine_tf._ops, h_in.contiguous(), tokens, step, mine_tf._states[i]
                        )
                        actual.append(mine_tf._ops.hc_post(*out))
                        expected.append(h_out)
                        rnd.append(rounded_tf.layers[i](h_in.clone(), pos, tokens))
                for i, outs in layers.items():
                    check_within_rounding(*outs, f"{phase} layer {i} outputs")
                check_within_rounding(*logits, f"{phase} logits")
            for layer, state, official in zip(
                mine_tf._layers, mine_tf._states, ref.layers, strict=True
            ):
                _check_decode_state(layer, state, official, prompt_len + decode_steps)
    top_k = _SMALL["index_topk"]
    assert len(selections) == 1 + decode_steps
    for indices, start_pos, offset, ratio in selections:
        check_index_selection(indices, start_pos, offset, ratio, top_k)
    check_selection_agreement(selections, official_selections, top_k, _SMALL["sliding_window"])


@pytest.mark.sm90
def test_forward_refuses_a_decode_step_of_more_than_one_token(checkpoint):
    """Without the MTP layer, a call at ``start_pos > 0`` is a decode step of one token; a
    refused one leaves the request where it was."""
    path, _ = checkpoint
    model = DeepseekV4FlashForCausalLM.from_pretrained(path, device=run_device(), max_seq_len=18)
    ids = torch.zeros(1, 18, dtype=torch.long, device=run_device())
    model(ids[:, :16], 0)
    with pytest.raises(ValueError, match="got 2 tokens, the most is 1"):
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
    ("prompt_len", "decode_calls"),
    [
        pytest.param(3, (1, 2, 2, 1), id="short-prompt"),
        # Twice the sliding window: the decode steps overwrite the ring's first slots.
        pytest.param(256, (2, 1), id="two-windows-prompt"),
    ],
)
def test_mtp_drafts_match_the_official_mtp_block(checkpoint, prompt_len, decode_calls):
    """After a prefill and each of ``decode_calls``, decode steps of that many tokens, the MTP
    layer drafts over the call's positions from the tokens after them, a decode step's in one
    draft, the prefill's in two, the second of its last position: the MTP layer's output
    streams, its draft logits over all calls and its window ring, against the official
    ``MTPBlock``, which runs a decode step's positions one at a time, as the official decoder
    does, all fed the unrounded official decoder's last-layer streams, against which the
    streams the model keeps for the draft are checked first. The decoder layer inside takes
    its input rounded apart, through ``h_proj`` and ``e_proj``, so its window ring flips more
    FP8 codes than a decoder layer fed the official input."""
    path, tensors = checkpoint
    max_seq_len = 264
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len, cuda_graph=False, mtp=True
    )
    outputs = []
    mine._mtp = Recorded(mine._mtp, lambda out, *_: outputs.append(out))
    g = torch.Generator().manual_seed(4)
    end = prompt_len + sum(decode_calls)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, end + 1), generator=g).to(run_device())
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
        start = 0
        for n in (prompt_len, *decode_calls):
            mine(ids[:, start : start + n], start)
            ones = [(pos, pos + 1) for pos in range(start, start + n)]
            rows = ([], [])
            for a, b in ones if start else [(0, n)]:
                for i, ref in enumerate(refs):
                    ref(ids[:, a:b], a)
                    rows[i].append(last[i][0])
            rows = [torch.cat(r) for r in rows]
            for i, x in enumerate((mine._hidden[:n], *rows)):
                kept[i].append(x.clone())
            mine._hidden[:n].copy_(rows[0])
            for spans in [ones] if start else [[(0, n - 1)], [(n - 1, n)]]:
                first, stop = spans[0][0], spans[-1][1]
                drafts[0].append(mine.draft(ids[:, first + 1 : stop + 1], first))
                hidden[0].append(outputs.pop())
                for i, ref in enumerate(refs):
                    out = []
                    for a, b in spans:
                        fed = rows[0][None, a - start : b - start]
                        draft = ref.mtp[0](fed, a, ids[:, a + 1 : b + 1])
                        out.append(streams[i])
                    drafts[i + 1].append(draft.float())
                    hidden[i + 1].append(torch.cat(out, 1))
            start += n
        check_within_rounding(*kept, "kept last-layer streams")
        check_within_rounding(*hidden, "MTP output streams")
        check_within_rounding(*drafts, "draft logits")
        _check_decode_state(mine._mtp.block, mine._states[-1], refs[0].mtp[0], end, 3e-2)


@pytest.mark.sm90
def test_a_call_after_position_0_runs_up_to_two_tokens(checkpoint):
    """With the MTP layer, a decode step and a draft after position 0 each run up to two
    positions; a refused call leaves the request and its drafts where they were."""
    path, _ = checkpoint
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=64, mtp=True
    )
    ids = torch.arange(2, 12, device=run_device()).view(1, -1)
    mine(ids[:, :5], 0)
    mine.draft(ids[:, 1:3], 0)
    with pytest.raises(ValueError, match="got 3 tokens, the most is 2"):
        mine.draft(ids[:, 3:6], 2)
    with pytest.raises(ValueError, match="got 3 tokens, the most is 2"):
        mine(ids[:, 5:8], 5)
    mine.draft(ids[:, 3:5], 2)
    mine(ids[:, 5:7], 5)


def _check_same_caches(states: list, refs: list) -> None:
    """Assert the layers' ``states`` hold the KV and indexer caches of ``refs`` bitwise."""
    for i, (mine, ref) in enumerate(zip(states, refs, strict=True)):
        assert torch.equal(mine.kv, ref.kv), f"layer {i} KV cache"
        if ref.index is not None:
            for name in ("codes", "scales"):
                state = getattr(mine.index, name), getattr(ref.index, name)
                assert torch.equal(*state), f"layer {i} indexer {name}"


@pytest.mark.sm90
@pytest.mark.parametrize(
    "delayed", [None, 0, 1, 2], ids=["in-order", "late-side-0", "late-side-1", "late-side-2"]
)
def test_decode_replays_the_eager_step_bitwise_in_every_phase(
    checkpoint, graph_calls, monkeypatch, delayed
):
    """Decode steps replayed from CUDA graphs return the eager step's logits bitwise and leave
    the same KV and indexer caches, over two requests: the first, from a one-token prompt, takes
    each of the four phases at least twice; the second replays the graphs the first captured.
    An indexer top-k of 8 lets its scores reach the logits. Delaying the blocks of any one side
    stream changes no result, so every reader of a block waits for it."""
    if delayed is not None:
        # The longest stretch runs from the attention's first fork, through both query
        # projections and the indexer's selection, to its last joins.
        delay_side_streams(monkeypatch, delayed)
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    eager, graph = (
        DeepseekV4FlashForCausalLM(
            config, device=run_device(), max_seq_len=264, cuda_graph=cuda_graph
        )
        for cuda_graph in (False, True)
    )
    for model in (eager, graph):
        model.load_weights(read_checkpoint(path))
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, 265), generator=g).to(run_device())
    requests = ((1, 264), (130, 140))
    for prompt_len, end in requests:
        logits = {}
        for pos in [0, *range(prompt_len, end)]:
            n = prompt_len if pos == 0 else 1
            tokens = ids[:, pos : pos + n]
            logits[pos] = eager(tokens, pos), graph(tokens, pos)
        for pos, (expected, actual) in logits.items():
            assert torch.equal(actual, expected), f"request of {prompt_len}, position {pos}"
        _check_same_caches(graph._states, eager._states)
    decode_steps = sum(end - prompt_len for prompt_len, end in requests)
    assert graph_calls == {"capture_end": 4, "replay": decode_steps - 4}


@pytest.mark.parametrize("moved", [False, True], ids=["built", "moved"])
def test_decode_queries_see_exactly_their_window(moved):
    """KV rows labelled with their positions, written where and when the attention writes them,
    over decode steps of one and two tokens after prefills shorter and longer than the window,
    the second token of some rolled back, across several turns of the window ring: each query's
    window rows hold exactly its sliding window's positions and the call's tokens up to its
    own, and after each step the ring holds every position the next call's first query sees
    before its own. A step is built for each call or, as a CUDA graph replays it, one step a
    length is moved to each call. A decode step of three tokens is refused."""
    cfg = DeepseekV4FlashConfig.from_hf({**_SMALL, "sliding_window": 8})
    win, device = cfg.window_size, torch.device(run_device())
    junk = 1000
    with pytest.raises(ValueError, match="up to 2 tokens, got 3"):
        Step.build(cfg, 5, 3, device)
    for prompt_len in (3, 11):
        cache = torch.full((win + 1,), -1, device=device)
        for q in range(max(0, prompt_len - win), prompt_len):
            cache[q % win] = q
        steps, pos = {}, prompt_len
        for call in "arrdaradrr" * 4:
            n, kept = (1, 1) if call == "d" else (2, 2 if call == "a" else 1)
            step = Step.build(cfg, pos, n, device)
            if moved:
                step = steps.setdefault(n, step).moved_to(pos)
            labels = torch.tensor([pos, pos + 1 + (junk if kept < n else 0)], device=device)[:n]
            cache.index_copy_(0, step.ring(0), labels)
            for i, rows in enumerate(step.window.long()):
                seen = sorted(cache[rows[rows >= 0]].tolist())
                expected = [*range(max(0, pos + i - win + 1), pos), *labels[: i + 1].tolist()]
                assert seen == sorted(expected), (
                    f"query at {pos + i} after a prompt of {prompt_len}"
                )
            if n == 2:
                cache.index_copy_(0, step.settled(), labels[1:])
            pos += kept
            ring = [int(cache[q % win]) for q in range(max(0, pos - win + 1), pos)]
            assert ring == list(range(max(0, pos - win + 1), pos)), f"ring before {pos}"


@pytest.mark.sm90
def test_prompts_of_as_many_key_blocks_take_as_many_key_slots(checkpoint, monkeypatch):
    """A prefill's queries hold their window keys, and the compressed entries a layer shows them
    all of, in whole 64-slot blocks, so a prompt of another length seldom builds new attention
    programs."""
    model = DeepseekV4FlashForCausalLM.from_pretrained(
        checkpoint[0], device=run_device(), max_seq_len=512
    )
    attention = mock.Mock(wraps=model._ops.attention)
    monkeypatch.setattr(model._ops, "attention", attention)
    top_k = _SMALL["index_topk"]
    for prompt_len, window, entries in ((5, 64, 0), (60, 64, 0), (130, 128, 64), (300, 128, 64)):
        attention.reset_mock()
        model(torch.zeros((1, prompt_len), dtype=torch.int64, device=run_device()), 0)
        slots = [call.args[2].shape[-1] for call in attention.call_args_list]
        assert slots == [window, window + top_k, window + entries]


_VERIFIED = (
    (1, "drrarraadarada"),
    (120, "aaarrarada"),
    (254, "a"),
    (255, "a"),
    (3, "ddddd"),
    (127, "d"),
    (255, "d"),
)


def _verified_calls(ids: torch.Tensor, prompt_len: int, calls: str, junk: int = 1):
    """Yield each call of a ``_VERIFIED`` request over the tokens ``ids`` (``[1, S]``): its
    tokens, its start and how many of its tokens the next call starts after.

    A request is a prompt of ``prompt_len`` tokens, then per letter of ``calls``: "a" verifies
    a token and an accepted draft, "r" a token and a rejected draft, the next token plus
    ``junk``, and "d" is a decode step of one token. Windows of four close at every fourth
    position, of 128 at the 128th: ``_VERIFIED`` accepts and rejects drafts closing either
    window at their first or second token, drafts whose queries see the first ratio-4 entry
    apart and drafts across the window ring's turn, and closes either window in two decode
    steps of one token."""
    pos = prompt_len
    for call in calls:
        if call == "d":
            yield ids[:, pos : pos + 1], pos, 1
        else:
            draft = ids[:, pos + 1 : pos + 2]
            draft = draft if call == "a" else (draft + junk) % _SMALL["vocab_size"]
            yield torch.cat([ids[:, pos : pos + 1], draft], 1), pos, 2 if call == "a" else 1
        pos += 2 if call == "a" else 1


@pytest.mark.sm90
def test_verify_gives_the_official_logits_at_the_accepted_tokens(checkpoint):
    """Over the calls of ``_VERIFIED``, the logits of every token the next call starts after
    match the official model's, which runs those tokens alone, one a step, as if no rejected
    draft was ever passed. After each request, the first layer's window ring matches the
    official one: the layer's input, the token embeddings, is the official layer's, while the
    later layers' inputs drift apart by rounding, which the logits bound."""
    path, tensors = checkpoint
    max_seq_len = 264
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len, cuda_graph=False, mtp=True
    )
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, max_seq_len), generator=g).to(run_device())
    logits = ([], [], [])
    with official_defaults(run_device()), torch.inference_mode():
        on_device = {k: v.to(run_device()) for k, v in tensors.items()}
        refs = [official_model(on_device, _SMALL, max_seq_len, rounded=r) for r in (False, True)]
        for prompt_len, calls in _VERIFIED:
            for model in (mine, *refs):
                model(ids[:, :prompt_len], 0)
            for tokens, start, kept in _verified_calls(ids, prompt_len, calls):
                logits[0].append(verified(mine, tokens, start)[:kept])
                for out, ref in zip(logits[1:], refs, strict=True):
                    out.append(
                        torch.cat([ref(tokens[:, i : i + 1], start + i) for i in range(kept)])
                    )
            _check_decode_state(mine._layers[0], mine._states[0], refs[0].layers[0], start + kept)
    check_within_rounding(*logits, "logits of the accepted tokens")


@pytest.mark.sm90
@pytest.mark.parametrize(
    "delayed", [None, 0, 1, 2], ids=["in-order", "late-side-0", "late-side-1", "late-side-2"]
)
def test_verify_replays_the_eager_call_bitwise(checkpoint, graph_calls, monkeypatch, delayed):
    """Verified calls, decode steps and the drafts after them, replayed from CUDA graphs, return
    the eager calls' logits bitwise over the calls of ``_VERIFIED`` and leave the same caches,
    each call captured once per length and phase, each draft once per length. Delaying the
    blocks of any one side stream changes no result. A rejected draft leaves no trace: with
    other rejected drafts, which the MTP layer also drafts over before they are rolled back, the
    logits of the accepted tokens, the drafts and the caches are the same bitwise."""
    if delayed is not None:
        delay_side_streams(monkeypatch, delayed)
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    eager, graph, other = (
        DeepseekV4FlashForCausalLM(
            config, device=run_device(), max_seq_len=264, cuda_graph=cuda_graph, mtp=True
        )
        for cuda_graph in (False, True, False)
    )
    for model in (eager, graph, other):
        model.load_weights(read_checkpoint(path))
    g = torch.Generator().manual_seed(6)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, 264), generator=g).to(run_device())
    phases = []
    for prompt_len, calls in _VERIFIED:
        for model in (eager, graph, other):
            model(ids[:, :prompt_len], 0)
            model.draft(ids[:, 1 : prompt_len + 1], 0)
        junk = (_verified_calls(ids, prompt_len, calls, j) for j in (1, 1, 2))
        for (tokens, start, kept), (same, _, _), (others, _, _) in zip(*junk, strict=True):
            n = tokens.shape[1]
            expected, actual = verified(eager, tokens, start), verified(graph, same, start)
            assert torch.equal(actual, expected), f"call at position {start}"
            rows = verified(other, others, start)[:kept]
            assert torch.equal(rows, expected[:kept]), f"other drafts, call at position {start}"
            after = ids[:, start + 1 : start + kept + 1]
            drafts = [model.draft(after, start) for model in (eager, graph)]
            assert torch.equal(drafts[1], drafts[0]), f"draft after the call at {start}"
            if kept == n:
                draft = other.draft(after, start)
                assert torch.equal(draft, drafts[0]), f"other drafts, draft at {start}"
            else:
                other.draft(ids[:, start + 1 : start + n + 1], start)
            # Which token closes a window of 4 and of 128, if any, and whether the ratio-4
            # indexer holds an entry.
            closing = (
                next((i for i in range(n) if (start + i + 1) % r == 0), None) for r in (4, 128)
            )
            phases += [("call", n, *closing, start + n >= 4), ("draft", kept)]
    for model in (graph, other):
        _check_same_caches(model._states, eager._states)
    assert graph_calls == {
        "capture_end": len(set(phases)),
        "replay": len(phases) - len(set(phases)),
    }


@pytest.mark.sm90
def test_speculate_takes_the_official_argmax(checkpoint):
    """``speculate`` from prompts before the first window closes and across the window ring's
    turn, every other draft replaced by the token ``generate`` takes there, so drafts are both
    accepted and rejected: each token's official logit, given the tokens before it, is the
    official maximum to within twice the reference's own bfloat16 rounding of the logits; it
    stops at an EOS token, after ``max_new_tokens`` tokens and, from the longest prompt,
    earlier, once the sequence fills ``max_seq_len``."""
    path, tensors = checkpoint
    max_seq_len = 190
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len, cuda_graph=True, mtp=True
    )
    vocab = _SMALL["vocab_size"]
    g = torch.Generator().manual_seed(7)
    drafted = mine.draft
    with official_defaults(run_device()):
        on_device = {k: v.to(run_device()) for k, v in tensors.items()}
        ref, rounded = (
            official_model(on_device, _SMALL, max_seq_len, rounded=r) for r in (False, True)
        )
    for n in (1, 6, 120):
        prompt = torch.randint(0, vocab, (n,), generator=g).tolist()
        greedy = mine.generate(prompt, 72, eos_token_id=-1)
        mine.draft = assisted_draft(drafted, n, greedy)
        out, accepted = mine.speculate(prompt, 72, eos_token_id=-1)
        assert len(out) == min(72, max_seq_len - n) and 0 < accepted < len(out)
        with official_defaults(run_device()), torch.inference_mode():
            ids = torch.tensor([prompt + out[:-1]])
            steps = [(ids[:, :n], 0)] + [(ids[:, p : p + 1], p) for p in range(n, ids.shape[1])]
            for token, (step, pos) in zip(out, steps, strict=True):
                check_argmax_within_rounding(
                    token,
                    ref(step, pos)[0].float(),
                    rounded(step, pos)[0].float(),
                    f"prompt of {n} tokens, position {pos}",
                )
        eos = out[len(out) // 2]
        stop = out.index(eos) + 1
        mine.draft = assisted_draft(drafted, n, greedy)
        assert mine.speculate(prompt, 72, eos_token_id=eos)[0] == out[:stop]
    assert mine.speculate(prompt, 0)[0] == []


@pytest.mark.sm90
def test_a_request_after_another_matches_a_fresh_model(checkpoint):
    """A request after another on the same model returns, call by call, the logits and drafts a
    fresh model returns for it, bitwise. The first request fills the sliding window, both
    compressors and the indexer's cache past position 256; the second crosses the ratio-4 and
    ratio-128 boundaries again. The MTP layer only adds the hidden states it keeps, so its model
    covers the decoder's path too."""
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    used, fresh = (
        DeepseekV4FlashForCausalLM(
            config, device=run_device(), max_seq_len=264, cuda_graph=False, mtp=True
        )
        for _ in range(2)
    )
    for model in (used, fresh):
        model.load_weights(read_checkpoint(path))
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, _SMALL["vocab_size"], (2, 259), generator=g).to(run_device())
    check_request_after_another(
        used, fresh, (ids[:1], [257, 1]), (ids[1:, :131], [127, 1, 1, 1]), draft=True
    )


def test_the_request_cache_gives_a_slot_to_one_request_at_a_time():
    """Slots are taken lowest first, each by one request until it is freed; an allocation with
    none free, freeing a slot no request holds and reading the state of one are refused."""
    cache = RequestCache(
        DeepseekV4FlashConfig.from_hf(_SMALL), 3, 64, torch.device(run_device()), mtp=True
    )
    assert cache.allocate() == 0
    for slot in (1, 3, -1):
        with pytest.raises(ValueError, match=f"slot {slot} holds no request"):
            cache.states(slot)
    assert [cache.allocate() for _ in range(2)] == [1, 2]
    with pytest.raises(RuntimeError, match="all 3 slots"):
        cache.allocate()
    cache.free(1)
    with pytest.raises(ValueError, match="slot 1 holds no request"):
        cache.free(1)
    assert cache.allocate() == 1


def _tensors(state) -> list[torch.Tensor]:
    """The tensors of a layer's state, or of a list of them, viewed as bytes."""
    if state is None:
        return []
    if isinstance(state, torch.Tensor):
        return [state.view(torch.uint8)]
    return [t for part in state for t in _tensors(part)]


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("prompt_len", "calls"),
    [
        pytest.param(1, "drrarraada", id="short-prompt"),
        pytest.param(120, "aaarrarada", id="long-prompt"),
    ],
)
def test_a_request_in_a_dirty_slot_matches_a_fresh_model(checkpoint, prompt_len, calls):
    """A request run in the middle slot of a three-slot cache whose every byte is 0x7F, FP8 NaN
    codes and floats near the largest finite, returns, call by call, the logits and drafts a
    fresh model returns for it, bitwise, and leaves the other slots' state unchanged. The short
    request starts before any window has closed; the long one closes a window of 128 tokens and
    turns the window ring."""
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    mine, fresh = (
        DeepseekV4FlashForCausalLM(
            config, device=run_device(), max_seq_len=264, cuda_graph=True, mtp=True
        )
        for _ in range(2)
    )
    for model in (mine, fresh):
        model.load_weights(read_checkpoint(path))
    cache = RequestCache(config, 3, 264, mine.device, mtp=True)
    for t in _tensors(cache.layers):
        t.fill_(0x7F)
    others = [t[[0, 2]].clone() for t in _tensors(cache.layers)]
    cache.allocate()
    mine._states = cache.states(cache.allocate())
    g = torch.Generator().manual_seed(8)
    ids = torch.randint(0, _SMALL["vocab_size"], (1, 264), generator=g).to(run_device())
    for tokens, start, kept in [
        (ids[:, :prompt_len], 0, prompt_len),
        *_verified_calls(ids, prompt_len, calls),
    ]:
        after = ids[:, start + 1 : start + kept + 1]
        run = verified if start else lambda model, tokens, start: model(tokens, start)
        logits, expected = (run(model, tokens, start) for model in (mine, fresh))
        assert torch.equal(logits, expected), f"call at position {start}"
        drafts = [model.draft(after, start) for model in (mine, fresh)]
        assert torch.equal(*drafts), f"draft after the call at {start}"
    for t, before in zip(_tensors(cache.layers), others, strict=True):
        assert torch.equal(t[[0, 2]], before)


_BATCH_LEN = 384
_BATCH_SIZES = (1, 3, 17, 3, 17, 1, 17, 3, 17, 1, 17, 17)
_PROMPTS = (0, 1, 3, 6, 119, 121, 123, 124, 126, 127, 128, 249, 250, 251, 253, 254)
_PROMPTS += (_BATCH_LEN - len(_BATCH_SIZES),)


def _batches() -> Iterator[tuple[list[int], list[int]]]:
    """The slots and positions of steps of ``_BATCH_SIZES`` of 17 requests, the one in slot ``s``
    after a prompt of ``_PROMPTS[s]`` tokens, slot 0's after none. A step's rows are in no order of
    slots and close a window of 4 or of 128 or turn the window ring in some rows only. The last
    slot's request is in every step and ends at the cache's last position. ``_BATCH_LEN``, a
    multiple of 128 as ``decode_batch`` requires, holds three windows of 128, each closed by some
    request. 17 requests are past the 16 rows up to which the FP8 GEMMs run a kernel of their own.
    Each size comes back after others, and 17 often enough that every request closes a window of
    4."""
    rng, passed = random.Random(9), list(_PROMPTS)
    for size in _BATCH_SIZES:
        slots = [16, *rng.sample(range(16), size - 1)]
        yield slots, [passed[slot] for slot in slots]
        for slot in slots:
            passed[slot] += 1


def _batch_ids() -> torch.Tensor:
    """The tokens ``[17, _BATCH_LEN]`` of the requests of ``_batches``."""
    g = torch.Generator().manual_seed(9)
    shape = (len(_PROMPTS), _BATCH_LEN)
    return torch.randint(0, _SMALL["vocab_size"], shape, generator=g).to(run_device())


def _chunks(n: int) -> list[int]:
    """Lengths of the chunks a prompt of ``n`` tokens runs in, which end at 128 and 130 if it is
    past them. They take four values in all, as each length builds kernels of its own."""
    chunks = []
    for start, stop in itertools.pairwise(sorted({0, *(cut for cut in (128, 130) if cut < n), n})):
        rest, span = stop - start, []
        for length in (242, 116, 3, 1):
            span += [length] * (rest // length)
            rest %= length
        chunks += reversed(span)
    return chunks


def _prefilled(
    model, ids: torch.Tensor, whole: Container[int] = ()
) -> tuple[RequestCache, list[list[torch.Tensor]]]:
    """A cache, every byte 0x7F before ``prefill_batch`` ran the requests' prompts, those of the
    slots ``whole`` in one chunk and the others in ``_chunks``, and by slot a list of the logits of
    its prompt's last token, if it has a prompt."""
    cache = RequestCache(model.config, len(_PROMPTS), _BATCH_LEN, model.device)
    for t in _tensors(cache.layers):
        t.fill_(0x7F)
    slots, logits = [cache.allocate() for _ in _PROMPTS], [[] for _ in _PROMPTS]
    chunks = [[n] if slot in whole else _chunks(n) for slot, n in enumerate(_PROMPTS)]
    while slots := [slot for slot in slots if chunks[slot]]:
        starts = [cache.passed[slot] for slot in slots]
        ends = [start + chunks[slot].pop(0) for slot, start in zip(slots, starts, strict=True)]
        tokens = [ids[slot, a:b] for slot, a, b in zip(slots, starts, ends, strict=True)]
        out = model.prefill_batch(tokens, starts, slots, cache)
        for slot, row in zip(slots, out.split(1), strict=True):
            logits[slot] = [row]
    return cache, logits


# Each chunk length builds its own kernels; without cached ones this outlasts the nightly's limit.
@pytest.mark.timeout(1800, method="thread")
@pytest.mark.sm90
def test_batched_steps_match_the_official_model_run_a_request_at_a_time(checkpoint):
    """Each request's logits of its prompt, run in chunks cut inside windows of 4 and at the end of
    one of 128, the last starting after the window ring has wrapped and longer than the sliding
    window, and of its tokens in ``_batches`` match the official model's, which runs it alone, the
    prompt whole and then one token a step, to within twice the reference's own rounding, and so do
    the compressed entries of the request that fills its slot: a rotation wrong in some entries
    hardly moves the logits. These are not ``forward``'s bit for bit, as ops round a row by the
    batch it is in. The official model keeps compressor state from one request to the next, so each
    starts from a new model's buffers."""
    path, tensors = checkpoint
    mine = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=_BATCH_LEN, cuda_graph=False
    )
    ids = _batch_ids()
    cache, logits = _prefilled(mine, ids)
    for slots, positions in _batches():
        out = mine.decode_batch(ids[slots, positions], positions, slots, cache)
        for slot, row in zip(slots, out, strict=True):
            logits[slot].append(row[None])
    with official_defaults(run_device()), torch.inference_mode():
        on_device = {k: v.to(run_device()) for k, v in tensors.items()}
        refs = [official_model(on_device, _SMALL, _BATCH_LEN, rounded=r) for r in (False, True)]
        new = [[b.clone() for b in ref.buffers()] for ref in refs]
        for slot, (actual, n) in enumerate(zip(logits, _PROMPTS, strict=True)):
            for ref, buffers in zip(refs, new, strict=True):
                for b, first in zip(ref.buffers(), buffers, strict=True):
                    b.copy_(first)
            bounds = itertools.pairwise(sorted({0, *range(n, cache.passed[slot] + 1)}))
            steps = [(ids[slot : slot + 1, p:q], p) for p, q in bounds]
            expected, rounded = ([ref(*step) for step in steps] for ref in refs)
            check_within_rounding(actual, expected, rounded, f"request {slot}'s logits")
        win, states = mine.config.window_size, cache.states(slot)[1:]
        kept = [state.kv[:, win + 1 :] for state in states]
        official = ([layer.attn.kv_cache[:, win:] for layer in ref.layers[1:]] for ref in refs)
        check_within_rounding(kept, *official, "the last request's entries")
        index = states[0].index
        kept = [index.codes[:, :, 0].float() * index.scales]
        official = ([ref.layers[1].attn.indexer.kv_cache] for ref in refs)
        check_within_rounding(kept, *official, "the last request's indexer entries")


@pytest.mark.sm90
def test_a_batch_of_one_gives_the_one_request_step_bitwise(checkpoint, monkeypatch):
    """A prompt in one chunk, of one token, short of the sliding window or past it, and steps of
    one request after it, the first run again after it raised past the last layer and the later
    ones replayed from a CUDA graph, return the logits ``forward`` returns in the model's own cache
    bitwise, before the first window of 4 closes and over the closing of one of 128, and leave
    ``forward``'s request where it was. An indexer top-k of 8 lets its scores reach the logits."""
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    model = DeepseekV4FlashForCausalLM(config, device=run_device(), max_seq_len=_BATCH_LEN)
    model.load_weights(read_checkpoint(path))
    ids = _batch_ids()
    compared = (16, 1, 4, 15)
    cache, logits = _prefilled(model, ids, whole=compared)
    with monkeypatch.context() as patch, pytest.raises(MemoryError):
        patch.setattr(model, "_logits", mock.Mock(side_effect=MemoryError))
        model.decode_batch(ids[16, _PROMPTS[16:]], _PROMPTS[16:], [16], cache)
    for slot in compared:
        n, row = _PROMPTS[slot], ids[slot : slot + 1]
        assert torch.equal(model(row[:, :n], 0), logits[slot][0]), f"slot {slot}'s prompt"
        for p in range(n, n + 10):
            expected = model(row[:, p : p + 1], p)
            actual = model.decode_batch(row[:, p], [p], [slot], cache)
            assert torch.equal(actual, expected), f"slot {slot}, position {p}"


@pytest.mark.sm90
def test_batched_steps_replay_the_eager_step_bitwise(checkpoint, graph_calls):
    """``_batches`` replayed from CUDA graphs return the eager steps' logits bitwise, over two
    caches in turn, each of which captures one graph a size. Every step's logits are kept to the
    end, so a replay that writes over them fails. A dropped cache is freed with its graphs."""
    path, _ = checkpoint
    config = DeepseekV4FlashConfig.from_hf({**_SMALL, "index_topk": 8})
    eager, graph = (
        DeepseekV4FlashForCausalLM(
            config, device=run_device(), max_seq_len=_BATCH_LEN, cuda_graph=cuda_graph
        )
        for cuda_graph in (False, True)
    )
    for model in (eager, graph):
        model.load_weights(read_checkpoint(path))
    ids, logits = _batch_ids(), []
    runs = [(model, _prefilled(model, ids)[0]) for model in (eager, graph, graph)]
    for slots, positions in _batches():
        call = ids[slots, positions], positions, slots
        logits.append([model.decode_batch(*call, cache) for model, cache in runs])
    for expected, *actual in logits:
        assert all(torch.equal(rows, expected) for rows in actual)
    captured = 2 * len(set(_BATCH_SIZES))
    assert graph_calls == {"capture_end": captured, "replay": 2 * len(logits) - captured}
    dropped = weakref.ref(runs.pop()[1])
    assert dropped() is None and len(graph._batch_graphs) == 1


@pytest.mark.sm90
def test_a_block_of_the_batched_indexer_scores_one_request(checkpoint, monkeypatch):
    """Each block of queries the indexer's kernel scores in a step of three requests has the
    window of one of them, so it walks no other's entries."""
    model = DeepseekV4FlashForCausalLM.from_pretrained(
        checkpoint[0], device=run_device(), max_seq_len=256, cuda_graph=False
    )
    cache, ids = RequestCache(model.config, 4, 256, model.device), _batch_ids()[:3, :9]
    slots = [cache.allocate() for _ in range(4)][::-1][:3]
    model.prefill_batch(list(ids[:, :8]), [0] * 3, slots, cache)
    score = mock.Mock(wraps=model._ops.index_logits)
    monkeypatch.setattr(model._ops, "index_logits", score)
    model.decode_batch(ids[:, 8], [8] * 3, slots, cache)
    (queries,) = {k._ROWS // k.heads for k in score._mock_wraps.iter_kernels()}
    first, end = score.call_args.args[3:5]
    assert (end - first).view(-1, queries).count_nonzero(dim=1).tolist() == [1, 1, 1]


def test_batched_calls_refuse_what_a_cache_cannot_run():
    """No request, a slot given twice or holding no request, a position its request is not at or
    past the cache, lists of different lengths, and a cache longer than the model, with part of a
    window or of another config are refused, as is an empty chunk. A chunk that raises while it
    runs leaves its request at position 0."""
    config = DeepseekV4FlashConfig.from_hf(_SMALL)
    model = DeepseekV4FlashForCausalLM(config, device=run_device(), max_seq_len=256)
    cache, part, long = (RequestCache(config, 4, n, model.device) for n in (256, 192, 384))
    fewer = {**_SMALL, "num_hidden_layers": 2, "compress_ratios": [0, 4, 0]}
    other = RequestCache(DeepseekV4FlashConfig.from_hf(fewer), 4, 256, model.device)
    for c in (cache, part, long, other):
        assert [c.allocate() for _ in range(3)] == [0, 1, 2]
        c.passed.update({0: 5, 1: 256})
    one, none = torch.zeros(2, 1, dtype=torch.long, device=run_device()).split([1, 0], dim=1)
    both = (model.decode_batch, one.view(-1)), (model.prefill_batch, one)
    empty = (model.decode_batch, none.view(-1)), (model.prefill_batch, [])
    for calls, positions, slots, c, match in [
        (empty, (), (), cache, r"got \[\] tokens"),
        (both, (5, 5), (0, 0), cache, "given twice"),
        (both, (5, 0), (0, 3), cache, "slot 3 holds no request"),
        (both, (5, 1), (0, 2), cache, r"at positions \[5, 0\], got \[5, 1\]"),
        (both, (5, 256), (0, 1), cache, "position 257 exceeds the cache's 256"),
        (both, (5,), (0,), cache, r"got \[1, 1\] tokens, positions \[5\]"),
        (both, (5, 0), (0,), cache, r"slots \[0\]"),
        (both, (5, 0), (0, 2), part, r"multiple of each of \(4, 128\)"),
        (both, (5, 0), (0, 2), long, "at most 256"),
        (both, (5, 0), (0, 2), other, "another config"),
        ([(model.prefill_batch, none)], (5, 0), (0, 2), cache, r"got \[0, 0\] tokens"),
    ]:
        for call, ids in calls:
            with pytest.raises(ValueError, match=match):
                call(ids, positions, slots, c)
    assert cache.passed == {0: 5, 1: 256, 2: 0}
    with pytest.raises(AttributeError):
        model.prefill_batch(one[:1], [5], [0], cache)
    assert cache.passed[0] == 0


def test_the_throughput_run_samples_the_first_layer_of_each_kind():
    """The throughput run gives every layer the weights of the first sampled layer of its kind,
    and refuses a sample that leaves a kind out."""
    from scripts.model_throughput_rows import common

    kinds = ["window", "window", "ratio-4", "ratio-128", "ratio-4"]
    assert common.first_of_each_kind(kinds, 4) == {"window": 0, "ratio-4": 2, "ratio-128": 3}
    with pytest.raises(ValueError, match="ratio-128"):
        common.first_of_each_kind(kinds, 3)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_the_throughput_run_refuses_non_finite_logits(bad):
    """A run whose logits overflowed reports an error, not its tokens/s."""
    from scripts.model_throughput_rows import common

    common.check_finite([torch.zeros(2), torch.ones(2)])
    with pytest.raises(ValueError, match="non-finite"):
        common.check_finite([torch.zeros(2), torch.tensor([0.0, bad])])


def test_a_layer_call_counts_the_seconds_one_more_call_adds(monkeypatch):
    """Two calls less one reads one call and leaves out the start from an idle device: a call
    that takes 20 ms, and 10 ms more when a synchronize has left the device idle, reads 20 ms."""
    from scripts.model_throughput_rows import common

    idle = [True]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: idle.__setitem__(0, True))

    def call():
        time.sleep(0.03 if idle[0] else 0.02)
        idle[0] = False

    assert common.layer_call_seconds(call) == pytest.approx(0.02, abs=0.004)


def test_a_throughput_run_killed_mid_model_leaves_that_model_an_error(monkeypatch, tmp_path):
    """While each model is timed, the JSON on disk already holds the finished models' results
    and an error for every other model, so a run killed there, even by SIGKILL, leaves the report
    a row for each."""
    from scripts import model_throughput as throughput

    output = tmp_path / "throughput.json"
    on_disk = []

    def done(device, sizes):
        on_disk.append(json.loads(output.read_text()))
        return {"run": "x"}

    def killed(device, sizes):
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
    """The nightly's layer-by-layer timing (``scripts/model_throughput_rows``) runs what
    ``forward`` runs: with each layer filled, run over the prefills and decode steps, and dropped
    before the next, its logits of the prompt and of every decode step equal ``forward``'s."""
    path, tensors = checkpoint
    from scripts.model_throughput_rows import common
    from scripts.model_throughput_rows.deepseek_v4_flash import deepseek_layer_by_layer

    lengths, steps = (130, 260), 6
    max_seq_len = lengths[-1] + steps
    whole = DeepseekV4FlashForCausalLM.from_pretrained(
        path, device=run_device(), max_seq_len=max_seq_len
    )
    alone = DeepseekV4FlashForCausalLM(
        DeepseekV4FlashConfig.from_hf(_SMALL), device=run_device(), max_seq_len=max_seq_len
    )
    device = alone.device
    load_outside(alone, common.sample_outside(tensors, device))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(_SMALL["vocab_size"], (1, lengths[-1]), generator=g).to(device)
    tokens = [
        torch.randint(_SMALL["vocab_size"], (1, 1), generator=g).to(device) for _ in range(steps)
    ]
    with torch.accelerator.device_index(device.index), torch.inference_mode():
        prefill, decode, logits = deepseek_layer_by_layer(
            alone, lambda i: common.sample_layer(tensors, i, device), prompt, tokens, lengths
        )
    expected = [whole(prompt, 0)]
    expected += [whole(token, lengths[-1] + t) for t, token in enumerate(tokens)]
    for got, want in zip(logits, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert alone._layers == [None] * len(alone._layers)
    assert min(prefill.values()) > 0 and decode > 0
