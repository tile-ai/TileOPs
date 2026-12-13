"""Batch-1 prefill and decode tokens/s of the models under ``models/``, on one GPU, for the
nightly report.

The weights are random: like a model test, the run reads no checkpoint. Qwen3.8-27B (54 GB)
runs whole. DeepSeek-V4-Flash (156 GB) and GLM-5.3-Flash (337 GB) do not fit one H200, so they
run one layer at a time (:func:`deepseek_layer_by_layer`, :func:`glm_layer_by_layer`). A
whole-model call is timed from an idle device to an idle device.
The prefills cover ``PREFILL_LENGTHS``, a short, a medium and a long prompt. Decode follows a
prefill; its steps take one token each with no host read between them, replay CUDA graphs, and
are timed as one run of ``DECODE_STEPS`` steps, which spreads the run's start from an idle
device over them. The per-layer graphs leave out what a whole-model replay adds each step: the
host work of moving the step and copying the token in and the logits out, and the step's
derived tensors: DeepSeek-V4-Flash's key indices, which its prefill seconds leave out as well,
and GLM-5.3-Flash's pool counts and tail indices. GLM-5.3-Flash's vision encoder is a row of its
own, timed on one square image of each of ``IMAGE_TOKENS`` merged tokens.

Qwen3.8-Flash-Next's text-model row runs all 48 layers one at a time, with all 512 experts and
the full PLE table. Weights are generated directly in bf16 on the device, outside the timed
calls. As with the other layer-by-layer rows, transfer and whole-model scheduling costs are
not part of the result. Its component rows each time one component at the published widths
with a reduced PLE vocabulary: each prefill and each run of ``DECODE_STEPS`` decode steps
replays a CUDA graph, timed on the device by CUDA events, after an untimed reset and, for
decode, the prefill of its context.

Usage: ``python scripts/model_throughput.py --output model_throughput.json``.
Select a row with ``--models qwen3_8_flash_next/qwen_atten``; omit it to run every nightly row.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import statistics
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from models.causal_lm import indexed_device
from models.components.hybrid_decoder import load_hybrid_layer
from models.components.hyper_connection import MixedLater
from models.components.moe import MoE, load_moe
from models.components.step import Step as QwenStep
from models.deepseek_v4_flash import DeepseekV4FlashConfig, DeepseekV4FlashForCausalLM
from models.deepseek_v4_flash import loader as deepseek_loader
from models.deepseek_v4_flash.layers import Step
from models.glm5_next import Glm5NextConfig, Glm5NextForCausalLM, Glm5NextVisionConfig
from models.glm5_next import loader as glm_loader
from models.glm5_next.vision import VisionEncoder
from models.loader import load_outside
from models.qwen3_8 import Qwen3_8Config, Qwen3_8ForCausalLM
from models.qwen3_8_flash_next import loader as flash_next_loader
from models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from models.qwen3_8_flash_next.layers import PLE, GatedDeltaNet, GatedResidual, QwenAtten
from models.qwen3_8_flash_next.model import Qwen3_8FlashNextForCausalLM
from models.qwen3_8_flash_next.ops import ModelOps as FlashNextOps
from workloads.models import deepseek_v4_flash as deepseek_reference
from workloads.models import glm5_next as glm_reference
from workloads.models import qwen3_8 as qwen_reference
from workloads.models import qwen3_8_flash_next as flash_next_reference

PREFILL_LENGTHS = (512, 2048, 4096)
DECODE_STEPS = 32
# A small, a medium and a large image, in merged tokens of four 14-pixel patches: 448, 896 and
# 1792 pixels square, under the processor's 8000-token cap.
IMAGE_TOKENS = (256, 1024, 4096)


def _timed(fn: Callable[[], object]) -> tuple[object, float]:
    """``fn``'s result and its wall seconds, from an idle device to an idle device."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def _median_of_three(reading: Callable[[], float]) -> float:
    """The median of three ``reading()`` values."""
    return statistics.median(reading() for _ in range(3))


def _seconds(fn: Callable[[], object]) -> float:
    """The wall seconds of ``fn`` after one untimed call, which compiles and tunes."""
    fn()
    return _median_of_three(lambda: _timed(fn)[1])


def _layer_call_seconds(call: Callable[[], object]) -> float:
    """The seconds ``call`` adds to a run of calls: two calls less one, which leaves out the
    idle device a timed call starts from."""
    call()
    return _median_of_three(lambda: _timed(lambda: (call(), call()))[1] - _timed(call)[1])


def _first_tokens(h: torch.Tensor | MixedLater, n: int) -> torch.Tensor | MixedLater:
    """The first ``n`` tokens of streams ``h`` (``[1, S, ...]``), or of each tensor of a
    layer's output not yet mixed into them."""
    if isinstance(h, MixedLater):
        return MixedLater(*(t[:, :n].contiguous() for t in h))
    return h[:, :n].contiguous()


def _mix_last(
    settle: Callable[[MixedLater], torch.Tensor],
    prefill: dict[int, float],
    outs: dict[int, MixedLater],
    hd: list[MixedLater],
) -> tuple[float, dict[int, torch.Tensor], list[torch.Tensor]]:
    """Time ``settle``, which mixes the last layer's output into the streams, as a layer: add
    its prefill seconds of each ``outs[n]`` to ``prefill[n]``; return its decode seconds a
    step over the outputs ``hd`` of the decode steps after the longest prefill, and the
    streams."""
    longest = max(outs)
    for n, out in outs.items():
        prefill[n] += _layer_call_seconds(functools.partial(settle, out))
    streams = {n: settle(out) for n, out in outs.items() if n != longest}
    streams[longest], hd, seconds = _decode_after_prefill(
        functools.partial(settle, outs[longest]), lambda: [settle(x) for x in hd]
    )
    return seconds / len(hd), streams, hd


def _check_finite(logits: Sequence[torch.Tensor]) -> None:
    """Raise unless every one of ``logits`` is finite: a run on overflowed random activations
    is not the run real weights make."""
    if not all(torch.isfinite(x).all() for x in logits):
        raise ValueError("the random-weight run produced non-finite logits")


def _sample_layer(sample: dict[str, torch.Tensor], j: int, device: torch.device) -> dict:
    """Layer ``j``'s tensors of ``sample`` on ``device``, named relative to ``layers.<j>.``."""
    key = f"layers.{j}."
    return {n.split(key, 1)[1]: t.to(device) for n, t in sample.items() if key in n}


def _sample_outside(sample: dict[str, torch.Tensor], device: torch.device) -> dict:
    """The tensors of ``sample`` outside its layers, on ``device``."""
    return {n: t.to(device) for n, t in sample.items() if "layers." not in n}


def _first_of_each_kind(kinds: Sequence[object], sampled: int) -> dict[object, int]:
    """The first of the ``sampled`` leading layers of each kind in ``kinds``: a random checkpoint
    of those layers gives every layer of a kind the same weights. Every kind must have one."""
    first: dict[object, int] = {}
    for j in range(sampled):
        first.setdefault(kinds[j], j)
    missing = set(kinds) - set(first)
    if missing:
        raise ValueError(f"the first {sampled} layers hold no layer of kinds {sorted(missing)}")
    return first


def _decode_after_prefill(
    prefill: Callable[[], torch.Tensor], run: Callable[[], list[torch.Tensor]]
) -> tuple[torch.Tensor, list[torch.Tensor], float]:
    """Run a layer's decode steps (``run``) once eagerly, so they compile, on the state the
    layer's last prefill of the whole prompt left, capture them in one CUDA graph and replay it
    once, which uploads it to the device; run ``prefill``, which starts the request afresh, and
    time a second replay. Return the prefill's output, the steps' outputs and the second
    replay's seconds."""
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    graph.replay()
    out = prefill()
    _, seconds = _timed(graph.replay)
    return out, outputs, seconds


def _outside_seconds(
    model: DeepseekV4FlashForCausalLM | Glm5NextForCausalLM | Qwen3_8FlashNextForCausalLM,
    build_step: Callable[[int], object],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
) -> tuple[dict[int, float], float]:
    """The seconds of everything a layer-by-layer run times outside its layers: for each ``n``
    in ``lengths``, a prefill's streams of the first ``n`` tokens of ``prompt``, its step
    (``build_step(n)``) and its logits; and one decode step's streams, logits and argmax, the
    steps taking ``tokens`` replayed in one CUDA graph. The last of ``lengths`` must be the
    prompt's length, and the prompt and ``tokens`` must fit ``model.max_seq_len``."""
    ops, total = model.ops, prompt.shape[1]
    if lengths[-1] != total:
        raise ValueError(f"the last length must be the prompt's {total} tokens, got {lengths[-1]}")
    if total + len(tokens) > model.max_seq_len:
        raise ValueError(
            f"{total} + {len(tokens)} positions exceed max_seq_len {model.max_seq_len}"
        )

    def outside_prefill(n: int) -> torch.Tensor:
        h = model.streams(prompt[:, :n])
        build_step(n)
        return model.logits(h)

    def outside_decode() -> None:
        for token in tokens:
            ops.argmax(model.logits(model.streams(token)))

    prefill = {n: _seconds(lambda n=n: outside_prefill(n)) for n in lengths}
    outside_decode()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outside_decode()
    return prefill, _seconds(graph.replay) / len(tokens)


def deepseek_layer_by_layer(
    model: DeepseekV4FlashForCausalLM,
    weights_of: Callable[[int], dict[str, torch.Tensor]],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
) -> tuple[dict[int, float], float, list[torch.Tensor]]:
    """Run ``model`` one layer at a time on its current device, dropping each layer after use.

    Returns the prefill seconds of the first ``n`` tokens of ``prompt`` (``[1, S]``) for each
    ``n`` in ``lengths``, the seconds of one decode step after the whole prompt, and the logits
    of the whole prompt and of each decode step taking ``tokens`` (each ``[1, 1]``), which equal
    ``model.forward``'s. Layer ``i`` is filled from ``weights_of(i)``. The last of ``lengths``
    must be ``S``.

    A layer's prefill time is that of two calls less one, which drops the idle-device start a
    layer inside a whole forward never meets; a layer's decode steps replay one CUDA graph.
    """
    cfg, ops, device = model.config, model.ops, model.device
    total = prompt.shape[1]
    prefill, decode = _outside_seconds(
        model, lambda n: Step.build(cfg, 0, n, device), prompt, tokens, lengths
    )
    prefill_steps = {n: Step.build(cfg, 0, n, device) for n in lengths}
    decode_steps = [Step.build(cfg, total + t, 1, device) for t in range(len(tokens))]
    h = model.streams(prompt)
    hd = [model.streams(token) for token in tokens]
    for i, layer in enumerate(model.layers):
        deepseek_loader.load_layer(layer, weights_of(i), cfg.n_routed_experts)
        for n in lengths:
            prefill[n] += _layer_call_seconds(
                functools.partial(layer, ops, _first_tokens(h, n), prompt[:, :n], prefill_steps[n])
            )
        h, hd, seconds = _decode_after_prefill(
            functools.partial(layer, ops, h, prompt, prefill_steps[total]),
            lambda layer=layer, hd=hd: [
                layer(ops, x, tok, step)
                for x, tok, step in zip(hd, tokens, decode_steps, strict=True)
            ],
        )
        decode += seconds / len(tokens)
        model.layers[i] = None
    seconds, streams, hd = _mix_last(
        lambda out: ops.hc_post(*out), prefill, {n: _first_tokens(h, n) for n in lengths}, hd
    )
    return prefill, decode + seconds, [model.logits(streams[total])] + [model.logits(x) for x in hd]


def _deepseek_v4_flash(device: torch.device) -> dict:
    """DeepSeek-V4-Flash, one layer at a time, decoding after the longest prefill. Its first
    five layers hold the four kinds: sliding-window and ratio-4 hash-routed, ratio 128 and
    ratio 4."""
    published = deepseek_reference.DEEPSEEK_V4_FLASH_CONFIG
    cfg = DeepseekV4FlashConfig.from_hf(published)
    total = max(PREFILL_LENGTHS)
    model = DeepseekV4FlashForCausalLM(cfg, device=device, max_seq_len=total + DECODE_STEPS)
    kinds = [(r, i < cfg.n_hash_layers) for i, r in enumerate(cfg.compress_ratios[: cfg.n_layers])]
    sampled = 5
    first = _first_of_each_kind(kinds, sampled)
    sample = deepseek_reference.random_checkpoint(
        {**published, "num_hidden_layers": sampled}, seed=0
    )
    deepseek_loader.load_outside(model, _sample_outside(sample, device))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(cfg.vocab_size, (1, total), generator=g).to(device)
    tokens = [
        torch.randint(cfg.vocab_size, (1, 1), generator=g).to(device) for _ in range(DECODE_STEPS)
    ]
    prefill, decode, logits = deepseek_layer_by_layer(
        model,
        lambda i: _sample_layer(sample, first[kinds[i]], device),
        prompt,
        tokens,
        PREFILL_LENGTHS,
    )
    _check_finite(logits)
    return {
        "run": "layer by layer",
        "prefill_tokens_per_s": {str(n): n / s for n, s in prefill.items()},
        "decode_tokens_per_s": {str(total): 1 / decode},
    }


def glm_layer_by_layer(
    model: Glm5NextForCausalLM,
    weights_of: Callable[[int], dict[str, torch.Tensor]],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
) -> tuple[dict[int, float], float, dict[int, torch.Tensor], list[torch.Tensor]]:
    """Run ``model`` one layer at a time on its current device, dropping each layer after use.

    Returns the prefill seconds by length and the seconds of one decode step, as
    :func:`deepseek_layer_by_layer` does; then the logits of the first ``n`` tokens of ``prompt`` for
    each ``n`` in ``lengths``, keyed by ``n``, and those of each decode step, which all equal
    ``model.forward``'s. Each prefill length runs through every layer on its own streams. A KDA
    layer's state carries from call to call, so every prefill resets the layer first.
    """
    return _stream_layers(
        model,
        weights_of,
        prompt,
        tokens,
        lengths,
        glm_loader.load_layer,
        lambda layer, h, ids, step: layer(model.ops, h, step),
        lambda out: model.ops.hc_post(*out),
    )


def flash_next_layer_by_layer(
    model: Qwen3_8FlashNextForCausalLM,
    weights_of: Callable[[int], dict[str, torch.Tensor]],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
) -> tuple[dict[int, float], float, dict[int, torch.Tensor], list[torch.Tensor]]:
    """Time every text layer, including PLE, then release its weights and request state."""
    return _stream_layers(
        model,
        weights_of,
        prompt,
        tokens,
        lengths,
        flash_next_loader.load_layer,
        lambda layer, h, ids, step: layer(model.ops, h, ids, step),
    )


def _stream_layers(
    model: Glm5NextForCausalLM | Qwen3_8FlashNextForCausalLM,
    weights_of: Callable[[int], dict[str, torch.Tensor]],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
    load_layer: Callable,
    run: Callable,
    settle: Callable | None = None,
) -> tuple[dict[int, float], float, dict[int, torch.Tensor], list[torch.Tensor]]:
    """Load, reset, time and release each layer; decode follows the longest prefill. A layer
    that leaves its output for the next one to mix in names ``settle``, which mixes the last
    layer's, timed as one more layer.

    Each prefill length carries its own streams. Weight generation/loading stays outside
    timings, which sum layer compute and the embedding/final mixer/head.
    """
    total = prompt.shape[1]
    prefill, decode = _outside_seconds(model, lambda n: model._step(0, n), prompt, tokens, lengths)
    prefill_steps = {n: model._step(0, n) for n in lengths}
    decode_steps = [model._step(total + i, 1) for i in range(len(tokens))]
    streams = {n: model.streams(prompt[:, :n]) for n in lengths}
    hd = [model.streams(token) for token in tokens]
    for i, layer in enumerate(model.layers):
        load_layer(layer, weights_of(i))

        def prefill_layer(n: int, h: torch.Tensor, layer=layer) -> torch.Tensor:
            layer.reset()
            return run(layer, h, prompt[:, :n], prefill_steps[n])

        for n in lengths:
            call = functools.partial(prefill_layer, n, streams[n])
            prefill[n] += _layer_call_seconds(call)
            if n != total:
                streams[n] = call()
        del call
        streams[total], hd, seconds = _decode_after_prefill(
            functools.partial(prefill_layer, total, streams[total]),
            lambda layer=layer, hd=hd: [
                run(layer, x, ids, step)
                for x, ids, step in zip(hd, tokens, decode_steps, strict=True)
            ],
        )
        decode += seconds / len(tokens)
        model.layers[i] = None
        del prefill_layer, layer
    if settle is not None:
        seconds, streams, hd = _mix_last(settle, prefill, streams, hd)
        decode += seconds
    return (
        prefill,
        decode,
        {n: model.logits(h) for n, h in streams.items()},
        [model.logits(x) for x in hd],
    )


def _flash_next_model(device: torch.device) -> dict:
    """All 48 text layers, 512 experts and the complete PLE table, one layer at a time."""
    published = flash_next_reference.QWEN3_8_FLASH_NEXT_CONFIG
    cfg = Qwen3_8FlashNextConfig.from_hf(published)
    total = max(PREFILL_LENGTHS)
    model = Qwen3_8FlashNextForCausalLM(cfg, device=device, max_seq_len=total + DECODE_STEPS)
    flash_next_loader.load_outside(model, flash_next_reference.random_outside(published, 0, device))
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(cfg.vocab_size, (1, total + DECODE_STEPS), generator=g).to(device)
    prefill, decode, prefill_logits, decode_logits = flash_next_layer_by_layer(
        model,
        lambda i: flash_next_reference.random_layer(published, i, i + 1, device),
        ids[:, :total],
        ids[:, total:].split(1, dim=1),
        PREFILL_LENGTHS,
    )
    _check_finite([*prefill_logits.values(), *decode_logits])
    return {
        "run": "layer by layer",
        "prefill_tokens_per_s": {str(n): n / s for n, s in prefill.items()},
        "decode_tokens_per_s": {str(total): 1 / decode},
    }


def _glm5_next(device: torch.device) -> dict:
    """GLM-5.3-Flash, one layer at a time, decoding after the longest prefill. Its first five
    layers hold the three kinds: KDA with a dense MLP, sparse attention with routed experts and
    KDA with routed experts."""
    published = glm_reference.GLM5_3_FLASH_CONFIG
    cfg = Glm5NextConfig.from_hf(published)
    total = max(PREFILL_LENGTHS)
    model = Glm5NextForCausalLM(cfg, device=device, max_seq_len=total + DECODE_STEPS)
    kinds = list(zip(cfg.layer_types, cfg.mlp_layer_types, strict=True))
    sampled = 5
    first = _first_of_each_kind(kinds, sampled)
    text = published["text_config"]
    sample = glm_reference.random_checkpoint(
        {
            **published,
            "text_config": {
                **text,
                "num_hidden_layers": sampled,
                "layer_types": text["layer_types"][:sampled],
                "mlp_layer_types": text["mlp_layer_types"][:sampled],
            },
        },
        seed=0,
    )
    glm_loader.load_outside(model, _sample_outside(sample, device))
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(cfg.vocab_size, (1, total + DECODE_STEPS), generator=g).to(device)
    prefill, decode, prefill_logits, decode_logits = glm_layer_by_layer(
        model,
        lambda i: _sample_layer(sample, first[kinds[i]], device),
        ids[:, :total],
        ids[:, total:].split(1, dim=1),
        PREFILL_LENGTHS,
    )
    _check_finite([*prefill_logits.values(), *decode_logits])
    return {
        "run": "layer by layer",
        "prefill_tokens_per_s": {str(n): n / s for n, s in prefill.items()},
        "decode_tokens_per_s": {str(total): 1 / decode},
    }


def _glm5_next_vision(device: torch.device) -> dict:
    """GLM-5.3-Flash's vision encoder, a component row gated by GLM-5.3-Flash's model tests: its
    merged tokens/s on one square image of each of ``IMAGE_TOKENS`` tokens, four patches each,
    from the processor's float32 pixel values to the encoder's tokens."""
    published = glm_reference.GLM5_3_FLASH_VISION_CONFIG
    cfg = Glm5NextVisionConfig.from_hf(published)
    encoder = VisionEncoder(cfg, device)
    sample = glm_reference.random_vision_checkpoint(published, seed=0)
    glm_loader.load_vision(
        encoder, {n.removeprefix("model.visual."): t.to(device) for n, t in sample.items()}
    )
    g = torch.Generator().manual_seed(0)
    rates = {}
    for tokens in IMAGE_TOKENS:
        side = cfg.spatial_merge_size * math.isqrt(tokens)
        grid = [[1, side, side]]
        pixels = torch.randn(side * side, cfg.patch_dim, generator=g).to(device)
        out = encoder(pixels, encoder.patches(pixels, grid))
        if out.shape[0] != tokens:
            raise ValueError(f"a {side} x {side} image gave {out.shape[0]} tokens, not {tokens}")
        _check_finite([out])
        seconds = _seconds(lambda p=pixels, grid=grid: encoder(p, encoder.patches(p, grid)))
        rates[str(tokens)] = tokens / seconds
    return {
        "run": "component (whole encoder)",
        "test_suite": "glm5_next",
        "image_tokens_per_s": rates,
    }


def _greedy_steps(model: Qwen3_8ForCausalLM, logits: torch.Tensor, pos: int) -> torch.Tensor:
    """``DECODE_STEPS`` decode steps from ``pos``, each taking the argmax of the logits before
    it; return the last step's logits."""
    for p in range(pos, pos + DECODE_STEPS):
        logits = model.forward(model.ops.argmax(logits).view(1, 1), p)
    return logits


def _qwen3_8(device: torch.device) -> dict:
    """Qwen3.8-27B whole, decoding after the shortest and the longest prefill: its
    full-attention layers read the whole KV cache. Its first four layers hold both kinds."""
    published = qwen_reference.QWEN3_8_27B_CONFIG
    text = published["text_config"]
    cfg = Qwen3_8Config.from_hf(published)
    total = max(PREFILL_LENGTHS)
    model = Qwen3_8ForCausalLM(cfg, device=device, max_seq_len=total + DECODE_STEPS)
    sampled = 4
    first = _first_of_each_kind(cfg.layer_types, sampled)
    sample = qwen_reference.random_checkpoint(
        {
            **published,
            "text_config": {
                **text,
                "num_hidden_layers": sampled,
                "layer_types": text["layer_types"][:sampled],
            },
        },
        seed=0,
    )
    for i, layer in enumerate(model.layers):
        weights = _sample_layer(sample, first[cfg.layer_types[i]], device)
        load_hybrid_layer(layer, weights, model.load_mlp)
    load_outside(model, _sample_outside(sample, device))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(cfg.vocab_size, (1, total), generator=g).to(device)
    prefill = {
        n: n / _seconds(lambda n=n: model.forward(prompt[:, :n], 0)) for n in PREFILL_LENGTHS
    }
    decode = {}
    for ctx in (min(PREFILL_LENGTHS), total):
        _greedy_steps(model, model.forward(prompt[:, :ctx], 0), ctx)
        start = model.forward(prompt[:, :ctx], 0)
        last, seconds = _timed(functools.partial(_greedy_steps, model, start, ctx))
        _check_finite([start, last])
        decode[str(ctx)] = DECODE_STEPS / seconds
    return {
        "run": "whole model",
        "prefill_tokens_per_s": {str(n): v for n, v in prefill.items()},
        "decode_tokens_per_s": decode,
    }


def _captured(run: Callable[[], list[torch.Tensor]]) -> tuple[torch.cuda.CUDAGraph, list]:
    """``run`` captured in a CUDA graph after one eager call, which compiles it, and the
    outputs a replay of the graph writes."""
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs


def _replay_seconds(graph: torch.cuda.CUDAGraph, prepare: Callable[[], object]) -> float:
    """The median of three device seconds of a replay of ``graph``, measured by CUDA events
    around it, each after an untimed ``prepare()``; a first replay uploads the graph."""
    prepare()
    graph.replay()

    def reading() -> float:
        prepare()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / 1e3

    return _median_of_three(reading)


def flash_next_component(
    kind: str,
    cfg: Qwen3_8FlashNextConfig,
    case: flash_next_reference.ComponentCase,
    max_seq_len: int,
) -> tuple[object, Callable[[QwenStep], torch.Tensor], Callable[[], None]]:
    """The Flash-Next component of ``kind`` on ``case``'s weights; its call on the tokens of
    ``case`` a step covers, which returns the branch output; and its reset. The ``residual``
    kind mixes, then injects a supplied branch."""
    device, weights = case.x.device, case.rounded.state_dict()
    if kind in ("residual", "final"):
        component = GatedResidual(cfg, use_combine=kind != "final")
        flash_next_loader.load_gated_residual(component, weights)
    elif kind == "moe":
        component = MoE(cfg)
        load_moe(component, weights)
    elif kind == "ple":
        component = PLE(cfg, device)
        flash_next_loader.load_ple(component, weights)
    elif kind == "gdn":
        component = GatedDeltaNet(cfg, device)
        flash_next_loader.load_gdn(component, weights)
    else:
        component = QwenAtten(cfg, max_seq_len, device)
        flash_next_loader.load_qwen_atten(component, weights)
    ops = FlashNextOps(cfg)
    branch = case.x[:, : cfg.hidden_size].contiguous()

    def call(step: QwenStep) -> torch.Tensor:
        start = step.start_pos
        end = start + step.positions.shape[-1]
        x = case.x[start:end]
        if kind == "moe":
            return component(ops, x)
        if kind in ("residual", "final"):
            mixed, injection = component.mix(ops, x)
            if injection is None:
                return mixed
            return component.combine(ops, x, branch[start:end], injection)
        if kind == "ple":
            return component(ops, x, case.tokens[start:end], step)
        out = component(ops, x, step)
        return out[0] if kind == "qwen_atten" else out

    return component, call, getattr(component, "reset", lambda: None)


def _flash_next(kind: str, device: torch.device) -> dict:
    """One Flash-Next component, each prefill and each run of ``DECODE_STEPS`` decode steps
    replayed from a CUDA graph and timed on the device by CUDA events. The reset, and for
    decode the prefill of its context, run untimed before each replay."""
    cfg, total = Qwen3_8FlashNextConfig(), max(PREFILL_LENGTHS)
    case = flash_next_reference.make_case(kind, asdict(cfg), total + DECODE_STEPS, device)
    _, call, reset = flash_next_component(kind, cfg, case, total + DECODE_STEPS)
    prefill = {}
    for n in PREFILL_LENGTHS:
        step = QwenStep.build(0, n, case.cos_sin)
        reset()
        graph, outputs = _captured(lambda step=step: [call(step)])
        prefill[str(n)] = n / _replay_seconds(graph, reset)
        _check_finite(outputs)
        del graph, outputs
    decode = {}
    for context in sorted({min(PREFILL_LENGTHS), total}):
        start = QwenStep.build(0, context, case.cos_sin)
        steps = [QwenStep.build(context + i, 1, case.cos_sin) for i in range(DECODE_STEPS)]

        def prepare(start: QwenStep = start) -> None:
            reset()
            call(start)

        prepare()
        graph, outputs = _captured(lambda steps=steps: [call(step) for step in steps])
        decode[str(context)] = DECODE_STEPS / _replay_seconds(graph, prepare)
        _check_finite(outputs)
        del graph, outputs
    return {
        "run": "component (PLE vocab base 67)" if kind == "ple" else "component",
        "test_suite": "qwen3_8_flash_next_components",
        "prefill_tokens_per_s": prefill,
        "decode_tokens_per_s": decode,
    }


_MODELS = {
    "deepseek_v4_flash": _deepseek_v4_flash,
    "qwen3_8": _qwen3_8,
    "glm5_next": _glm5_next,
    "glm5_next/vision": _glm5_next_vision,
    "qwen3_8_flash_next": _flash_next_model,
    **{
        f"qwen3_8_flash_next/{kind}": functools.partial(_flash_next, kind)
        for kind in ("residual", "final", "ple", "qwen_atten", "gdn", "moe")
    },
}


def _hold_device(device: torch.device) -> None:
    """Create this process's context on *device*, waiting up to five minutes while another
    process holds the card. The card is Exclusive_Process, so the context keeps it for the run."""
    # An outside process holds the card for seconds; five minutes still leaves the step's
    # 40-minute budget to the models.
    deadline = time.monotonic() + 300
    while True:
        try:
            torch.zeros(1, device=device)
            return
        except torch.AcceleratorError as e:
            if "busy or unavailable" not in str(e) or time.monotonic() > deadline:
                raise
            time.sleep(5)


def main() -> int:
    """Time each model and write ``{model: result}`` to ``--output`` before the runs and after
    each one; a model not yet timed reads ``{"error": "the run did not finish"}``, so a run killed
    midway still lists it. Exit 1 if a model failed, its result then ``{"error": ...}``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the JSON to write")
    parser.add_argument(
        "--models", nargs="+", choices=list(_MODELS), help="Rows to run (default: all)"
    )
    args = parser.parse_args()
    output = Path(args.output)
    selected = args.models if args.models is not None else list(_MODELS)
    device = indexed_device("cuda")
    results = {name: {"error": "the run did not finish"} for name in selected}
    output.write_text(json.dumps(results, indent=2) + "\n")
    try:
        _hold_device(device)
    except Exception as e:
        traceback.print_exc()
        results = {name: {"error": f"{type(e).__name__}: {e}"} for name in selected}
        output.write_text(json.dumps(results, indent=2) + "\n")
        return 1
    for name in selected:
        run = _MODELS[name]
        try:
            with torch.inference_mode():
                results[name] = run(device)
        except Exception as e:
            traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {e}"}
        output.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps({name: results[name]}), flush=True)
    return int(any("error" in r for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
