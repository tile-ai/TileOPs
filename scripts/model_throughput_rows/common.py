"""What the model throughput rows share: the run sizes, timing, checkpoint sampling and the
whole-model row of a hybrid decoder."""

from __future__ import annotations

import functools
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from models.causal_lm import CausalLM
from models.components.hybrid_decoder import HybridDecoder, load_hybrid_layer
from models.components.hyper_connection import MixedLater
from models.loader import load_outside


@dataclass(frozen=True)
class RunSizes:
    """The sizes a throughput row times: prompt lengths, decode steps after a prefill, and image
    sizes in merged vision tokens."""

    prefill_lengths: tuple[int, ...]
    decode_steps: int
    image_tokens: tuple[int, ...] = ()


def timed(fn: Callable[[], object]) -> tuple[object, float]:
    """``fn``'s result and its wall seconds, from an idle device to an idle device."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def median_of_three(reading: Callable[[], float]) -> float:
    """The median of three ``reading()`` values."""
    return statistics.median(reading() for _ in range(3))


def wall_seconds(fn: Callable[[], object]) -> float:
    """The wall seconds of ``fn`` after one untimed call, which compiles and tunes."""
    fn()
    return median_of_three(lambda: timed(fn)[1])


def layer_call_seconds(call: Callable[[], object]) -> float:
    """The seconds ``call`` adds to a run of calls: two calls less one, which leaves out the
    idle device a timed call starts from."""
    call()
    return median_of_three(lambda: timed(lambda: (call(), call()))[1] - timed(call)[1])


def first_tokens(h: torch.Tensor | MixedLater, n: int) -> torch.Tensor | MixedLater:
    """The first ``n`` tokens of streams ``h`` (``[1, S, ...]``), or of each tensor of a
    layer's output not yet mixed into them."""
    if isinstance(h, MixedLater):
        return MixedLater(*(t[:, :n].contiguous() for t in h))
    return h[:, :n].contiguous()


def mix_last(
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
        prefill[n] += layer_call_seconds(functools.partial(settle, out))
    streams = {n: settle(out) for n, out in outs.items() if n != longest}
    streams[longest], hd, seconds = decode_after_prefill(
        functools.partial(settle, outs[longest]), lambda: [settle(x) for x in hd]
    )
    return seconds / len(hd), streams, hd


def check_finite(logits: Sequence[torch.Tensor]) -> None:
    """Raise unless every one of ``logits`` is finite: a run on overflowed random activations
    is not the run real weights make."""
    if not all(torch.isfinite(x).all() for x in logits):
        raise ValueError("the random-weight run produced non-finite logits")


def sample_layer(sample: dict[str, torch.Tensor], j: int, device: torch.device) -> dict:
    """Layer ``j``'s tensors of ``sample`` on ``device``, named relative to ``layers.<j>.``."""
    key = f"layers.{j}."
    return {n.split(key, 1)[1]: t.to(device) for n, t in sample.items() if key in n}


def sample_outside(sample: dict[str, torch.Tensor], device: torch.device) -> dict:
    """The tensors of ``sample`` outside its layers, on ``device``."""
    return {n: t.to(device) for n, t in sample.items() if "layers." not in n}


def first_of_each_kind(kinds: Sequence[object], sampled: int) -> dict[object, int]:
    """The first of the ``sampled`` leading layers of each kind in ``kinds``: a random checkpoint
    of those layers gives every layer of a kind the same weights. Every kind must have one."""
    first: dict[object, int] = {}
    for j in range(sampled):
        first.setdefault(kinds[j], j)
    missing = set(kinds) - set(first)
    if missing:
        raise ValueError(f"the first {sampled} layers hold no layer of kinds {sorted(missing)}")
    return first


def decode_after_prefill(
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
    _, seconds = timed(graph.replay)
    return out, outputs, seconds


def outside_seconds(
    model: Any,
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

    prefill = {n: wall_seconds(lambda n=n: outside_prefill(n)) for n in lengths}
    outside_decode()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outside_decode()
    return prefill, wall_seconds(graph.replay) / len(tokens)


def stream_layers(
    model: Any,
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
    prefill, decode = outside_seconds(model, lambda n: model._step(0, n), prompt, tokens, lengths)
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
            prefill[n] += layer_call_seconds(call)
            if n != total:
                streams[n] = call()
        del call
        streams[total], hd, seconds = decode_after_prefill(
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
        seconds, streams, hd = mix_last(settle, prefill, streams, hd)
        decode += seconds
    return (
        prefill,
        decode,
        {n: model.logits(h) for n, h in streams.items()},
        [model.logits(x) for x in hd],
    )


def captured(run: Callable[[], list[torch.Tensor]]) -> tuple[torch.cuda.CUDAGraph, list]:
    """``run`` captured in a CUDA graph after one eager call, which compiles it, and the
    outputs a replay of the graph writes."""
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs


def replay_seconds(graph: torch.cuda.CUDAGraph, prepare: Callable[[], object]) -> float:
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

    return median_of_three(reading)


def greedy_steps(model: CausalLM, logits: torch.Tensor, pos: int, steps: int) -> torch.Tensor:
    """``steps`` decode steps from ``pos``, each taking the argmax of the logits before it;
    return the last step's logits."""
    for p in range(pos, pos + steps):
        logits = model.forward(model.ops.argmax(logits).view(1, 1), p)
    return logits


def time_hybrid_model(
    device: torch.device,
    sizes: RunSizes,
    *,
    model_type: type[HybridDecoder],
    published: dict,
    random_checkpoint: Callable[[dict, int], dict[str, torch.Tensor]],
) -> dict:
    """A hybrid decoder of the ``published`` config whole, decoding after the shortest and the
    longest prefill: its full-attention layers read the whole KV cache. Its first four layers
    must hold both kinds; each layer takes the random weights of the first of its kind."""
    text = published["text_config"]
    cfg = model_type.config_type.from_hf(published)
    total = max(sizes.prefill_lengths)
    model = model_type(cfg, device=device, max_seq_len=total + sizes.decode_steps)
    sampled = 4
    first = first_of_each_kind(cfg.layer_types, sampled)
    sample = random_checkpoint(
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
        weights = sample_layer(sample, first[cfg.layer_types[i]], device)
        load_hybrid_layer(layer, weights, model.load_mlp)
    load_outside(model, sample_outside(sample, device))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(cfg.vocab_size, (1, total), generator=g).to(device)
    prefill = {
        n: n / wall_seconds(lambda n=n: model.forward(prompt[:, :n], 0))
        for n in sizes.prefill_lengths
    }
    decode = {}
    for ctx in (min(sizes.prefill_lengths), total):
        greedy_steps(model, model.forward(prompt[:, :ctx], 0), ctx, sizes.decode_steps)
        start = model.forward(prompt[:, :ctx], 0)
        last, seconds = timed(
            functools.partial(greedy_steps, model, start, ctx, sizes.decode_steps)
        )
        check_finite([start, last])
        decode[str(ctx)] = sizes.decode_steps / seconds
    return {
        "run": "whole model",
        "prefill_tokens_per_s": {str(n): v for n, v in prefill.items()},
        "decode_tokens_per_s": decode,
    }
