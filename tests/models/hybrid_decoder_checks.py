"""Checks the tests of the hybrid decoders (``tileops.models._components.hybrid_decoder``) share: a
four-layer model, three Gated DeltaNet layers and then a full-attention layer, against its
Hugging Face reference."""

from collections.abc import Callable
from typing import Any

import torch

from tests.models.conftest import (
    Recorded,
    check_request_after_another,
    check_request_logits_match,
)
from tests.models.references.rounding import check_within_rounding
from tileops.models._components.gated_delta_net import GatedDeltaNetState
from tileops.validation.workloads.device import run_device

# Per request: the lengths of the calls that prefill it, then the decode steps. GDNFwdOp splits
# each call into 64-token chunks from its first token: 130 is 64 + 64 + 2, 67 is 64 + 3, and 64 is
# one whole chunk. The 64-row KV-cache pages count from position 0, so the 67- and 64-token calls
# start mid-page, at 130 and 197. The 2100-token prefill runs 32 whole chunks and a 52-token tail,
# so the recurrent state's rounding builds up over a long walk.
REQUESTS = {
    "short": ([5], 6),
    "chunked-prefill": ([130, 67, 64], 4),
    "long": ([2100], 3),
}


def check_layers_logits_and_state_match_hf(
    model_cls: Any,
    checkpoint: Any,
    vocab_size: int,
    reference_request: Callable[[Any], Callable[..., Any]],
    reference_model: Callable[..., Any],
    torch_paths: Callable[[], Any],
    chunks: list[int],
    decode_steps: int,
) -> None:
    """Every layer's output and the logits over every call, then the decoding state."""
    # Holds the longest request, 2103 tokens: the 2100-token prefill and three decode steps.
    mine = model_cls.from_pretrained(
        checkpoint, device=run_device(), max_seq_len=2304, cuda_graph=False
    )
    records = [[] for _ in mine._layers]
    mine._layers = [
        Recorded(layer, lambda out, *_, r=r: r.append(out[0].float() + out[1].float()))
        for layer, r in zip(mine._layers, records, strict=True)
    ]
    lengths = chunks + [1] * decode_steps
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, vocab_size, (1, sum(lengths)), generator=g)
    ids = ids.to(run_device())
    with torch_paths() as ran:
        exact, rounded = (
            reference_request(reference_model(checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        logits = ([], [], [])
        layers = [([], [], []) for _ in mine._layers]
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
    for i, mixed in enumerate(mine._layer_states):
        states = [ref.cache.layers[i] for ref in (exact, rounded)]
        if isinstance(mixed, GatedDeltaNetState):
            width = mixed.conv_state.shape[-1]
            # Ours is [HV, V, K]; Hugging Face's is [HV, K, V].
            check_within_rounding(
                [mixed.state.transpose(-1, -2)],
                *([s.recurrent_states[0]] for s in states),
                f"layer {i} GDN state",
            )
            check_within_rounding(
                [mixed.conv_state],
                *([s.conv_states[0][..., -width:]] for s in states),
                f"layer {i} conv state",
            )
        else:
            for name, cache in zip(("keys", "values"), mixed[:2], strict=True):
                ours = cache.flatten(0, 1)[:start].permute(1, 0, 2)
                check_within_rounding(
                    [ours], *([getattr(s, name)[0]] for s in states), f"layer {i} cached {name}"
                )


def check_decode_replays_the_eager_step_bitwise(
    model_cls: Any, checkpoint: Any, vocab_size: int, graph_calls: dict
) -> None:
    """Decode steps replayed from one CUDA graph return the eager step's logits bitwise, each
    kept past the steps after it, over two requests: the first crosses a KV-cache page, the
    second, started by one token and then a chunked prefill, replays the graph the first
    captured. The first continuing decode step captures the graph and every later one replays
    it."""
    eager, graph = (
        model_cls.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=256, cuda_graph=cuda_graph
        )
        for cuda_graph in (False, True)
    )
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, vocab_size, (1, 256), generator=g)
    ids = ids.to(run_device())
    requests = ([3] + [1] * 70, [1, 69, 60] + [1] * 6)
    for lengths in requests:
        check_request_logits_match(eager, graph, ids, lengths)
    decode_steps = sum(lengths[1:].count(1) for lengths in requests)
    assert graph_calls == {"capture_end": 1, "replay": decode_steps - 1}


def check_a_request_starts_from_cleared_states(
    model_cls: Any, checkpoint: Any, vocab_size: int
) -> None:
    """A request after another on the same model returns, call by call, the logits a fresh
    model returns for it, bitwise: its start clears the Gated DeltaNet states the request
    before it left."""
    used, fresh = (
        model_cls.from_pretrained(checkpoint, device=run_device(), max_seq_len=64, cuda_graph=False)
        for _ in range(2)
    )
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, vocab_size, (2, 9), generator=g)
    first, second = ids.to(run_device()).split(1)
    check_request_after_another(used, fresh, (first, [8, 1]), (second, [8, 1]))
