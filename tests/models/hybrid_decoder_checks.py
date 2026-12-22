"""Checks the tests of the hybrid decoders (``tileops.models._components.hybrid_decoder``) share: a
four-layer model, three Gated DeltaNet layers and then a full-attention layer, against its
Hugging Face reference."""

from collections.abc import Callable
from typing import Any

import torch

from tests.models.conftest import Recorded
from tileops.models._components.gated_delta_net import GatedDeltaNet
from workloads.device import run_device
from workloads.models.rounding import check_within_rounding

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
    records = [[] for _ in mine.layers]
    mine.layers = [
        Recorded(layer, lambda out, *_, r=r: r.append(out[0].float() + out[1].float()))
        for layer, r in zip(mine.layers, records, strict=True)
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
