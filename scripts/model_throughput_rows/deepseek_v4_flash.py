"""DeepSeek-V4-Flash's throughput row.

The model (156 GB) does not fit one H200, so it runs one layer at a time, decoding after the
longest prefill. The per-layer graphs leave out what a whole-model replay adds each step: the
host work of moving the step and copying the token in and the logits out, and the step's key
indices, which its prefill seconds leave out as well.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import torch

from scripts.model_throughput_rows.common import (
    RunSizes,
    check_finite,
    decode_after_prefill,
    first_of_each_kind,
    layer_by_layer_row,
    layer_call_seconds,
    mix_last,
    outside_seconds,
    sample_layer,
    sample_outside,
)
from tests.models.references import deepseek_v4_flash as deepseek_reference
from tileops.models._components.hyper_connection import MixedLater
from tileops.models.deepseek_v4_flash import DeepseekV4FlashConfig, DeepseekV4FlashForCausalLM
from tileops.models.deepseek_v4_flash import loader as deepseek_loader
from tileops.models.deepseek_v4_flash.layers import Step

__all__ = ["ROWS", "deepseek_layer_by_layer", "time_model"]


def first_tokens(h: torch.Tensor | MixedLater, n: int) -> torch.Tensor | MixedLater:
    """The first ``n`` tokens of streams ``h`` (``[1, S, ...]``), or of each tensor of a
    layer's output not yet mixed into them."""
    if isinstance(h, MixedLater):
        return MixedLater(*(t[:, :n].contiguous() for t in h))
    return h[:, :n].contiguous()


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
    cfg, ops, device = model.config, model._ops, model.device
    total = prompt.shape[1]
    prefill, decode = outside_seconds(
        model, lambda n: Step.build(cfg, 0, n, device), prompt, tokens, lengths
    )
    prefill_steps = {n: Step.build(cfg, 0, n, device) for n in lengths}
    decode_steps = [Step.build(cfg, total + t, 1, device) for t in range(len(tokens))]
    h = model._streams(prompt)
    hd = [model._streams(token) for token in tokens]
    for i, (layer, state) in enumerate(zip(model._layers, model._states, strict=True)):
        deepseek_loader.load_layer(layer, weights_of(i), cfg.n_routed_experts)
        for n in lengths:
            prefill[n] += layer_call_seconds(
                functools.partial(
                    layer, ops, first_tokens(h, n), prompt[:, :n], prefill_steps[n], state
                )
            )
        h, hd, seconds = decode_after_prefill(
            functools.partial(layer, ops, h, prompt, prefill_steps[total], state),
            lambda layer=layer, hd=hd, state=state: [
                layer(ops, x, tok, step, state)
                for x, tok, step in zip(hd, tokens, decode_steps, strict=True)
            ],
        )
        decode += seconds / len(tokens)
        model._layers[i] = None
    seconds, streams, hd = mix_last(
        lambda out: ops.hc_post(*out), prefill, {n: first_tokens(h, n) for n in lengths}, hd
    )
    return (
        prefill,
        decode + seconds,
        [model._logits(streams[total])] + [model._logits(x) for x in hd],
    )


def time_model(device: torch.device, sizes: RunSizes, *, published: dict) -> dict:
    """DeepSeek-V4-Flash of the ``published`` config, one layer at a time, decoding after the
    longest prefill. Its first five layers must hold the four kinds: sliding-window and ratio-4
    hash-routed, ratio 128 and ratio 4."""
    cfg = DeepseekV4FlashConfig.from_hf(published)
    total = max(sizes.prefill_lengths)
    model = DeepseekV4FlashForCausalLM(cfg, device=device, max_seq_len=total + sizes.decode_steps)
    kinds = [(r, i < cfg.n_hash_layers) for i, r in enumerate(cfg.compress_ratios[: cfg.n_layers])]
    sampled = 5
    first = first_of_each_kind(kinds, sampled)
    sample = deepseek_reference.random_checkpoint(
        {**published, "num_hidden_layers": sampled}, seed=0
    )
    deepseek_loader.load_outside(model, sample_outside(sample, device))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(cfg.vocab_size, (1, total), generator=g).to(device)
    tokens = [
        torch.randint(cfg.vocab_size, (1, 1), generator=g).to(device)
        for _ in range(sizes.decode_steps)
    ]
    prefill, decode, logits = deepseek_layer_by_layer(
        model,
        lambda i: sample_layer(sample, first[kinds[i]], device),
        prompt,
        tokens,
        sizes.prefill_lengths,
    )
    check_finite(logits)
    return layer_by_layer_row(prefill, decode, total)


ROWS = {
    "deepseek_v4_flash": functools.partial(
        time_model, published=deepseek_reference.DEEPSEEK_V4_FLASH_CONFIG
    )
}
