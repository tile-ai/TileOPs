"""GLM-5.3-Flash's throughput rows.

The text decoder (337 GB) does not fit one H200, so it runs one layer at a time, decoding after
the longest prefill. The per-layer graphs leave out what a whole-model replay adds each step:
the host work of moving the step and copying the token in and the logits out, and the step's
pool counts and tail indices. The vision encoder is a row of its own, timed on one square image
of each of ``sizes.image_tokens`` merged tokens.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import torch

from models.glm5_next import Glm5NextConfig, Glm5NextForCausalLM, Glm5NextVisionConfig
from models.glm5_next import loader as glm_loader
from models.glm5_next.vision import VisionEncoder
from scripts.model_throughput_rows.common import (
    RunSizes,
    check_finite,
    first_of_each_kind,
    sample_layer,
    sample_outside,
    stream_layers,
    wall_seconds,
)
from workloads.models import glm5_next as glm_reference

__all__ = ["ROWS", "glm_layer_by_layer", "time_model", "time_vision"]


def glm_layer_by_layer(
    model: Glm5NextForCausalLM,
    weights_of: Callable[[int], dict[str, torch.Tensor]],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
) -> tuple[dict[int, float], float, dict[int, torch.Tensor], list[torch.Tensor]]:
    """Run ``model`` one layer at a time on its current device, dropping each layer after use.

    Returns the prefill seconds of the first ``n`` tokens of ``prompt`` for each ``n`` in
    ``lengths``, the seconds of one decode step after the whole prompt, then those prefills'
    logits, keyed by ``n``, and those of each decode step taking ``tokens``, which all equal
    ``model.forward``'s. Each prefill length runs through every layer on its own streams. A KDA
    layer's state carries from call to call, so every prefill resets the layer first.
    """
    return stream_layers(
        model,
        weights_of,
        prompt,
        tokens,
        lengths,
        glm_loader.load_layer,
        lambda layer, h, ids, step: layer(model.ops, h, step),
        lambda out: model.ops.hc_post(*out),
    )


def time_model(device: torch.device, sizes: RunSizes, *, published: dict) -> dict:
    """GLM-5.3-Flash of the ``published`` config, one layer at a time, decoding after the longest
    prefill. Its first five layers must hold the three kinds: KDA with a dense MLP, sparse
    attention with routed experts and KDA with routed experts."""
    cfg = Glm5NextConfig.from_hf(published)
    total = max(sizes.prefill_lengths)
    model = Glm5NextForCausalLM(cfg, device=device, max_seq_len=total + sizes.decode_steps)
    kinds = list(zip(cfg.layer_types, cfg.mlp_layer_types, strict=True))
    sampled = 5
    first = first_of_each_kind(kinds, sampled)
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
    glm_loader.load_outside(model, sample_outside(sample, device))
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(cfg.vocab_size, (1, total + sizes.decode_steps), generator=g).to(device)
    prefill, decode, prefill_logits, decode_logits = glm_layer_by_layer(
        model,
        lambda i: sample_layer(sample, first[kinds[i]], device),
        ids[:, :total],
        ids[:, total:].split(1, dim=1),
        sizes.prefill_lengths,
    )
    check_finite([*prefill_logits.values(), *decode_logits])
    return {
        "run": "layer by layer",
        "prefill_tokens_per_s": {str(n): n / s for n, s in prefill.items()},
        "decode_tokens_per_s": {str(total): 1 / decode},
    }


def time_vision(device: torch.device, sizes: RunSizes, *, published: dict) -> dict:
    """The vision encoder of the ``published`` vision config, a component row gated by
    GLM-5.3-Flash's model tests: its merged tokens/s on one square image of each of
    ``sizes.image_tokens`` tokens, four patches each, from the processor's float32 pixel values
    to the encoder's tokens."""
    cfg = Glm5NextVisionConfig.from_hf(published)
    encoder = VisionEncoder(cfg, device)
    sample = glm_reference.random_vision_checkpoint(published, seed=0)
    glm_loader.load_vision(
        encoder, {n.removeprefix("model.visual."): t.to(device) for n, t in sample.items()}
    )
    g = torch.Generator().manual_seed(0)
    rates = {}
    for tokens in sizes.image_tokens:
        side = cfg.spatial_merge_size * math.isqrt(tokens)
        grid = [[1, side, side]]
        pixels = torch.randn(side * side, cfg.patch_dim, generator=g).to(device)
        out = encoder(pixels, encoder.patches(pixels, grid))
        if out.shape[0] != tokens:
            raise ValueError(f"a {side} x {side} image gave {out.shape[0]} tokens, not {tokens}")
        check_finite([out])
        seconds = wall_seconds(lambda p=pixels, grid=grid: encoder(p, encoder.patches(p, grid)))
        rates[str(tokens)] = tokens / seconds
    return {
        "run": "component (whole encoder)",
        "test_suite": "glm5_next",
        "image_tokens_per_s": rates,
    }


ROWS = {
    "glm5_next": functools.partial(time_model, published=glm_reference.GLM5_3_FLASH_CONFIG),
    "glm5_next/vision": functools.partial(
        time_vision, published=glm_reference.GLM5_3_FLASH_VISION_CONFIG
    ),
}
