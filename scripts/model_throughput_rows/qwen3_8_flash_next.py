"""Qwen3.8-Flash-Next's throughput rows.

The text-model row runs all 48 layers one at a time, with all 512 experts and the full PLE
table. Weights are generated directly in bf16 on the device, outside the timed calls; transfer
and whole-model scheduling costs are not part of the result. Each component row times one
component at the published widths with a reduced PLE vocabulary: each prefill and each run of
``sizes.decode_steps`` decode steps replays a CUDA graph, timed on the device by CUDA events,
after an untimed reset and, for decode, the prefill of its context.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import asdict

import torch

from models.components.moe import MoE, load_moe
from models.components.step import Step
from models.qwen3_8_flash_next import loader as flash_next_loader
from models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from models.qwen3_8_flash_next.layers import PLE, GatedDeltaNet, GatedResidual, QwenAtten
from models.qwen3_8_flash_next.model import Qwen3_8FlashNextForCausalLM
from models.qwen3_8_flash_next.ops import ModelOps
from scripts.model_throughput_rows.common import (
    RunSizes,
    captured,
    check_finite,
    median_of_three,
    stream_layers,
)
from workloads.models import qwen3_8_flash_next as flash_next_reference

__all__ = [
    "ROWS",
    "flash_next_component",
    "flash_next_layer_by_layer",
    "time_component",
    "time_model",
]


def flash_next_layer_by_layer(
    model: Qwen3_8FlashNextForCausalLM,
    weights_of: Callable[[int], dict[str, torch.Tensor]],
    prompt: torch.Tensor,
    tokens: Sequence[torch.Tensor],
    lengths: Sequence[int],
) -> tuple[dict[int, float], float, dict[int, torch.Tensor], list[torch.Tensor]]:
    """Time every text layer, including PLE, then release its weights and request state."""
    return stream_layers(
        model,
        weights_of,
        prompt,
        tokens,
        lengths,
        flash_next_loader.load_layer,
        lambda layer, h, ids, step: layer(model.ops, h, ids, step),
    )


def time_model(device: torch.device, sizes: RunSizes, *, published: dict) -> dict:
    """Every text layer of the ``published`` config, with all its experts and the complete PLE
    table, one layer at a time."""
    cfg = Qwen3_8FlashNextConfig.from_hf(published)
    total = max(sizes.prefill_lengths)
    model = Qwen3_8FlashNextForCausalLM(
        cfg, device=device, max_seq_len=total + sizes.decode_steps, fused_decode=True
    )
    flash_next_loader.load_outside(model, flash_next_reference.random_outside(published, 0, device))
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(cfg.vocab_size, (1, total + sizes.decode_steps), generator=g).to(device)
    prefill, decode, prefill_logits, decode_logits = flash_next_layer_by_layer(
        model,
        lambda i: flash_next_reference.random_layer(published, i, i + 1, device),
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


def flash_next_component(
    kind: str,
    cfg: Qwen3_8FlashNextConfig,
    case: flash_next_reference.ComponentCase,
    max_seq_len: int,
) -> tuple[object, Callable[[Step], torch.Tensor], Callable[[], None]]:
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
    ops = ModelOps(cfg)
    branch = case.x[:, : cfg.hidden_size].contiguous()

    def call(step: Step) -> torch.Tensor:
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


def time_component(
    device: torch.device, sizes: RunSizes, *, kind: str, config: Qwen3_8FlashNextConfig
) -> dict:
    """The Flash-Next component of ``kind`` at ``config``'s widths, each prefill and each run of
    ``sizes.decode_steps`` decode steps replayed from a CUDA graph and timed on the device by
    CUDA events. The reset, and for decode the prefill of its context, run untimed before each
    replay."""
    cfg, total = config, max(sizes.prefill_lengths)
    case = flash_next_reference.make_case(kind, asdict(cfg), total + sizes.decode_steps, device)
    _, call, reset = flash_next_component(kind, cfg, case, total + sizes.decode_steps)
    prefill = {}
    for n in sizes.prefill_lengths:
        step = Step.build(0, n, case.cos_sin)
        reset()
        graph, outputs = captured(lambda step=step: [call(step)])
        prefill[str(n)] = n / replay_seconds(graph, reset)
        check_finite(outputs)
        del graph, outputs
    decode = {}
    for context in sorted({min(sizes.prefill_lengths), total}):
        start = Step.build(0, context, case.cos_sin)
        steps = [Step.build(context + i, 1, case.cos_sin) for i in range(sizes.decode_steps)]

        def prepare(start: Step = start) -> None:
            reset()
            call(start)

        prepare()
        graph, outputs = captured(lambda steps=steps: [call(step) for step in steps])
        decode[str(context)] = sizes.decode_steps / replay_seconds(graph, prepare)
        check_finite(outputs)
        del graph, outputs
    return {
        "run": "component (PLE vocab base 67)" if kind == "ple" else "component",
        "test_suite": "qwen3_8_flash_next_components",
        "prefill_tokens_per_s": prefill,
        "decode_tokens_per_s": decode,
    }


ROWS = {
    "qwen3_8_flash_next": functools.partial(
        time_model, published=flash_next_reference.QWEN3_8_FLASH_NEXT_CONFIG
    ),
    **{
        f"qwen3_8_flash_next/{kind}": functools.partial(
            time_component, kind=kind, config=Qwen3_8FlashNextConfig()
        )
        for kind in ("residual", "final", "ple", "qwen_atten", "gdn", "moe")
    },
}
