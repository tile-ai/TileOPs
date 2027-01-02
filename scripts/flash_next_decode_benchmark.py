"""Compare ordinary and fused Flash-Next decoder layers on one GPU.

Both paths use the same full-size random weights, inputs and prefilled state. A CUDA
graph contains ``--steps`` consecutive single-token calls of a complete DecoderLayer:
GDN or indexed attention, both gated residuals, and the 512-expert/top-10 MoE. Reset
and prefill run before every replay, outside the CUDA events. Step construction,
weight loading, compilation, capture and correctness checks are also untimed.

These are per-layer compute latencies, not whole-model throughput. Layers 0 and 3
cover GDN+MoE and attention+MoE; neither contains the second layer's PLE.

Run from the repository root, with its source on PYTHONPATH:
``python scripts/flash_next_decode_benchmark.py --output decode_layers.json``.
Select the GPU through CUDA_VISIBLE_DEVICES or ``--device cuda:N``. Run on an idle
device; the script does not reserve a GPU or change its clocks.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch

from tests.models.references.qwen3_8_flash_next import (
    QWEN3_8_FLASH_NEXT_CONFIG,
    decoder_inputs,
    random_layer,
)
from tileops.models._components.step import rope_cos_sin
from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.models.qwen3_8_flash_next.layers import DecoderLayer, GatedDeltaNet, Step
from tileops.models.qwen3_8_flash_next.loader import load_layer
from tileops.models.qwen3_8_flash_next.ops import ModelOps
from tileops.validation.workloads.device import set_run_device


def _states(layer: DecoderLayer) -> tuple[torch.Tensor, ...]:
    mixer = layer.mixer
    if isinstance(mixer, GatedDeltaNet):
        return mixer.state, mixer.conv_state
    return mixer.keys, mixer.values, mixer.indexer.raw_keys, mixer.indexer.block_keys


def _check(outputs, states, expected_outputs, expected_states) -> None:
    for actual, expected in zip(outputs, expected_outputs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(states, expected_states, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _reading(graph, prepare, start, end, steps: int) -> float:
    """Microseconds per decode step, including gaps inside the graph replay."""
    prepare()
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / steps


@torch.inference_mode()
def benchmark_case(layer_id: int, context: int, seed: int, args) -> dict:
    cfg = Qwen3_8FlashNextConfig()
    inputs, ids = decoder_inputs(seed, context, args.steps)
    device = inputs.device
    layer = DecoderLayer(cfg, layer_id, context + args.steps, device, pack_experts=True)
    load_layer(layer, random_layer(QWEN3_8_FLASH_NEXT_CONFIG, layer_id, seed, device))
    table = rope_cos_sin(cfg, context + args.steps, device)
    prefill = Step.build(0, context, table)
    steps = [Step.build(context + i, 1, table) for i in range(args.steps)]
    modes = {"ordinary": ModelOps(cfg), "fused": ModelOps(cfg, fused_decode=True)}

    def prepare():
        layer.reset()
        layer(modes["ordinary"], inputs[:context], ids[:, :context], prefill)

    def decode(ops):
        return [
            layer(
                ops,
                inputs[context + i : context + i + 1],
                ids[:, context + i : context + i + 1],
                step,
            )
            for i, step in enumerate(steps)
        ]

    prepare()
    expected_outputs = [value.clone() for value in decode(modes["ordinary"])]
    expected_states = [value.clone() for value in _states(layer)]
    for value in (*expected_outputs, *expected_states):
        if not torch.isfinite(value).all():
            raise ValueError("the ordinary path produced non-finite output or state")

    graphs, outputs = {}, {}
    stream = torch.cuda.Stream(device=device)
    for name, ops in modes.items():
        prepare()
        eager = decode(ops)
        _check(eager, _states(layer), expected_outputs, expected_states)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            prepare()
            decode(ops)
        torch.cuda.current_stream(device).wait_stream(stream)
        prepare()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = decode(ops)
        prepare()
        graph.replay()
        _check(captured, _states(layer), expected_outputs, expected_states)
        graphs[name], outputs[name] = graph, captured

    # Alternate order so the second implementation is not always the same one.
    for iteration in range(args.warmups):
        order = ("ordinary", "fused") if iteration % 2 == 0 else ("fused", "ordinary")
        for name in order:
            prepare()
            graphs[name].replay()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {name: [] for name in modes}
    orders = []
    for iteration in range(args.samples):
        order = ("ordinary", "fused") if iteration % 2 == 0 else ("fused", "ordinary")
        orders.append(order)
        for name in order:
            samples[name].append(_reading(graphs[name], prepare, start, end, args.steps))

    # Recheck replayed outputs and all persistent state after the timing rounds.
    for name, graph in graphs.items():
        prepare()
        graph.replay()
        _check(outputs[name], _states(layer), expected_outputs, expected_states)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {
        "layer_id": layer_id,
        "layer_type": cfg.layer_types[layer_id],
        "context": context,
        "cache_capacity": context + args.steps,
        "seed": seed,
        "steps_per_graph": args.steps,
        "warmup_pairs": args.warmups,
        "sample_pairs": args.samples,
        "hidden_size": cfg.hidden_size,
        "residual_streams": cfg.hc_count,
        "experts": cfg.num_experts,
        "top_k": cfg.num_experts_per_tok,
        "expert_intermediate_size": cfg.moe_intermediate_size,
        "correctness": "bitwise outputs and persistent state, eager and graph",
        "sample_order": orders,
        "samples_us_per_step": samples,
        "median_us_per_step": medians,
        "speedup": medians["ordinary"] / medians["fused"],
        "latency_reduction_percent": 100 * (1 - medians["fused"] / medians["ordinary"]),
    }


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", nargs="+", type=int, choices=(0, 3), default=[0, 3])
    parser.add_argument("--contexts", nargs="+", type=_positive, default=[512, 4096])
    parser.add_argument("--seeds", nargs="+", type=int, default=[19, 731])
    parser.add_argument("--steps", type=_positive, default=32)
    parser.add_argument("--warmups", type=_positive, default=10)
    parser.add_argument("--samples", type=_positive, default=50)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("CUDA graph/event timing requires a CUDA device")
    torch.cuda.set_device(device)
    set_run_device(device)
    properties = torch.cuda.get_device_properties(device)
    report = {
        "complete": False,
        "started_at": datetime.now(UTC).isoformat(),
        "method": "CUDA events around one graph of consecutive decoder-layer steps",
        "reset": "ordinary reset and prefill before each replay, outside events",
        "weights": "random BF16, identical for ordinary and fused paths",
        "variants": {"ordinary": {"fused_decode": False}, "fused": {"fused_decode": True}},
        "device": str(device),
        "gpu": properties.name,
        "gpu_uuid": str(properties.uuid),
        "sm_count": properties.multi_processor_count,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "tilelang": version("tilelang"),
        "transformers": version("transformers"),
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    for layer_id in args.layers:
        for context in args.contexts:
            for seed in args.seeds:
                result = benchmark_case(layer_id, context, seed, args)
                report["results"].append(result)
                save()
                print(
                    f"layer={layer_id} context={context} seed={seed}: "
                    f"{result['median_us_per_step']} us/step, {result['speedup']:.3f}x",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
    report["complete"] = True
    report["finished_at"] = datetime.now(UTC).isoformat()
    save()


if __name__ == "__main__":
    main()
