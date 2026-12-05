"""Read a sharded Hugging Face checkpoint onto a model's device."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch

from models.causal_lm import CausalLM

__all__ = ["read_checkpoint"]


def read_checkpoint(
    model: CausalLM,
    path: Path,
    *,
    prefix: str,
    skipped: tuple[str, ...],
    outside: tuple[str, ...],
    load_layer: Callable[[int, dict[str, torch.Tensor]], None],
    layers: int | None = None,
    renamed: tuple[str, str] = ("", ""),
    kept: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    """Read the tensors of the checkpoint at ``path`` onto ``model.device``, and return those
    outside the layers.

    Needs the ``safetensors`` package. A layer's tensors are ``<prefix>layers.<i>.<name>``,
    passed as ``{name: tensor}`` to ``load_layer(i, ...)`` once all of them are read;
    ``outside`` names the tensors outside the layers, tensors starting with one of ``kept``
    are returned with them, and tensors starting with one of ``skipped`` are not read.
    ``layers`` is the number of layers read, ``len(model.layers)`` unless given. A tensor named
    ``old<name>``, ``(old, new)`` being ``renamed``, is read as ``new<name>``, as if the
    checkpoint named it so.
    Any other tensor and a layer without tensors, the renamed one named ``old``, raise
    ``ValueError`` before any tensor is read;
    a tensor ``load_layer`` asks for and does not find raises ``ValueError``.
    """
    from safetensors import safe_open

    layers = len(model.layers) if layers is None else layers
    layer_re = re.compile(rf"{re.escape(prefix)}layers\.(\d+)\.")
    with open(path / "model.safetensors.index.json") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    old, new = renamed
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    per_layer: dict[int, set[str]] = defaultdict(set)
    unused = []
    for stored, shard in weight_map.items():
        if stored.startswith(skipped):
            continue
        name = new + stored[len(old) :] if stored.startswith(old) else stored
        m = layer_re.match(name)
        known = int(m.group(1)) < layers if m else name in outside or name.startswith(kept)
        if not known:
            unused.append(stored)
            continue
        by_shard[shard].append((name, stored))
        if m:
            per_layer[int(m.group(1))].add(name)
    if unused:
        raise ValueError(f"unused checkpoint tensors: {sorted(unused)[:8]}")
    missing = sorted(set(range(layers)) - set(per_layer))
    if missing:
        named = [old if f"{prefix}layers.{i}." == new else i for i in missing]
        raise ValueError(f"the checkpoint holds no tensors of layers {named}")
    tensors: dict[str, torch.Tensor] = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(path / shard), framework="pt", device=str(model.device)) as f:
            for name, stored in names:
                tensors[name] = f.get_tensor(stored)
        for layer_id in sorted({int(m.group(1)) for n, _ in names if (m := layer_re.match(n))}):
            if all(n in tensors for n in per_layer[layer_id]):
                layer_prefix = f"{prefix}layers.{layer_id}."
                own = {n[len(layer_prefix) :]: tensors.pop(n) for n in per_layer[layer_id]}
                try:
                    load_layer(layer_id, own)
                except KeyError as missing_name:
                    raise ValueError(f"layer {layer_id}: missing tensor {missing_name}") from None
    return tensors
