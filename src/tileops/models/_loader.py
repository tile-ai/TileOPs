"""Read a sharded Hugging Face checkpoint onto a model's device."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import torch

from tileops.models._causal_lm import CausalLM

__all__ = ["load_outside", "outside_names", "read_checkpoint"]


def read_checkpoint(
    model: CausalLM,
    path: Path,
    *,
    prefix: str,
    skipped: tuple[str, ...],
    outside: tuple[str, ...],
    load_layer: Callable[[int, dict[str, torch.Tensor]], None],
    kept: tuple[str, ...] = (),
    mtp: tuple[str, Callable[[dict[str, torch.Tensor]], None]] | None = None,
) -> dict[str, torch.Tensor]:
    """Read the tensors of the checkpoint at ``path`` onto ``model.device``, and return those
    outside the layers.

    Needs the ``tileops[models]`` extra, which installs ``safetensors``. A layer's tensors are
    ``<prefix>layers.<i>.<name>``, passed as ``{name: tensor}`` to ``load_layer(i, ...)`` once
    all of them are read, for each of ``model.layers``; ``outside`` names the tensors outside
    the layers, tensors starting with one of ``kept`` are returned with them, and tensors
    starting with one of ``skipped`` are not read. ``mtp`` is the MTP layer's: the prefix of its tensors, read as one more
    layer's and passed, named relative to it, to its loader if ``model.mtp`` is built, and not
    read otherwise.
    Any other tensor and a layer without tensors raise ``ValueError`` before any tensor is
    read; a tensor a loader asks for and does not find raises ``ValueError``.
    """
    from safetensors import safe_open

    layers = len(model.layers)
    layer_re = re.compile(rf"{re.escape(prefix)}layers\.(\d+)\.")
    with open(path / "model.safetensors.index.json") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    mtp_prefix, load_mtp = mtp if mtp is not None else (None, None)
    if model.mtp is None:
        load_mtp = None
    # The MTP layer's tensors are read as layer ``layers``'s.
    read_mtp = load_mtp is not None
    mtp_layer = f"{prefix}layers.{layers}."
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    per_layer: dict[int, set[str]] = defaultdict(set)
    unused = []
    for stored, shard in weight_map.items():
        if mtp_prefix is not None and stored.startswith(mtp_prefix):
            if not read_mtp:
                continue
            name = mtp_layer + stored[len(mtp_prefix) :]
        elif stored.startswith(skipped):
            continue
        else:
            name = stored
        m = layer_re.match(name)
        known = (
            int(m.group(1)) < layers + read_mtp if m else name in outside or name.startswith(kept)
        )
        if not known:
            unused.append(stored)
            continue
        by_shard[shard].append((name, stored))
        if m:
            per_layer[int(m.group(1))].add(name)
    if unused:
        raise ValueError(f"unused checkpoint tensors: {sorted(unused)[:8]}")
    missing = sorted(set(range(layers + read_mtp)) - set(per_layer))
    if missing:
        named = [mtp_prefix if i == layers else i for i in missing]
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
                    if load_mtp is not None and layer_id == layers:
                        load_mtp(own)
                    else:
                        load_layer(layer_id, own)
                except KeyError as missing_name:
                    raise ValueError(f"layer {layer_id}: missing tensor {missing_name}") from None
    return tensors


def outside_names(prefix: str) -> tuple[str, ...]:
    """Tensor names `load_outside` reads; decoder names carry `prefix`."""
    return (f"{prefix}embed_tokens.weight", f"{prefix}norm.weight", "lm_head.weight")


def load_outside(
    model: CausalLM, t: dict[str, torch.Tensor], prefix: str = "model.language_model."
) -> None:
    """Fill the embedding, the final norm and the LM head from their tensors.

    The embedding and final-norm tensors are named under the text decoder's ``prefix``."""
    model.embed = t.pop(f"{prefix}embed_tokens.weight")
    model.norm = t.pop(f"{prefix}norm.weight")
    model.lm_head = t.pop("lm_head.weight")
