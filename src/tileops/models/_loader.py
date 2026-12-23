"""Route a Hugging Face checkpoint's tensors to a model's layers, and read one from disk."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tileops.models._causal_lm import CausalLM

__all__ = ["load_layers", "load_outside", "outside_names", "read_checkpoint"]


def read_checkpoint(path: Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Every tensor the index of the sharded safetensors checkpoint at ``path`` names, read from
    the shard it maps the tensor to, named as stored, on the CPU. Needs the ``safetensors``
    package."""
    from safetensors import safe_open

    with open(path / "model.safetensors.index.json") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(name)
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(path / shard), framework="pt") as f:
            for name in names:
                yield name, f.get_tensor(name)


def load_layers(
    model: CausalLM,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    prefix: str,
    skipped: tuple[str, ...],
    outside: tuple[str, ...],
    load_layer: Callable[[int, dict[str, torch.Tensor]], None],
    kept: tuple[str, ...] = (),
    mtp: tuple[str, Callable[[dict[str, torch.Tensor]], None]] | None = None,
) -> dict[str, torch.Tensor]:
    """Move the tensors ``weights`` yields, in any order, onto ``model.device``, fill the layers
    from them, and return those outside the layers.

    A layer's tensors are ``<prefix>layers.<i>.<name>``, passed as ``{name: tensor}`` to
    ``load_layer(i, ...)`` once ``weights`` is exhausted, for each of ``model._layers``;
    ``outside`` names the tensors outside the layers, tensors starting with one of ``kept`` are
    returned with them, and tensors starting with one of ``skipped`` are dropped. ``mtp`` is
    the MTP layer's: the prefix of its tensors, passed, named relative to it, to its loader if
    ``model._mtp`` is built, and dropped otherwise.
    A tensor named twice or of no place, an absent ``outside`` tensor, a layer without tensors,
    and a tensor a loader asks for and does not find raise ``ValueError``.
    """
    layers = len(model._layers)
    layer_re = re.compile(rf"{re.escape(prefix)}layers\.(\d+)\.")
    mtp_prefix, load_mtp = mtp if mtp is not None else (None, None)
    if model._mtp is None:
        load_mtp = None
    # The MTP layer's tensors are gathered as layer ``layers``'s.
    gathered: list[dict[str, torch.Tensor]] = [{} for _ in range(layers + (load_mtp is not None))]
    rest: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    for stored, tensor in weights:
        if stored in seen:
            raise ValueError(f"checkpoint tensor {stored} given twice")
        seen.add(stored)
        if mtp_prefix is not None and stored.startswith(mtp_prefix):
            if load_mtp is not None:
                gathered[layers][stored[len(mtp_prefix) :]] = tensor.to(model.device)
            continue
        if stored.startswith(skipped):
            continue
        m = layer_re.match(stored)
        if m is not None and int(m.group(1)) < layers:
            gathered[int(m.group(1))][stored[m.end() :]] = tensor.to(model.device)
        elif m is None and (stored in outside or stored.startswith(kept)):
            rest[stored] = tensor.to(model.device)
        else:
            raise ValueError(f"unused checkpoint tensors: {[stored]}")
    # Not to hold the last tensor while the layers transform theirs.
    tensor = None
    absent = [name for name in outside if name not in rest]
    if absent:
        raise ValueError(f"the checkpoint holds no tensors {absent}")
    missing = [i for i, own in enumerate(gathered) if not own]
    if missing:
        named = [mtp_prefix if i == layers else i for i in missing]
        raise ValueError(f"the checkpoint holds no tensors of layers {named}")
    for layer_id in range(len(gathered)):
        own, gathered[layer_id] = gathered[layer_id], {}
        try:
            if load_mtp is not None and layer_id == layers:
                load_mtp(own)
            else:
                load_layer(layer_id, own)
        except KeyError as missing_name:
            raise ValueError(f"layer {layer_id}: missing tensor {missing_name}") from None
    return rest


def outside_names(prefix: str) -> tuple[str, ...]:
    """Tensor names `load_outside` reads; decoder names carry `prefix`."""
    return (f"{prefix}embed_tokens.weight", f"{prefix}norm.weight", "lm_head.weight")


def load_outside(
    model: CausalLM, t: dict[str, torch.Tensor], prefix: str = "model.language_model."
) -> None:
    """Fill the embedding, the final norm and the LM head from their tensors.

    The embedding and final-norm tensors are named under the text decoder's ``prefix``."""
    model._embed = t.pop(f"{prefix}embed_tokens.weight")
    model._norm = t.pop(f"{prefix}norm.weight")
    model._lm_head = t.pop("lm_head.weight")
