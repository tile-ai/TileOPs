"""Hugging Face checkpoint directories for the models' tests and references."""

import json
import math
from collections.abc import Callable
from pathlib import Path

import torch

__all__ = [
    "dequant_blocks",
    "random_weights",
    "read_tensors",
    "write_checkpoint",
]


def write_checkpoint(path: Path, config: dict, tensors: dict[str, torch.Tensor]) -> None:
    """Write ``tensors`` and ``config`` to ``path`` as a Hugging Face checkpoint whose tensors
    alternate between two shards, so every layer spans both. Needs ``safetensors``."""
    from safetensors.torch import save_file

    names = sorted(tensors)
    weight_map = {n: f"model-0000{1 + i % 2}-of-00002.safetensors" for i, n in enumerate(names)}
    for shard in set(weight_map.values()):
        save_file({n: tensors[n] for n in names if weight_map[n] == shard}, str(path / shard))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (path / "config.json").write_text(json.dumps(config))


def read_tensors(
    path: Path,
    device: torch.device | str,
    skipped: tuple[str, ...] = (),
    dtype: torch.dtype | None = None,
    *,
    prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Every tensor of the checkpoint at ``path`` on ``device`` whose name starts with
    ``prefix`` and with none of ``skipped``, named without ``prefix`` and converted to ``dtype``
    as it is read if one is given. Needs ``safetensors``."""
    from safetensors import safe_open

    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(path / shard), framework="pt", device=str(device)) as f:
            for name in f.keys():
                if name.startswith(prefix) and not name.startswith(skipped):
                    tensor = f.get_tensor(name)
                    tensors[name.removeprefix(prefix)] = (
                        tensor if dtype is None else tensor.to(dtype)
                    )
    return tensors


def dequant_blocks(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Float32 values of FP8 ``codes`` (``[N, K]``, ``K`` a multiple of 128) under 128x128
    block ``scale``."""
    rows = scale.float().repeat_interleave(128, 0)[: codes.shape[0]]
    return (codes.float().unflatten(-1, (-1, 128)) * rows.unsqueeze(-1)).flatten(-2)


def random_weights(
    g: torch.Generator,
) -> tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]:
    """``randn`` and ``linear`` drawing from ``g``.

    ``randn(*shape, std=1.0, mean=0.0, dtype=torch.bfloat16)`` is ``N(mean, std)`` in
    ``dtype``; ``linear(out_features, *in_shape)`` is a bfloat16 weight scaled by
    ``fan_in ** -0.5``.
    """

    def randn(
        *shape: int, std: float = 1.0, mean: float = 0.0, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        return (torch.randn(shape, generator=g) * std + mean).to(dtype)

    def linear(out_features: int, *in_shape: int) -> torch.Tensor:
        return randn(out_features, *in_shape, std=math.prod(in_shape) ** -0.5)

    return randn, linear
