"""The default kernel package: the kernels of this directory, loaded by op family."""

import functools
import importlib
from collections.abc import Callable, Mapping

from tileops.manifest import load_manifest

__all__ = ["loaders"]


def _load(family: str, op: str) -> Mapping[str, type]:
    """The kernels *family*'s ``registry`` lists for *op*; none for a composite."""
    return importlib.import_module(f"tileops._kernels.{family}.registry").KERNELS.get(op, {})


def loaders() -> dict[str, Callable[[], Mapping[str, type]]]:
    """How to load the kernels of each op of the manifest, as ``register_kernels`` takes it."""
    return {
        op: functools.partial(_load, entry["family"], op) for op, entry in load_manifest().items()
    }
