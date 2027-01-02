"""The kernels of this package, loaded by op family."""

import functools
import importlib
from collections.abc import Mapping

from tileops.backend import LoadKernels
from tileops.manifest import load_manifest

__all__ = ["loaders"]


def _load(family: str, op: str) -> Mapping[str, type]:
    """The kernels *family*'s ``registry`` lists for *op*, empty for a composite."""
    return importlib.import_module(f"tileops_nvidia_h200.{family}.registry").KERNELS.get(op, {})


def loaders() -> dict[str, LoadKernels]:
    """The loader of each op's kernels, by op name."""
    return {
        op: functools.partial(_load, entry["family"], op) for op, entry in load_manifest().items()
    }
