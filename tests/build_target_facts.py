"""Substitute device facts and observe compilation targets.

The substituted architecture cannot load on the real device, exposing accidental reuse.
"""

import contextlib
import functools
import importlib
import inspect
import pkgutil
import types
from collections.abc import Iterator

import torch
from tilelang.contrib.nvcc import get_target_arch
from tilelang.jit import JITImpl

import tileops._utils.utils as device_utils
from tileops._kernels.build_target import target_cache


def arch(index: int) -> int:
    """The architecture device *index* reports."""
    major, minor = torch.cuda.get_device_capability(index)
    return major * 10 + minor


def other_arch(index: int) -> int:
    """An architecture whose binaries device *index* cannot load."""
    return 90 if arch(index) // 10 == 8 else 89


def sm(arch: int) -> str:
    """How TileLang names SM *arch* in a target, spelled as ``building_on`` spells it."""
    return f"sm_{get_target_arch((arch // 10, arch % 10))}"


@contextlib.contextmanager
def described(stated: "dict[int, dict]") -> Iterator[None]:
    """Temporarily override device facts by CUDA device index."""
    real = device_utils._device_facts

    def facts(index: int) -> device_utils.CudaFacts:
        return real(index)._replace(**stated.get(index, {}))

    device_utils.forget_device_properties()
    device_utils._device_facts = functools.lru_cache(maxsize=16)(facts)
    try:
        yield
    finally:
        device_utils._device_facts = real
        # After the reader is back, so no fact read under the description stays cached.
        device_utils.forget_device_properties()


@contextlib.contextmanager
def compiles() -> Iterator[list]:
    """The architecture of each program TileLang compiles inside the block, in order."""
    built = []
    compile_ = JITImpl.compile

    def recorded(self, *args, **kwargs):
        program = compile_(self, *args, **kwargs)
        built.append(str(program.target.attrs["arch"]))
        return program

    JITImpl.compile = recorded
    try:
        yield built
    finally:
        JITImpl.compile = compile_


# The code of every function ``target_cache`` returns.
_TARGET_KEYED = target_cache()(lambda: None).__code__


def unkeyed(value: object, seen: "set[int] | None" = None) -> bool:
    """Find target-unaware caches reachable from imported objects.

    Objects created or rebound only at call time are outside this audit.
    """
    seen = set() if seen is None else seen
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, JITImpl):
        return True
    if isinstance(value, functools._lru_cache_wrapper):
        return unkeyed(value.__wrapped__, seen)
    if isinstance(value, types.FunctionType) and value.__code__ is _TARGET_KEYED:
        # Its own memo cache holds the target; a JIT object it wraps directly compiles through it.
        held = [] if isinstance(value.__wrapped__, JITImpl) else [value.__wrapped__]
    elif isinstance(value, (staticmethod, classmethod)):
        held = [value.__func__]
    elif isinstance(value, dict):
        held = list(value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        held = list(value)
    elif isinstance(value, functools.partial):
        held = [value.func, *value.args, *value.keywords.values()]
    elif isinstance(value, types.FunctionType):
        held = [_contents(cell) for cell in value.__closure__ or ()]
        held += [value.__wrapped__] if hasattr(value, "__wrapped__") else []
    else:
        held = []
    return any(unkeyed(item, seen) for item in held)


def _contents(cell: types.CellType) -> object:
    """What *cell* holds, ``None`` while it is unbound."""
    try:
        return cell.cell_contents
    except ValueError:
        return None


def unkeyed_caches(package: types.ModuleType) -> list[str]:
    """The modules' and classes' attributes of *package* that cache builds without the target."""
    found = []
    for info in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
        module = importlib.import_module(info.name)
        owners = [module, *(c for _, c in inspect.getmembers(module, inspect.isclass))]
        for owner in owners:
            found += [
                f"{getattr(owner, '__qualname__', module.__name__)}.{name}"
                for name, value in vars(owner).items()
                if unkeyed(value)
            ]
    return found
