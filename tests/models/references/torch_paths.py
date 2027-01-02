"""Run a transformers model's kernel-backed functions on their torch implementations."""

import contextlib
import functools
import inspect
from collections import Counter
from collections.abc import Iterator
from types import ModuleType

__all__ = ["torch_paths"]


@contextlib.contextmanager
def torch_paths(module: ModuleType, names: tuple[str, ...]) -> Iterator[Counter]:
    """Within the block, replace each function ``names`` of the modeling ``module`` by the
    torch implementation it decorates, which transformers swaps for a hub or package kernel
    when one is installed; yield a counter of the calls each takes, by function name."""
    calls: Counter = Counter()
    saved = {name: getattr(module, name) for name in names}

    def recorded(name: str) -> object:
        fn = inspect.unwrap(saved[name])
        assert fn.__module__ == module.__name__, f"{name} resolves to {fn.__module__}.{fn.__name__}"

        @functools.wraps(fn)
        def run(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)

        return run

    try:
        for name in names:
            setattr(module, name, recorded(name))
        yield calls
    finally:
        for name, fn in saved.items():
            setattr(module, name, fn)
