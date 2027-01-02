"""Tune the kernels an op has built to a known candidate, recording each launch."""

import types
from typing import Any

import pytest

from tileops._kernels.kernel_base import Kernel
from tileops._ops.op_base import Op


class LaunchRecord:
    """The builder arguments of each program a kernel launched, in launch order."""

    def __init__(self, kernel: Kernel, tuned: dict) -> None:
        self.kernel = kernel
        self.tuned = tuned
        self.launches: list[dict[str, Any]] = []


def another_candidate(kernel: Kernel) -> dict:
    """A tuning candidate that differs from the kernel's current config."""
    for candidate in kernel.autotune_configs:
        if any(kernel.config.get(key) != value for key, value in candidate.items()):
            return dict(candidate)
    raise AssertionError(f"every {type(kernel).__name__} candidate equals its current config")


def retune_built_kernels(
    op: Op, monkeypatch: pytest.MonkeyPatch, pick=another_candidate
) -> list[LaunchRecord]:
    """Run ``op.request_tune()`` with each built kernel's sweep answering the candidate *pick*
    chooses, by default one other than its launched config; every program built from here on
    records its builder arguments on launch."""
    records = []
    for kernel in op.iter_kernels():
        if kernel.autotune_configs is None:
            continue
        builder = kernel.kernel
        parameters = list(builder.signature.parameters)
        record = LaunchRecord(kernel, pick(kernel))

        def build(*args, _builder=builder, _parameters=parameters, _record=record, **kwargs):
            program = _builder(*args, **kwargs)
            arguments = {**dict(zip(_parameters[: len(args)], args, strict=True)), **kwargs}

            def launch(*tensors, **options):
                _record.launches.append(arguments)
                return program(*tensors, **options)

            return launch

        def sweep(*args, _tuned=record.tuned, **kwargs):
            return types.SimpleNamespace(config=dict(_tuned))

        monkeypatch.setattr(kernel, "kernel", build)
        monkeypatch.setattr(kernel, "tune_jit_kernel", sweep)
        records.append(record)
    assert records, f"{type(op).__name__} built no tunable kernel"
    op.request_tune()
    return records
