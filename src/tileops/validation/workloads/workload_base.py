"""Base classes of the workloads tests and benchmarks share, and reusable pytest
parametrize decorators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar
from zlib import crc32

import torch

from tileops.manifest import Call, entry_plan, instantiate, load_adts, load_manifest
from tileops.manifest.primitives import WORKLOAD_SEED
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import Evidence, Exact

_F = TypeVar("_F", bound=Callable[..., Any])


class WorkloadBase(ABC):
    """Inputs of an op call (``gen_inputs``), its reference and its numerical declaration.

    A subclass named for one op defines ``ref_program``: float32 or wider, rounded once at
    its output, earlier only where the op's contract stores an intermediate. An optional
    ``torch_program`` is the op as torch runs it at the input dtype. ``verification()`` owns
    numerical policy; consumers own scheduling and reporting.
    """

    # Whether ref_program reads an op call's inputs in the form its manifest call states.
    # False where gen_inputs makes another form that the workload's benchmark adapts for
    # the op; a consumer passing an op call's own inputs then has no reference for them.
    reference_takes_call_inputs = True

    @abstractmethod
    def gen_inputs(self) -> tuple[Any, ...]:
        raise NotImplementedError

    def verification(self, *inputs: Any) -> Evidence:
        """The correctness declaration shared by tests and every benchmark tag."""
        return Exact()

    def rng(self, tag: str = "", *, device: torch.device | str = "cpu") -> torch.Generator:
        """A freshly seeded generator private to this workload class and *tag*, on *device*.

        An input drawn from it does not move when a draw is added anywhere earlier in the
        global stream; draws on a device tensor need that *device*.
        """
        seed = (WORKLOAD_SEED ^ crc32(f"{type(self).__name__}:{tag}".encode())) & 0xFFFFFFFF
        return torch.Generator(device=device).manual_seed(seed)

    def randn(
        self,
        shape: tuple[int, ...],
        tag: str,
        dtype: torch.dtype,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """A standard normal draw of *shape* on *device*, the run device by default, from
        ``rng(tag)``, cast to *dtype*.

        Drawn in float32 whatever *dtype* is: a CPU draw at a 16-bit dtype gives other values.
        """
        device = run_device() if device is None else device
        return torch.randn(
            shape, dtype=torch.float32, device=device, generator=self.rng(tag, device=device)
        ).to(dtype)


def manifest_call(op: str, dtype_case: dict | None = None, **row) -> Call:
    """The manifest call of *op* that *row* describes, as a workload row would.

    A test picks its own shapes; the call still takes its metadata from the entry's
    generators and its contract from the entry's signature (docs/design/manifest.md § Rows).
    """
    plan = entry_plan(op, load_manifest()[op], load_adts(), resolve=False)
    return instantiate(plan, {**row, "label": "test"}, dtype_case or {})


def call_dtype(call: Call, tensor: str) -> torch.dtype:
    """The dtype of *call*'s tensor *tensor*."""
    return getattr(torch, call.tensors[tensor][1])


class CallWorkload(WorkloadBase):
    """The inputs of one manifest call, a workload row instantiated from the op's entry.

    ``gen_inputs()`` returns the call-time inputs in signature order, ``None`` where the call
    omits one; ``arguments()`` the op's constructor arguments.
    """

    def __init__(self, call: Any, device: torch.device | str | None = None):
        self.call = call
        self._device = device

    @property
    def device(self) -> torch.device | str:
        """The device the inputs go on: the one passed in, else the run's."""
        return self._device if self._device is not None else run_device()

    def gen_inputs(self) -> tuple[Any, ...]:
        tensors = self.call.materialize(self.device)
        return tuple(tensors[t] for t in self.call.signature.inputs)

    def arguments(self) -> dict[str, Any]:
        return self.call.arguments()


def with_written_inputs(op: Any, run: Callable | None = None, inputs: tuple | None = None):
    """*run*, by default *op*, called as *op* is, returning its result followed by each input
    the call writes and no output returns, in signature order; a lone such input alone.

    The inputs a call writes follow *op*'s signature at that call; given *inputs*, in signature
    order, they are settled once on those instead.
    """
    plan = type(op)._signature
    names = list(plan.sig.inputs)
    positional = [name for name, t in plan.sig.inputs.items() if not t.kw_only]
    aliased = {t.alias for t in plan.sig.outputs.values()}
    run = op if run is None else run

    def kept(values: dict) -> list[str]:
        written = plan.check(op, dict.fromkeys(names) | values).written
        return [name for name in names if name in written and name not in aliased]

    def returning(appended: list[str]) -> Callable:
        slots = [(positional.index(n) if n in positional else None, n) for n in appended]

        def call(*args: Any, **keywords: Any) -> Any:
            out = run(*args, **keywords)
            outs = () if out is None else out if isinstance(out, tuple) else (out,)
            result = (
                *outs,
                *(args[i] if i is not None and i < len(args) else keywords[n] for i, n in slots),
            )
            return result[0] if len(result) == 1 else result

        return call

    if inputs is not None:
        appended = kept(dict(zip(names, inputs, strict=False)))
        return returning(appended) if appended else run

    def call(*args: Any, **keywords: Any) -> Any:
        appended = kept(dict(zip(positional, args, strict=False)) | keywords)
        return (returning(appended) if appended else run)(*args, **keywords)

    return call


class FixtureMeta(type):
    """Makes a fixture class a decorator applying ``pytest.mark.parametrize`` once per
    ``(names, values)`` entry of its ``PARAMS``, or of ``get_params()`` where it defines one."""

    def __call__(cls, fn: _F) -> _F:
        # Imported here so that importing workloads does not need pytest.
        import pytest

        params = cls.get_params() if hasattr(cls, "get_params") else cls.PARAMS
        for names, values in reversed(params):
            fn = pytest.mark.parametrize(names, values)(fn)
        return fn


class FixtureBase(metaclass=FixtureMeta):
    """A reusable parametrize decorator: ``PARAMS`` lists ``(names, values)`` entries, and
    entries stack as a cross product."""

    PARAMS = []
