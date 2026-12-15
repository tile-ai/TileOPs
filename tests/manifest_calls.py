"""The manifest ops and calls the whole-manifest target tests run."""

import math

import pytest

from tileops.manifest import Call, instantiate, load_manifest
from tileops.manifest._plan import EntryPlan
from tileops.manifest._workload import Elements

__all__ = ["implemented_calls", "implemented_ops", "smallest_call"]


def implemented_ops() -> list[str]:
    """The names of the manifest's implemented ops, sorted."""
    return sorted(n for n, e in load_manifest().items() if e.get("status") == "implemented")


def implemented_calls() -> list:
    """``(op name, row label)`` of each call the whole-manifest tests run: every implemented
    op with label ``None``, its smallest call, and the labelled calls of a kind the smallest
    call leaves out."""
    calls = [pytest.param(name, None, id=name) for name in implemented_ops()]
    also = {
        # The pre-permute call that returns its routes' weights; its smallest call takes ids
        # only.
        "MoEPrePermuteWithScalesFwdOp": ("decode-t32",),
        # The top-p and the paired calls; its smallest call passes top_k alone.
        "TopKTopPMaskFwdOp": ("llama-8b-b1-p-only", "llama-8b-b1"),
    }
    return calls + [
        pytest.param(n, label, id=f"{n}-{label}") for n, labels in also.items() for label in labels
    ]


def smallest_call(
    plan: EntryPlan, rows: list, *, label: str | None = None, metadata: bool = True
) -> Call:
    """The call of *rows* (workload rows of *plan*'s entry), only those labelled *label* when
    it is given, whose tensors hold the fewest elements, over every dtype case."""
    calls = (
        instantiate(plan, row, case, metadata=metadata)
        for row in rows
        if label is None or row.get("label") == label
        for case in row.get("dtype_cases") or [{}]
    )
    return min(calls, key=lambda call: sum(map(_elements, call.tensors.values())))


def _elements(tensor) -> int:
    """The elements a call tensor holds, a tensor sequence's summed over its elements."""
    pairs = tensor.items if isinstance(tensor, Elements) else (tensor,)
    return sum(math.prod(shape) for shape, _ in pairs)
