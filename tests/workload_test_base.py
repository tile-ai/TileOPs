from __future__ import annotations

import contextlib
import logging
import threading
from typing import Any

import pytest
import torch

from tileops.validation.workloads.numerics import Request, compare_outputs, verify
from tileops.validation.workloads.workload_base import FixtureBase, WorkloadBase

# Canonical import hub: tests import fixture types from here, not workloads.
__all__ = [
    "FixtureBase",
    "check",
]

_logger = logging.getLogger("tileops._ops")

# Thread-local storage for conftest hook to pick up per-test Op info.
_check_result = threading.local()


def _by_signature(op: object, run: Any) -> Any:
    """*run* taking *op*'s call-time inputs in signature order, each ``kw_only`` one passed by
    name as ``forward`` takes it."""
    plan = getattr(type(op), "_signature", None)
    if plan is None:
        return run

    def call(*inputs: Any) -> Any:
        args, keywords = plan.sig.forward_arguments(inputs)
        return run(*args, **keywords)

    return call


def check(workload: WorkloadBase, op, *inputs: torch.Tensor, runs=None) -> None:
    """Verify *workload*'s declaration and attribute the result to its Op.

    Numerical policy belongs to ``workload.verification()``, never to the call site. *runs*
    is a compiled or wrapped form of *op*, never a kernel: what executes reaches the kernel
    through the op's dispatch. *inputs* are in signature order; the op receives a
    ``kw_only`` one by name.
    """
    from tileops._kernels.kernel_base import Kernel
    from tileops._ops.op_base import Op

    _check_result.op_name = None
    _check_result.op_module = None
    _check_result.max_abs_err = None
    _check_result.checked_outputs = 0
    name, module = type(op).__name__, type(op).__module__
    # Raised before the reference runs.
    if not isinstance(op, Op):
        raise AssertionError(
            f"check() takes the Op the result belongs to, got {name}; "
            f"pass a compiled or wrapped form of it as runs="
        )
    if isinstance(getattr(runs, "__self__", runs), Kernel):
        raise AssertionError(
            "runs= takes a compiled or wrapped form of the op; reach a kernel through the "
            "op's dispatch, adding it with add_kernel"
        )
    _check_result.op_name = name
    _check_result.op_module = module
    result = verify(
        workload.ref_program,
        inputs,
        evidence=workload.verification(*inputs),
        requests={name: Request(_by_signature(op, op if runs is None else runs), inputs)},
    )[name]
    if not result.checked_outputs:
        pytest.skip(result.unchecked_reason)
    _check_result.checked_outputs = result.checked_outputs
    _check_result.max_abs_err = result.max_abs_err
    _logger.info(
        "op=%s module=%s status=pass checked_outputs=%s max_abs_err=%s",
        name,
        module,
        result.checked_outputs,
        result.max_abs_err,
    )


def accepts(workload: WorkloadBase, inputs: tuple, got: Any) -> bool:
    """Whether *workload*'s verification accepts *got* as its result on *inputs*."""
    try:
        compare_outputs(got, workload.ref_program(*inputs), workload.verification(*inputs))
    except AssertionError:
        return False
    return True


def add_kernel(patch: pytest.MonkeyPatch, op_cls, key: str, kernel_cls) -> None:
    """Add *kernel_cls* to the kernels *op_cls* selects among, as *key*, until *patch* undoes it."""
    patch.setattr(op_cls, "kernel_types", {**op_cls.kernel_types, key: kernel_cls})


def op_preferring(op_cls, name: str, kernel_cls, *args, **kwargs):
    """*op_cls* built with *kernel_cls* added as *name*; the addition does not outlive the
    construction."""
    with pytest.MonkeyPatch.context() as patch:
        add_kernel(patch, op_cls, name, kernel_cls)
        return op_cls(*args, **kwargs)


@contextlib.contextmanager
def failing_at(case: object):
    """Name *case* in a failure, for a test that loops over the inputs of one program."""
    try:
        yield
    except Exception as exc:
        exc.add_note(f"at {case}")
        raise


def smoke_first(cases: list) -> list:
    """*cases* with the smoke ones first, the order the tier check requires."""
    return sorted(cases, key=lambda case: case.marks[0].name != "smoke")


def check_overlapping_streams(op, inputs, *, rounds: int = 1) -> None:
    """Calls on two streams at once equal a serial call; the first round warms the allocator
    pools."""
    expected = op(*inputs)
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for _ in range(rounds):
        outputs = []
        for _ in range(4):
            for stream in streams:
                with torch.cuda.stream(stream):
                    outputs.append(op(*inputs))
        torch.cuda.synchronize()
    for output in outputs:
        torch.testing.assert_close(output, expected)


def check_strided_in_place(workload: WorkloadBase, op) -> None:
    """Check *op* against *workload*'s reference on its strided view, then that an in-place call
    writes only the view's elements of the wider tensor and returns the view itself."""
    check(workload, op, *workload.gen_inputs())
    (x,) = workload.gen_inputs()
    wide = x._base
    before = wide.clone()
    assert op(x)[2] is x
    kept = torch.ones_like(wide, dtype=torch.bool)
    kept[workload.index] = False
    assert torch.equal(wide[kept], before[kept])


def misaligned(t: torch.Tensor) -> torch.Tensor:
    """*t* copied into a contiguous view that starts one element into its storage."""
    view = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)[1:].view(t.shape)
    return view.copy_(t)
