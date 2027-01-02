"""What a repeated eager call observes of its launch (docs/design/ops-design.md § Call protocol).

A repeated specialization reuses its plan and its kernel's programs; the addresses, the
stream and the outputs belong to each call.
"""

import pytest
import torch

from tileops._ops.elementwise import SiLUFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import UnaryActivationCase
from tileops.validation.workloads.numerics import compare_outputs

pytestmark = pytest.mark.smoke

_N = 4096


_CASE = UnaryActivationCase(_N, torch.bfloat16, "SiLUFwdOp")


def _warm_silu(*values: float) -> tuple:
    """A warmed SiLU op, and an input of length ``_N`` per value in *values*."""
    op = SiLUFwdOp()
    op(torch.zeros(_N, dtype=torch.bfloat16, device=run_device()))
    return op, *(torch.full((_N,), v, dtype=torch.bfloat16, device=run_device()) for v in values)


def _verify(y: torch.Tensor, x: torch.Tensor) -> None:
    """Hold *y* to the workload's reference for *x* under its verification."""
    compare_outputs(y, _CASE.ref_program(x), _CASE.verification(x))


def test_a_warm_call_on_a_misaligned_slice_of_the_same_layout_is_correct():
    """An equal shape, stride, dtype and device does not fix the address: a slice starting
    off a vector boundary is prepared on its own launch."""
    (op,) = _warm_silu()
    shifted = torch.randn(_N + 1, dtype=torch.bfloat16, device=run_device())[1:]
    _verify(op(shifted), shifted)


@pytest.mark.in_tree_kernels
def test_a_warm_call_runs_on_the_current_stream():
    """The stream is the caller's on each launch: work queued before the call on a side
    stream is ordered before the kernel."""
    op, x = _warm_silu(0.0)
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        torch.cuda._sleep(50_000_000)
        x.fill_(1.0)
        y = op(x)
    side.synchronize()
    _verify(y, x)


def test_outputs_kept_alive_are_not_reused_by_later_calls():
    """Each call returns a fresh output: two earlier results stay as they were."""
    op, *inputs = _warm_silu(1, 2, 3)
    outputs = [op(x) for x in inputs]
    for x, y in zip(inputs, outputs, strict=True):
        _verify(y, x)
