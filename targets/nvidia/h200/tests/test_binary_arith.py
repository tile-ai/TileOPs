"""The H200 kernels behind binary_arith calls: selection, tuning and internals."""

from math import prod

import pytest
import torch
from elementwise_helpers import COUNT_CASES, assert_count_programs

from tests.kernels.tuned_rebuild_helpers import retune_built_kernels
from tests.workload_test_base import check
from tileops._ops.elementwise import (
    MulFwdOp,
)
from tileops._ops.op_base import Op
from tileops.backend import BUILTIN
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import (
    BinarySameShapeCase,
    ElementwiseWorkload,
)


def _launch_shape(launch: dict) -> tuple:
    """The threads and elements a thread of a launch config or a program's builder arguments."""
    return launch["threads"], launch.get("num_per_thread", 1)


def _mul(op: Op, *shapes: tuple) -> None:
    """Call *op* on fp16 operands of *shapes* and check its output."""
    inputs = [torch.randn(shape, device=run_device(), dtype=torch.float16) for shape in shapes]
    check(ElementwiseWorkload("MulFwdOp", tuple(inputs)), op, *inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_flat_mul_runs_its_tuned_config_at_the_counts_it_serves(monkeypatch) -> None:
    """A same-shape kernel runs its tuned config at counts the default policy launches as the
    count tuning timed; a count launched otherwise, or one the default covers in whole blocks
    and the tuned config does not, runs the default."""
    op = MulFwdOp(target=BUILTIN)
    _mul(op, (4096,), (4096,))
    (kernel,) = op.iter_kernels()
    timed = kernel._tune_count
    default = kernel._launch_config(timed)
    ragged = timed + prod(_launch_shape(default))

    def partial_at_ragged(kernel):
        return next(c for c in kernel.autotune_configs if ragged % prod(_launch_shape(c)))

    (record,) = retune_built_kernels(op, monkeypatch, partial_at_ragged)
    tuned = _launch_shape(record.tuned)
    for count, launch in (
        (timed, record.tuned),
        (4096, kernel._launch_config(4096)),
        (ragged, default),
    ):
        _mul(op, (count,), (count,))
        assert _launch_shape(record.launches[-1]) == _launch_shape(launch), count
    assert tuned not in (_launch_shape(kernel._launch_config(4096)), _launch_shape(default))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_broadcast_mul_runs_its_tuned_config(monkeypatch) -> None:
    """A broadcast kernel times its own shape, so its tuned config runs though its blocks
    leave a partial one."""
    op = MulFwdOp(target=BUILTIN)
    _mul(op, (1002, 5120), (5120,))
    (kernel,) = op.iter_kernels()

    def partial(kernel):
        return next(c for c in kernel.autotune_configs if kernel.N_total % prod(_launch_shape(c)))

    (record,) = retune_built_kernels(op, monkeypatch, partial)
    _mul(op, (1002, 5120), (5120,))
    assert _launch_shape(record.launches[-1]) == _launch_shape(record.tuned)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("width, token_counts, programs, last_two", COUNT_CASES)
def test_mul_counts_share_one_program(
    width: int, token_counts: tuple, programs: int, last_two: list
) -> None:
    """Calls at different element counts, operands of one shape but for leading ones among
    them, launch one program of one kernel an offset type and ``whole``."""
    op = MulFwdOp()
    for tokens in token_counts:
        workload = BinarySameShapeCase(tokens * width, torch.bfloat16, "MulFwdOp")
        check(workload, op, *workload.gen_inputs())
    a = torch.randn(1, 200, width, device=run_device(), dtype=torch.bfloat16)
    b = torch.randn(200, width, device=run_device(), dtype=torch.bfloat16)
    check(ElementwiseWorkload("MulFwdOp", (a, b)), op, a, b)
    assert_count_programs(op, width, token_counts, programs, last_two)
