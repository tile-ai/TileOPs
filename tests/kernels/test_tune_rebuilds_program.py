"""A kernel tuned after its first launch runs the program of its tuned config.

``Op.request_tune`` reaches the kernels an op has already built. A kernel that compiled its
program from the config it held at that point compiles again from the config tuning
assigns. Each case calls an op once, has tuning assign a known config to every built
kernel, calls the op again, and checks the result and the program that ran.
"""

import types
from math import prod
from typing import Any

import pytest
import torch

from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops._ops.elementwise import MulFwdOp, ReLUFwdOp, SoftplusFwdOp
from tileops._ops.op_base import Op
from tileops.backend import BUILTIN
from tileops.gemm import BMMFP8FwdOp, BMMFwdOp, GEMMFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import ElementwiseWorkload, UnaryActivationCase
from tileops.validation.workloads.gemm import BMMFP8Workload, BMMWorkload, GEMMWorkload
from tileops.validation.workloads.workload_base import WorkloadBase

pytestmark = pytest.mark.smoke


class _LaunchRecord:
    """The builder arguments of each program a kernel launched, in launch order."""

    def __init__(self, kernel: Kernel, tuned: dict) -> None:
        self.kernel = kernel
        self.tuned = tuned
        self.launches: list[dict[str, Any]] = []


def _another_candidate(kernel: Kernel) -> dict:
    """A tuning candidate that differs from the kernel's current config."""
    for candidate in kernel.autotune_configs:
        if any(kernel.config.get(key) != value for key, value in candidate.items()):
            return dict(candidate)
    raise AssertionError(f"every {type(kernel).__name__} candidate equals its current config")


def _retune_built_kernels(
    op: Op, monkeypatch: pytest.MonkeyPatch, pick=_another_candidate
) -> list[_LaunchRecord]:
    """Run ``op.request_tune()`` with each built kernel's sweep answering the candidate *pick*
    chooses, by default one other than its launched config; every program built from here on
    records its builder arguments on launch."""
    records = []
    for kernel in op.iter_kernels():
        if kernel.autotune_configs is None:
            continue
        builder = kernel.kernel
        parameters = list(builder.signature.parameters)
        record = _LaunchRecord(kernel, pick(kernel))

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


def _check_tuned_launch(workload: WorkloadBase, op: Op, monkeypatch: pytest.MonkeyPatch) -> None:
    """Call *op*, tune what it built, call it again, and check what that call launched."""
    inputs = workload.gen_inputs()
    op(*inputs)
    records = _retune_built_kernels(op, monkeypatch)
    check(workload, op, *inputs)
    for record in records:
        kernel = record.kernel
        name = type(kernel).__name__
        assert record.tuned.items() <= kernel.config.items(), f"{name} kept {kernel.config}"
        assert record.launches, f"{name} launched the program compiled before tuning"
        launched = record.launches[-1]
        assert record.tuned.items() <= launched.items(), (
            f"{name} launched {launched}, tuned to {record.tuned}"
        )


@pytest.mark.in_tree_kernels
@pytest.mark.cuda_only("cuda-kernel")
@pytest.mark.parametrize("op_cls, n_total", [(ReLUFwdOp, 2**18), (SoftplusFwdOp, 4096)])
def test_elementwise_launches_the_tuned_program(op_cls, n_total: int, monkeypatch) -> None:
    """``ReLUFwdOp`` runs a unary strategy kernel, which compiles its program on the first
    launch, and ``SoftplusFwdOp`` a multi-input one, which compiles it at construction. A
    tuned unary config serves counts launched by default as the count tuning timed; 2**18
    elements are one."""
    workload = UnaryActivationCase(n_total, torch.float16, op_cls.__name__)
    _check_tuned_launch(workload, op_cls(target=BUILTIN), monkeypatch)


def _launch_shape(launch: dict) -> tuple:
    """The threads and elements a thread of a launch config or a program's builder arguments."""
    return launch["threads"], launch.get("num_per_thread", 1)


def _mul(op: Op, *shapes: tuple) -> None:
    """Call *op* on fp16 operands of *shapes* and check its output."""
    inputs = [torch.randn(shape, device=run_device(), dtype=torch.float16) for shape in shapes]
    check(ElementwiseWorkload("MulFwdOp", tuple(inputs)), op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.cuda_only("cuda-kernel")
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

    (record,) = _retune_built_kernels(op, monkeypatch, partial_at_ragged)
    tuned = _launch_shape(record.tuned)
    for count, launch in (
        (timed, record.tuned),
        (4096, kernel._launch_config(4096)),
        (ragged, default),
    ):
        _mul(op, (count,), (count,))
        assert _launch_shape(record.launches[-1]) == _launch_shape(launch), count
    assert tuned not in (_launch_shape(kernel._launch_config(4096)), _launch_shape(default))


@pytest.mark.in_tree_kernels
@pytest.mark.cuda_only("cuda-kernel")
def test_broadcast_mul_runs_its_tuned_config(monkeypatch) -> None:
    """A broadcast kernel times its own shape, so its tuned config runs though its blocks
    leave a partial one."""
    op = MulFwdOp(target=BUILTIN)
    _mul(op, (1002, 5120), (5120,))
    (kernel,) = op.iter_kernels()

    def partial(kernel):
        return next(c for c in kernel.autotune_configs if kernel.N_total % prod(_launch_shape(c)))

    (record,) = _retune_built_kernels(op, monkeypatch, partial)
    _mul(op, (1002, 5120), (5120,))
    assert _launch_shape(record.launches[-1]) == _launch_shape(record.tuned)


@pytest.mark.in_tree_kernels
@pytest.mark.cuda_only("cuda-kernel")
def test_gemm_launches_the_tuned_program(monkeypatch) -> None:
    """K = 2 is TMA-misaligned, so the pipelined kernel serves it on every architecture;
    it compiles its program on the first launch."""
    workload = GEMMWorkload(32, 64, 2, torch.bfloat16, False, True)
    _check_tuned_launch(workload, GEMMFwdOp(trans_b=True, target=BUILTIN), monkeypatch)


@pytest.mark.in_tree_kernels
@pytest.mark.cuda_only("cuda-kernel")
def test_bmm_launches_the_tuned_program(monkeypatch) -> None:
    """The batched kernel compiles its program on the first launch."""
    workload = BMMWorkload(4, 128, 128, 128, torch.float16)
    _check_tuned_launch(workload, BMMFwdOp(target=BUILTIN), monkeypatch)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "arch",
    [
        # The FP8 programs run on SM89 and SM90 only. The warp-specialized and persistent
        # ones are SM90-only, so SM89 runs the classic 3D-grid program instead.
        pytest.param("sm90", marks=pytest.mark.sm90, id="sm90"),
        pytest.param("sm89", marks=pytest.mark.sm89, id="sm89"),
    ],
)
def test_bmm_fp8_launches_the_tuned_programs(arch, monkeypatch) -> None:
    """A ``[B, K, N]`` ``b`` also builds the transpose kernel; both compile their program
    on the first launch."""
    workload = BMMFP8Workload(4, 128, 128, 128, torch.float8_e4m3fn, out_dtype=torch.bfloat16)
    _check_tuned_launch(
        workload, BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False, target=BUILTIN), monkeypatch
    )
