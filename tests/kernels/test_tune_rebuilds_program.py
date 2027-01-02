"""A kernel tuned after its first launch runs the program of its tuned config.

``Op.request_tune`` reaches the kernels an op has already built. A kernel that compiled its
program from the config it held at that point compiles again from the config tuning
assigns. Each case calls an op once, has tuning assign a known config to every built
kernel, calls the op again, and checks the result and the program that ran.
"""

import pytest
import torch

from tests.kernels.tuned_rebuild_helpers import retune_built_kernels
from tests.workload_test_base import check
from tileops._ops.elementwise import ReLUFwdOp, SoftplusFwdOp
from tileops._ops.op_base import Op
from tileops.backend import BUILTIN
from tileops.gemm import BMMFP8FwdOp, BMMFwdOp, GEMMFwdOp
from tileops.validation.workloads.elementwise import UnaryActivationCase
from tileops.validation.workloads.gemm import BMMFP8Workload, BMMWorkload, GEMMWorkload
from tileops.validation.workloads.workload_base import WorkloadBase

pytestmark = pytest.mark.smoke


def _check_tuned_launch(workload: WorkloadBase, op: Op, monkeypatch: pytest.MonkeyPatch) -> None:
    """Call *op*, tune what it built, call it again, and check what that call launched."""
    inputs = workload.gen_inputs()
    op(*inputs)
    records = retune_built_kernels(op, monkeypatch)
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
