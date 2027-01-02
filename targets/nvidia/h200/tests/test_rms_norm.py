"""The H200 kernels behind rms_norm calls: selection, tuning and internals."""

import re

import pytest
import torch

from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops._ops.norm.fused_add_rms_norm import FusedAddRMSNormFwdOp
from tileops._ops.norm.rms_norm import RMSNormFwdOp
from tileops._utils import device_facts
from tileops.backend import OpNotAvailableError
from tileops.contracts.norm import RMSNormCall
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    FusedAddRMSNormWorkload,
    RMSNormWorkload,
    RMSNormZeroCenteredOffsetWorkload,
)
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN, SM_RESIDENT_BLOCKS
from tileops_nvidia_h200.norm import rms_norm_staged
from tileops_nvidia_h200.norm.rms_norm import (
    RMSNormPairedKernel,
    RMSNormTwoPassKernel,
    _two_pass_shape,
    paired_width,
)
from tileops_nvidia_h200.tiling import ALIGNMENT


def _check_without_weight(workload: RMSNormWorkload, op: RMSNormFwdOp) -> None:
    """*op* scaling by one matches *workload*'s reference without a weight."""
    x, _ = workload.gen_inputs()
    check(workload, op, x, None)


def _check_served_by(
    rows: int, n: int, dtype: torch.dtype, kernel: str, zero_centered: bool = False
) -> Kernel:
    """*rows* rows of *n* are right with and without a weight, and *kernel* alone serves them;
    returns that kernel."""
    workload = RMSNormWorkload(rows, n, dtype, zero_centered=zero_centered)
    op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6, zero_centered=zero_centered)
    check(workload, op, *workload.gen_inputs())
    _check_without_weight(workload, op)
    (served,) = op._entries_built("rms_norm").values()
    assert type(served).__name__ == kernel
    return served


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, marks=pytest.mark.sm90, id="bf16-sm90"),
        pytest.param(torch.float16, marks=pytest.mark.sm90, id="fp16-sm90"),
        pytest.param(torch.bfloat16, marks=pytest.mark.sm80, id="bf16-sm80"),
        pytest.param(torch.float16, marks=pytest.mark.sm80, id="fp16-sm80"),
    ],
)
def test_rms_norm_one_wave_of_row_pairs(dtype: torch.dtype) -> None:
    """The staged kernel handles an odd final row, with and without affine weights."""
    sm_count = torch.cuda.get_device_properties(run_device()).multi_processor_count
    wave = rms_norm_staged._CTAS_PER_SM * sm_count
    _check_served_by(rms_norm_staged._ROWS * wave - 1, 3072, dtype, "RMSNormStagedKernel")


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n",
    [
        pytest.param(2048, id="thread-bound", marks=pytest.mark.smoke),
        pytest.param(1024, id="cap-bound", marks=pytest.mark.full),
    ],
)
def test_rms_norm_many_waves_of_held_rows(n: int) -> None:
    """The paired kernel handles sustained launches with and without affine weights, and a
    block the resident-block cap bounds asks the compiler to fit that cap of blocks an SM while
    a block the SM's threads bound asks for none."""
    props = torch.cuda.get_device_properties(run_device())
    threads = paired_width(n, torch.bfloat16.itemsize)
    per_sm = props.max_threads_per_multi_processor // threads
    # At least as many blocks an SM as its threads admit, so at least the kernel's waves.
    rows = RMSNormPairedKernel._MIN_WAVES * per_sm * props.multi_processor_count
    kernel = _check_served_by(rows, n, torch.bfloat16, "RMSNormPairedKernel")
    sources = [program.get_kernel_source() for program in kernel._generation.programs.values()]
    cap = SM_RESIDENT_BLOCKS[props.major * 10 + props.minor]
    bound = f"{threads}, {cap if per_sm >= cap else 1}"
    assert {b for s in sources for b in re.findall(r"__launch_bounds__\(([\d, ]+)\)", s)} == {bound}


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n,dtype,zero_centered,served",
    [
        pytest.param(
            2048,
            torch.bfloat16,
            True,
            "RMSNormPairedKernel",
            id="block-row-zero-centered",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            2048,
            torch.float16,
            True,
            "RMSNormPairedKernel",
            id="block-row-zero-centered-fp16",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            4096,
            torch.bfloat16,
            False,
            "RMSNormPairedKernel",
            id="block-row",
            marks=pytest.mark.full,
        ),
        pytest.param(
            1024, torch.bfloat16, False, "RMSNormKernel", id="warp-held", marks=pytest.mark.full
        ),
    ],
)
def test_rms_norm_one_row_an_sm(
    n: int, dtype: torch.dtype, zero_centered: bool, served: str
) -> None:
    """A launch of one row an SM is right with and without a weight. The paired kernel takes
    it where a warp row's lane group cannot hold the row within the vectors it packs; one row
    more, or a row a warp holds, stays with ``RMSNormKernel``."""
    sm_count = torch.cuda.get_device_properties(run_device()).multi_processor_count
    for rows, kernel in ((sm_count, served), (sm_count + 1, "RMSNormKernel")):
        _check_served_by(rows, n, dtype, kernel, zero_centered)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_zero_centered_many_waves_of_held_rows_stay_with_the_row_kernel() -> None:
    """A zero-centered launch of the paired kernel's many waves stays with ``RMSNormKernel``,
    with and without a weight: only a launch of at most one row an SM takes a zero-centered
    call to the paired kernel."""
    props = torch.cuda.get_device_properties(run_device())
    threads = paired_width(2048, torch.bfloat16.itemsize)
    per_sm = min(
        props.max_threads_per_multi_processor // threads,
        SM_RESIDENT_BLOCKS[props.major * 10 + props.minor],
    )
    rows = RMSNormPairedKernel._MIN_WAVES * per_sm * props.multi_processor_count
    _check_served_by(rows, 2048, torch.bfloat16, "RMSNormKernel", zero_centered=True)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_untuned_warp_rows_take_the_fewest_threads_that_fill_the_sm() -> None:
    """Untuned warp rows run on the fewest threads a block whose resident-block cap still fills
    the SM's threads, and are right with and without a weight past the last full block."""
    props = torch.cuda.get_device_properties(run_device())
    threads = (
        props.max_threads_per_multi_processor // SM_RESIDENT_BLOCKS[props.major * 10 + props.minor]
    )
    workload = RMSNormWorkload(33, 256, torch.bfloat16)
    op = RMSNormFwdOp(normalized_shape=(256,), eps=1e-6)
    check(workload, op, *workload.gen_inputs())
    _check_without_weight(workload, op)
    (kernel,) = op._entries_built("rms_norm").values()
    assert kernel.config["threads"] == threads


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_rows_of_two_vectors_a_thread_in_long_launches() -> None:
    """Rows of two 16-byte vectors a thread are read twice from ``_MIN_WAVES`` waves on."""
    props = torch.cuda.get_device_properties(run_device())
    _, _, blocks, _ = _two_pass_shape(
        8192, torch.bfloat16.itemsize, props.max_threads_per_multi_processor
    )
    rows = RMSNormTwoPassKernel._MIN_WAVES * blocks * props.multi_processor_count
    _check_served_by(rows, 8192, torch.bfloat16, "RMSNormTwoPassKernel")


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_widest_row_past_the_sm_count() -> None:
    # The widest row shared memory holds, at more rows than SMs: staged beside the reduction's
    # scratch it would pass the budget, so the row kernel holds it in registers.
    n = device_facts().smem_budget // 2 // ALIGNMENT * ALIGNMENT
    workload = RMSNormWorkload(device_facts().sm_count + 1, n, torch.float16)
    check(workload, RMSNormFwdOp(normalized_shape=(n,), eps=1e-6), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("kind", "n", "row_counts", "programs"),
    [
        pytest.param("rms-norm", 5120, (2, 5, 33, 200), 1, marks=pytest.mark.smoke, id="rms-norm"),
        pytest.param("fused-add", 5120, (2, 5, 33, 200), 1, marks=pytest.mark.full, id="fused-add"),
        # Whole warp-row blocks, then a partial one, which needs the guarded program.
        pytest.param("warp-rows", 1024, (64, 33), 2, marks=pytest.mark.full, id="warp-rows"),
    ],
)
def test_row_counts_share_one_program(kind: str, n: int, row_counts: tuple, programs: int) -> None:
    """Calls of one kernel at different row counts launch one program a set of facts."""
    if kind == "fused-add":
        op = FusedAddRMSNormFwdOp()
    else:
        op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6, zero_centered=kind == "warp-rows")
    for rows in row_counts:
        if kind == "fused-add":
            workload = FusedAddRMSNormWorkload(rows, n, torch.bfloat16)
        elif kind == "warp-rows":
            workload = RMSNormZeroCenteredOffsetWorkload(
                rows, n, torch.bfloat16, zero_centered=True
            )
        else:
            workload = RMSNormWorkload(rows, n, torch.bfloat16)
        check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert len(kernel._generation.programs) == programs


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fused_add_rms_norm_shared_memory_budget() -> None:
    """A whole float32 row exceeds SM90's budget. A split row and a rounded row fit."""
    (in_tree,) = Kernel.devices

    def select(rows, rounded):
        call = RMSNormCall(
            device=torch.device(in_tree),
            arch=90,
            smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
            n=65536,
            rows=rows,
            dtype=torch.bfloat16,
            round_before_norm=rounded,
        )
        return FusedAddRMSNormFwdOp(round_before_norm=rounded).key_for("fused_add_rms_norm", call)

    with pytest.raises(OpNotAvailableError, match="262212 bytes of shared memory"):
        select(2, False)
    assert select(1, False) == select(2, True) == "fused_add_rms_norm"
