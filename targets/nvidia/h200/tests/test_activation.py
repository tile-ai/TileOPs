"""The H200 kernels behind activation calls: selection, tuning and internals."""

import pytest
import torch
from elementwise_helpers import (
    COUNT_CASES,
    assert_count_programs,
    elementwise_launch_bounds,
    full_occupancy_bounds,
)

from tests.ops.activation_helpers import randn
from tests.workload_test_base import check
from tileops._ops.elementwise import (
    GELUFwdOp,
    ReLUFwdOp,
    SigmoidFwdOp,
    TanhFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import (
    ReLUWorkload,
    UnaryActivationCase,
)
from tileops_nvidia_h200.elementwise._base import UnaryKernel


def _launch_size(launch: str, dtype: torch.dtype) -> int:
    """Input sizes covering launch-policy boundaries on the test device."""
    props = torch.cuda.get_device_properties(run_device())
    resident = props.multi_processor_count * props.max_threads_per_multi_processor
    run = 256 * 64 // dtype.itemsize
    wave = 20 * resident // run * run
    if launch in ("wave", "ragged") and not UnaryKernel.fits_l2_budget(
        wave, 2 * dtype.itemsize, props.L2_cache_size
    ):
        pytest.skip("twenty elements per resident thread exceed three quarters of this L2")
    return {
        "tiny": 2048,
        "few-blocks": 4096,
        "wave": wave,
        "ragged": wave + 3,
        "past-l2": props.L2_cache_size // (2 * dtype.itemsize) + 4096,
    }[launch]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "launch,dtype",
    [
        pytest.param("tiny", torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param("ragged", torch.float32, marks=pytest.mark.smoke),
        pytest.param("few-blocks", torch.bfloat16, marks=pytest.mark.full),
        pytest.param("wave", torch.bfloat16, marks=pytest.mark.full),
        pytest.param("wave", torch.float32, marks=pytest.mark.full),
        pytest.param("past-l2", torch.float32, marks=pytest.mark.full),
    ],
)
def test_relu_launch_sizes(launch: str, dtype: torch.dtype) -> None:
    """ReLU remains correct across block-size, alignment and cache-size boundaries."""
    workload = ReLUWorkload(_launch_size(launch, dtype), dtype)
    check(workload, ReLUFwdOp(), *workload.gen_inputs())


def _launch_bounds(op, dtype: torch.dtype) -> tuple[int, list[tuple[str, str]]]:
    """*op* run on 1M elements of *dtype*, and its program's threads and launch bounds."""
    op(randn(1_048_576, dtype))
    return elementwise_launch_bounds(op)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_keeps_an_sm_of_threads_resident(approximate: str) -> None:
    """Both GELU forms ask for an SM's full thread count at 32 registers a thread."""
    threads, bounds = _launch_bounds(GELUFwdOp(approximate=approximate), torch.float16)
    assert bounds == full_occupancy_bounds(threads)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_tanh_keeps_an_sm_of_threads_resident_for_16bit_inputs(dtype: torch.dtype) -> None:
    """A 16-bit input asks for as many blocks an SM as the register file holds threads at 32
    registers each."""
    threads, bounds = _launch_bounds(TanhFwdOp(), dtype)
    assert bounds == full_occupancy_bounds(threads)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_float32_tanh_leaves_the_register_budget_to_nvcc() -> None:
    """A float32 input asks for one resident block, nvcc's default budget."""
    threads, bounds = _launch_bounds(TanhFwdOp(), torch.float32)
    assert bounds == [(str(threads), "1")]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("width, token_counts, programs, last_two", COUNT_CASES)
def test_sigmoid_counts_share_one_program(
    width: int, token_counts: tuple, programs: int, last_two: list
) -> None:
    """Calls of one kernel at different element counts launch one program an offset type and
    ``whole``."""
    op = SigmoidFwdOp()
    for tokens in token_counts:
        workload = UnaryActivationCase(tokens * width, torch.bfloat16, "SigmoidFwdOp", gen_fn=randn)
        check(workload, op, *workload.gen_inputs())
    assert_count_programs(op, width, token_counts, programs, last_two)
