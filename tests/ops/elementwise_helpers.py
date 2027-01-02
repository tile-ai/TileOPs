"""The ``__launch_bounds__`` and program-count checks shared by the elementwise op tests."""

import re

import pytest
import torch

from tileops.validation.workloads.device import run_device


def elementwise_launch_bounds(op) -> tuple[int, list[tuple[str, str]]]:
    """The threads of the one program *op* has built and its ``__launch_bounds__`` pairs."""
    (kernel,) = op._entries_built("elementwise").values()
    (program,) = kernel._generation.programs.values()
    bounds = re.findall(r"__launch_bounds__\((\d+), (\d+)\)", program.get_kernel_source())
    return int(bounds[0][0]), bounds


def full_occupancy_bounds(threads: int) -> list[tuple[str, str]]:
    """The ``__launch_bounds__`` of *threads*-thread blocks enough to fill an SM's register file
    at 32 registers a thread."""
    resident = torch.cuda.get_device_properties(run_device()).regs_per_multiprocessor // 32
    return [(str(threads), str(resident // threads))]


# Element counts of one kernel, ``tokens * width``, the programs they build, and the offset
# type and ``whole`` of the last two counts.
COUNT_CASES = [
    pytest.param(
        6144, (100, 129, 300), 1, [("int32", True)] * 2, marks=pytest.mark.smoke, id="int32"
    ),
    # 833 rows of 5120 leave a partial last block, which the guarded program takes.
    pytest.param(
        5120,
        (200, 833),
        2,
        [("int32", True), ("int32", False)],
        marks=pytest.mark.full,
        id="whole-then-partial",
    ),
    # One token past 2**31 elements: offsets past int32 in the int64 program.
    pytest.param(
        6144,
        (100, 2**31 // 6144 + 1),
        2,
        [("int32", True), ("int64", True)],
        marks=[pytest.mark.full, pytest.mark.large_memory],
        id="past-int32",
    ),
]


def assert_count_programs(op, width: int, token_counts: tuple, programs: int, last_two: list):
    """*op*'s one kernel holds *programs* programs, and the last two counts take the offset
    type and ``whole`` of *last_two*."""
    (kernel,) = op.iter_kernels()
    assert len(kernel._generation.programs) == programs
    facts = [kernel.m_facts(kernel.config, t * width) for t in token_counts[-2:]]
    assert [(f[0], f[-1]) for f in facts] == last_two
