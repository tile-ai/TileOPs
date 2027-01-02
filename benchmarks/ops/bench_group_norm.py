"""Benchmarks for GroupNormFwdOp, affine and not, against flag_gems and torch."""

import math

import pytest

from benchmarks.baselines import (
    FLAGGEMS_TAG,
    TORCH_COMPILE_TAG,
    compiled_reference,
    flaggems_group_norm,
)
from tileops.norm import GroupNormFwdOp
from tileops.validation import api as bench

_CASES = bench.cases(GroupNormFwdOp)


def _affine(case: bench.Case) -> bool:
    return "weight" in case.params


def _bench(case: bench.Case) -> None:
    x, weight, bias = case.inputs
    op = GroupNormFwdOp(**case.arguments)
    groups, eps = (case.params["num_groups"], case.params["eps"])
    baseline_fn = case.torch
    n, c, *spatial = x.shape
    # flag_gems loads next_power_of_2(C // groups) channels a group and masks them by C.
    group_size = c // groups
    flaggems = bench.Implementation(
        run=flaggems_group_norm(n, c, math.prod(spatial), groups, eps),
        noncomparable_reason=(
            "flag_gems group_norm masks by C, not the group's end, so it is wrong when "
            "C // num_groups is not a power of two"
            if group_size & (group_size - 1)
            else None
        ),
    )
    implementations = {
        FLAGGEMS_TAG: flaggems,
        "torch": baseline_fn,
        TORCH_COMPILE_TAG: compiled_reference(baseline_fn),
    }
    bench.Runner(op, case).compare(implementations)


@pytest.mark.parametrize("case", [c for c in _CASES if _affine(c)])
def test_group_norm_bench(case) -> None:
    _bench(case)


@pytest.mark.parametrize("case", [c for c in _CASES if not _affine(c)])
def test_group_norm_no_affine_bench(case) -> None:
    _bench(case)
