"""The H200 kernels behind grouped_gemm calls: selection, tuning and internals."""

import pytest
import torch
from gemm_template_helpers import (
    assert_swept,
    count_tuning_readings,
    record_specs,
    skip_off_a_132_sm_h200,
)

from tests.tuning_stubs import FAIL_ON_SKIPPED_CANDIDATE
from tests.workload_test_base import check
from tileops.gemm import GroupedGEMMFwdOp
from tileops.validation.workloads.gemm import GroupedGEMMWorkload

_K_GROUPS = [100, 0, 300, 64, 7, 1]


def _k_grouped(sizes, m, n, tune=False, trans_a=True, trans_b=False):
    """Run *sizes* groups, TN by default; returns the kernel reached."""
    workload = GroupedGEMMWorkload(
        sum(sizes), len(sizes), m, n, torch.bfloat16, trans_a, trans_b, sizes
    )
    op = GroupedGEMMFwdOp(trans_a=trans_a, trans_b=trans_b)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    return kernel


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, m, n, expected",
    [
        pytest.param(
            _K_GROUPS,
            200,
            136,
            {"block_m": 64, "num_math_warpgroups": 1},
            marks=pytest.mark.smoke,
            id="one-wg",
        ),
        pytest.param(
            [1000, 0, 2000, 640, 70, 386],
            512,
            136,
            {"block_m": 128, "num_math_warpgroups": 2, "epilogue_stage_n": 0},
            marks=pytest.mark.full,
            id="two-wgs",
        ),
        pytest.param(
            _K_GROUPS,
            200,
            1024,
            {"block_m": 128, "epilogue_stage_n": 64, "epilogue_buffers": 2},
            marks=pytest.mark.full,
            id="two-buffer-epilogue",
        ),
    ],
)
def test_k_grouped_gemm_on_each_tile(monkeypatch, sizes, m, n, expected):
    """Groups along K of MN-major operands (TN), on each tile the H200 selector routes these
    inputs to: each group's K tail is masked in shared memory, a group with no tokens stores
    zeros, and ragged M and N edges are clipped by the TMA store."""
    skip_off_a_132_sm_h200()
    specs = record_specs(monkeypatch)
    _k_grouped(sizes, m, n)
    (spec,) = specs
    for field, value in expected.items():
        assert getattr(spec, field) == value, (field, spec)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "trans_a, trans_b, tune",
    [
        pytest.param(True, False, False, marks=pytest.mark.smoke, id="tn-untuned"),
        # The groups split K.
        pytest.param(True, False, True, marks=pytest.mark.full, id="tn-tuned"),
        # The groups split the rows of a.
        pytest.param(False, True, True, marks=pytest.mark.nightly, id="nt-tuned"),
        # A per-group operand stored untransposed (NN), and the groups splitting K of an
        # untransposed b (TT).
        pytest.param(False, False, True, marks=pytest.mark.nightly, id="nn-tuned"),
        pytest.param(True, True, True, marks=pytest.mark.nightly, id="tt-tuned"),
    ],
)
@FAIL_ON_SKIPPED_CANDIDATE
def test_grouped_gemm_tuned(monkeypatch, trans_a, trans_b, tune):
    """Untuned, the persistent grouped GEMM times no candidate; in tuned mode it times every
    legal tile of a K-grouped or an M-grouped call and publishes one, whose output still meets
    the reference."""
    readings = count_tuning_readings(monkeypatch)
    kernel = _k_grouped(_K_GROUPS, 200, 1024, tune=tune, trans_a=trans_a, trans_b=trans_b)
    assert_swept(kernel, readings, tune)
