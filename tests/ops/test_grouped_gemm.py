import pytest
import torch

from tests.ops.gemm_template_helpers import (
    FAIL_ON_SKIPPED_CANDIDATE,
    assert_swept,
    count_tuning_readings,
    record_specs,
    skip_off_a_132_sm_h200,
)
from tests.workload_test_base import FixtureBase, check
from tileops._ops.gemm.grouped_gemm import GroupedGEMMFwdOp
from tileops.validation.workloads.gemm import GroupedGEMMWorkload


class GroupedGEMMFixture(FixtureBase):
    PARAMS = [
        (
            "batch_sum, batch_count, N, K, dtype, trans_a, trans_b",
            [
                pytest.param(
                    16384,
                    4,
                    4864,
                    4096,
                    torch.float16,
                    False,
                    True,
                    marks=pytest.mark.smoke,
                ),
                pytest.param(
                    4099,
                    6,
                    4000,
                    4096,
                    torch.float16,
                    False,
                    True,
                    marks=pytest.mark.full,
                    id="uneven-unaligned",
                ),
                pytest.param(
                    4099,
                    6,
                    4000,
                    4096,
                    torch.float16,
                    False,
                    False,
                    marks=pytest.mark.full,
                    id="nn-uneven-unaligned",
                ),
                # K-grouped with more output tiles than SMs: each CTA runs a second wave.
                pytest.param(
                    16384,
                    4,
                    4864,
                    4096,
                    torch.float16,
                    True,
                    False,
                    marks=pytest.mark.full,
                ),
            ],
        ),
    ]


@GroupedGEMMFixture
def test_grouped_gemm(
    batch_sum: int,
    batch_count: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    trans_a: bool,
    trans_b: bool,
) -> None:
    workload = GroupedGEMMWorkload(batch_sum, batch_count, N, K, dtype, trans_a, trans_b)
    check(workload, GroupedGEMMFwdOp(trans_a=trans_a, trans_b=trans_b), *workload.gen_inputs())


@pytest.mark.parametrize(
    "dtype, trans_b",
    [
        pytest.param(torch.float16, True, marks=pytest.mark.smoke, id="fp16-tt"),
        pytest.param(torch.bfloat16, True, marks=pytest.mark.smoke, id="bf16-tt"),
        pytest.param(torch.float16, False, marks=pytest.mark.full, id="fp16-tn"),
    ],
)
def test_k_grouped_gemm_with_ragged_groups(dtype: torch.dtype, trans_b: bool) -> None:
    """Groups split K: ragged group lengths, an empty group and output edges off the tile grid.

    A group whose length is not a multiple of 8 starts mid-vector, and the empty group's
    output block is zero.
    """
    sizes = [100, 0, 300, 64, 7, 1]
    workload = GroupedGEMMWorkload(sum(sizes), len(sizes), 200, 136, dtype, True, trans_b, sizes)
    op = GroupedGEMMFwdOp(trans_a=True, trans_b=trans_b)
    check(workload, op, *workload.gen_inputs())


_EMPTY_ENDS = [0, 100, 0, 300, 128, 7, 64, 0]
_SKEWED = [360, 34, 103, 889, 352, 155, 1993, 31, 363, 749, 160, 899, 142, 558, 0, 55]
_ONE_ROW_TILE = [40, 0, 64, 17, 60, 64, 3, 50]


@pytest.mark.parametrize(
    "sizes, n, k, trans_b",
    [
        # Empty first and last groups end where the next group starts and at the last row.
        pytest.param(_EMPTY_ENDS, 256, 512, True, marks=pytest.mark.smoke, id="empty-ends-nt"),
        pytest.param(_EMPTY_ENDS, 256, 512, False, marks=pytest.mark.full, id="empty-ends-nn"),
        # Enough groups that their row ends leave the 192-wide ping-pong tile a deeper ring
        # only when it stages its output by 64-column box; it needs a K-major B, so NT only.
        pytest.param(
            [193] * 1280, 192, 64, True, marks=pytest.mark.full, id="many-groups-box-staged-nt"
        ),
        # The short-group tile over a K tail of 64 and an output tail of 40 columns.
        pytest.param(
            _ONE_ROW_TILE, 1000, 1088, True, marks=pytest.mark.full, id="one-row-tile-tails-nt"
        ),
        pytest.param(
            _ONE_ROW_TILE, 1000, 1088, False, marks=pytest.mark.full, id="one-row-tile-tails-nn"
        ),
    ],
)
def test_m_grouped_gemm_group_starts(sizes: list, n: int, k: int, trans_b: bool) -> None:
    """Groups split the rows of ``a``: the kernel reads ``batch_offsets`` as group starts."""
    workload = GroupedGEMMWorkload(
        sum(sizes), len(sizes), n, k, torch.bfloat16, False, trans_b, sizes
    )
    op = GroupedGEMMFwdOp(trans_a=False, trans_b=trans_b)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "n, dtype",
    [
        pytest.param(1040, torch.float16, marks=pytest.mark.smoke, id="narrow-fp16"),
        pytest.param(1040, torch.bfloat16, marks=pytest.mark.smoke, id="narrow-bf16"),
        pytest.param(2024, torch.float16, marks=pytest.mark.full, id="box-staged-fp16"),
    ],
)
def test_m_grouped_gemm_skewed_pingpong_tails(n: int, dtype: torch.dtype) -> None:
    """Skewed groups past the ping-pong band, which takes a K-major B, with an output tail.

    N = 1040 runs the 192-wide tile, its last column tile 80 columns. N = 2024 runs the
    256-wide tile staged by 64-column box; its last box holds 40 columns, which each group's
    ragged last tile stores in 16-byte vectors.
    """
    workload = GroupedGEMMWorkload(sum(_SKEWED), len(_SKEWED), n, 768, dtype, False, True, _SKEWED)
    op = GroupedGEMMFwdOp(trans_a=False, trans_b=True)
    check(workload, op, *workload.gen_inputs())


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
