"""The H200 kernels behind group_norm calls: selection, tuning and internals."""

import math

import pytest
import torch

from tests.workload_test_base import check, failing_at, smoke_first
from tileops._ops.norm.group_norm import GroupNormFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    GroupNormFarFromZeroWorkload,
    GroupNormOutlierWorkload,
    GroupNormWorkload,
    normalization_verification,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops_nvidia_h200.norm.group_norm_split import GroupNormSplitKernel

_FAR_ROWS = ["constant", "noisy", "huge"]
# The other kernel of a path (with or without the affine) shares its statistics: it takes
# the rows that reach its own write.
_FAR_WRITE_ROWS = ["constant", "huge"]


def _path(kernel) -> str:
    """The body a built GroupNorm kernel runs."""
    if isinstance(kernel, GroupNormSplitKernel):
        return "split"
    if kernel._warp_row_vector() is not None:
        return "warp"
    if kernel._held_row_vector() is not None:
        return "held"
    return "staged"


def _far_group_case(shape, path, affine, dtype, inputs, mark=pytest.mark.full):
    n, c, spatial, g = shape
    width = c // g * math.prod(spatial)
    tag = f"{path}-{width}-{'affine' if affine else 'no-affine'}-{str(dtype)[6:]}"
    return pytest.param(n, c, spatial, g, path, affine, dtype, inputs, marks=mark, id=tag)


# A padded row staged in shared memory (4003 of 4096 columns), a row the registers hold
# (32768), a wider row the access divides held a block by vectors (6272), and rows cut
# across blocks (60000 columns, and one row of 80001).
_GROUP_NORM_FAR_PATHS = [
    ((2, 1, (4003,), 1), "staged", True),
    ((2, 32, (64, 64), 4), "held", False),
    ((2, 8, (784,), 1), "held", True),
    ((1, 1, (80001,), 1), "split", True),
    ((2, 128, (100, 150), 32), "split", True),
]
_GROUP_NORM_FAR_CASES = smoke_first(
    [
        _far_group_case(
            *case, torch.float32, _FAR_ROWS, pytest.mark.smoke if i < 2 else pytest.mark.full
        )
        for i, case in enumerate(_GROUP_NORM_FAR_PATHS)
    ]
    + [
        _far_group_case(
            *case, torch.bfloat16, ["huge"], pytest.mark.smoke if i < 1 else pytest.mark.full
        )
        for i, case in enumerate(_GROUP_NORM_FAR_PATHS)
    ]
    + [
        _far_group_case(shape, path, not affine, torch.float32, _FAR_WRITE_ROWS)
        for shape, path, affine in _GROUP_NORM_FAR_PATHS
    ]
    + [
        # Constant 1e36 rows whose references a sum of raw values would round off the row: a
        # held row of 12288 (12 reference elements a thread) and 512 split pieces of 4096.
        _far_group_case(shape, path, True, torch.float32, ["huge"])
        for shape, path in [((1, 1, (12288,), 1), "held"), ((1, 1, (2097152,), 1), "split")]
    ],
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("n, c, spatial, g, path, affine, dtype, inputs", _GROUP_NORM_FAR_CASES)
def test_group_norm_normalizes_groups_far_from_zero(
    n, c, spatial, g, path, affine, dtype, inputs
) -> None:
    op = GroupNormFwdOp(num_groups=g)
    for row in inputs:
        workload = GroupNormFarFromZeroWorkload(n, c, spatial, g, dtype, row=row)
        x, weight, bias = workload.gen_inputs()
        with failing_at(row):
            check(workload, op, *((x, weight, bias) if affine else (x,)))
    (built,) = op.iter_kernels()
    assert _path(built) == path


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, c, spatial, g, stride, affine, path",
    [
        # One warp a group of 1024; one block a group of 4096 and of 40000
        pytest.param(2, 32, (32, 32), 32, None, True, "warp", marks=pytest.mark.smoke),
        pytest.param(2, 32, (64, 64), 32, None, False, "held", marks=pytest.mark.smoke),
        # SM89's shared memory budget sends a 40000-element group to the split kernel.
        pytest.param(
            1, 1, (40000,), 1, None, True, "held", marks=(pytest.mark.smoke, pytest.mark.sm90)
        ),
        # One block a group of 1999, by single elements
        pytest.param(2, 2, (1999,), 2, None, True, "held", marks=pytest.mark.full),
        # A padded row staged in shared memory
        pytest.param(
            1,
            1,
            (12001,),
            1,
            None,
            True,
            "staged",
            marks=pytest.mark.full,
            id="1-1-spatial5-1-None-True-staged",
        ),
        # Rows cut into pieces of 4096: the far element leads the row, then every piece
        pytest.param(
            2,
            128,
            (100, 150),
            32,
            None,
            False,
            "split",
            marks=pytest.mark.full,
            id="2-128-spatial6-32-None-False-split",
        ),
        pytest.param(
            2,
            128,
            (100, 150),
            32,
            1024,
            True,
            "split",
            marks=pytest.mark.full,
            id="2-128-spatial7-32-1024-True-split",
        ),
    ],
)
def test_group_norm_normalizes_groups_led_by_an_outlier(
    n, c, spatial, g, stride, affine, path
) -> None:
    workload = GroupNormOutlierWorkload(n, c, spatial, g, torch.float32, stride=stride)
    x, weight, bias = workload.gen_inputs()
    op = GroupNormFwdOp(num_groups=g)
    check(workload, op, *((x, weight, bias) if affine else (x,)))
    (built,) = op.iter_kernels()
    assert _path(built) == path


def _extreme_row(kind: str, width: int, value: float) -> torch.Tensor:
    """A ``(1, 1, width)`` row: zeros led by four ``value`` ("lead"), ``+-value`` alternating
    ("alternate"), ``-value`` but ``value`` in lane 0's 4-element vectors ("lane0"), or
    ``-value`` to ``value`` ("ramp")."""
    if kind == "lead":
        x = torch.zeros(1, 1, width, device=run_device())
        x[..., :4] = value
    elif kind == "alternate":
        x = torch.full((1, 1, width), value, device=run_device())
        x[..., ::2] = -value
    elif kind == "ramp":
        x = torch.linspace(-value, value, width, device=run_device()).view(1, 1, width)
    else:
        x = torch.full((1, 1, width), -value, device=run_device())
        x[..., (torch.arange(width, device=x.device) // 4) % 32 == 0] = value
    return x


# Per width and path, rows of (kind, value, weight, eps).
# "lead": a lane's differences (5e18) or the lanes' about lane 0's mean (4e18) square past
# fp32's range unless scaled. A weight of 5e37 folds into rstd only within range. Values of
# 1.3e-19 and less: squares near fp32's smallest normal, taken again unscaled. "lane0":
# references at, below and above the bound past which a warp keeps its scale (2^55 at 1024,
# 2^54 at 4096). Width 3: one element a thread, whose warp merge still takes the lanes'
# factor. 1e18: a sum of squares past fp32's range.
_TINY_ROWS = [
    ("alternate", 1.3e-19, 1.0, 2.0**-126),
    ("alternate", 1.3e-20, 1.0, 2.0**-132),
    ("alternate", 1.3e-21, 1.0, 2.0**-138),
]
_WEIGHT_ROW = ("alternate", 1.0, 5e37, 1e-5)
_EXTREME_CASES = [
    pytest.param(
        1024,
        "warp",
        [
            ("lead", 5e18, 1.0, 1e-5),
            _WEIGHT_ROW,
            *_TINY_ROWS,
            *[("lane0", 2.0**e, 1.0, 1e-5) for e in (54, 55, 56)],
        ],
        marks=pytest.mark.smoke,
    ),
    pytest.param(3, "held", [("ramp", 1.0, 1.0, 1e-5)], marks=pytest.mark.smoke),
    pytest.param(128, "warp", [("lead", 4e18, 1.0, 1e-5)], marks=pytest.mark.full),
    pytest.param(4003, "staged", [("alternate", 1e18, 1.0, 1e-5)], marks=pytest.mark.full),
    pytest.param(60000, "split", [("alternate", 1e18, 1.0, 1e-5)], marks=pytest.mark.full),
    pytest.param(
        4096,
        "held",
        [_WEIGHT_ROW, *_TINY_ROWS, *[("lane0", 2.0**e, 1.0, 1e-5) for e in (53, 54, 55)]],
        marks=pytest.mark.full,
    ),
]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("width, path, rows", _EXTREME_CASES)
def test_group_norm_matches_float64_on_extreme_rows(width, path, rows) -> None:
    for kind, value, scale, eps in rows:
        x = _extreme_row(kind, width, value)
        weight = torch.full((1,), scale, device=x.device)
        bias = torch.zeros(1, device=x.device)
        op = GroupNormFwdOp(num_groups=1, eps=eps)
        y = op(x, weight, bias)
        (built,) = op.iter_kernels()
        assert _path(built) == path
        expected = torch.nn.functional.group_norm(
            x.double(), 1, weight.double(), bias.double(), eps=eps
        )
        with failing_at((kind, value, scale, eps)):
            compare_outputs(
                y, expected.float(), normalization_verification("GroupNormFwdOp", x.dtype)
            )


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, c, spatial, g, path, max_threads",
    [
        pytest.param(1, 256, (64, 64), 32, "held", 256, marks=pytest.mark.smoke, id="held-32768"),
        pytest.param(
            1, 512, (64, 64), 32, "split", None, marks=pytest.mark.smoke, id="split-65536"
        ),
        pytest.param(1, 480, (64, 64), 32, "held", 256, marks=pytest.mark.full, id="held-61440"),
    ],
)
def test_group_norm_wide_register_budget_dispatch(
    n: int, c: int, spatial: tuple, g: int, path: str, max_threads: int | None
) -> None:
    """Wide rows stay within 256 threads up to 61,440 elements and split at 65,536."""
    workload = GroupNormWorkload(n, c, spatial, g, torch.bfloat16)
    x, weight, bias = workload.gen_inputs()
    op = GroupNormFwdOp(num_groups=g)
    check(workload, op, x, weight, bias)
    (built,) = op.iter_kernels()
    assert _path(built) == path
    if max_threads is not None:
        assert built.config["threads"] <= max_threads
