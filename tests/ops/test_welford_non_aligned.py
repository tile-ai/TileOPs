"""VarFwdOp, StdFwdOp and VarMeanFwdOp over a reduced extent off the 256-element alignment:
the zero padding must not reach the Welford statistics."""

import pytest
import torch

from tests.workload_test_base import check
from tileops._ops.reduction.reduce import StdFwdOp, VarFwdOp, VarMeanFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.reduction import (
    WelfordNonAlignedCase,
    reduction_reference,
    reduction_verification,
)

_OPS = {"var": VarFwdOp, "std": StdFwdOp, "var_mean": VarMeanFwdOp}


def _row_cases() -> list:
    """One above the alignment at bf16 for each op and at fp16, and a row shorter than the
    padding. ``test_reduce.py`` reduces every variance op over a 255-wide fp16 row."""
    smoke, full = pytest.mark.smoke, pytest.mark.full
    return [
        pytest.param("var", 32, 257, torch.float16, marks=smoke, id="var-32-257-dtype0"),
        pytest.param("var", 32, 257, torch.bfloat16, marks=smoke, id="var-32-257-dtype1"),
        pytest.param("std", 32, 257, torch.bfloat16, marks=smoke, id="std-32-257-dtype3"),
        pytest.param("var_mean", 32, 257, torch.bfloat16, marks=smoke, id="var_mean-32-257-dtype5"),
        pytest.param("var", 32, 7, torch.float16, marks=full, id="var-32-7-dtype6"),
    ]


@pytest.mark.parametrize("op_kind, m, n, dtype", _row_cases())
def test_welford_non_aligned_rows(op_kind: str, m: int, n: int, dtype: torch.dtype) -> None:
    workload = WelfordNonAlignedCase((m, n), dtype, op_kind, correction=1)
    check(workload, _OPS[op_kind](dim=-1), *workload.gen_inputs())


def _nd_cases() -> list:
    """Two reduced axes flattening to 255 and 63."""
    smoke = pytest.mark.smoke
    return [
        pytest.param(
            "var",
            (2, 5, 51),
            [1, 2],
            False,
            torch.float16,
            marks=smoke,
            id="var-shape0-dim0-False-dtype0",
        ),
        pytest.param(
            "var",
            (4, 7, 9),
            [1, 2],
            False,
            torch.bfloat16,
            marks=smoke,
            id="var-shape4-dim4-False-dtype4",
        ),
    ]


@pytest.mark.parametrize("op_kind, shape, dim, keepdim, dtype", _nd_cases())
def test_welford_non_aligned_axes(
    op_kind: str, shape: tuple, dim, keepdim: bool, dtype: torch.dtype
) -> None:
    x = torch.randn(*shape, dtype=dtype, device=run_device())
    out = _OPS[op_kind](dim=dim, keepdim=keepdim)(x)
    ref = reduction_reference(
        _OPS[op_kind].__name__, x, dict(dim=dim, keepdim=keepdim, correction=1)
    )
    pairs = zip(out, ref, strict=True) if isinstance(ref, tuple) else [(out, ref)]
    for got, want in pairs:
        assert got.shape == want.shape, f"shape {got.shape} vs ref {want.shape}"
        compare_outputs(got, want, reduction_verification(want.dtype))
