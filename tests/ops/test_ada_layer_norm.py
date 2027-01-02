"""Tests for AdaLayerNorm and AdaLayerNormZero."""

import pytest
import torch

from tests.workload_test_base import FixtureBase, check, misaligned
from tileops._ops.norm.ada_layer_norm import AdaLayerNormFwdOp
from tileops._ops.norm.ada_layer_norm_zero import AdaLayerNormZeroFwdOp
from tileops.validation.workloads.norm import (
    AdaLayerNormWorkload,
    AdaLayerNormZeroWorkload,
)

_CASES = [
    # Each dtype on the held kernel, its CTAs queued.
    pytest.param(1024, 4096, torch.float32, marks=pytest.mark.smoke),
    pytest.param(1024, 4096, torch.float16, marks=pytest.mark.smoke),
    pytest.param(1024, 4096, torch.bfloat16, marks=pytest.mark.smoke),
    # A held share the block's accesses do not divide: the last access skipped
    pytest.param(1024, 3000, torch.float32, marks=pytest.mark.full, id="1024-3000-dtype5"),
    pytest.param(1024, 3000, torch.bfloat16, marks=pytest.mark.full, id="1024-3000-dtype6"),
]


class AdaLayerNormFixture(FixtureBase):
    PARAMS = [
        (
            "m, n, dtype",
            [
                *_CASES,
                # An odd row: one-element accesses
                pytest.param(
                    4, 511, torch.float16, marks=pytest.mark.full, id="4-511-fp16-odd-row"
                ),
            ],
        ),
    ]


@AdaLayerNormFixture
def test_ada_layer_norm_op(m: int, n: int, dtype: torch.dtype) -> None:
    workload = AdaLayerNormWorkload(m, n, dtype)
    op = AdaLayerNormFwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("zero", [False, True], ids=["ada", "ada-zero"])
@pytest.mark.parametrize(
    "dtype",
    [pytest.param(torch.float16, id="dtype0"), pytest.param(torch.float32, id="dtype2")],
)
def test_ada_layer_norm_kernel_handles_natural_unaligned_shape(
    dtype: torch.dtype, zero: bool
) -> None:
    m, n = 16, 1152
    workload = (AdaLayerNormZeroWorkload if zero else AdaLayerNormWorkload)(m, n, dtype)
    op = (AdaLayerNormZeroFwdOp if zero else AdaLayerNormFwdOp)(eps=workload.eps)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("zero", [False, True], ids=["ada", "ada-zero"])
def test_ada_layer_norm_3d(zero: bool) -> None:
    """Leading axes fold into rows, the modulation tensors' with them."""
    batch, seq, hidden, dtype = 2, 512, 4096, torch.bfloat16
    workload = (AdaLayerNormZeroWorkload if zero else AdaLayerNormWorkload)(
        batch * seq, hidden, dtype
    )
    inputs = (t.view(batch, seq, hidden) for t in workload.gen_inputs())
    check(workload, AdaLayerNormZeroFwdOp() if zero else AdaLayerNormFwdOp(), *inputs)


class AdaLayerNormZeroFixture(FixtureBase):
    PARAMS = [("m, n, dtype", _CASES)]


@AdaLayerNormZeroFixture
def test_ada_layer_norm_zero_op(m: int, n: int, dtype: torch.dtype) -> None:
    workload = AdaLayerNormZeroWorkload(m, n, dtype)
    op = AdaLayerNormZeroFwdOp()
    check(workload, op, *workload.gen_inputs())


_TUNE = [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)]


@pytest.mark.parametrize("tune", _TUNE)
def test_ada_layer_norm_under_tuning(tune: bool) -> None:
    workload = AdaLayerNormWorkload(17, 514, torch.float16)
    op = AdaLayerNormFwdOp(eps=workload.eps)
    if tune:
        op.request_tune()
        # The first call tunes and returns the untuned result; the check reads the tuned one.
        op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize("tune", _TUNE)
def test_ada_layer_norm_zero_under_tuning(tune: bool) -> None:
    workload = AdaLayerNormZeroWorkload(17, 514, torch.float16)
    op = AdaLayerNormZeroFwdOp(eps=workload.eps)
    if tune:
        op.request_tune()
        # The first call tunes and returns the untuned result; the check reads the tuned one.
        op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("zero", [False, True], ids=["ada", "ada-zero"])
def test_ada_layer_norm_reads_inputs_off_the_vector_boundary(zero: bool) -> None:
    """A contiguous input and modulation tensors may start anywhere in their storage."""
    workload = (AdaLayerNormZeroWorkload if zero else AdaLayerNormWorkload)(4, 1024, torch.float16)
    op = AdaLayerNormZeroFwdOp() if zero else AdaLayerNormFwdOp()
    check(workload, op, *(misaligned(t) for t in workload.gen_inputs()))
