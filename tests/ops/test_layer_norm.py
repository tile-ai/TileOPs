"""Tests for LayerNorm and fused-add LayerNorm."""

import pytest
import torch
import torch.nn.functional as F

from tests.workload_test_base import FixtureBase, check, misaligned
from tileops._ops.norm.fused_add_layer_norm import FusedAddLayerNormFwdOp
from tileops._ops.norm.layer_norm import LayerNormFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    FusedAddLayerNormWorkload,
    LayerNormWorkload,
    layer_norm_verification,
    normalization_verification,
)
from tileops.validation.workloads.numerics import compare_outputs


class LayerNormFixture(FixtureBase):
    PARAMS = [
        (
            "m, n, dtype, tune",
            [
                # Each dtype on the held kernel, its CTAs queued.
                pytest.param(1024, 4096, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(1024, 4096, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(1024, 4096, torch.bfloat16, False, marks=pytest.mark.smoke),
                # A DiT row: narrow, unaligned, one warp per row; a tail CTA holds one row
                pytest.param(1025, 1152, torch.bfloat16, False, marks=pytest.mark.full),
                # Rows queued past a thread's registers: the fragment kernel
                pytest.param(1024, 8192, torch.float32, False, marks=pytest.mark.full),
                # A held share the block's accesses do not divide: the last access skipped
                pytest.param(
                    1024,
                    3000,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="1024-3000-dtype8-False",
                ),
                # A wider share: the 2-byte and 4-byte accesses divide it differently
                pytest.param(
                    2048,
                    5120,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="2048-5120-dtype10-False",
                ),
                pytest.param(
                    2048,
                    5120,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="2048-5120-dtype11-False",
                ),
                # fp32, one warp per row: 250 vectors, so six lanes hold one fewer
                pytest.param(
                    1025,
                    1000,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="1025-1000-dtype13-False",
                ),
                # Tuned over 128 and 256 threads: 256 leaves each thread an odd 95 elements
                # of a row walked from shared memory by a 512-row grid.
                pytest.param(
                    512,
                    24320,
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="512-24320-dtype14-True",
                ),
            ],
        ),
    ]


@LayerNormFixture
def test_layer_norm_op(m: int, n: int, dtype: torch.dtype, tune: bool) -> None:
    workload = LayerNormWorkload(m, n, dtype)
    op = LayerNormFwdOp(normalized_shape=(n,))
    if tune:
        op.request_tune()
        # The first call tunes and returns the untuned result; the check reads the tuned one.
        op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "view, dtype", [("strided", torch.float32), ("3d", torch.bfloat16)], ids=["strided", "3d"]
)
def test_layer_norm_views(view: str, dtype: torch.dtype) -> None:
    """A strided view and leading axes folded into rows."""
    n = 4096
    if view == "strided":
        x = torch.randn(1024, 2 * n, dtype=dtype, device=run_device())[:, :n]
    else:
        x = torch.randn(2, 512, n, dtype=dtype, device=run_device())
    weight = torch.randn(n, dtype=dtype, device=run_device())
    bias = torch.randn(n, dtype=dtype, device=run_device())
    expected = F.layer_norm(x.float(), (n,), weight.float(), bias.float(), eps=1e-5)
    y = LayerNormFwdOp(normalized_shape=(n,))(x, weight, bias)
    compare_outputs(y, expected.to(dtype), layer_norm_verification(dtype))


@pytest.mark.smoke
def test_layer_norm_serves_changing_row_counts() -> None:
    """The row count is a fact of the call: one op serves any."""
    n = 4096
    dtype = torch.float16

    op = LayerNormFwdOp(normalized_shape=(n,))
    weight = torch.randn(n, dtype=dtype, device=run_device())
    bias = torch.randn(n, dtype=dtype, device=run_device())

    x1 = torch.randn(512, n, dtype=dtype, device=run_device())
    y1 = op(x1, weight, bias)
    assert y1.shape == x1.shape

    x2 = torch.randn(1024, n, dtype=dtype, device=run_device())
    y2 = op(x2, weight, bias)
    assert y2.shape == x2.shape

    y_ref = F.layer_norm(
        x2.float(),
        (n,),
        weight=weight.float(),
        bias=bias.float(),
        eps=1e-5,
    ).to(dtype)
    compare_outputs(y2, y_ref, layer_norm_verification(dtype))


# One warp a row, and the held kernel: each builds a program per affine pair.
@pytest.mark.parametrize(
    "give, n",
    [
        pytest.param(give, n, marks=mark, id=f"{give}-{n}")
        for n, mark in ((1152, pytest.mark.smoke), (256, pytest.mark.full))
        for give in ("weight", "bias", "neither")
    ],
)
def test_either_affine_tensor_alone_matches_torch(give: str, n: int) -> None:
    dtype = torch.float16
    x = torch.randn(8, n, dtype=dtype, device=run_device())
    kwargs = {} if give == "neither" else {give: torch.randn(n, dtype=dtype, device=run_device())}
    got = LayerNormFwdOp(normalized_shape=(n,))(x, **kwargs)
    expected = F.layer_norm(x.float(), (n,), **{k: v.float() for k, v in kwargs.items()})
    compare_outputs(got, expected.to(dtype), normalization_verification("LayerNormFwdOp", x.dtype))


@pytest.mark.smoke
def test_layer_norm_accepts_normalized_shape() -> None:
    op = LayerNormFwdOp(normalized_shape=[4096])
    assert tuple(op.normalized_shape) == (4096,)


@pytest.mark.smoke
def test_layer_norm_accepts_tuple_normalized_shape_runtime() -> None:
    """Multi-axis ``normalized_shape`` is the manifest contract; weight/bias
    must match ``tuple(normalized_shape)``."""
    op = LayerNormFwdOp(normalized_shape=(2, 3))
    assert tuple(op.normalized_shape) == (2, 3)
    x = torch.randn(4, 2, 3, dtype=torch.float16, device=run_device())
    w = torch.randn(2, 3, dtype=torch.float16, device=run_device())
    b = torch.randn(2, 3, dtype=torch.float16, device=run_device())
    y = op(x, w, b)
    assert y.shape == x.shape


@pytest.mark.smoke
@pytest.mark.parametrize(
    "n", [pytest.param(4096, id="aligned-row"), pytest.param(1000, id="warp-row")]
)
def test_layer_norm_reads_inputs_off_the_vector_boundary(n: int) -> None:
    """A contiguous input, weight and bias may start anywhere in their storage."""
    dtype = torch.bfloat16
    x = misaligned(torch.randn(2, n, dtype=dtype, device=run_device()))
    weight = misaligned(torch.randn(n, dtype=dtype, device=x.device))
    bias = misaligned(torch.randn(n, dtype=dtype, device=x.device))
    compare_outputs(
        LayerNormFwdOp(normalized_shape=(n,))(x, weight, bias),
        F.layer_norm(x.float(), (n,), weight.float(), bias.float()).to(dtype),
        normalization_verification("LayerNormFwdOp", dtype),
    )


class FusedAddLayerNormFixture(FixtureBase):
    PARAMS = [
        (
            "m, n, dtype, tune",
            [
                # One CTA a row, 16-byte accesses -- each dtype
                pytest.param(1024, 4096, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(1024, 4096, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(1024, 4096, torch.bfloat16, False, marks=pytest.mark.smoke),
                # A share the block's accesses do not divide: the last access skipped
                pytest.param(
                    1024,
                    3000,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="1024-3000-dtype5-False",
                ),
                # The fragment kernel at a padded width, and accesses narrower than 16 bytes
                pytest.param(
                    264,
                    6531,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="264-6531-dtype7-False",
                ),
                # Tuned mode
                pytest.param(
                    1024,
                    3072,
                    torch.bfloat16,
                    True,
                    marks=pytest.mark.full,
                    id="1024-3072-dtype8-True",
                ),
                # Tune the masked fragment past the two-buffer shared-memory budget.
                pytest.param(
                    264,
                    6531,
                    torch.float32,
                    True,
                    marks=pytest.mark.nightly,
                    id="fragment-tail-tuned",
                ),
            ],
        ),
    ]


@FusedAddLayerNormFixture
def test_fused_add_layer_norm_op(m: int, n: int, dtype: torch.dtype, tune: bool) -> None:
    workload = FusedAddLayerNormWorkload(m, n, dtype)
    op = FusedAddLayerNormFwdOp()
    if tune:
        op.request_tune()
        # The first call tunes and returns the untuned result; the check reads the tuned one.
        op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "view, dtype", [("strided", torch.float32), ("3d", torch.bfloat16)], ids=["strided", "3d"]
)
def test_fused_add_layer_norm_views(view: str, dtype: torch.dtype) -> None:
    """A strided input and residual, and leading axes folded into rows."""
    n = 4096
    if view == "strided":
        shape = (1024, 2 * n)
        x = torch.randn(*shape, dtype=dtype, device=run_device())[:, :n]
        residual = torch.randn(*shape, dtype=dtype, device=run_device())[:, :n]
    else:
        x = torch.randn(2, 512, n, dtype=dtype, device=run_device())
        residual = torch.randn(2, 512, n, dtype=dtype, device=run_device())
    weight = torch.randn(n, dtype=dtype, device=run_device())
    bias = torch.randn(n, dtype=dtype, device=run_device())
    workload = FusedAddLayerNormWorkload(x.numel() // n, n, dtype)
    y_ref, add_ref = workload.ref_program(x.contiguous(), residual.contiguous(), weight, bias)
    y, residual_out = FusedAddLayerNormFwdOp()(x, residual, weight, bias)
    verification = normalization_verification("FusedAddLayerNormFwdOp", dtype)
    compare_outputs(y, y_ref, verification)
    compare_outputs(residual_out, add_ref, verification)


@pytest.mark.smoke
def test_fused_add_layer_norm_reads_inputs_off_the_vector_boundary() -> None:
    """A contiguous input, residual, weight and bias may start anywhere in their storage."""
    workload = FusedAddLayerNormWorkload(4, 1024, torch.float16)
    check(workload, FusedAddLayerNormFwdOp(), *(misaligned(t) for t in workload.gen_inputs()))
