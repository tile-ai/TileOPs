import inspect

import pytest
import torch

from tests.workload_test_base import FixtureBase, check, misaligned
from tileops._ops._signature_codegen import CheckError
from tileops._ops.norm.group_norm import GroupNormFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    GroupNormWorkload,
)


class GroupNormFixture(FixtureBase):
    PARAMS = [
        (
            "n, c, spatial, g, dtype",
            [
                pytest.param(2, 32, (8, 8), 8, torch.float32, marks=pytest.mark.smoke),
                pytest.param(2, 32, (8, 8), 8, torch.float16, marks=pytest.mark.smoke),
                pytest.param(2, 32, (8, 8), 8, torch.bfloat16, marks=pytest.mark.smoke),
                # Wide groups: Stable Diffusion's 64 x 64 latent (40960 a group, held in
                # registers), an SDXL latent no block holds, and a padded fp32 row staged
                # in shared memory (cut across blocks on SM89).
                pytest.param(2, 320, (64, 64), 32, torch.float16, marks=pytest.mark.full),
                pytest.param(2, 320, (152, 104), 32, torch.float16, marks=pytest.mark.full),
                pytest.param(
                    2,
                    128,
                    (50, 125),
                    32,
                    torch.float32,
                    marks=pytest.mark.full,
                    id="2-128-spatial6-32-dtype6",
                ),
                # A padded fp32 row past SM90 shared memory, cut across blocks.
                pytest.param(
                    2,
                    128,
                    (100, 150),
                    32,
                    torch.float32,
                    marks=pytest.mark.full,
                    id="2-128-spatial7-32-dtype7",
                ),
                # One warp a row: one channel a group
                pytest.param(
                    2,
                    32,
                    (4, 4),
                    32,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-32-spatial10-32-dtype10",
                ),
                # Non-power-of-two channels per group: a padded row, full vectors
                pytest.param(
                    2,
                    30,
                    (4, 4),
                    5,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-30-spatial14-5-dtype14",
                ),
                # Non-aligned spatial: a padded row read four elements at a time
                pytest.param(
                    2,
                    32,
                    (7, 7),
                    8,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-32-spatial15-8-dtype15",
                ),
            ],
        ),
    ]


@GroupNormFixture
def test_group_norm_op(n: int, c: int, spatial: tuple, g: int, dtype: torch.dtype) -> None:
    workload = GroupNormWorkload(n, c, spatial, g, dtype)
    op = GroupNormFwdOp(num_groups=g)
    check(workload, op, *workload.gen_inputs())


class GroupNormNonContigFixture(FixtureBase):
    PARAMS = [
        (
            "n, c, spatial, g, dtype",
            [
                pytest.param(2, 32, (8, 8), 8, torch.float16, marks=pytest.mark.smoke),
            ],
        ),
    ]


@GroupNormNonContigFixture
def test_group_norm_non_contiguous(
    n: int, c: int, spatial: tuple, g: int, dtype: torch.dtype
) -> None:
    workload = GroupNormWorkload(n, c, spatial, g, dtype)
    _, weight, bias = workload.gen_inputs()
    x = torch.randn((n, c * 2, *spatial), dtype=dtype, device=run_device())[:, :c]
    check(workload, GroupNormFwdOp(num_groups=g), x, weight, bias)


@pytest.mark.smoke
def test_group_norm_serves_changing_shapes_and_dtypes() -> None:
    """One op serves a repeated call and calls of other shapes and dtypes."""
    op = GroupNormFwdOp(num_groups=4)

    def run_case(n: int, c: int, spatial: tuple[int, ...], dtype: torch.dtype) -> None:
        workload = GroupNormWorkload(n, c, spatial, 4, dtype)
        check(workload, op, *workload.gen_inputs())

    run_case(2, 16, (4, 4), torch.float16)
    assert op.eval_roofline() == (
        7 * 2 * 16 * 16,
        (2 * 2 * 16 * 16 + 2 * 16) * torch.float16.itemsize,
    )

    run_case(2, 16, (4, 4), torch.float16)

    run_case(3, 24, (2, 8), torch.bfloat16)
    assert op.eval_roofline() == (
        7 * 3 * 24 * 16,
        (2 * 3 * 24 * 16 + 2 * 24) * torch.bfloat16.itemsize,
    )


@pytest.mark.skipif(
    torch.device(run_device()).type == "cpu",
    reason="mixes a run-device tensor with a cpu one, so the run device is not cpu",
)
@pytest.mark.smoke
def test_group_norm_rejects_affine_device_mismatch() -> None:
    """Forward refuses weight or bias on another device than x; CPU stands for the other
    device, since the op compares devices."""
    n, c, spatial, g, dtype = 2, 32, (8, 8), 8, torch.float16
    op = GroupNormFwdOp(num_groups=g)
    x = torch.randn((n, c, *spatial), dtype=dtype, device=run_device())
    elsewhere = torch.randn((c,), dtype=dtype, device="cpu")
    same = torch.randn((c,), dtype=dtype, device=run_device())

    with pytest.raises(CheckError, match="one device"):
        op(x, elsewhere, same)
    with pytest.raises(CheckError, match="one device"):
        op(x, same, elsewhere)


class GroupNormNoAffineFixture(FixtureBase):
    PARAMS = [
        (
            "n, c, spatial, g, dtype",
            [
                pytest.param(2, 32, (8, 8), 8, torch.float32, marks=pytest.mark.smoke),
                pytest.param(2, 32, (8, 8), 8, torch.float16, marks=pytest.mark.smoke),
                pytest.param(2, 32, (8, 8), 8, torch.bfloat16, marks=pytest.mark.smoke),
                # Wide groups, cut across blocks and held in registers.
                pytest.param(2, 320, (152, 104), 32, torch.float16, marks=pytest.mark.full),
                pytest.param(2, 320, (64, 64), 32, torch.float16, marks=pytest.mark.full),
                # Non-aligned spatial: a padded row held in registers.
                pytest.param(
                    2,
                    32,
                    (7, 7),
                    8,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-32-spatial6-8-dtype6",
                ),
            ],
        ),
    ]


@GroupNormNoAffineFixture
def test_group_norm_no_affine_op(
    n: int, c: int, spatial: tuple, g: int, dtype: torch.dtype
) -> None:
    """No-affine GroupNorm op matches torch.nn.functional.group_norm with weight=bias=None."""
    workload = GroupNormWorkload(n, c, spatial, g, dtype)
    x, _, _ = workload.gen_inputs()
    check(workload, GroupNormFwdOp(num_groups=g), x)


@pytest.mark.smoke
def test_group_norm_forward_signature() -> None:
    """One forward takes input plus the optional affine pair."""
    sig = inspect.signature(GroupNormFwdOp.forward)
    params = [p for p in sig.parameters if p != "self"]
    assert params == ["input", "weight", "bias"], f"got {params}"
    for name in ("weight", "bias"):
        assert sig.parameters[name].default is None, f"{name} must default to None"


@pytest.mark.smoke
@pytest.mark.parametrize("give", ["weight", "bias"])
def test_group_norm_takes_either_affine_tensor_alone(give: str) -> None:
    """weight and bias are independent, as in ``torch.nn.functional.group_norm``."""
    workload = GroupNormWorkload(2, 32, (8, 8), 8, torch.float16)
    x, weight, bias = workload.gen_inputs()
    inputs = (x, weight) if give == "weight" else (x, None, bias)
    check(workload, GroupNormFwdOp(num_groups=8), *inputs)


@pytest.mark.parametrize(
    "n, c, spatial, g",
    [
        # Very few rows, so the grid is one or two blocks wide.
        pytest.param(1, 24, (4, 4), 3, marks=pytest.mark.smoke),  # M = 3
        pytest.param(3, 30, (2, 2), 5, marks=pytest.mark.full),  # M = 15
        pytest.param(1, 16, (8, 8), 1, marks=pytest.mark.full),  # M = 1
    ],
)
def test_group_norm_no_affine_tail_block(n: int, c: int, spatial: tuple, g: int) -> None:
    """No-affine GroupNorm handles a row count smaller than one grid block."""
    workload = GroupNormWorkload(n, c, spatial, g, torch.float16)
    x, _, _ = workload.gen_inputs()
    check(workload, GroupNormFwdOp(num_groups=g), x)


@pytest.mark.parametrize(
    "tune",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
)
def test_group_norm_under_tuning(tune: bool) -> None:
    """Tuned mode builds and times every candidate for a group of 8192 elements."""
    workload = GroupNormWorkload(2, 32, (32, 32), 4, torch.float16)
    op = GroupNormFwdOp(num_groups=4)
    if tune:
        op.request_tune()
        # The first call tunes and returns the untuned result; the check reads the tuned one.
        op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_group_norm_constant_group() -> None:
    """A group of equal elements normalizes to zero, at a width the row is cut across blocks."""
    workload = GroupNormWorkload(1, 32, (4096,), 1, torch.float16)
    x, _, _ = workload.gen_inputs()
    check(workload, GroupNormFwdOp(num_groups=1), torch.full_like(x, 10000.0))


@pytest.mark.smoke
@pytest.mark.parametrize("affine", [True, False], ids=["affine", "no-affine"])
def test_group_norm_reads_inputs_off_the_vector_boundary(affine: bool) -> None:
    """A contiguous input, weight and bias may start anywhere in their storage."""
    workload = GroupNormWorkload(2, 32, (16, 16), 8, torch.float16)
    x, weight, bias = (misaligned(t) for t in workload.gen_inputs())
    check(workload, GroupNormFwdOp(num_groups=8), *((x, weight, bias) if affine else (x,)))
