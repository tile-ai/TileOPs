"""The H200 kernels behind instance_norm calls: selection, tuning and internals."""

import pytest
import torch
import torch.nn.functional as F

from tests.workload_test_base import check
from tileops._ops.norm.instance_norm import InstanceNormFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    InstanceNormOutlierWorkload,
    normalization_verification,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops_nvidia_h200.norm.instance_norm import (
    InstanceNormFwdTrainKernel,
    InstanceNormFwdTrainSingleKernel,
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, spatial, kernel, path",
    [
        # One block a channel: one warp a sample, register fragments, and a padded row
        # staged in shared memory
        pytest.param(2, (1024,), InstanceNormFwdTrainSingleKernel, "warp", marks=pytest.mark.smoke),
        pytest.param(
            2, (64, 64), InstanceNormFwdTrainSingleKernel, "registers", marks=pytest.mark.smoke
        ),
        pytest.param(2, (4003,), InstanceNormFwdTrainKernel, "staged", marks=pytest.mark.smoke),
        # Blocks over the batch: one warp a sample, and register fragments; a row of 40960
        pytest.param(300, (1024,), InstanceNormFwdTrainKernel, "warp", marks=pytest.mark.full),
        # One warp a sample of 784: the first four lanes hold a vector more than the rest
        pytest.param(2, (784,), InstanceNormFwdTrainSingleKernel, "warp", marks=pytest.mark.full),
        pytest.param(16, (64, 64), InstanceNormFwdTrainKernel, "registers", marks=pytest.mark.full),
        pytest.param(2, (40960,), InstanceNormFwdTrainKernel, "registers", marks=pytest.mark.full),
    ],
)
def test_instance_norm_trains_on_rows_led_by_an_outlier(n, spatial, kernel, path) -> None:
    workload = InstanceNormOutlierWorkload(n, 3, spatial, torch.float32)
    x, mean, var, weight, bias = workload.gen_inputs()
    op = InstanceNormFwdOp()
    check(workload, op, x, mean.clone(), var.clone(), weight, bias)
    (built,) = op.iter_kernels()
    if built._warp_row_vector() is not None:
        body = "warp"
    elif built._holds_row_in_registers(built.D, built.D_padded):
        body = "registers"
    else:
        body = "staged"
    assert (type(built), body) == (kernel, path)
    if body == "registers":
        # Training holds two fp32 fragments for each row.
        assert built.D * built.block_m <= 64 * built.config["threads"]
    stats = [mean.clone(), var.clone()]
    op(x, *stats, weight, bias)
    expected = [mean.double(), var.double()]
    F.instance_norm(x.double(), *expected, weight.double(), bias.double(), use_input_stats=True)
    compare_outputs(
        stats,
        [s.float() for s in expected],
        normalization_verification("InstanceNormFwdOp", x.dtype),
    )


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "lead, rest, eps",
    [
        pytest.param(1.3e-19, -1.3e-19, 2.0**-126, marks=pytest.mark.smoke),
        pytest.param(1.3e-20, -1.3e-20, 2.0**-132, marks=pytest.mark.smoke),
        pytest.param(4e18, 0.0, 1e-5, marks=pytest.mark.smoke),
        pytest.param(1.3e-21, -1.3e-21, 2.0**-138, marks=pytest.mark.full),
        pytest.param(2.0**55, -(2.0**55), 1e-5, marks=pytest.mark.full),
        pytest.param(2.0**56, -(2.0**56), 1e-5, marks=pytest.mark.full),
    ],
)
def test_instance_norm_warp_rows_keep_their_squares_in_range(lead, rest, eps) -> None:
    """Warp rows of 1024: alternating signs for the small sizes, lane 0's 4-element vectors
    at *lead* ahead of *rest* otherwise. Squares near fp32's smallest normal stay unscaled;
    lanes whose references reach the range bound (2^55 here) or whose squares are large keep
    the scale, so the lanes' square sums about lane 0's mean stay finite."""
    x = torch.full((300, 1, 1024), rest, device=run_device())
    if abs(lead) < 1.0:
        x[..., ::2] = lead
    else:
        x[..., (torch.arange(1024, device=x.device) // 4) % 32 == 0] = lead
    weight, bias = torch.ones(1, device=x.device), torch.zeros(1, device=x.device)
    op = InstanceNormFwdOp(eps=eps)
    y = op(x, None, None, weight, bias)
    (built,) = op.iter_kernels()
    assert built._warp_row_vector() is not None
    expected = F.instance_norm(x.double(), weight=weight.double(), bias=bias.double(), eps=eps)
    compare_outputs(y, expected.float(), normalization_verification("InstanceNormFwdOp", x.dtype))
