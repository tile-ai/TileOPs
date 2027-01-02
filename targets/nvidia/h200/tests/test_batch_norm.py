"""The H200 kernels behind batch_norm calls: selection, tuning and internals."""

import pytest
import torch

from tests.tuning_stubs import Stub, lowest_in_the_middle, unavailable
from tests.workload_test_base import smoke_first
from tileops._ops.norm.batch_norm import BatchNormFwdOp
from tileops._utils import cupti
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    BatchNormFwdWorkload,
    batch_norm_forward_result,
    batch_norm_forward_verification,
    batch_norm_fwd_ref,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops_nvidia_h200.norm import batch_norm_train_split
from tileops_nvidia_h200.norm.batch_norm_train import (
    BatchNormFwdTrainKernel,
    BatchNormFwdTrainWholeKernel,
)
from tileops_nvidia_h200.norm.batch_norm_train_split import BatchNormFwdTrainSplitKernel
from tileops_nvidia_h200.norm.batch_norm_train_wide import BatchNormFwdTrainWideKernel


def _lead_positions(lead: str, kernel, length: int) -> list:
    """The channel positions *lead* names, for the kernel that serves the channel: its first
    element, each split piece's first, each tile slot's first (the first tile), or in
    a wide block, where the threads take vectors in turn, each thread's first element or the
    first of each group it sums."""
    if lead == "channel":
        return [0]
    if lead == "piece":
        return list(range(0, length, -(-length // kernel.config["splits"])))
    if lead == "slot":
        return list(range(kernel.config["block_l"]))
    threads, vector = kernel.launch
    steps = -(-length // (threads * vector))
    every = max(1, kernel.GROUP_ELEMENTS // vector) if lead == "group" else steps
    heads = ((k * threads + t) * vector for k in range(0, steps, every) for t in range(threads))
    return [head for head in heads if head < length]


# Zeros, or standard normal values, led by a far value at the positions `_lead_positions`
# names: a sum less a far element rounds the mean at its distance every term.
_TRAINING_KERNELS = {
    "whole": BatchNormFwdTrainWholeKernel,
    "wide": BatchNormFwdTrainWideKernel,
    "split": BatchNormFwdTrainSplitKernel,
    "tiled": BatchNormFwdTrainKernel,
}


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "path, lead, shape, scale, value",
    [
        pytest.param(
            "whole", "channel", (32, 64), 1.0, 123456.7, marks=pytest.mark.smoke, id="whole-channel"
        ),
        pytest.param(
            "wide",
            "channel",
            (8, 16, 32, 32),
            1.0,
            123456.7,
            marks=pytest.mark.smoke,
            id="wide-channel",
        ),
        pytest.param(
            "split",
            "piece",
            (1, 64, 2**19),
            0.0,
            123456.7,
            marks=pytest.mark.smoke,
            id="split-piece",
        ),
        pytest.param(
            "wide", "thread", (1, 1, 8193), 0.0, 10000.1, marks=pytest.mark.full, id="wide-thread"
        ),
        pytest.param(
            "wide", "group", (8, 2, 8001), 0.0, 10000.1, marks=pytest.mark.full, id="wide-group"
        ),
        pytest.param(
            "tiled",
            "slot",
            (1, 1024, 262656),
            0.0,
            10000.1,
            marks=pytest.mark.full,
            id="tiled-slot",
        ),
    ],
)
def test_training_forward_matches_torch_on_channels_led_by_outliers(
    path, lead, shape, scale, value
) -> None:
    op = BatchNormFwdOp(training=True)
    torch.manual_seed(0)
    x = torch.randn(shape, device=run_device()) * scale
    op(x, None, None, None, None)
    (built,) = op.iter_kernels()
    assert isinstance(built, _TRAINING_KERNELS[path])
    length = x[:, 0].numel()
    positions = torch.as_tensor(_lead_positions(lead, built, length), device=x.device)
    spatial = length // shape[0]
    x.view(shape[0], shape[1], -1)[positions // spatial, :, positions % spatial] = value
    if path == "wide":
        # Off zero by a deviation, so the wide block's raw sums fail and the shifted rule runs.
        x += x.std()
    y, mean, invstd, *_ = batch_norm_forward_result(op, x, None, None, None, None)
    want_y, want_mean, want_invstd, *_ = batch_norm_fwd_ref(
        x.double(), None, None, None, None, True
    )
    compare_outputs(
        (y, mean, invstd),
        (want_y.float(), want_mean.float(), want_invstd.float()),
        batch_norm_forward_verification(x.dtype),
    )


def _split_kernel(monkeypatch) -> tuple:
    """The training forward op after one call its split kernel serves, that kernel with its
    launches stubbed, and the list each config it publishes is appended to."""
    op = BatchNormFwdOp(training=True)
    op(*BatchNormFwdWorkload(4, 4, (256, 512), torch.float16, True).gen_inputs())
    (kernel,) = op.iter_kernels()
    assert type(kernel) is BatchNormFwdTrainSplitKernel
    monkeypatch.setattr(kernel, "_launch_of", lambda splits, threads: Stub())
    published = []
    monkeypatch.setattr(kernel, "_publish_tuned", published.append)
    return op, kernel, published


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_the_batch_norm_split_sweep_keeps_the_lowest_busy_reading(monkeypatch) -> None:
    """Every ``(splits, threads)`` pair is read by the tuner's reading, and the lowest is
    published."""
    op, kernel, published = _split_kernel(monkeypatch)
    swept = kernel.tuning_candidates(kernel.autotune_configs)
    readings = []
    reading = lowest_in_the_middle(readings, swept)
    monkeypatch.setattr(batch_norm_train_split, "candidate_busy_ms", reading)

    op.request_tune()

    lowest = swept[readings.index(min(readings))]
    assert len(readings) == len(swept) > 1
    assert published == [{"splits": lowest["splits"], "threads": lowest["threads"]}]


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_the_batch_norm_split_sweep_fails_when_no_reading_can_be_taken(monkeypatch) -> None:
    """The sweep skips a pair the layout refuses, but not a reading the collector failed to
    take."""
    op, _, published = _split_kernel(monkeypatch)
    monkeypatch.setattr(batch_norm_train_split, "candidate_busy_ms", unavailable)

    with pytest.raises(cupti.CUPTIError, match="unavailable"):
        op.request_tune()
    assert not published


def _alternating_channels(shape, value):
    """*value* with the sign ``(-1)^l`` at element ``l = n * S + s`` of each channel."""
    x = torch.full(shape, torch.tensor(value, dtype=torch.float32).item(), device=run_device())
    items = x.view(shape[0], shape[1], -1)
    if items.shape[2] % 2:
        items[1::2] *= -1
    items[:, :, 1::2] *= -1
    return x


def _extreme_case(path, shape, value, mark, pattern="alt", eps=1e-5, stats=False, tag=""):
    return pytest.param(
        path, shape, value, pattern, eps, stats, marks=mark, id=f"{path}-{tag or f'{value:g}'}"
    )


# Channels of +-value, alternating ("alt") or +value then -value ("half"): at 1e-21 and
# 1.3e-21 with eps 2^-138 the variance and eps lie among the subnormals; at 1e18 and 1e25 the
# squares or the variance pass fp32's range; at 2e37 a sum less one element does; at 2e19
# the variance does while the momentum-weighted running variance does not; at 1e17 split
# pieces keep their raw sums while the channel's square sum passes the range.
_EXTREME_CASES = smoke_first(
    [
        _extreme_case("wide", (1, 1, 8192), 1.3e-21, pytest.mark.smoke, eps=2.0**-138),
        _extreme_case("split", (1, 2, 2**17), 1.3e-21, pytest.mark.smoke, eps=2.0**-138),
        _extreme_case("wide", (1, 1, 8192), 1e-21, pytest.mark.full, eps=2.0**-138),
        _extreme_case("whole", (32, 2), 1e-21, pytest.mark.smoke, eps=2.0**-138),
        _extreme_case("split", (1, 2, 2**17), 1e-21, pytest.mark.full, eps=2.0**-138),
        _extreme_case("wide", (1, 1, 4001), 1e25, pytest.mark.full),
        _extreme_case("split", (1, 2, 2**17), 1e18, pytest.mark.full),
        _extreme_case("whole", (32, 2), 2e37, pytest.mark.full, tag="mean"),
        _extreme_case("wide", (1, 1, 4001), 2e38, pytest.mark.full, tag="mean"),
        _extreme_case("split", (1, 2, 2**17), 2e37, pytest.mark.full, pattern="half", tag="mean"),
        *[
            _extreme_case(path, shape, 2e19, pytest.mark.full, stats=True, tag="running-var")
            for path, shape in [
                ("whole", (32, 2)),
                ("wide", (1, 1, 8192)),
                ("split", (1, 2, 2**17)),
            ]
        ],
        _extreme_case("split", (1, 2, 2**17), 1e17, pytest.mark.full, stats=True, tag="raw-pieces"),
        _extreme_case("tiled", (1, 1024, 65537), 1e-21, pytest.mark.full, eps=2.0**-138),
        _extreme_case("tiled", (1, 1024, 65537), 1e18, pytest.mark.full),
        _extreme_case("tiled", (1, 1024, 65537), 2e37, pytest.mark.full, tag="mean"),
        _extreme_case(
            "tiled", (1, 1024, 65537), 2e19, pytest.mark.full, stats=True, tag="running-var"
        ),
    ],
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path, shape, value, pattern, eps, stats", _EXTREME_CASES)
def test_training_forward_keeps_extreme_statistics(path, shape, value, pattern, eps, stats) -> None:
    if pattern == "alt":
        x = _alternating_channels(shape, value)
    else:
        x = torch.full(shape, torch.tensor(value, dtype=torch.float32).item(), device=run_device())
        items = x.view(shape[0], shape[1], -1)
        # The second half of each channel's elements, in batch-then-spatial order, is negative.
        signs = torch.ones(items.shape[0] * items.shape[2], device=run_device())
        signs[signs.numel() // 2 :] = -1
        items *= signs.view(items.shape[0], 1, items.shape[2])
    channels = shape[1]
    weight = torch.ones(channels, device=run_device())
    bias = torch.zeros(channels, device=run_device())
    rm = torch.zeros(channels, device=run_device()) if stats else None
    rv = torch.ones(channels, device=run_device()) if stats else None
    expected = batch_norm_fwd_ref(
        x.double(),
        weight.double(),
        bias.double(),
        None if rm is None else rm.double(),
        None if rv is None else rv.double(),
        True,
        0.1,
        eps,
    )
    op = BatchNormFwdOp(training=True, momentum=0.1, eps=eps)
    produced = batch_norm_forward_result(op, x, rm, rv, weight, bias)
    (built,) = op.iter_kernels()
    assert isinstance(built, _TRAINING_KERNELS[path])
    count = 5 if stats else 3
    compare_outputs(
        produced[:count],
        tuple(t.float() for t in expected[:count]),
        batch_norm_forward_verification(x.dtype, 0.1),
    )


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_wide_training_merges_groups_within_fp32_range() -> None:
    """Thread 0's first group of ``GROUP_ELEMENTS`` (32) at -b, then 32b alone in its second
    group: the groups' means' difference squares past fp32's range, the merged square sum
    does not."""
    b = 5.65e17
    x = torch.zeros((1, 1, 32769), device=run_device())
    op = BatchNormFwdOp(training=True)
    op(x, None, None, None, None)
    (built,) = op.iter_kernels()
    assert isinstance(built, BatchNormFwdTrainWideKernel)
    threads, vector = built.launch
    # One element an access, so thread 0's group of 32 spans 32 steps.
    group = built.GROUP_ELEMENTS
    assert vector == 1 and x.numel() == threads * group + 1
    x[..., : threads * group : threads] = -b
    x[..., threads * group] = group * b
    actual = batch_norm_forward_result(op, x, None, None, None, None)
    expected = batch_norm_fwd_ref(x.double(), None, None, None, None, True)
    compare_outputs(
        actual[:3], tuple(t.float() for t in expected[:3]), batch_norm_forward_verification(x.dtype)
    )
