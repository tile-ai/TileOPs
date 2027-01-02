"""The H200 kernels behind ada_layer_norm calls: selection, tuning and internals."""

import pytest
import torch
from layer_norm_helpers import (
    assert_raw_sums_fail,
    check_held_launch,
    far_case,
    outlier_case,
    outlier_rows,
    warp_leads,
)

from tests.workload_test_base import check, failing_at, op_preferring
from tileops._ops.norm.ada_layer_norm import AdaLayerNormFwdOp
from tileops._ops.norm.ada_layer_norm_zero import AdaLayerNormZeroFwdOp
from tileops._utils import device_facts
from tileops.validation.workloads.norm import (
    AdaLayerNormFarFromZeroWorkload,
    AdaLayerNormOutlierLeadWorkload,
    AdaLayerNormZeroFarFromZeroWorkload,
    AdaLayerNormZeroOutlierLeadWorkload,
)
from tileops_nvidia_h200.norm.ada_layer_norm import AdaLayerNormKernel, AdaLayerNormZeroKernel
from tileops_nvidia_h200.norm.layer_norm_held import (
    AdaLayerNormHeldKernel,
    AdaLayerNormZeroHeldKernel,
)


def _gated(gated, case):
    """*case*, a `far_case` or `outlier_case`, for the gated variant or not."""
    variant = "ada-zero" if gated else "ada"
    return pytest.param(gated, *case.values, marks=case.marks, id=f"{variant}-{case.id}")


def _far_case(gated, *case):
    return _gated(gated, far_case(*case))


# (rows, or rows an SM when a float, n, kernel): "held" holds a row in registers, padded
# (1152) and aligned (4096); "fragment" serves rows that queue past a thread's registers,
# aligned (16384) and padded (16000). The gated variant shares the statistics: one case a
# kernel and width.
_ADA_FAR_CASES = [
    _far_case(
        False,
        *(4, 1152, "held", torch.float32, ["huge", "constant", "noisy", "wide_spread"]),
        pytest.mark.smoke,
    ),
    _far_case(False, 4, 1152, "held", torch.bfloat16, ["huge"], pytest.mark.smoke),
    _far_case(True, 4, 4096, "held", torch.float32, ["noisy"], pytest.mark.smoke),
    _far_case(False, 4, 4096, "held", torch.float32, ["noisy", "constant"]),
    _far_case(False, 4, 4096, "held", torch.bfloat16, ["huge"]),
    _far_case(True, 4, 1152, "held", torch.float32, ["huge"]),
    _far_case(False, 2.0, 16384, "fragment", torch.float32, ["constant", "noisy", "huge"]),
    _far_case(False, 2.0, 16384, "fragment", torch.bfloat16, ["huge"]),
    _far_case(False, 2.0, 16000, "fragment", torch.float32, ["noisy", "huge"]),
    _far_case(True, 2.0, 16384, "fragment", torch.float32, ["constant"]),
    _far_case(True, 2.0, 16000, "fragment", torch.float32, ["huge", "wide_spread"]),
]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("gated, rows, n, kernel, dtype, inputs", _ADA_FAR_CASES)
def test_ada_layer_norm_normalizes_rows_far_from_zero(
    gated, rows, n, kernel, dtype, inputs
) -> None:
    m = outlier_rows(rows)
    workload_cls = AdaLayerNormZeroFarFromZeroWorkload if gated else AdaLayerNormFarFromZeroWorkload
    op = (AdaLayerNormZeroFwdOp if gated else AdaLayerNormFwdOp)()
    for row in inputs:
        workload = workload_cls(m, n, dtype, row=row)
        with failing_at(row):
            check(workload, op, *workload.gen_inputs())
    (built,) = op.iter_kernels()
    held = AdaLayerNormZeroHeldKernel if gated else AdaLayerNormHeldKernel
    assert isinstance(built, held) == (kernel == "held")


def _outlier_case(gated, rows, n, kernel, leads, mark):
    return _gated(gated, outlier_case(rows, n, kernel, leads, mark))


# (rows, n, kernel, leads), as `test_layer_norm_normalizes_rows_with_an_outlier_lead` reads
# them; "fragment" serves rows queued past a thread's registers, aligned (16384) and padded
# (16000). The gated variant takes the held kernel alone and queued, where it reads its gate
# late.
_ADA_OUTLIER_CASES = [
    *[_outlier_case(gated, 4, 4096, "split", "row", pytest.mark.smoke) for gated in (False, True)],
    *[
        _outlier_case(False, rows, n, kernel, leads, pytest.mark.full)
        for rows, n, kernel, leads in [
            (1, 262144, "split", "warps"),
            (2.0, 6144, "queued", "row"),
            (2.0, 16384, "fragment", "row"),
            (2.0, 16000, "fragment", "row"),
        ]
    ],
    _outlier_case(True, 2.0, 6144, "queued", "row", pytest.mark.full),
]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("gated, rows, n, kernel, leads", _ADA_OUTLIER_CASES)
def test_ada_layer_norm_normalizes_rows_with_an_outlier_lead(gated, rows, n, kernel, leads) -> None:
    m, dtype = outlier_rows(rows), torch.float32
    held = AdaLayerNormZeroHeldKernel if gated else AdaLayerNormHeldKernel
    check_held_launch(held, kernel, m, n, dtype)
    positions = (0,) if leads == "row" else warp_leads(held, m, n, dtype)
    workload_cls = AdaLayerNormZeroOutlierLeadWorkload if gated else AdaLayerNormOutlierLeadWorkload
    workload = workload_cls(m, n, dtype, leads=positions)
    op = (AdaLayerNormZeroFwdOp if gated else AdaLayerNormFwdOp)()
    inputs = workload.gen_inputs()
    assert_raw_sums_fail(inputs[0])
    check(workload, op, *inputs)
    (built,) = op.iter_kernels()
    assert isinstance(built, held) == (kernel != "fragment")


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "gated",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
    ids=["ada", "ada-zero"],
)
def test_ada_layer_norm_fragment_prefetches_rows_with_an_outlier_lead(gated) -> None:
    # The held kernel serves 3000-wide fp32 rows; the fragment kernel, made to take them,
    # prefetches the modulation of a padded row that fits shared memory.
    class Queued(AdaLayerNormZeroHeldKernel if gated else AdaLayerNormHeldKernel):
        @classmethod
        def _queued_past_registers(cls, *args) -> bool:
            return True

    op_cls = AdaLayerNormZeroFwdOp if gated else AdaLayerNormFwdOp
    fragment = AdaLayerNormZeroKernel if gated else AdaLayerNormKernel

    class Prefetched(fragment):
        general = False
        preferred_over = frozenset(op_cls.kernel_types)
        _held = Queued

    op = op_preferring(op_cls, "ada_layer_norm_prefetched", Prefetched)
    n = 3000
    workload_cls = AdaLayerNormZeroOutlierLeadWorkload if gated else AdaLayerNormOutlierLeadWorkload
    workload = workload_cls(2 * device_facts().sm_count, n, torch.float32, leads=(0,))
    inputs = workload.gen_inputs()
    assert_raw_sums_fail(inputs[0])
    check(workload, op, *inputs)
    (built,) = op.iter_kernels()
    assert isinstance(built, Prefetched)
    assert built.use_cp_async
