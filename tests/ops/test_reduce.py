"""SumFwdOp, MeanFwdOp, AminFwdOp, AmaxFwdOp, ProdFwdOp, StdFwdOp, VarFwdOp and VarMeanFwdOp
over one int dim; the variance ops also over a tuple and ``None``. Other ``dim`` forms are in
``test_reduction_dims.py``."""

import pytest
import torch

from tests.ops.reduction_helpers import check_reduction, reduction_input
from tests.workload_test_base import check, misaligned
from tileops._ops.reduction import (
    AmaxFwdOp,
    AminFwdOp,
    MeanFwdOp,
    ProdFwdOp,
    StdFwdOp,
    SumFwdOp,
    VarFwdOp,
    VarMeanFwdOp,
    VectorNormFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.reduction import (
    ExtremaNanCase,
    ProdWorkload,
    ReduceCase,
    VarianceConstantCase,
    WelfordCase,
    reduction_reference,
    reduction_verification,
)
from tileops.validation.workloads.workload_base import WorkloadBase

_MIDDLE_MEAN_SMOKE = (7, 4, 2560)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape,dim,dtype,fast",
    [
        pytest.param(_MIDDLE_MEAN_SMOKE, 1, None, True, marks=pytest.mark.smoke, id="four"),
        pytest.param(_MIDDLE_MEAN_SMOKE, 1, "float32", False, marks=pytest.mark.smoke, id="wide"),
        pytest.param((2, 3, 2, 5, 108), -3, None, True, marks=pytest.mark.full, id="two-tail"),
        pytest.param((3, 4, 513), 1, None, False, marks=pytest.mark.full, id="ragged"),
        pytest.param((3, 3, 512), 1, None, False, marks=pytest.mark.full, id="three"),
    ],
)
def test_middle_mean(shape, dim, dtype, fast) -> None:
    """Only short BF16 means of whole vectors use the direct interior-axis kernel."""
    x = reduction_input(shape, torch.bfloat16)
    if dim < 0:
        x = misaligned(x)
    op = MeanFwdOp(dim=dim, keepdim=True, dtype=getattr(torch, dtype) if dtype else None)
    check_reduction(op, x, dim=dim, keepdim=True, dtype=dtype)
    (entry,) = op._entries_built("reduce").values()
    assert (type(entry).__name__ == "ReduceMiddleMeanKernel") == fast


@pytest.mark.smoke
@pytest.mark.parametrize("kind", ["var", "std", "var_mean"])
def test_variance_constant_offset(kind) -> None:
    """A finite common offset does not poison the first partial merge."""

    axes = (0, 2)
    workload = VarianceConstantCase((2, 3, 16), axes, kind, 1e20)
    op = {"var": VarFwdOp, "std": StdFwdOp, "var_mean": VarMeanFwdOp}[kind](dim=axes, correction=0)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize("kind", ["amax", "amin"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape,axes",
    [
        pytest.param((3, 257), (1,), marks=pytest.mark.smoke, id="row-tail"),
        pytest.param((3, 256), (1,), marks=pytest.mark.full, id="row-vector"),
        pytest.param((3, 32769), (1,), marks=pytest.mark.full, id="row-tiled"),
        pytest.param((257, 3), (0,), marks=pytest.mark.full, id="leading"),
        pytest.param((4, 24, 2048), (0, 2), marks=pytest.mark.full, id="edge-fold"),
        pytest.param((17, 24, 2048), (0, 2), marks=pytest.mark.full, id="edge-passes"),
    ],
)
def test_extrema_preserves_nan(shape, axes, dtype, kind) -> None:
    """NaNs survive row, leading and edge reductions, including across partials."""

    workload = ExtremaNanCase(shape, dtype, axes, kind)
    op = AmaxFwdOp(dim=axes) if kind == "amax" else AminFwdOp(dim=axes)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "shape,dtype,kind",
    [
        pytest.param(
            (1024, 256), torch.float16, "amax", marks=pytest.mark.smoke, id="split-tail-f16"
        ),
        pytest.param(
            (1024, 256), torch.float32, "amin", marks=pytest.mark.smoke, id="split-tail-f32"
        ),
        pytest.param((1024, 512), torch.float16, "amax", marks=pytest.mark.full, id="split-f16"),
        pytest.param((1024, 512), torch.float32, "amin", marks=pytest.mark.full, id="rows-f32"),
        pytest.param(
            (1025, 512), torch.float16, "amax", marks=pytest.mark.full, id="split-ragged-f16"
        ),
        pytest.param(
            (1025, 512), torch.float32, "amin", marks=pytest.mark.full, id="ragged-rows-f32"
        ),
        pytest.param((2, 524288), torch.float16, "amax", marks=pytest.mark.full, id="vector-f16"),
        pytest.param((2, 524288), torch.float32, "amin", marks=pytest.mark.full, id="vector-f32"),
        pytest.param((2048, 4096), torch.float16, "amax", marks=pytest.mark.full, id="cluster-f16"),
        pytest.param(
            (1000, 4104), torch.float16, "amin", marks=pytest.mark.full, id="cluster-ragged-f16"
        ),
    ],
)
def test_extrema_leading_preserves_nan(shape, dtype, kind) -> None:
    """NaNs survive leading-axis reductions split across row slices (a column tail, even and
    short last slices), the one-launch vector walk over whole 16-byte tiles at two element
    widths, and the thread-block cluster that merges NaNs held by different CTAs (SM90)."""

    workload = ExtremaNanCase(shape, dtype, (0,), kind)
    op = AmaxFwdOp(dim=0) if kind == "amax" else AminFwdOp(dim=0)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_extrema_tuned_preserves_nan() -> None:
    """Tuned mode builds and times every candidate; NaNs survive the one it keeps.

    The row is off the copy alignment, so it reads its end masked, and the odd row
    count leaves a multi-row candidate's last block short.
    """

    workload = ExtremaNanCase((37, 1001), torch.float16, (1,), "amax")
    op = AmaxFwdOp(dim=1)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())


_OPS = {
    "sum": SumFwdOp,
    "mean": MeanFwdOp,
    "amin": AminFwdOp,
    "amax": AmaxFwdOp,
    "prod": ProdFwdOp,
    "std": StdFwdOp,
    "var": VarFwdOp,
    "var_mean": VarMeanFwdOp,
}


def _row_workload(op_kind: str, m: int, n: int, dtype: torch.dtype) -> WorkloadBase:
    if op_kind == "prod":
        return ProdWorkload((m, n), dtype)
    if op_kind in ("std", "var", "var_mean"):
        return WelfordCase(m, n, dtype, op_kind, correction=1)
    return ReduceCase(m, n, dtype, op_kind)


def _row_cases() -> list:
    """Every op at every dtype is smoke: the dtype sets the fold's vector width and the op its
    combine, so each pair is its own program. The families' row-shape boundaries follow."""
    smoke, full = pytest.mark.smoke, pytest.mark.full
    f16, bf16 = torch.float16, torch.bfloat16
    cases = [
        pytest.param(
            k,
            128,
            512,
            dtype,
            marks=[smoke, pytest.mark.packaging(family="reduction")]
            if (k, dtype) == ("sum", torch.float16)
            else smoke,
        )
        for k in _OPS
        for dtype in (torch.float16, torch.float32, torch.bfloat16)
    ]
    cases += [
        # A row of 4096 vectors: sum and prod fold at 512 threads, var takes the tiled kernel.
        pytest.param("sum", 64, 32768, bf16, marks=full, id="sum-64-32768-dtype24"),
        pytest.param("prod", 64, 32768, bf16, marks=full, id="prod-64-32768-dtype25"),
        pytest.param("var", 64, 32768, bf16, marks=full, id="var-64-32768-dtype26"),
        # Both the final block of rows and the last vector of each row are partial.
        pytest.param("var_mean", 8193, 255, bf16, marks=full, id="var-mean-packed-tails"),
        # Mask rows that end off a 16-byte vector boundary.
        pytest.param("sum", 128, 300, f16, marks=full, id="sum-unaligned-n"),
        pytest.param("prod", 128, 300, f16, marks=full, id="prod-unaligned-n"),
        pytest.param("var", 128, 300, f16, marks=full, id="var-unaligned-n"),
        # Mean divides a padded row by its unpadded N.
        pytest.param("mean", 128, 300, f16, marks=full, id="mean-unaligned-n"),
        # Only the first row in the final packed block is valid.
        pytest.param("var", 8193, 512, f16, marks=full, id="var-tail-m"),
        pytest.param("sum", 64, 32769, bf16, marks=full, id="sum-tiled-tail"),
        pytest.param("prod", 64, 32769, bf16, marks=full, id="prod-tiled-tail"),
        pytest.param("var", 64, 32769, bf16, marks=full, id="var-tiled-tail"),
    ]
    return cases


@pytest.mark.parametrize("op_kind, m, n, dtype", _row_cases())
def test_reduce_rows(op_kind: str, m: int, n: int, dtype: torch.dtype) -> None:
    workload = _row_workload(op_kind, m, n, dtype)
    check(workload, _OPS[op_kind](dim=-1), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "m, n, threads", [(4, 11008, 512), (1024, 8200, 1024)], ids=["512-threads", "1024-threads"]
)
def test_sum_wide_fold_tail(m: int, n: int, threads: int) -> None:
    """A row long enough for a wide fold that ends in a partial step.

    2752 fp32 vectors a row on 4 rows: five full steps of 512 threads, then a guarded
    step in which 192 threads load. 2050 vectors a row on 1024 rows: two full steps of
    1024 threads, then a guarded step in which 2 threads load.
    """

    op = SumFwdOp(dim=-1)
    workload = ReduceCase(m, n, torch.float32, "sum")
    check(workload, op, *workload.gen_inputs())
    (entry,) = op._entries_built("reduce").values()
    assert entry.config["threads"] == threads


@pytest.mark.smoke
def test_reduce_untiled_autotune_unaligned_n() -> None:
    """Every untiled candidate builds at an N_padded off the pass width.

    N_padded=7936 neither divides nor is a multiple of threads * 16 bytes / elem_bytes, so
    ``layout_ok`` must leave only block_m 1; the row still fits the register budget, so it
    is not tiled.
    """

    m, n, dtype = 8, 7935, torch.float16
    workload = ReduceCase(m, n, dtype, "sum")
    op = SumFwdOp(dim=-1)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "op_kind",
    [
        pytest.param("sum", marks=pytest.mark.smoke),
        # Welford builds a different tiled kernel with two shared buffers.
        pytest.param("var", marks=pytest.mark.full),
    ],
)
def test_reduce_tiled_autotune(op_kind: str) -> None:
    """``request_tune()`` must build and time every tiled candidate.

    N is not a power of two: a power-of-two N_padded lets ``compute_tile_n``
    fall back on an exact divisor, which hides a mis-derived tile_n.
    """

    m, n, dtype = 4, 39999, torch.float16
    if op_kind == "sum":
        workload = ReduceCase(m, n, dtype, "sum")
        op = SumFwdOp(dim=-1)
        op.request_tune()
    else:
        workload = WelfordCase(m, n, dtype, "var", correction=1)
        op = VarFwdOp(dim=-1)
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


def _input(op_kind: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
    return reduction_input(shape, dtype, "near_one" if op_kind == "prod" else "normal")


def _dim_cases() -> list:
    """A rank-3 input reduced over its last, leading and middle axis, and with keepdim. The
    ``(128, 512)`` row is ``test_reduce_rows``'s."""
    smoke, full = pytest.mark.smoke, pytest.mark.full
    shape, f16, bf16 = (4, 32, 512), torch.float16, torch.bfloat16
    cases = [
        ("sum", -1, False, bf16, smoke, 1),
        # The pair of results is reshaped apart from a single one.
        ("var_mean", -1, False, bf16, smoke, 15),
        ("sum", 0, False, f16, smoke, 16),
        ("sum", 1, False, f16, full, 17),
        ("sum", -1, True, bf16, full, 18),
        ("prod", 0, False, f16, full, 19),
        ("prod", 1, False, f16, full, 20),
        ("var", 0, False, f16, full, 22),
        ("var", 1, False, f16, full, 23),
    ]
    return [
        pytest.param(
            k, shape, dim, keepdim, dtype, marks=tier, id=f"{k}-shape{i}-{dim}-{keepdim}-dtype{i}"
        )
        for k, dim, keepdim, dtype, tier, i in cases
    ]


@pytest.mark.parametrize("op_kind, shape, dim, keepdim, dtype", _dim_cases())
def test_reduce_dim_and_keepdim(
    op_kind: str, shape: tuple, dim: int, keepdim: bool, dtype: torch.dtype
) -> None:
    check_reduction(
        _OPS[op_kind](dim=dim, keepdim=keepdim),
        _input(op_kind, shape, dtype),
        dim=dim,
        keepdim=keepdim,
        correction=None,
    )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "op_kind, view",
    [("sum", "strided"), ("sum", "1d"), ("var", "1d")],
    ids=["sum-strided", "sum-1d", "var-1d"],
)
def test_reduce_views(op_kind: str, view: str) -> None:
    """A strided view and a 1-D input reduce along their last axis."""
    if view == "strided":
        x = _input(op_kind, (128, 1024), torch.float16)[:, :512]
    else:
        x = _input(op_kind, (512,), torch.float16)
    check_reduction(_OPS[op_kind](dim=-1), x, dim=-1, correction=None)


@pytest.mark.smoke
def test_reduce_view_off_vector_boundary() -> None:
    """A contiguous view whose storage starts off a 16-byte boundary reduces correctly."""

    x = misaligned(torch.rand(4, 4096, dtype=torch.float16, device=run_device()) * 0.001 + 1)
    assert x.is_contiguous() and x.data_ptr() % 16

    for op in (SumFwdOp(dim=-1), ProdFwdOp(dim=-1)):
        ref = reduction_reference(type(op).__name__, x, {"dim": -1})
        compare_outputs(op(x), ref, reduction_verification(torch.float16))


@pytest.mark.parametrize(
    "name, in_dtype, out_dtype",
    [
        pytest.param("sum", torch.bfloat16, torch.float32, marks=pytest.mark.smoke, id="sum-widen"),
        pytest.param("l2", torch.bfloat16, torch.float32, marks=pytest.mark.smoke, id="l2-widen"),
        pytest.param("sum", torch.float32, torch.float16, marks=pytest.mark.smoke, id="sum-narrow"),
        # The fold kernel's widened store, as sum's, under the product's combine.
        pytest.param(
            "prod", torch.bfloat16, torch.float32, marks=pytest.mark.full, id="prod-widen"
        ),
    ],
)
def test_dtype_casts_the_input_before_reducing(name, in_dtype, out_dtype) -> None:
    """``dtype`` casts the input first and is the output's, as in torch."""

    op = {
        "sum": SumFwdOp(dim=-1, dtype=out_dtype),
        "prod": ProdFwdOp(-1, dtype=out_dtype),
        "l2": VectorNormFwdOp(2, dim=-1, dtype=out_dtype),
    }[name]
    x = torch.rand(8, 512, device=run_device()).mul(0.01).add(0.995).to(in_dtype)
    params = {"dim": -1, "ord": 2, "dtype": str(out_dtype).removeprefix("torch.")}
    got = op(x)
    assert got.dtype == out_dtype
    want = reduction_reference(type(op).__name__, x, params, native=True)
    compare_outputs(got, want, reduction_verification(out_dtype))


_VARIANCE_DIMS = [
    pytest.param(-1, marks=pytest.mark.smoke, id="dim=int"),
    pytest.param((0, 2), marks=pytest.mark.full, id="dim=tuple"),
    pytest.param(None, marks=pytest.mark.full, id="dim=None"),
]
_VARIANCE_OPS = ["var", "std", "var_mean"]


def _check_variance(op_kind: str, x: torch.Tensor, dim, keepdim: bool, correction) -> None:
    op = _OPS[op_kind](dim=dim, correction=correction, keepdim=keepdim)
    check_reduction(op, x, dim=dim, keepdim=keepdim, correction=correction)


@pytest.mark.parametrize(
    "op_kind, dim",
    [
        pytest.param("var", -1, marks=pytest.mark.smoke, id="keepdim=True-dim=int-var"),
        pytest.param(
            "var_mean", (0, 2), marks=pytest.mark.smoke, id="keepdim=True-dim=tuple-var_mean"
        ),
        pytest.param(
            "var_mean", None, marks=pytest.mark.smoke, id="keepdim=True-dim=None-var_mean"
        ),
        pytest.param("var_mean", -1, marks=pytest.mark.full, id="keepdim=True-dim=int-var_mean"),
    ],
)
def test_the_variance_output_shape_matches_torch(op_kind, dim) -> None:
    """keepdim on each kernel, for one result and a pair; without keepdim the shapes are
    ``test_variance_over_an_unaligned_innermost_dim_matches_torch``'s."""
    torch.manual_seed(0)
    x = torch.randn(4, 8, 256, dtype=torch.float16, device=run_device())
    _check_variance(op_kind, x, dim, keepdim=True, correction=1)


@pytest.mark.parametrize("op_kind", _VARIANCE_OPS)
@pytest.mark.parametrize(
    "dim",
    [
        pytest.param(-1, marks=pytest.mark.smoke, id="rows"),
        pytest.param((0, 2), marks=pytest.mark.full, id="edge"),
    ],
)
def test_a_zero_correction_matches_torch(op_kind, dim) -> None:
    """The one ``correction`` that differs in kind: the denominator is ``N``, not ``N - c``;
    the rows kernel and the edge-axis merge each bake it in."""
    torch.manual_seed(0)
    x = torch.randn(4, 8, 256, dtype=torch.float16, device=run_device())
    _check_variance(op_kind, x, dim, keepdim=False, correction=0)


@pytest.mark.parametrize(
    "op_kind, shape, dim",
    [
        # The edge-axis path merges Welford partials.
        pytest.param("var", (4, 8, 256), (0, 2), marks=pytest.mark.smoke, id="edge"),
        # Padded rows, one tile and several: the pad is masked out of the centered sum.
        pytest.param("var", (4, 8, 255), -1, marks=pytest.mark.full, id="row"),
        pytest.param("var_mean", (4, 8, 255), -1, marks=pytest.mark.full, id="row-pair"),
        pytest.param("std", (4, 33000), -1, marks=pytest.mark.full, id="tiled-row"),
        pytest.param("var_mean", (4, 33000), -1, marks=pytest.mark.full, id="tiled-row-pair"),
    ],
)
def test_variance_keeps_a_large_mean_fp16(op_kind, shape, dim) -> None:
    """A mean far from zero, where a naive sum of squares would cancel."""
    torch.manual_seed(0)
    x = (torch.randn(*shape, dtype=torch.float16, device=run_device()) + 60.0).half()
    _check_variance(op_kind, x, dim, keepdim=False, correction=1)


@pytest.mark.parametrize("op_kind", _VARIANCE_OPS)
@pytest.mark.parametrize("dim", _VARIANCE_DIMS)
def test_variance_over_an_unaligned_innermost_dim_matches_torch(op_kind, dim) -> None:
    """255 flushes the masked-load boundary that a tile-multiple extent skips."""
    torch.manual_seed(0)
    x = torch.randn(4, 8, 255, dtype=torch.float16, device=run_device())
    _check_variance(op_kind, x, dim, keepdim=False, correction=1)


@pytest.mark.smoke
@pytest.mark.filterwarnings("ignore:.*degrees of freedom:UserWarning")
@pytest.mark.parametrize(
    "op_cls, correction",
    [(VarFwdOp, 0.5), (VarFwdOp, 2), (StdFwdOp, 2)],
    ids=["VarFwdOp-0.5", "VarFwdOp-2", "StdFwdOp-2"],
)
def test_a_fractional_or_excess_variance_correction_matches_torch(op_cls, correction) -> None:
    """torch divides by ``max(0, n - correction)``: a spread over no degrees of freedom is
    ``inf``, including one too small for the storage dtype, and no spread is NaN. Any
    correction of at least ``n`` takes the same branch."""
    x = torch.tensor([[0.0, 1e-4], [1.0, 1.0]], dtype=torch.float16, device=run_device())
    check_reduction(op_cls(dim=1, correction=correction), x, dim=1, correction=correction)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_the_arch_check_asks_about_the_input_s_device(monkeypatch) -> None:
    """Not whichever device is current: the two differ on a mixed-architecture host.

    A homogeneous host cannot show the wrong answer, so what is asserted is which device
    was asked about.
    """
    import tileops._utils as utils

    asked: list = []
    real = utils.device_facts

    def recording(index=None):
        asked.append(index)
        return real(index)

    # The call record carries the architecture the kernel is checked against.
    monkeypatch.setattr(utils, "device_facts", recording)

    x = torch.randn(4, 8, dtype=torch.float16, device=run_device())
    SumFwdOp(dim=-1)(x)

    assert asked, "the kernel declares supported_archs, so the call record must have probed"
    assert all(i == x.device.index for i in asked), asked
