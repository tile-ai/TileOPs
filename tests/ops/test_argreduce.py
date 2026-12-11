"""ArgmaxFwdOp and ArgminFwdOp: int64 indices, matched exactly against torch."""

import math

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.ops.reduction_helpers import check_reduction
from tests.workload_test_base import check
from tileops._kernels.reduction.call_spec import ArgreduceCall
from tileops._ops.reduction import ArgmaxFwdOp, ArgminFwdOp
from workloads.device import run_device
from workloads.numerics import compare_outputs
from workloads.reduction import ArgreduceCase, reduction_verification

_OPS = {"argmax": ArgmaxFwdOp, "argmin": ArgminFwdOp}


def _check(op_kind: str, x: torch.Tensor, dim, keepdim: bool = False) -> None:
    check_reduction(_OPS[op_kind](dim=dim, keepdim=keepdim), x, dim=dim, keepdim=keepdim)


def _row_cases() -> list:
    cases = [
        pytest.param(k, 128, 512, dtype, marks=pytest.mark.smoke)
        for k in _OPS
        for dtype in (torch.float32, torch.float16, torch.bfloat16)
    ]
    for k in _OPS:
        cases += [
            pytest.param(k, 2048, 4096, torch.bfloat16, marks=pytest.mark.full),
            pytest.param(k, 128, 300, torch.float16, marks=pytest.mark.full),
            # Regression: a block-per-row row within the register budget that does not
            # split into whole 16-byte vectors per thread failed to compile.
            pytest.param(k, 4, 4097, torch.float32, marks=pytest.mark.full),
        ]
    return cases


@pytest.mark.parametrize("op_kind, m, n, dtype", _row_cases())
def test_argreduce_rows(op_kind: str, m: int, n: int, dtype: torch.dtype) -> None:
    workload = ArgreduceCase(m, n, dtype, op_kind)
    check(workload, _OPS[op_kind](dim=-1), *workload.gen_inputs())


@pytest.mark.smoke
# argmin shares the op's view handling, and its row kernel is in test_argreduce_rows.
@pytest.mark.parametrize("op_kind", ["argmax"])
@pytest.mark.parametrize("view", ["strided", "1d", "4d"])
def test_argreduce_views(op_kind: str, view: str) -> None:
    """A strided view, a 1-D row, and leading axes folded into rows."""
    shape = {"strided": (128, 1024), "1d": (512,), "4d": (2, 4, 8, 512)}[view]
    x = torch.randn(*shape, dtype=torch.float16, device=run_device())
    _check(op_kind, x[:, :512] if view == "strided" else x, -1)


def _dim_case(slot: int, k: str, shape: tuple, dim: int, keepdim: bool, dtype, marks):
    return pytest.param(
        k,
        shape,
        dim,
        keepdim,
        dtype,
        marks=marks,
        id=f"{k}-shape{slot}-{dim}-{keepdim}-dtype{slot}",
    )


def _dim_cases() -> list:
    """The strided kernel at each dtype and with keepdim, then a long and a middle axis."""
    smoke, full = pytest.mark.smoke, pytest.mark.full
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    cases = [
        _dim_case(3 * i + j, k, (4, 8, 256), 0, False, dt, smoke)
        for i, k in enumerate(_OPS)
        for j, dt in enumerate(dtypes)
    ]
    cases.append(_dim_case(6, "argmax", (2, 4, 8, 256), 0, True, torch.float16, smoke))
    for k, base in (("argmax", 8), ("argmin", 11)):
        cases += [
            _dim_case(base, k, (512, 4, 32), 0, False, torch.float16, full),
            _dim_case(base + 1, k, (4, 32, 512), 1, False, torch.float16, full),
        ]
    return cases


@pytest.mark.parametrize("op_kind, shape, dim, keepdim, dtype", _dim_cases())
def test_argreduce_dim_and_keepdim(
    op_kind: str, shape: tuple, dim: int, keepdim: bool, dtype: torch.dtype
) -> None:
    _check(op_kind, torch.randn(*shape, dtype=dtype, device=run_device()), dim, keepdim)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="ArgmaxFwdOp")
@pytest.mark.smoke
def test_argmax_graph_replay() -> None:
    """DeepSeek-V4-Flash's greedy pick over one token's float32 logits."""
    check_replay(ArgreduceCase(1, 129280, torch.float32, "argmax"), ArgmaxFwdOp(dim=-1))


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("op_name", ["argmax", "argmin"])
def test_argreduce_signed_zero_breaks_to_lower_index(op_name: str, dtype: torch.dtype) -> None:
    """A row of alternating -0.0 and +0.0 is one tie, which index 0 has to win."""
    x = torch.zeros(8, 4096, dtype=dtype, device=run_device())
    x[:, ::2] = -0.0
    y = _OPS[op_name](dim=-1)(x)
    compare_outputs(y, torch.zeros_like(y), reduction_verification(y.dtype))


@pytest.mark.smoke
@pytest.mark.parametrize("op_kind", list(_OPS))
@pytest.mark.parametrize("dim", [[0, 1], (0, 1)], ids=["list", "tuple"])
def test_argreduce_rejects_multidim(op_kind: str, dim) -> None:
    """Argreduce ops take one int dim or None."""
    with pytest.raises((TypeError, ValueError)):
        _OPS[op_kind](dim=dim)


@pytest.mark.parametrize(
    "op_kind, shape, dtype",
    [
        # dtype dispatch on one 2D shape; the flatten of more axes is dtype-agnostic.
        *[
            pytest.param(k, (16, 64), dtype, marks=pytest.mark.smoke)
            for k in _OPS
            for dtype in (torch.float16, torch.bfloat16, torch.float32)
        ],
        pytest.param("argmax", (4, 8, 32), torch.float16, marks=pytest.mark.smoke),
    ],
)
def test_argreduce_dim_none(op_kind: str, shape: tuple, dtype: torch.dtype) -> None:
    """``dim=None`` indexes the flattened input; keepdim keeps every axis at size 1."""
    x = torch.randn(*shape, dtype=dtype, device=run_device())
    for keepdim in (False, True):
        _check(op_kind, x, None, keepdim)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("op_kind", "dtype"), [pytest.param("argmin", torch.bfloat16, id="argmin-dtype1")]
)
def test_argreduce_large_n(op_kind: str, dtype: torch.dtype) -> None:
    """The multi-CTA path supports the LM-head workload without tiling skips; argmax's is in
    test_argmax_wide_rows_under_tuning."""
    _check(op_kind, torch.randn(4, 102400, dtype=dtype, device=run_device()), -1)


@pytest.mark.smoke
def test_strided_stage_with_a_partial_last_step() -> None:
    """Five axis positions leave the last staging step partial. Float32: a 16-bit float
    this even is scanned in pairs, without staging."""
    x = torch.randn(5, 8, 256, dtype=torch.float32, device=run_device())
    for op_kind in _OPS:
        _check(op_kind, x, 0)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_strided_stage_16bit_one_output_a_thread() -> None:
    """One output a thread leaves no pair to scan, so a 16-bit call stages its tile; three axis
    positions leave the one staging step partial."""
    x = torch.randn(3, 8, 256, dtype=torch.float16, device=run_device())
    for op_kind, op_cls in _OPS.items():
        call = ArgreduceCall(
            shape=tuple(x.shape), axes=(0,), dtype=x.dtype, op_kind=op_kind, device=x.device
        )
        kernel = op_cls(dim=0).kernel_for("reduce", lambda call=call: call)
        kernel.init_config({"block_m": 256, "threads": 256})
        assert torch.equal(kernel(x), getattr(torch, op_kind)(x, 0))


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op_kind", ["argmax", "argmin"])
def test_argreduce_strided_pairs_semantics(op_kind: str, dtype: torch.dtype) -> None:
    """A 16-bit short strided axis is scanned two adjacent outputs a word: NaN of either sign
    wins, the first of several NaNs or equal values wins, -0 ties +0, and each lane of a word
    keeps its own answer. Column ``c`` carries the pattern ``c % 11``."""
    x = torch.randn(4, 8, 256, dtype=dtype, device=run_device())
    f = x.view(4, -1)
    pattern = torch.arange(f.shape[1], device=f.device) % 11
    f[:, pattern == 0] = 0.0
    f[0, pattern == 0] = -0.0
    f[1, pattern == 1] = float("nan")
    f[3, pattern == 2] = float("nan")
    f[0, pattern == 3] = -float("nan")
    f[3, pattern == 3] = float("nan")
    f[:, pattern == 4] = 1.0
    f[:, pattern == 5] = float("inf")
    f[:, pattern == 6] = -float("inf")
    f[3, pattern == 7] = 100
    f[3, pattern == 8] = -100
    f[0, pattern == 9] = 7
    f[3, pattern == 9] = 7
    _check(op_kind, x, 0)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype, shape, config",
    [
        # Pairs scanned: a 16-byte vector's worth of outputs a thread, 128 threads.
        (torch.float16, (4, 128, 4096), {"block_m": 1024, "threads": 128}),
        (torch.bfloat16, (2, 4, 6), {"block_m": 1024, "threads": 128}),
        # No pairs (float32, or an odd stride), a walk of 24 bytes: two outputs a thread over
        # 256 threads on every device.
        (torch.float32, (6, 128, 4096), {"block_m": 512, "threads": 256}),
        (torch.float16, (12, 129, 4095), {"block_m": 512, "threads": 256}),
    ],
)
def test_argreduce_strided_config(dtype: torch.dtype, shape: tuple, config: dict) -> None:
    """The strided program's pair scan keeps a 16-byte vector's worth of outputs in flight a
    thread at each axis position; calls it does not scan keep the two-outputs rule."""
    call = ArgreduceCall(shape=shape, axes=(0,), dtype=dtype, device=run_device())
    assert ArgmaxFwdOp(dim=0).kernel_for("reduce", lambda: call).config == config


@pytest.mark.smoke
@pytest.mark.parametrize("op_kind", ["argmax", "argmin"])
def test_argreduce_first_index_and_nan_semantics(op_kind: str) -> None:
    """Pair reduction preserves PyTorch's first-index and NaN behavior."""
    x = torch.tensor(
        [
            [1.0, float("nan"), 3.0, float("nan"), 3.0],
            [2.0, 2.0, -1.0, -1.0, 0.0],
        ],
        dtype=torch.float32,
        device=run_device(),
    )
    _check(op_kind, x, -1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op_kind", ["argmax", "argmin"])
@pytest.mark.parametrize(
    "m, n",
    [
        pytest.param(64, 8192, marks=pytest.mark.smoke),
        pytest.param(2048, 4096, marks=pytest.mark.full),
    ],
)
def test_argreduce_scanned_run_semantics(op_kind: str, m: int, n: int, dtype: torch.dtype) -> None:
    """A 16-bit row held whole as vectors is folded in pairs, its winner keyed: NaN of
    either sign wins, the first of several NaNs or equal values wins, and -0 ties +0.

    A thread holds ``c`` vectors of eight, ``n / c`` columns apart: the row's last element
    ends the last thread's run, and element ``n - n // c + 7`` ends thread 0's run, for each
    count ``c`` a block width gives.
    """
    x = torch.randn(m, n, dtype=dtype, device=run_device())
    x[0, n - 1] = float("nan")
    for row, chunks in enumerate((1, 2, 4, 8), start=1):
        x[row, n - n // chunks + 7] = float("nan")
    x[6, 100] = -float("nan")
    x[6, 3000] = float("nan")
    x[7] = 0.0
    x[7, ::2] = -0.0
    x[8, 9] = x[8, 2000] = 50
    x[8, 11] = x[8, 3000] = -50
    x[9, n - 1] = 100
    x[10, n - 1] = -100
    x[11, 0] = float("nan")
    x[11, n - 1] = float("nan")
    x[12] = float("inf")
    x[13] = -float("inf")
    x[14] = 1.0
    _check(op_kind, x, -1)


@pytest.mark.parametrize("op_kind", ["argmax", "argmin"])
@pytest.mark.parametrize("negative_first", [False, True])
@pytest.mark.parametrize(
    "n",
    [
        pytest.param(8, marks=pytest.mark.smoke),
        pytest.param(4096, marks=pytest.mark.full),
        pytest.param(40960, marks=pytest.mark.full),
    ],
)
def test_argreduce_ties_between_two_nans(op_kind: str, negative_first: bool, n: int) -> None:
    """Two NaNs tie, so the lower index wins — on every reduction layout.

    No float comparison can express this: every comparison between two NaNs is
    false, so an ordering that leans on them returns whichever lane merged
    first. The three row lengths select the warp, CTA and multi-CTA paths, and
    the NaNs sit far enough apart to land in different lanes. One NaN has its sign
    bit set, so a key that ranks NaN by its sign misses the tie.
    """
    x = torch.arange(1, n + 1, dtype=torch.float32, device=run_device())
    first, second = n // 4, n // 2
    x[first] = float("nan")
    x[second] = float("nan")
    signed = first if negative_first else second
    x.view(torch.int32)[signed] = -0x00400000  # 0xFFC00000: NaN with the sign bit set

    got = _OPS[op_kind](dim=-1)(x)
    assert got.item() == first, f"{op_kind} n={n}: got {got.item()}, expected {first}"


@pytest.mark.smoke
@pytest.mark.parametrize(
    "shape, dim, dtype",
    [
        ((4, 8, 256), 0, torch.float16),  # strided program, pairs scanned
        ((64, 8192), -1, torch.bfloat16),  # row program, run scanned
    ],
)
def test_argmin_scanned_paths_under_tuning(shape: tuple, dim: int, dtype: torch.dtype) -> None:
    """The tuner times the configs of both scanned programs."""
    x = torch.randn(*shape, dtype=dtype, device=run_device())
    op = ArgminFwdOp(dim=dim)
    op.request_tune()
    check_reduction(op, x, dim=dim)


@pytest.mark.parametrize(
    "tune",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
)
def test_argmax_wide_rows_under_tuning(tune: bool) -> None:
    """Rows wide enough to split across CTAs; the extremes sit in late chunks."""
    x = torch.randn(3, 65536, dtype=torch.float16, device=run_device())
    x[0, 65000] = 100.0
    x[1, 40000] = 100.0
    x[2, 64000] = float("nan")
    op = ArgmaxFwdOp(dim=-1)
    if tune:
        op.request_tune()
    check_reduction(op, x, dim=-1)


@pytest.mark.parametrize(
    "shape, dim",
    [
        pytest.param((64, 8192), -1, marks=pytest.mark.smoke, id="rows"),
        pytest.param((4, 128, 4096), 0, marks=pytest.mark.full, id="strided"),
    ],
)
def test_argmax_contiguous_input_off_a_vector_boundary(shape: tuple, dim: int) -> None:
    """A contiguous input starting one element past a 16-byte boundary matches torch."""
    x = torch.randn(math.prod(shape) + 1, dtype=torch.float16, device=run_device())[1:]
    x = x.view(shape)
    _check("argmax", x, dim)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "arch, m, n, key",
    [
        # Seven rows get a cluster each on SMs of their own; an eighth shares SMs.
        (90, 7, 32000, "argreduce_cluster"),
        (90, 8, 32000, "argreduce"),
        # The cluster serves rows the two-launch split also takes.
        (90, 4, 102400, "argreduce_cluster"),
        # A row whose cluster spans exceed the register budget splits across two launches.
        (90, 1, 2048 * 4096, "argreduce_split"),
        # A row one block holds as whole vectors, and a row a warp takes, do not split.
        (90, 4, 16384, "argreduce"),
        (90, 4, 4095, "argreduce"),
        # Without clusters, long rows split across two launches.
        (80, 4, 102400, "argreduce_split"),
    ],
)
def test_argreduce_cluster_dispatch(arch: int, m: int, n: int, key: str) -> None:
    """A row splits across a cluster while every row's cluster gets SMs of its own, one block
    cannot hold the row as whole vectors, and each CTA's span fits the register budget."""
    call = ArgreduceCall(
        shape=(m, n),
        axes=(1,),
        dtype=torch.bfloat16,
        arch=arch,
        sm_count=132,
        smem_budget=0,
        spread_clusters=7 if arch == 90 else 0,
        device=torch.device("cuda", 0),  # lint: device-literal allow: facts are stated
    )
    assert ArgmaxFwdOp(dim=-1).key_for("reduce", call) == key


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_argreduce_cluster_reads_the_device_spread() -> None:
    """The device's own spread_clusters is positive, so a few long rows take the cluster."""
    call = ArgreduceCall(shape=(4, 32000), axes=(1,), dtype=torch.bfloat16, device=run_device())
    assert call.spread_clusters > 0
    assert ArgmaxFwdOp(dim=-1).key_for("reduce", call) == "argreduce_cluster"


@pytest.mark.parametrize(
    "n",
    [
        pytest.param(50000, marks=pytest.mark.smoke),
        # Not whole vectors: the cluster streams scalars.
        pytest.param(50001, marks=pytest.mark.full),
        # Every span whole: no lane is masked.
        pytest.param(131072, marks=pytest.mark.full),
    ],
)
def test_argreduce_cluster_rows(n: int) -> None:
    """Rows split across a cluster. Nothing past the row's end enters the last CTA's span:
    neither the next row's maximum at column 0 nor a zero read in its place, which would win
    over row 0's negative values. A maximum tied across CTAs goes to the lower index, and a
    NaN in the last CTA's span wins."""
    x = torch.randn(4, n, dtype=torch.bfloat16, device=run_device())
    x[0] = -x[0].abs() - 1
    x[1, 0] = 100.0
    x[2, [n // 3, n - 1]] = 100.0
    x[3, n - 3] = float("nan")
    _check("argmax", x, -1)
