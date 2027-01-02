"""The H200 kernels behind pool calls: selection, tuning and internals."""

import pytest
import torch
import torch.nn.functional as F

from tests.workload_test_base import check
from tileops._utils import device_facts
from tileops.backend import BUILTIN
from tileops.contracts.pool import AvgPoolCall, MaxPoolCall
from tileops.pool import (
    AdaptiveAvgPool2dFwdOp,
    AdaptiveMaxPool2dFwdOp,
    AvgPool1dFwdOp,
    MaxPool2dFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.pool import (
    AvgPoolWorkload,
    MaxPoolWorkload,
)
from tileops_nvidia_h200.constants import SM_RESIDENT_BLOCKS
from tileops_nvidia_h200.pool.adaptive_avg_pool2d import (
    AdaptiveAvgPool2dKernel,
    AdaptiveAvgPool2dLanesKernel,
)
from tileops_nvidia_h200.pool.adaptive_max_pool2d import (
    AdaptiveMaxPool2dKernel,
    AdaptiveMaxPool2dRegisterKernel,
)
from tileops_nvidia_h200.pool.avg_pool1d import AvgPool1dKernel
from tileops_nvidia_h200.pool.avg_pool1d_register import AvgPool1dRegisterKernel
from tileops_nvidia_h200.pool.max_pool2d import MaxPool2dKernel, MaxPool2dWarpKernel


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "l_in, kernel_l, stride_l, pad_l, dtype",
    [
        pytest.param(33, 3, 2, 1, torch.float16, id="33-3-2-1-dtype6", marks=pytest.mark.smoke),
        pytest.param(30, 4, 4, 2, torch.bfloat16, id="30-4-4-2-dtype5", marks=pytest.mark.smoke),
        pytest.param(
            28000,
            12000,
            4001,
            0,
            torch.float16,
            id="28000-12000-4001-0-dtype3",
            marks=pytest.mark.full,
        ),
        pytest.param(127, 7, 3, 3, torch.bfloat16, id="127-7-3-3-dtype4", marks=pytest.mark.full),
    ],
)
def test_avg_pool1d_staged_windows_match_the_reference(
    l_in: int, kernel_l: int, stride_l: int, pad_l: int, dtype: torch.dtype
) -> None:
    """Rows, strides and padding the register kernel refuses move the staging boundaries,
    including a window too wide to stage at 128 outputs."""
    workload = AvgPoolWorkload(1, kernel_l, stride_l, pad_l, False, True, None, dtype)
    op = AvgPool1dFwdOp(kernel_size=kernel_l, stride=stride_l, padding=pad_l, target=BUILTIN)
    check(workload, op, *workload.gen_inputs(1, 1, l_in))
    assert [type(k) for k in op.iter_kernels()] == [AvgPool1dKernel]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "rows, l_in, kernel_l, stride_l, pad_l, ceil_mode, count_include_pad, dtype, offset",
    [
        pytest.param(
            (2, 3),
            4096,
            3,
            2,
            1,
            False,
            True,
            torch.float16,
            0,
            id="s2-pad-before-fp16",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 3),
            1024,
            3,
            1,
            1,
            False,
            True,
            torch.float32,
            0,
            id="s1-pad-both-sides-fp32",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 3),
            512,
            4,
            4,
            0,
            False,
            True,
            torch.bfloat16,
            0,
            id="s4-one-output-a-load-bf16",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 3),
            2048,
            4,
            2,
            1,
            True,
            False,
            torch.bfloat16,
            0,
            id="uncounted-pad-both-edges-bf16",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (2, 3),
            8,
            3,
            2,
            0,
            True,
            True,
            torch.float32,
            0,
            id="ceil-window-past-the-row-fp32",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (2, 3),
            4096,
            3,
            2,
            1,
            False,
            True,
            torch.float16,
            1,
            id="misaligned-fp16",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (2, 3),
            1024,
            5,
            4,
            0,
            False,
            True,
            torch.float32,
            0,
            id="s4-reach-past-the-load-fp32",
            marks=pytest.mark.full,
        ),
        # Two 16-bit elements a side, each side one 4-byte load.
        pytest.param(
            (2, 3),
            1024,
            5,
            1,
            2,
            False,
            True,
            torch.bfloat16,
            0,
            id="s1-two-each-side-bf16",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (2, 3),
            4096,
            5,
            2,
            2,
            False,
            False,
            torch.float16,
            0,
            id="uncounted-two-before-one-after-fp16",
            marks=pytest.mark.full,
        ),
        # Rows of 256 runs fill a row-grid block, so only the grid's y axis takes the launch
        # off the row grid.
        pytest.param(
            (1, 65536),
            1024,
            3,
            2,
            1,
            False,
            True,
            torch.float32,
            0,
            id="rows-past-the-grid-y-axis-fp32",
            marks=pytest.mark.full,
        ),
        # 2**19 rows of 4096: 2**31 elements, an extent one past INT32_MAX. Costs 8 GiB.
        pytest.param(
            (1, 2**19),
            4096,
            3,
            2,
            1,
            False,
            True,
            torch.float16,
            0,
            id="int32-max-plus-one-elements-fp16",
            marks=pytest.mark.full,
        ),
    ],
)
def test_avg_pool1d_windows_read_into_registers(
    rows: tuple[int, int],
    l_in: int,
    kernel_l: int,
    stride_l: int,
    pad_l: int,
    ceil_mode: bool,
    count_include_pad: bool,
    dtype: torch.dtype,
    offset: int,
) -> None:
    """Windows a 16-byte load covers whole outputs of, read with the elements they reach
    past it on either side and divided as torch divides, so the result matches it bit for
    bit: a window the row's edge cuts divides by the positions it counts. A thread past a
    row's last run stores nothing; more rows than the grid's y axis holds, and an input of
    2**31 elements, are served too, as is an input starting ``offset`` elements into its
    storage."""
    n, c_in = rows
    storage = torch.randn(offset + n * c_in * l_in, device=run_device(), dtype=dtype)
    x = storage[offset:].view(n, c_in, l_in)
    op = AvgPool1dFwdOp(
        kernel_size=kernel_l,
        stride=stride_l,
        padding=pad_l,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        target=BUILTIN,
    )
    # Tuning compiles through TileLang's autotuner, which refuses a builder that closes over
    # anything but scalars.
    op.request_tune()
    out = op(x)
    expected = F.avg_pool1d(x, kernel_l, stride_l, pad_l, ceil_mode, count_include_pad)
    assert [type(k) for k in op.iter_kernels()] == [AvgPool1dRegisterKernel]
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape, kernel_l, stride_l, pad_l, kernel_type",
    [
        # The fixture's fp16 smoke shape.
        pytest.param(
            (2, 64, 512),
            3,
            2,
            1,
            AvgPool1dRegisterKernel,
            id="fixture-shape-register",
            marks=pytest.mark.smoke,
        ),
        # One row of 2**31 elements: the last window ends at 2**31. Costs 6 GiB.
        pytest.param(
            (1, 1, 2**31),
            3,
            2,
            1,
            AvgPool1dRegisterKernel,
            id="row-of-2-31-elements-register",
            marks=pytest.mark.full,
        ),
        # A row past 2**31 elements: loads, windows and stores start past INT32_MAX. Costs 6 GiB.
        pytest.param(
            (1, 1, 2**31 + 16),
            3,
            2,
            1,
            AvgPool1dRegisterKernel,
            id="row-past-2-31-elements-register",
            marks=pytest.mark.full,
        ),
        # A window reaching three 16-bit elements before a load is staged in shared memory.
        # Costs 6 GiB.
        pytest.param(
            (1, 1, 2**31),
            7,
            2,
            3,
            AvgPool1dKernel,
            id="row-of-2-31-elements-staged",
            marks=pytest.mark.full,
        ),
        # Stride 1 and padding give each row one output more than its input: 2**31 outputs
        # from fewer than 2**31 inputs, so the output alone takes int64 extents. Costs 8 GiB.
        pytest.param(
            (1, 2, 2**30 - 1),
            2,
            1,
            1,
            AvgPool1dKernel,
            id="output-of-2-31-elements-staged",
            marks=pytest.mark.full,
        ),
        # Stride 1 past 2**31 elements: output indices pass INT32_MAX. Costs 12 GiB.
        pytest.param(
            (1, 1, 2**31 + 8),
            7,
            1,
            3,
            AvgPool1dKernel,
            id="row-past-2-31-elements-staged",
            marks=pytest.mark.full,
        ),
    ],
)
def test_avg_pool1d_divides_each_end_of_the_row(
    shape: tuple[int, int, int],
    kernel_l: int,
    stride_l: int,
    pad_l: int,
    kernel_type: type,
) -> None:
    """The windows at each end of a row divide by the positions they count, also where the
    last window's end passes INT32_MAX. torch pools a row of 2**31 elements to zeros, so
    each end is checked against torch on a slice of at most 1024 elements, dropping the
    windows the slice, not the row, cuts."""
    edge = min(shape[-1], 1024)
    x = torch.randn(*shape, device=run_device(), dtype=torch.float16)
    op = AvgPool1dFwdOp(
        kernel_size=kernel_l,
        stride=stride_l,
        padding=pad_l,
        count_include_pad=False,
        target=BUILTIN,
    )
    out = op(x)
    assert [type(k) for k in op.iter_kernels()] == [kernel_type]

    def pool(part: torch.Tensor) -> torch.Tensor:
        return F.avg_pool1d(part, kernel_l, stride_l, pad_l, False, False)

    # Head windows ending inside the slice; tail windows starting inside it.
    head = pool(x[..., :edge])[..., : (edge + pad_l - kernel_l) // stride_l + 1]
    tail = pool(x[..., -edge:])[..., -(-pad_l // stride_l) :]
    torch.testing.assert_close(out[..., : head.shape[-1]], head, rtol=0, atol=0)
    torch.testing.assert_close(out[..., -tail.shape[-1] :], tail, rtol=0, atol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_avg_pool1d_refuses_an_output_row_of_2_31_from_a_shorter_input_row() -> None:
    """Stride 1 and padding make a row of 2**31 - 1 inputs pool to 2**31 outputs, which
    TileLang's int32 literals for the shorter input row cannot lower; no kernel serves it."""
    call = AvgPoolCall(
        n=1, c_in=1, size=(2**31 - 1,), window=(2,), stride=(1,), pad=(1,), dtype=torch.float16
    )
    assert "2**31" in AvgPool1dKernel.refusal(call)
    assert AvgPool1dRegisterKernel.refusal(call) is not None


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_avg_pool1d_register_refuses_groups_past_its_int32_thread_index() -> None:
    """The register kernel's one-axis grid indexes a thread a group of outputs in int32, so
    a call of more rows than grid y holds whose groups and one more block pass 2**31 - 1
    goes to AvgPool1dKernel."""
    # fp16, kernel 2, stride 2: four outputs a group, 16385 groups a row, 2**31 + 2**17 in all.
    call = AvgPoolCall(
        n=1,
        c_in=131072,
        size=(131080,),
        window=(2,),
        stride=(2,),
        pad=(0,),
        dtype=torch.float16,
    )
    assert "groups of outputs" in AvgPool1dRegisterKernel.refusal(call)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_avg_pool1d_register_serves_one_row_past_int32_groups_one_run_a_thread() -> None:
    """A row of 2**31 groups of 4-byte stores would pair runs on the one-axis grid, whose
    int32 thread index cannot hold them; it takes one run a thread on the row grid."""
    # fp16, kernel 5, stride 4, padding 2: two outputs (4 bytes) a group, 2**31 groups.
    call = AvgPoolCall(
        n=1, c_in=1, size=(2**34,), window=(5,), stride=(4,), pad=(2,), dtype=torch.float16
    )
    assert AvgPool1dRegisterKernel.refusal(call) is None
    # An input of 2**34 elements is too large to run the op on.
    config = AvgPool1dRegisterKernel(call).config  # 2**34 input
    assert (config["flat"], config["runs"]) == (False, 1)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "case",
    [
        pytest.param("sub-wave", id="sub-wave-one-block-an-sm", marks=pytest.mark.smoke),
        pytest.param("widest", id="widest-blocks-one-an-sm", marks=pytest.mark.full),
        pytest.param(
            "past-one-block-an-sm", id="past-one-block-an-sm-row-grid", marks=pytest.mark.full
        ),
        pytest.param("short-rows", id="short-rows-one-axis", marks=pytest.mark.full),
        pytest.param(
            "short-rows-resident", id="short-rows-all-resident-row-grid", marks=pytest.mark.full
        ),
        pytest.param(
            "full-rows-past-residency",
            id="full-rows-past-residency-row-grid",
            marks=pytest.mark.full,
        ),
    ],
)
def test_avg_pool1d_register_launch_fills_each_sm_once(case: str) -> None:
    """Where the row grid puts a second block on some SM, a launch that one block an SM of
    at most 1024 threads covers runs as one block an SM of the fewest whole warps that cover
    it. Another runs 128-thread blocks along each row, unless the row grid has more blocks
    than the SMs hold at once and a row leaves so many of a block's threads idle that the
    blocks an SM holds cannot fill it: then its blocks span rows on one grid axis."""
    facts = device_facts(run_device().index)
    sm_count = facts.sm_count
    # Row-grid blocks the SMs hold at once.
    resident = sm_count * SM_RESIDENT_BLOCKS[facts.arch]
    # fp32 input, kernel 2, stride 2: one thread a 16-byte run of four values, l_in // 4 runs
    # a row.
    shape = {
        # Rows of 64 runs; one block an SM covers both launches, so the row grid's fill does
        # not decide them. Four rows an SM and one more: an SM's share is 8 warps and part of
        # a ninth, which takes a whole warp.
        "sub-wave": (1, sm_count * 4 + 1, 256),
        "widest": (1, sm_count * 16, 256),
        # Rows of 128 runs fill a row-grid block, so the blocks an SM holds fill it on every
        # supported architecture.
        "past-one-block-an-sm": (1, sm_count * 8 + 1, 512),
        "full-rows-past-residency": (1, resident + 1, 512),
        # Rows of 8 runs: past what one block an SM covers and the blocks the SMs hold at
        # once, and as many rows as SMs.
        "short-rows": (1, sm_count * 128 + 8, 32),
        "short-rows-resident": (1, sm_count, 32),
    }[case]
    launch = {
        "sub-wave": {"flat": True, "threads": 288},
        "widest": {"flat": True, "threads": 1024},
        "past-one-block-an-sm": {"flat": False, "threads": 128},
        "short-rows": {"flat": True, "threads": 128},
        "short-rows-resident": {"flat": False, "threads": 128},
        "full-rows-past-residency": {"flat": False, "threads": 128},
    }[case]
    op = AvgPool1dFwdOp(kernel_size=2, stride=2, target=BUILTIN)
    x = torch.randn(*shape, device=run_device(), dtype=torch.float32)
    out = op(x)
    (kernel,) = op.iter_kernels()
    assert type(kernel) is AvgPool1dRegisterKernel
    assert {key: kernel.config[key] for key in launch} == launch
    torch.testing.assert_close(out, F.avg_pool1d(x, 2, 2), rtol=0, atol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_avg_pool1d_register_reads_a_side_in_one_load_of_at_most_4_bytes() -> None:
    """The register kernel reads the elements a window reaches past a load on one side as
    one load of at most 4 bytes, so a side of two fp32 elements goes to AvgPool1dKernel
    while one of two 16-bit elements does not."""
    call = AvgPoolCall(
        n=1, c_in=8, size=(1024,), window=(5,), stride=(2,), pad=(2,), dtype=torch.float32
    )
    assert "at most 4 bytes" in AvgPool1dRegisterKernel.refusal(call)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "case",
    [
        pytest.param("paired", id="narrow-store-paired", marks=pytest.mark.smoke),
        pytest.param("covered", id="narrow-store-one-block-an-sm-covers", marks=pytest.mark.full),
        pytest.param("wide-store", id="wide-store-one-run", marks=pytest.mark.full),
    ],
)
def test_avg_pool1d_register_pairs_runs_of_narrow_stores(case: str) -> None:
    """A thread pools two runs half the launch apart where a run's outputs take at most 4
    bytes and one block an SM cannot cover the launch at two runs a thread; otherwise one
    run. An odd number of runs leaves the last thread's second run past the end, which it
    reads and does not store. The paired case spans three rows, so a thread's second run
    lies in another row, and divides by the positions it counts."""
    facts = device_facts(run_device().index)
    # One block an SM covers sm_count * 1024 threads, so 2 * sm_count * 1024 runs at two
    # runs a thread.
    covered_runs = 2 * facts.sm_count * 1024
    # Three rows whose runs total an odd count above covered_runs.
    row_runs = (covered_runs // 3 + 1) | 1
    # (dtype, kernel, stride, padding, runs in the one row): a run is 16 bytes.
    window = {
        # fp16, kernel 5, stride 4, padding 2: two outputs (4 bytes) a run of 8 elements.
        "paired": (torch.float16, 5, 4, 2, row_runs),
        "covered": (torch.float16, 5, 4, 2, covered_runs),
        # fp32, kernel 3, stride 2, padding 1: two outputs (8 bytes) a run of 4 elements.
        "wide-store": (torch.float32, 3, 2, 1, covered_runs + 1),
    }[case]
    dtype, kernel_l, stride_l, pad_l, runs = window
    launch = {
        "paired": {"runs": 2, "flat": True},
        "covered": {"runs": 1},
        "wide-store": {"runs": 1},
    }[case]
    run = 16 // dtype.itemsize
    rows = 3 if case == "paired" else 1
    shape = (1, rows, runs * run)
    counted = case != "paired"
    workload = AvgPoolWorkload(1, kernel_l, stride_l, pad_l, False, counted, None, dtype)
    (x,) = workload.gen_inputs(*shape)
    op = AvgPool1dFwdOp(
        kernel_size=kernel_l,
        stride=stride_l,
        padding=pad_l,
        count_include_pad=counted,
        target=BUILTIN,
    )
    check(workload, op, x)
    (kernel,) = op.iter_kernels()
    assert type(kernel) is AvgPool1dRegisterKernel
    assert {key: kernel.config[key] for key in launch} == launch


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "rows, l_in, dtype",
    [
        # 65536 rows: one more than the grid's y axis holds.
        pytest.param(
            (64, 1024),
            64,
            torch.float16,
            id="rows-past-the-grid-y-axis-fp16",
            marks=pytest.mark.smoke,
        ),
        # 32768 rows of 65536: 2**31 elements, an extent one past INT32_MAX, in rows the
        # grid's y axis holds. Costs 8 GiB.
        pytest.param(
            (1, 32768),
            65536,
            torch.float16,
            id="int32-max-plus-one-elements-fp16",
            marks=pytest.mark.full,
        ),
        # 2**31 rows of one element: one block a row, one more than grid x holds. Costs 9 GiB.
        pytest.param(
            (2, 2**30),
            1,
            torch.float16,
            id="blocks-past-the-grid-x-axis-fp16",
            marks=pytest.mark.full,
        ),
    ],
)
def test_avg_pool1d_staged_kernel_launch_limits(
    rows: tuple[int, int], l_in: int, dtype: torch.dtype
) -> None:
    """A window reaching three 16-bit elements before a load is staged in shared memory;
    more rows than the grid's y axis holds, more tiles than grid x holds, and an input of
    2**31 elements, pool like torch. Torch is run a batch entry at a time, under its own
    int32 limit."""
    x = torch.randn(*rows, l_in, device=run_device(), dtype=dtype)
    op = AvgPool1dFwdOp(kernel_size=7, stride=2, padding=3, target=BUILTIN)
    out = op(x)
    assert [type(k) for k in op.iter_kernels()] == [AvgPool1dKernel]
    for n in range(x.shape[0]):
        torch.testing.assert_close(out[n], F.avg_pool1d(x[n], 7, 2, 3), rtol=0, atol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "height,width,dtype",
    [
        pytest.param(33, 33, torch.bfloat16, marks=pytest.mark.smoke, id="bf16-half-warp"),
        pytest.param(55, 55, torch.float16, marks=pytest.mark.smoke, id="fp16-warp-window"),
        pytest.param(47, 63, torch.bfloat16, marks=pytest.mark.full, id="bf16-warp-window"),
    ],
)
def test_warp_pool_odd_rectangle_and_nan(height, width, dtype):
    x = torch.randn(2, 3, height, width, device=run_device(), dtype=dtype)
    x[:, :, -1, -1] = float("nan")
    op = MaxPool2dFwdOp(3, stride=2, ceil_mode=True, target=BUILTIN)
    check(MaxPoolWorkload(2, 3, 2, 0, 1, True, dtype), op, x)
    (kernel,) = op.iter_kernels()
    assert type(kernel) is MaxPool2dWarpKernel


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_max_pool2d_warp_refuses_mixed_extents() -> None:
    """A 33-wide axis is served only when both axes are 33; 33 by 63 goes to the fallback."""
    call = MaxPoolCall(
        n=2,
        c_in=3,
        size=(33, 63),
        window=(3, 3),
        stride=(2, 2),
        pad=(0, 0),
        dilation=(1, 1),
        ceil_mode=True,
        dtype=torch.bfloat16,
    )
    assert MaxPool2dWarpKernel.refusal(call) is not None


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_max_pool2d_65x65_bf16_default_config():
    """An unpadded 3x3 stride-2 BF16 pool on 65x65 takes MaxPool2dKernel's tile_h=8 default."""
    x = torch.randn(1, 1, 65, 65, device=run_device(), dtype=torch.bfloat16)
    op = MaxPool2dFwdOp(3, stride=2, target=BUILTIN)
    check(MaxPoolWorkload(2, 3, 2, 0, 1, False, torch.bfloat16), op, x)
    (kernel,) = op.iter_kernels()
    assert type(kernel) is MaxPool2dKernel
    assert kernel.config == {"block_m": 128, "threads": 128, "tile_h": 8, "tile_w": 1}


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_adaptive_avg_pool2d_lanes_follow_window_and_device() -> None:
    """A bin splits over lanes while a lane reads past one full-width access and the grid does not fill the device."""
    facts = device_facts(run_device().index)
    resident = facts.sm_count * facts.threads_per_sm
    cases = [
        ((1, 4, 7, 7), (1, 1), AdaptiveAvgPool2dLanesKernel, 8),
        ((1, resident // 2, 7, 7), (1, 1), AdaptiveAvgPool2dLanesKernel, 2),
        ((1, 4, 8, 8), (8, 1), AdaptiveAvgPool2dKernel, 1),
        ((1, resident, 7, 7), (1, 1), AdaptiveAvgPool2dKernel, 1),
    ]
    for shape, size, implementation, lanes in cases:
        op = AdaptiveAvgPool2dFwdOp(output_size=size, target=BUILTIN)
        op(torch.randn(shape, device=run_device(), dtype=torch.float16))
        (kernel,) = op.iter_kernels()
        assert type(kernel) is implementation, (shape, size)
        assert kernel.config.get("lanes", 1) == lanes, (shape, size)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    "h_in, implementation",
    [
        pytest.param(7, AdaptiveMaxPool2dRegisterKernel, id="7x7-registers"),
        pytest.param(28, AdaptiveMaxPool2dKernel, id="28x28-staged"),
    ],
)
def test_adaptive_max_pool2d_global_lane_run_selects_kernel(h_in: int, implementation) -> None:
    """A global pool reads planes into registers while a lane's run is at most 32 bytes."""
    op = AdaptiveMaxPool2dFwdOp(output_size=(1, 1), target=BUILTIN)
    op(torch.randn(1, 4, h_in, h_in, device=run_device(), dtype=torch.float16))
    assert [type(k) for k in op.iter_kernels()] == [implementation]
