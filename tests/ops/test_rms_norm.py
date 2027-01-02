"""Tests for RMSNorm and fused-add RMSNorm."""

import re

import pytest
import torch
import torch.nn.functional as F

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import FixtureBase, check, misaligned
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN, SM_RESIDENT_BLOCKS
from tileops._kernels.kernel_base import Kernel
from tileops._ops.norm.fused_add_rms_norm import FusedAddRMSNormFwdOp
from tileops._ops.norm.rms_norm import RMSNormFwdOp
from tileops._utils import device_facts
from tileops.backend import OpNotAvailableError
from tileops.backend._dispatch import device_facts_of
from tileops.contracts.norm import RMSNormCall
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import (
    FusedAddRMSNormRoundingCall,
    FusedAddRMSNormWorkload,
    FusedAddRMSNormZeroCenteredOffsetWorkload,
    NormCall,
    RMSNormGroupedCall,
    RMSNormGroupedOffsetCall,
    RMSNormWorkload,
    RMSNormZeroCenteredOffsetWorkload,
    normalization_verification,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.norm import rms_norm_staged
from tileops_nvidia_h200.norm.rms_norm import (
    RMSNormPairedKernel,
    RMSNormTwoPassKernel,
    _two_pass_shape,
    paired_width,
)
from tileops_nvidia_h200.tiling import ALIGNMENT

register_compile_contract(RMSNormFwdOp)


class RMSNormFixture(FixtureBase):
    PARAMS = [
        (
            "m, n, dtype",
            [
                # Standard aligned shapes; bf16 stands for both 2-byte dtypes past smoke.
                pytest.param(
                    1024,
                    4096,
                    torch.float16,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="norm")],
                ),
                pytest.param(1024, 4096, torch.bfloat16, marks=pytest.mark.smoke),
                # The held row on SM90, read twice on SM80
                pytest.param(
                    8192, 8192, torch.bfloat16, marks=pytest.mark.full, id="8192-8192-dtype3"
                ),
                # Non-aligned N: the padded fragment
                pytest.param(
                    1024, 3000, torch.bfloat16, marks=pytest.mark.full, id="1024-3000-dtype4"
                ),
                # One wave of row pairs on SM90, the held row on SM80
                pytest.param(
                    2048, 5120, torch.bfloat16, marks=pytest.mark.full, id="2048-5120-dtype5"
                ),
                # A short unaligned row: several share a block, with a tail block.
                pytest.param(17, 96, torch.bfloat16, marks=pytest.mark.full, id="17-96-dtype7"),
                # Rows a group of a warp's lanes holds, with a tail; 64 rows of 2048, which a
                # block a row holds on a device of at least 64 SMs; and a row read twice.
                pytest.param(33, 256, torch.float16, marks=pytest.mark.full, id="33-256-dtype8"),
                pytest.param(64, 2048, torch.bfloat16, marks=pytest.mark.full, id="64-2048-dtype9"),
                pytest.param(4, 32768, torch.float16, marks=pytest.mark.full, id="4-32768-dtype10"),
                # One row past 2**30 elements: the int64 paired, two-pass and streaming programs.
                pytest.param(
                    2**18 + 1, 4096, torch.bfloat16, marks=pytest.mark.full, id="past-int32-paired"
                ),
                pytest.param(
                    32769, 32768, torch.bfloat16, marks=pytest.mark.full, id="past-int32-two-pass"
                ),
                pytest.param(
                    513, 2**21, torch.bfloat16, marks=pytest.mark.full, id="past-int32-streaming"
                ),
            ],
        ),
    ]


@RMSNormFixture
def test_rms_norm_op(m: int, n: int, dtype: torch.dtype) -> None:
    workload = RMSNormWorkload(m, n, dtype)
    op = RMSNormFwdOp(normalized_shape=(n,))
    check(workload, op, *workload.gen_inputs())


def _view(view: str, n: int, dtype: torch.dtype) -> torch.Tensor:
    """A strided ``(1024, n)`` view, or a ``(2, 512, n)`` input whose leading axes fold."""
    if view == "strided":
        return torch.randn(1024, 2 * n, dtype=dtype, device=run_device())[:, :n]
    return torch.randn(2, 512, n, dtype=dtype, device=run_device())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "view, dtype", [("strided", torch.float16), ("3d", torch.bfloat16)], ids=["strided", "3d"]
)
def test_rms_norm_views(view: str, dtype: torch.dtype) -> None:
    n = 4096
    x = _view(view, n, dtype)
    weight = torch.randn(n, dtype=dtype, device=run_device())
    check(RMSNormWorkload(x.numel() // n, n, dtype), RMSNormFwdOp(normalized_shape=(n,)), x, weight)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="RMSNormFwdOp")
@pytest.mark.parametrize(
    "T, B, n, row",
    [
        pytest.param("float16", 1024, 4096, {}, marks=pytest.mark.smoke, id="fp16"),
        pytest.param(
            "bfloat16",
            3,
            10240,
            {"zero_centered": True, "group_size": 2560},
            marks=pytest.mark.smoke,
            id="grouped",
        ),
        *(
            pytest.param("bfloat16", *case, marks=pytest.mark.full, id=f"deepseek-v4-flash-{name}")
            for name, *case in (
                ("hidden", 1, 4096, {}),
                ("query-lora", 1, 1024, {}),
                ("kv", 1, 512, {}),
                ("indexer-entry", 1, 128, {}),
                ("query-heads", 64, 512, {"some": []}),
            )
        ),
        pytest.param(
            "bfloat16", 1, 5120, {"zero_centered": True}, marks=pytest.mark.full, id="qwen3.8-27b"
        ),
    ],
)
def test_rms_norm_graph_replay(T, B, n, row) -> None:
    """Replay consumes changed input and weight contents at their captured addresses."""
    row = {"eps": 1e-6, "some": ["weight"], **row}
    call = manifest_call("RMSNormFwdOp", {"T": T}, B=[B], normalized_shape=[n], **row)
    check_replay(NormCall(call), RMSNormFwdOp(**call.arguments()))


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_a_cold_op_traces_fullgraph_and_matches_eager() -> None:
    """Cold is the whole contract: a warm op has nothing left for dynamo to trace into."""
    op = RMSNormFwdOp(normalized_shape=(4096,))
    x = torch.randn(64, 4096, dtype=torch.float16, device=run_device())
    weight = torch.randn(4096, dtype=torch.float16, device=run_device())

    assert torch.equal(torch.compile(op, fullgraph=True)(x, weight), op(x, weight))


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_the_traced_graph_holds_only_this_ops_operator() -> None:
    """The node is the op's, so replacing the kernel cannot change the graph."""
    op = RMSNormFwdOp(normalized_shape=(256,))
    x = torch.randn(8, 256, dtype=torch.float16, device=run_device())
    weight = torch.randn(256, dtype=torch.float16, device=run_device())

    assert_op_owns_graph_nodes(op, x, weight)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_a_non_contiguous_input_compiles_to_the_shape_the_fake_promised() -> None:
    """The fake speaks before the body normalizes contiguity, so it promises contiguous."""
    op = RMSNormFwdOp(normalized_shape=(256,))
    x = torch.randn(8, 512, dtype=torch.float16, device=run_device())[:, ::2]
    weight = torch.randn(256, dtype=torch.float16, device=run_device())
    assert not x.is_contiguous()

    output = torch.compile(op, fullgraph=True)(x, weight)

    assert output.is_contiguous()
    assert torch.equal(output, op(x, weight))


@pytest.mark.smoke
def test_an_unaligned_row_comes_back_contiguous() -> None:
    """A row width that is not a multiple of the alignment still returns a contiguous output."""
    x = torch.randn(3, 96, dtype=torch.float16, device=run_device())
    assert RMSNormFwdOp(normalized_shape=(96,))(x).is_contiguous()


@pytest.mark.smoke
def test_no_weight_and_no_eps_match_torch() -> None:
    """An absent weight scales by one; ``eps=None`` is torch's float32 machine epsilon."""
    x = torch.full((2, 4), 1e-3, dtype=torch.float16, device=run_device())
    compare_outputs(
        RMSNormFwdOp(normalized_shape=(4,))(x),
        F.rms_norm(x, [4]),
        normalization_verification("RMSNormFwdOp", x.dtype),
    )


@pytest.mark.parametrize(
    "n,many_rows",
    [
        # Warp rows four rows a warp at 256; a held row; a row of 32768 read twice.
        pytest.param(256, False, marks=pytest.mark.smoke),
        pytest.param(8192, False, marks=pytest.mark.smoke),
        pytest.param(32768, False, marks=pytest.mark.smoke),
        # Warp rows at three vectors a lane, at two with the second row of the last lane group
        # past the end, and at the bound 2048 past one row an SM, weighted; a row of 12288 held
        # in registers at most four rows an SM and read twice past them, weighted; the fragment
        # body just past the warp-row bound; and the widest row read twice one vector a thread
        # at a time, weighted.
        pytest.param(768, False, marks=pytest.mark.full),
        pytest.param(512, False, marks=pytest.mark.full),
        pytest.param(2048, True, marks=pytest.mark.full),
        pytest.param(12288, False, marks=pytest.mark.full),
        pytest.param(12288, True, marks=[pytest.mark.full, pytest.mark.in_tree_kernels]),
        pytest.param(2304, False, marks=pytest.mark.full),
        pytest.param(16384, True, marks=[pytest.mark.full, pytest.mark.in_tree_kernels]),
    ],
)
def test_tuned_rms_norm_in_each_row_body(n: int, many_rows: bool) -> None:
    """Each body a row width and row count select is right tuned; the launches of more than
    four rows an SM carry a weight, the others scale by one."""
    rows = 4 * device_facts_of(torch.device(run_device())).sm_count + 1 if many_rows else 5
    workload = RMSNormWorkload(rows, n, torch.bfloat16)
    x, weight = workload.gen_inputs()
    op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6)
    op.request_tune()
    # The tune runs after the first launch, so check compares the tuned program.
    op(x, weight if many_rows else None)
    check(workload, op, x, weight if many_rows else None)


@pytest.mark.parametrize(
    "m, n",
    [
        # A held row; warp rows with a lane group past the last row; rows of the fragment body
        # sharing a block.
        pytest.param(5, 8192, marks=pytest.mark.smoke),
        pytest.param(33, 256, marks=pytest.mark.full),
        pytest.param(17, 96, marks=pytest.mark.full),
        # The int64 warp-row, fragment and held-row programs: one row past 2**30 elements, and
        # for the fragment body past 2**31, where an int32 offset would wrap.
        pytest.param(2**20 + 1, 1024, marks=pytest.mark.full, id="past-int32-warp-rows"),
        pytest.param(
            2**19 + 1,
            4096,
            marks=[pytest.mark.full, pytest.mark.large_memory],
            id="past-int32-fragment",
        ),
        pytest.param(2**17 + 1, 8192, marks=pytest.mark.full, id="past-int32-held-row"),
    ],
)
def test_rms_norm_zero_centered_in_each_row_body(m: int, n: int) -> None:
    """Each body scales a zero-centered row by one plus the weight, formed in float32: rounded to
    bfloat16 first, it moves outputs these inputs hold exactly."""
    workload = RMSNormZeroCenteredOffsetWorkload(m, n, torch.bfloat16, zero_centered=True)
    op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6, zero_centered=True)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_rms_norm_zero_centered_float16() -> None:
    workload = RMSNormWorkload(1024, 4096, torch.float16, zero_centered=True)
    op = RMSNormFwdOp(normalized_shape=(4096,), eps=1e-6, zero_centered=True)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_rms_norm_zero_centered_without_weight() -> None:
    """A zero-centered call without a weight scales by one, as by a zero weight's 1 + 0."""
    workload = RMSNormWorkload(5, 256, torch.bfloat16, zero_centered=True)
    x, _ = workload.gen_inputs()
    op = RMSNormFwdOp(normalized_shape=(256,), eps=1e-6, zero_centered=True)
    check(workload, op, x, None)


def _grouped_call(
    dtype="bfloat16", batch=(3,), shape=(10240,), group=2560, weighted=True, centered=True
):
    return manifest_call(
        "RMSNormFwdOp",
        {"T": dtype},
        B=list(batch),
        normalized_shape=list(shape),
        group_size=group,
        zero_centered=centered,
        eps=1e-6,
        some=["weight"] if weighted else [],
    )


@pytest.mark.parametrize(
    "dtype, batch, shape, group, centered, weighted, tune",
    [
        pytest.param(
            "float16", [3], [3, 33], 33, False, True, False, marks=pytest.mark.smoke, id="fp16-tail"
        ),
        pytest.param(
            "bfloat16", [5], [12], 1, True, True, False, marks=pytest.mark.smoke, id="unit-group"
        ),
        # Two groups of two warps each in a CTA, and an empty place for a fourth group.
        pytest.param(
            "bfloat16",
            [1],
            [3, 129],
            129,
            False,
            True,
            False,
            marks=pytest.mark.smoke,
            id="packed-multi-warp",
        ),
        pytest.param(
            "bfloat16",
            [37],
            [4, 64],
            64,
            False,
            True,
            False,
            marks=pytest.mark.smoke,
            id="packed-subwarp-64",
        ),
        pytest.param(
            "bfloat16",
            [2, 3],
            [4, 2560],
            2560,
            True,
            True,
            False,
            marks=pytest.mark.full,
            id="trailing-axes",
        ),
        pytest.param(
            "bfloat16",
            [64],
            [10240],
            2560,
            True,
            True,
            True,
            marks=pytest.mark.full,
            id="decode-tuned",
        ),
        pytest.param(
            "float16",
            [7],
            [4, 130],
            130,
            True,
            False,
            False,
            marks=pytest.mark.full,
            id="no-weight-tail",
        ),
        pytest.param(
            "bfloat16",
            [19],
            [4, 96],
            96,
            True,
            True,
            False,
            marks=pytest.mark.full,
            id="packed-subwarp-96",
        ),
    ],
)
def test_rms_norm_grouped(dtype, batch, shape, group, centered, weighted, tune) -> None:
    """Each group has independent statistics and its own slice of the full-width weight."""
    call = _grouped_call(dtype, batch, shape, group, weighted, centered)
    workload = RMSNormGroupedCall(call)
    op = RMSNormFwdOp(**call.arguments())
    inputs = workload.gen_inputs()
    if tune:
        op.request_tune()
        # The tune runs after the first launch, so check compares the tuned program.
        op(*inputs)
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_rms_norm_grouped_changing_row_count() -> None:
    """One op must not reuse stale row bounds when the input size changes and changes back."""
    op = RMSNormFwdOp(normalized_shape=(10240,), group_size=2560, eps=1e-6, zero_centered=True)
    for rows in (3, 1, 3):
        workload = RMSNormGroupedCall(_grouped_call(batch=(rows,)))
        check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_rms_norm_grouped_rounds_once() -> None:
    call = _grouped_call()
    workload = RMSNormGroupedOffsetCall(call)
    check(workload, RMSNormFwdOp(**call.arguments()), *workload.gen_inputs())


def _check_without_weight(workload: RMSNormWorkload, op: RMSNormFwdOp) -> None:
    """*op* scaling by one matches *workload*'s reference without a weight."""
    x, _ = workload.gen_inputs()
    check(workload, op, x, None)


def _check_served_by(
    rows: int, n: int, dtype: torch.dtype, kernel: str, zero_centered: bool = False
) -> Kernel:
    """*rows* rows of *n* are right with and without a weight, and *kernel* alone serves them;
    returns that kernel."""
    workload = RMSNormWorkload(rows, n, dtype, zero_centered=zero_centered)
    op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6, zero_centered=zero_centered)
    check(workload, op, *workload.gen_inputs())
    _check_without_weight(workload, op)
    (served,) = op._entries_built("rms_norm").values()
    assert type(served).__name__ == kernel
    return served


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, marks=pytest.mark.sm90, id="bf16-sm90"),
        pytest.param(torch.float16, marks=pytest.mark.sm90, id="fp16-sm90"),
        pytest.param(torch.bfloat16, marks=pytest.mark.sm80, id="bf16-sm80"),
        pytest.param(torch.float16, marks=pytest.mark.sm80, id="fp16-sm80"),
    ],
)
def test_rms_norm_one_wave_of_row_pairs(dtype: torch.dtype) -> None:
    """The staged kernel handles an odd final row, with and without affine weights."""
    sm_count = torch.cuda.get_device_properties(run_device()).multi_processor_count
    wave = rms_norm_staged._CTAS_PER_SM * sm_count
    _check_served_by(rms_norm_staged._ROWS * wave - 1, 3072, dtype, "RMSNormStagedKernel")


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n",
    [
        pytest.param(2048, id="thread-bound", marks=pytest.mark.smoke),
        pytest.param(1024, id="cap-bound", marks=pytest.mark.full),
    ],
)
def test_rms_norm_many_waves_of_held_rows(n: int) -> None:
    """The paired kernel handles sustained launches with and without affine weights, and a
    block the resident-block cap bounds asks the compiler to fit that cap of blocks an SM while
    a block the SM's threads bound asks for none."""
    props = torch.cuda.get_device_properties(run_device())
    threads = paired_width(n, torch.bfloat16.itemsize)
    per_sm = props.max_threads_per_multi_processor // threads
    # At least as many blocks an SM as its threads admit, so at least the kernel's waves.
    rows = RMSNormPairedKernel._MIN_WAVES * per_sm * props.multi_processor_count
    kernel = _check_served_by(rows, n, torch.bfloat16, "RMSNormPairedKernel")
    sources = [program.get_kernel_source() for program in kernel._generation.programs.values()]
    cap = SM_RESIDENT_BLOCKS[props.major * 10 + props.minor]
    bound = f"{threads}, {cap if per_sm >= cap else 1}"
    assert {b for s in sources for b in re.findall(r"__launch_bounds__\(([\d, ]+)\)", s)} == {bound}


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n,dtype,zero_centered,served",
    [
        pytest.param(
            2048,
            torch.bfloat16,
            True,
            "RMSNormPairedKernel",
            id="block-row-zero-centered",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            2048,
            torch.float16,
            True,
            "RMSNormPairedKernel",
            id="block-row-zero-centered-fp16",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            4096,
            torch.bfloat16,
            False,
            "RMSNormPairedKernel",
            id="block-row",
            marks=pytest.mark.full,
        ),
        pytest.param(
            1024, torch.bfloat16, False, "RMSNormKernel", id="warp-held", marks=pytest.mark.full
        ),
    ],
)
def test_rms_norm_one_row_an_sm(
    n: int, dtype: torch.dtype, zero_centered: bool, served: str
) -> None:
    """A launch of one row an SM is right with and without a weight. The paired kernel takes
    it where a warp row's lane group cannot hold the row within the vectors it packs; one row
    more, or a row a warp holds, stays with ``RMSNormKernel``."""
    sm_count = torch.cuda.get_device_properties(run_device()).multi_processor_count
    for rows, kernel in ((sm_count, served), (sm_count + 1, "RMSNormKernel")):
        _check_served_by(rows, n, dtype, kernel, zero_centered)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_zero_centered_many_waves_of_held_rows_stay_with_the_row_kernel() -> None:
    """A zero-centered launch of the paired kernel's many waves stays with ``RMSNormKernel``,
    with and without a weight: only a launch of at most one row an SM takes a zero-centered
    call to the paired kernel."""
    props = torch.cuda.get_device_properties(run_device())
    threads = paired_width(2048, torch.bfloat16.itemsize)
    per_sm = min(
        props.max_threads_per_multi_processor // threads,
        SM_RESIDENT_BLOCKS[props.major * 10 + props.minor],
    )
    rows = RMSNormPairedKernel._MIN_WAVES * per_sm * props.multi_processor_count
    _check_served_by(rows, 2048, torch.bfloat16, "RMSNormKernel", zero_centered=True)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_untuned_warp_rows_take_the_fewest_threads_that_fill_the_sm() -> None:
    """Untuned warp rows run on the fewest threads a block whose resident-block cap still fills
    the SM's threads, and are right with and without a weight past the last full block."""
    props = torch.cuda.get_device_properties(run_device())
    threads = (
        props.max_threads_per_multi_processor // SM_RESIDENT_BLOCKS[props.major * 10 + props.minor]
    )
    workload = RMSNormWorkload(33, 256, torch.bfloat16)
    op = RMSNormFwdOp(normalized_shape=(256,), eps=1e-6)
    check(workload, op, *workload.gen_inputs())
    _check_without_weight(workload, op)
    (kernel,) = op._entries_built("rms_norm").values()
    assert kernel.config["threads"] == threads


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_rows_of_two_vectors_a_thread_in_long_launches() -> None:
    """Rows of two 16-byte vectors a thread are read twice from ``_MIN_WAVES`` waves on."""
    props = torch.cuda.get_device_properties(run_device())
    _, _, blocks, _ = _two_pass_shape(
        8192, torch.bfloat16.itemsize, props.max_threads_per_multi_processor
    )
    rows = RMSNormTwoPassKernel._MIN_WAVES * blocks * props.multi_processor_count
    _check_served_by(rows, 8192, torch.bfloat16, "RMSNormTwoPassKernel")


@pytest.mark.parametrize(
    "rows,n,dtype,has_weight",
    [
        # On SM90 these four reach the on-chip kernel: one CTA staging by cp.async, a
        # cluster of two, and one CTA read synchronously with and without weight.
        pytest.param(
            3, 131072, torch.float16, True, id="on-chip-async-fp16", marks=pytest.mark.smoke
        ),
        pytest.param(
            3, 262144, torch.bfloat16, True, id="on-chip-cluster-bf16", marks=pytest.mark.smoke
        ),
        pytest.param(3, 65536, torch.float16, True, id="on-chip-fp16", marks=pytest.mark.full),
        pytest.param(
            3, 65536, torch.bfloat16, False, id="on-chip-no-weight", marks=pytest.mark.full
        ),
        # Widths the on-chip kernel cannot split reach the streaming kernel: an odd width,
        # and more rows than resident CTAs, so each CTA walks several rows.
        pytest.param(3, 131073, torch.bfloat16, False, id="tail-no-weight", marks=pytest.mark.full),
        pytest.param(600, 131080, torch.bfloat16, True, id="rows-per-cta", marks=pytest.mark.full),
    ],
)
def test_rms_norm_rows_exceeding_shared_memory(rows, n, dtype, has_weight) -> None:
    workload = RMSNormWorkload(rows, n, dtype)
    x, weight = workload.gen_inputs()
    op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6)
    op.request_tune()
    # The tune runs after the first launch, so check compares the tuned program.
    op(x, weight if has_weight else None)
    check(workload, op, x, weight if has_weight else None)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_rms_norm_widest_row_past_the_sm_count() -> None:
    # The widest row shared memory holds, at more rows than SMs: staged beside the reduction's
    # scratch it would pass the budget, so the row kernel holds it in registers.
    n = device_facts().smem_budget // 2 // ALIGNMENT * ALIGNMENT
    workload = RMSNormWorkload(device_facts().sm_count + 1, n, torch.float16)
    check(workload, RMSNormFwdOp(normalized_shape=(n,), eps=1e-6), *workload.gen_inputs())


@pytest.mark.parametrize(
    "n",
    [
        pytest.param(4096, id="register-row", marks=pytest.mark.smoke),
        pytest.param(131080, id="streaming", marks=pytest.mark.full),
        # The on-chip kernel on SM90, the streaming kernel before it.
        pytest.param(131072, id="on-chip", marks=pytest.mark.full),
    ],
)
def test_rms_norm_reads_an_input_and_weight_off_the_vector_boundary(n: int) -> None:
    """A contiguous input and weight may start anywhere in their storage."""
    workload = RMSNormWorkload(2, n, torch.bfloat16)
    op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6)
    check(workload, op, *(misaligned(t) for t in workload.gen_inputs()))


class FusedAddRMSNormFixture(FixtureBase):
    PARAMS = [
        (
            "m, n, dtype",
            [
                # Standard aligned shapes; bf16 stands for both 2-byte dtypes past smoke.
                pytest.param(1024, 4096, torch.float16, marks=pytest.mark.smoke),
                pytest.param(1024, 4096, torch.bfloat16, marks=pytest.mark.smoke),
                # A masked tail of whole vectors on the narrow block
                pytest.param(
                    1024, 3000, torch.bfloat16, marks=pytest.mark.full, id="1024-3000-dtype3"
                ),
                # A row past the narrow block's width: the wide block
                pytest.param(
                    2048, 5120, torch.bfloat16, marks=pytest.mark.full, id="2048-5120-dtype4"
                ),
                # A single row splits across CTAs; two rows take one CTA each.
                pytest.param(1, 16384, torch.bfloat16, marks=pytest.mark.full, id="1-16384-dtype6"),
                pytest.param(2, 16384, torch.bfloat16, marks=pytest.mark.full, id="2-16384-dtype7"),
            ],
        ),
    ]


@FusedAddRMSNormFixture
def test_fused_add_rms_norm_op(m: int, n: int, dtype: torch.dtype) -> None:
    workload = FusedAddRMSNormWorkload(m, n, dtype)
    check(workload, FusedAddRMSNormFwdOp(), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("kind", "n", "row_counts", "programs"),
    [
        pytest.param("rms-norm", 5120, (2, 5, 33, 200), 1, marks=pytest.mark.smoke, id="rms-norm"),
        pytest.param("fused-add", 5120, (2, 5, 33, 200), 1, marks=pytest.mark.full, id="fused-add"),
        # Whole warp-row blocks, then a partial one, which needs the guarded program.
        pytest.param("warp-rows", 1024, (64, 33), 2, marks=pytest.mark.full, id="warp-rows"),
    ],
)
def test_row_counts_share_one_program(kind: str, n: int, row_counts: tuple, programs: int) -> None:
    """Calls of one kernel at different row counts launch one program a set of facts."""
    if kind == "fused-add":
        op = FusedAddRMSNormFwdOp()
    else:
        op = RMSNormFwdOp(normalized_shape=(n,), eps=1e-6, zero_centered=kind == "warp-rows")
    for rows in row_counts:
        if kind == "fused-add":
            workload = FusedAddRMSNormWorkload(rows, n, torch.bfloat16)
        elif kind == "warp-rows":
            workload = RMSNormZeroCenteredOffsetWorkload(
                rows, n, torch.bfloat16, zero_centered=True
            )
        else:
            workload = RMSNormWorkload(rows, n, torch.bfloat16)
        check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert len(kernel._generation.programs) == programs


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_tuned_fused_add_rms_norm() -> None:
    """A tuned fused add RMSNorm matches the reference."""
    workload = FusedAddRMSNormWorkload(1024, 4096, torch.bfloat16)
    op = FusedAddRMSNormFwdOp()
    op.request_tune()
    inputs = workload.gen_inputs()
    # The tune runs after the first launch, so check compares the tuned program.
    op(*inputs)
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_fused_add_rms_norm_zero_centered() -> None:
    """A zero-centered call scales the normalized sum by one plus the weight, formed in float32:
    rounded to bfloat16 first, it moves outputs these inputs hold exactly."""
    workload = FusedAddRMSNormZeroCenteredOffsetWorkload(
        1024, 4096, torch.bfloat16, zero_centered=True
    )
    check(workload, FusedAddRMSNormFwdOp(zero_centered=True), *workload.gen_inputs())


@pytest.mark.smoke
def test_fused_add_rms_norm_zero_centered_float16() -> None:
    workload = FusedAddRMSNormWorkload(1024, 4096, torch.float16, zero_centered=True)
    check(workload, FusedAddRMSNormFwdOp(zero_centered=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    "T, rows, n, centered",
    [
        pytest.param("float16", 4, 1024, False, marks=pytest.mark.smoke, id="fp16-whole-row"),
        pytest.param("bfloat16", 1, 4095, True, marks=pytest.mark.smoke, id="bf16-split-centered"),
    ],
)
def test_fused_add_rms_norm_residual_rounding(T, rows, n, centered) -> None:
    """Changing only the rounding policy must select a separate kernel."""
    for options in ({}, {"round_before_norm": False}):
        call = manifest_call(
            "FusedAddRMSNormFwdOp", {"T": T}, B=[rows], N=n, zero_centered=centered, **options
        )
        workload = FusedAddRMSNormRoundingCall(call)
        op = FusedAddRMSNormFwdOp(zero_centered=centered, **options)
        check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fused_add_rms_norm_shared_memory_budget() -> None:
    """A whole float32 row exceeds SM90's budget. A split row and a rounded row fit."""
    (in_tree,) = Kernel.devices

    def select(rows, rounded):
        call = RMSNormCall(
            device=torch.device(in_tree),
            arch=90,
            smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
            n=65536,
            rows=rows,
            dtype=torch.bfloat16,
            round_before_norm=rounded,
        )
        return FusedAddRMSNormFwdOp(round_before_norm=rounded).key_for("fused_add_rms_norm", call)

    with pytest.raises(OpNotAvailableError, match="262212 bytes of shared memory"):
        select(2, False)
    assert select(1, False) == select(2, True) == "fused_add_rms_norm"


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="FusedAddRMSNormFwdOp")
@pytest.mark.smoke
def test_fused_add_rms_norm_graph_replay() -> None:
    """Qwen3.8-27B's decode call, one zero-centered bfloat16 row."""
    workload = FusedAddRMSNormWorkload(1, 5120, torch.bfloat16, zero_centered=True)
    check_replay(workload, FusedAddRMSNormFwdOp(zero_centered=True))


@pytest.mark.smoke
@pytest.mark.parametrize(
    "view, dtype", [("strided", torch.float16), ("3d", torch.bfloat16)], ids=["strided", "3d"]
)
def test_fused_add_rms_norm_views(view: str, dtype: torch.dtype) -> None:
    # The short strided row has a partial vector below the four-warp tile.
    n = 300 if view == "strided" else 4096
    x, residual = _view(view, n, dtype), _view(view, n, dtype)
    weight = torch.randn(n, dtype=dtype, device=run_device())
    workload = FusedAddRMSNormWorkload(x.numel() // n, n, dtype)
    check(workload, FusedAddRMSNormFwdOp(), x, residual, weight)


@pytest.mark.smoke
def test_fused_add_rms_norm_reads_inputs_off_the_vector_boundary() -> None:
    """A contiguous input, residual and weight may start anywhere in their storage."""
    # Still whole vectors, but beyond the four-warp span limit. Rounding to 256
    # columns gives 25856 here, whereas a 1024-column tile would take 26624.
    workload = FusedAddRMSNormWorkload(4, 25608, torch.float16)
    check(workload, FusedAddRMSNormFwdOp(), *(misaligned(t) for t in workload.gen_inputs()))


@pytest.mark.smoke
def test_rms_norm_reduces_over_a_multi_axis_normalized_shape() -> None:
    """``eps=None`` takes the default, and ``weight`` matches ``normalized_shape``."""
    op = RMSNormFwdOp(normalized_shape=(2, 3), eps=None)
    assert tuple(op.normalized_shape) == (2, 3)
    x = torch.randn(4, 2, 3, dtype=torch.float16, device=run_device())
    w = torch.randn(2, 3, dtype=torch.float16, device=run_device())
    assert op(x, w).shape == x.shape
