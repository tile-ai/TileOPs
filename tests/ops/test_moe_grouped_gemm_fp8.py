"""Tests for the block-scaled FP8 M-grouped GEMM op."""

import functools

import pytest
import torch

from tests.ops.moe_grouped_gemm_fp8_helpers import (
    fp8_contiguous_workload,
    fp8_scaled_inputs,
    fp8_workload,
)
from tests.ops.moe_grouped_gemm_helpers import (
    SENTINEL,
    check_manifest_row,
    contiguous_layout,
    run_into_guarded_out,
    with_counts,
)
from tests.workload_test_base import check, misaligned
from tileops._ops.moe import MaskedLayoutSpec, MoEGroupedGEMMFP8FwdOp
from tileops.manifest import load_workloads
from tileops.validation.workloads.moe import MoEGroupedGEMMFP8Workload

_OP = "MoEGroupedGEMMFP8FwdOp"


_ROWS = {row["label"]: row for row in load_workloads(_OP)}


@pytest.mark.parametrize(
    "label,arch",
    [
        pytest.param(label, arch, marks=[tier, getattr(pytest.mark, f"sm{arch}"), *extra])
        for label, tier, extra, archs in [
            # Aligned per-row rows: the SM90 kernel and the SM89 MMA kernel serve them in-tree.
            # SM89's MMA kernel runs one tile on every row: one masked and one aligned row.
            ("qwen3-30b-ep8-skew-down", pytest.mark.smoke, [pytest.mark.in_tree_kernels], (89, 90)),
            ("ds-v3-e8-up-masked", pytest.mark.smoke, [], (89, 90)),
            ("qwen3-235b-dec-b64-down", pytest.mark.full, [], (90,)),
            ("kimi-k2-dec-b256-up", pytest.mark.full, [], (90,)),
            ("kimi-k2-dec-b64-down", pytest.mark.full, [], (90,)),
            ("ds-v3-ep8-prefill-down", pytest.mark.full, [pytest.mark.in_tree_kernels], (90,)),
            # Tight runs of few rows: the SM90 decode kernel.
            (
                "glm5-b1-dec-e288-up",
                pytest.mark.full,
                [pytest.mark.in_tree_kernels, pytest.mark.large_memory],
                (90,),
            ),
            (
                "glm5-b1-dec-e288-down",
                pytest.mark.full,
                [pytest.mark.in_tree_kernels, pytest.mark.large_memory],
                (90,),
            ),
        ]
        for arch in archs
    ],
)
def test_fp8_grouped_gemm_runs_the_manifest_rows(label: str, arch: int) -> None:
    check_manifest_row(MoEGroupedGEMMFP8FwdOp, MoEGroupedGEMMFP8Workload, _ROWS[label])


@pytest.mark.parametrize(
    ("max_m", "dims", "counts", "arch"),
    [
        pytest.param(
            max_m,
            dims,
            counts,
            arch,
            marks=[tier, getattr(pytest.mark, f"sm{arch}")],
            id=f"max_m-{name}-{arch}",
        )
        for name, max_m, dims, counts, tier, archs in [
            ("64-n128-k128", 64, {"N": 128, "K": 128}, [64, 0, 1, 99], pytest.mark.smoke, (89, 90)),
            ("65", 65, {"K": 256}, [65, 0, 64, 1], pytest.mark.full, (89, 90)),
            ("0", 0, {"N": 128, "K": 128}, [0, 0], pytest.mark.full, (89, 90)),
            # SM89's one-tile MMA kernel meets no other boundary in these.
            ("128", 128, {}, [128, -1000, 1, 0], pytest.mark.full, (90,)),
            ("129", 129, {}, [0, 1, 64, 65, 129, 200], pytest.mark.full, (90,)),
            ("1152-e1", 1152, {"K": 128}, [1100], pytest.mark.full, (90,)),
        ]
        for arch in archs
    ],
)
def test_fp8_grouped_gemm_valid_rows_at_tile_and_slab_boundaries(
    max_m: int, dims: dict, counts: list, arch: int
) -> None:
    dims = {"N": 256, "K": 512, **dims}
    workload = fp8_workload(max_m, E=len(counts), **dims)
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=max_m))
    run_into_guarded_out(op, workload, *with_counts(workload, counts))


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_skips_aligned_padding_past_every_run(arch: int) -> None:
    """Rows past every run carry the id ``E``: their tiles are skipped and stay unwritten."""
    workload = fp8_contiguous_workload(contiguous_layout("aligned", "per_row", 128), [128, 3])
    a, a_scale, b, b_scale, ids = fp8_scaled_inputs(workload)
    pad = 128

    def padded(t: torch.Tensor, fill) -> torch.Tensor:
        return torch.cat([t, torch.full((pad, *t.shape[1:]), fill, dtype=t.dtype, device=t.device)])

    inputs = (
        padded(a.view(torch.uint8), 0).view(a.dtype),
        padded(a_scale, 1.0),
        b,
        b_scale,
        padded(ids, b.shape[0]),
    )
    out = run_into_guarded_out(
        MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"]), workload, *inputs
    )
    assert bool((out[-pad:] == SENTINEL).all())


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_grouped_gemm_tune_picks_a_correct_config(arch: int) -> None:
    """The tuned kernel handles different expert counts correctly."""
    workload = fp8_workload(128, E=4, N=256, K=512)
    inputs = with_counts(workload, [128, 0, 33, 100])
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=128))
    op.request_tune()
    check(workload, op, *inputs)
    check(workload, op, *with_counts(workload, [7, 128, 0, 64]))


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_grouped_gemm_rejects_another_fp8_format(arch: int) -> None:
    """Reject e5m2 operands before launch."""
    workload = fp8_workload(64, E=2, N=128, K=128)
    a, *rest = workload.gen_inputs()
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=64))
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        op(a.to(torch.float8_e5m2), *rest)


# The op's inputs, in the order it takes them.
_FP8_INPUTS = ("a", "a_scale", "b", "b_scale", "layout_metadata")


def _fp8_in_workspace(name, overlap):
    max_m, experts, n, k = 64, 2, 128, 128
    workload = fp8_workload(max_m, E=experts, N=n, K=k)
    inputs = dict(zip(_FP8_INPUTS, with_counts(workload, [max_m] * experts), strict=True))
    source = inputs[name]
    out_like = torch.empty(experts, max_m, n, dtype=torch.bfloat16)
    workspace = torch.zeros(
        out_like.nbytes + source.nbytes, dtype=torch.uint8, device=source.device
    )
    start = out_like.nbytes - (source.element_size() if overlap else 0)
    inputs[name] = torch.from_dlpack(
        workspace[start : start + source.nbytes].view(source.dtype).view(source.shape).copy_(source)
    )
    out = torch.from_dlpack(workspace[: out_like.nbytes].view(out_like.dtype).view(out_like.shape))
    return MoEGroupedGEMMFP8FwdOp(**workload.call.arguments()), inputs, out, workload, workspace


@pytest.mark.sm90
@pytest.mark.smoke
def test_fp8_refuses_out_overlapping_any_input():
    """The manifest lets ``out`` overlap no input: an output sharing an element with any input
    is refused without writing."""
    for name in _FP8_INPUTS:
        op, inputs, out, _, workspace = _fp8_in_workspace(name, True)
        before = workspace.clone()
        with pytest.raises(ValueError, match=f"out must not overlap {name}"):
            op(**inputs, out=out)
        assert torch.equal(workspace, before)


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_accepts_adjacent_dlpack_output(arch: int):
    """An output ending where an input starts is written by each architecture's kernel without
    modifying that input."""
    op, inputs, out, workload, workspace = _fp8_in_workspace("a", False)
    before = workspace.clone()
    assert op(**inputs, out=out) is out
    assert torch.equal(workspace[out.nbytes :], before[out.nbytes :])
    # check() restores the inputs after the call, so the input bytes are asserted above.
    check(workload, op, *inputs.values(), runs=functools.partial(op, out=out))


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_grouped_gemm_accepts_offset_storage(arch: int):
    """Offset views preserve input storage, output guards and idle expert rows."""
    workload = fp8_workload(65, E=3, N=256, K=256)
    inputs = list(with_counts(workload, [0, 33, 65]))
    for index in (0, 2):
        inputs[index] = misaligned(inputs[index])
        assert inputs[index].data_ptr() % 16
    before = [x.clone() for x in inputs]
    storage = torch.full(
        (3 * 65 * 256 + 2,), SENTINEL, dtype=torch.bfloat16, device=inputs[0].device
    )
    out = storage[1:-1].view(3, 65, 256)
    assert out.data_ptr() % 16
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=65))
    assert op(*inputs, out=out) is out
    assert bool((out[0] == SENTINEL).all())
    assert storage[0].item() == SENTINEL and storage[-1].item() == SENTINEL
    for old, new in zip(before, inputs, strict=True):
        assert torch.equal(old.view(torch.uint8), new.view(torch.uint8))
    # check() restores the inputs after the call, so their bytes are asserted above.
    check(workload, op, *inputs, runs=functools.partial(op, out=out))
