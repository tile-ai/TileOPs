"""Tests for MoEGroupedGateUpFP8FwdOp."""

import pytest
import torch

from tests.ops.moe_grouped_gemm_helpers import SIZES, contiguous_call, contiguous_layout
from tests.workload_test_base import check
from tileops.elementwise import SiLUAndMulFwdOp
from tileops.moe import MaskedLayoutSpec, MoEGroupedGateUpFP8FwdOp, MoEGroupedGEMMFP8FwdOp
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation.workloads.moe import MoEGroupedGateUpFP8Workload, valid_rows

_OP = "MoEGroupedGateUpFP8FwdOp"


def _workload(layout: dict, sizes: list, **dims) -> MoEGroupedGateUpFP8Workload:
    dims = {"N": 512, "K": 512, "swiglu_limit": 10.0, "eps": 1e-4, **dims}
    return MoEGroupedGateUpFP8Workload(contiguous_call(_OP, layout, sizes, **dims))


def _staged(layout, inputs, swiglu_limit: float, eps: float) -> tuple:
    """MoEGroupedGEMMFP8FwdOp, SiLUAndMulFwdOp and FP8QuantPerTokenGroupFwdOp in turn."""
    gate_up = MoEGroupedGEMMFP8FwdOp(layout)(*inputs)
    hidden = SiLUAndMulFwdOp(swiglu_limit=swiglu_limit)(gate_up)
    codes, scale, _ = FP8QuantPerTokenGroupFwdOp(128, eps=eps, use_ue8m0=False)(hidden)
    return codes, scale


# GLM-5.3-Flash's 288 experts of 4096 gate and up rows over K = 4096, at fewer than 64 rows an
# expert on average: SIZES' runs, then runs of 16 rows.
_GLM5_FEW_ROWS = SIZES + [16] * (288 - len(SIZES))

# Each layout's default or calibrated tile: tight and 128-aligned runs take 128-row tiles,
# 64-aligned runs 64-row tiles, and GLM-5.3-Flash's tight runs of few rows an expert their
# own 64-row calibration on H200.
_LAYOUT_CASES = [
    pytest.param(
        contiguous_layout("tight", "physical_psum"),
        SIZES,
        {},
        marks=pytest.mark.smoke,
        id="tight-psum",
    ),
    pytest.param(
        contiguous_layout("aligned", "physical_psum", 128),
        SIZES,
        {},
        marks=pytest.mark.full,
        id="aligned-psum-128",
    ),
    pytest.param(
        contiguous_layout("aligned", "per_row", 64),
        SIZES,
        {},
        marks=pytest.mark.full,
        id="aligned-per-row-64",
    ),
    pytest.param(
        contiguous_layout("tight", "per_row"),
        _GLM5_FEW_ROWS,
        {"N": 4096, "K": 4096},
        marks=[pytest.mark.full, pytest.mark.large_memory],
        id="glm5-few-rows-tight-per-row",
    ),
]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(("layout", "sizes", "dims"), _LAYOUT_CASES)
def test_the_op_equals_the_staged_ops_bit_for_bit(layout: dict, sizes: list, dims: dict) -> None:
    """Short tight tails, an empty and a one-row expert, runs over several tiles and CTAs
    running several tasks; the clamp binds on some gate and up values."""
    workload = _workload(layout, sizes, **dims)
    spec = workload.call.arguments()["layout"]
    op = MoEGroupedGateUpFP8FwdOp(spec, 10.0, 1e-4)
    a, a_scale, b, b_scale, metadata = workload.gen_inputs()
    # Projections of a few units each side of the clamp: their spread grows as the root of K.
    b_scale.mul_(8 * (512 / b.shape[-1]) ** 0.5)
    inputs = (a, a_scale, b, b_scale, metadata)
    codes, scale = op(*inputs)
    staged_codes, staged_scale = _staged(spec, inputs, 10.0, 1e-4)
    mask = valid_rows(spec, metadata, a.shape[0], b.shape[0])
    gate_up = MoEGroupedGEMMFP8FwdOp(spec)(*inputs)[mask].float().abs()
    assert (gate_up > 10).any() and (gate_up < 10).any()
    assert torch.equal(codes[mask].view(torch.uint8), staged_codes[mask].view(torch.uint8))
    assert torch.equal(scale[mask], staged_scale[mask])
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
def test_an_unclamped_zero_group_takes_the_eps_floor() -> None:
    workload = _workload(contiguous_layout("tight", "physical_psum"), SIZES, swiglu_limit=0.0)
    op = MoEGroupedGateUpFP8FwdOp(**workload.call.arguments())
    inputs = list(workload.gen_inputs())
    # The 300-row expert's second group of gate rows.
    expert = SIZES.index(300)
    rows = slice(sum(SIZES[:expert]), sum(SIZES[: expert + 1]))
    inputs[2][expert, 128:256] = 0
    codes, scale = op(*inputs)
    assert not codes[rows, 128:256].float().any()
    torch.testing.assert_close(scale[rows, 1], torch.full_like(scale[rows, 1], 1e-4 / 448))
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
def test_the_tuned_op_matches_the_reference() -> None:
    """``request_tune`` times the kernel's candidates on the call's rows, then runs the best."""
    workload = _workload(contiguous_layout("tight", "physical_psum"), SIZES)
    op = MoEGroupedGateUpFP8FwdOp(**workload.call.arguments())
    op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_the_op_refuses_an_alignment_its_tiles_do_not_divide() -> None:
    """Runs aligned to 32 rows pass the signature, but the kernel's shortest tile is 64 rows,
    which must divide the alignment, so the op refuses before building anything."""
    workload = _workload(contiguous_layout("aligned", "per_row", 32), SIZES)
    op = MoEGroupedGateUpFP8FwdOp(**workload.call.arguments())
    with pytest.raises(ValueError, match="got alignment 32"):
        op(*workload.gen_inputs())
    for interface in MoEGroupedGateUpFP8FwdOp.interfaces:
        assert not op._entries_built(interface)


@pytest.mark.smoke
def test_the_op_refuses_masked_slabs() -> None:
    with pytest.raises(ValueError, match="refinement fails: layout.kind == 'contiguous'"):
        MoEGroupedGateUpFP8FwdOp(MaskedLayoutSpec(max_m=64))
