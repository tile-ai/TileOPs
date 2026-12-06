"""Tests for the MXFP4 M-grouped GEMM op."""

import dataclasses
import functools
import re

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.ops.moe_grouped_gemm_helpers import (
    SENTINEL,
    SIZES,
    check_manifest_row,
    contiguous_call,
    contiguous_layout,
    masked_call,
    run_into_guarded_out,
    with_counts,
)
from tests.workload_test_base import check
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._kernels.moe import (
    MGroupedGEMMMXFP4Call,
    MoEGroupedGEMMMXFP4DecodeKernel,
    MoEGroupedGEMMMXFP4Kernel,
    MoEGroupedGEMMMXFP4SharedDecodeKernel,
)
from tileops._kernels.moe.grouped_tasks import walk_smem_bytes
from tileops._kernels.moe.moe_grouped_gemm_mxfp4 import (
    _prefill_smem_bytes,
    _shared_decode_smem_bytes,
    _smem_bytes,
    _uses_tables,
)
from tileops._ops.moe import ContiguousLayoutSpec, MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp
from tileops._ops.moe.contracts import layout_call_fields
from tileops.backend import BUILTIN
from tileops.manifest import load_workloads
from workloads.device import run_device
from workloads.moe import MoEGroupedGEMMMXFP4Workload
from workloads.numerics import compare_outputs

_OP = "MoEGroupedGEMMMXFP4FwdOp"
_E8M0 = {"S": "float8_e8m0fnu"}
_F32 = {"S": "float32"}
LOOKUP_SIZES = {
    "empty-first-middle-last": [0, 0, 5, 0, 0, 130, 0],
    # DeepSeek-V4-Flash's decode: one row in each of a few experts spread over all of them.
    "decode-e256": [int(e in (0, 51, 102, 153, 204, 255)) for e in range(256)],
    # More runs of a warp's width than one warp scans in two steps.
    "two-runs": [3 * (g % 4 == 1) for g in range(32)] + [64],
    # More experts than one warp sums and than a block has threads.
    "e2100": [2 * (g % 29 == 3) for g in range(2099)] + [70],
    # Many experts' rows over several waves.
    "prefill-e256": [g * 37 % 41 * 3 for g in range(256)],
}


def _workload(max_m: int, dtype_case: dict = _E8M0, **dims) -> MoEGroupedGEMMMXFP4Workload:
    return MoEGroupedGEMMMXFP4Workload(masked_call(_OP, max_m, dtype_case, **dims))


def _contiguous_workload(
    layout: dict, sizes: list, dtype_case: dict = _E8M0, **dims
) -> MoEGroupedGEMMMXFP4Workload:
    return MoEGroupedGEMMMXFP4Workload(contiguous_call(_OP, layout, sizes, dtype_case, **dims))


_ROWS = {row["label"]: row for row in load_workloads(_OP)}


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("label", "dtype_case"),
    [
        pytest.param("dsv4-dec-b64-up", _E8M0, marks=pytest.mark.smoke),
        pytest.param("dsv4-dec-b256-up", _F32, marks=pytest.mark.smoke),
        pytest.param("dsv4-dec-b256-down", _E8M0, marks=pytest.mark.full),
        pytest.param("dsv4-ep8-4k-down", _E8M0, marks=pytest.mark.full),
    ],
)
def test_mxfp4_grouped_gemm_runs_the_manifest_rows(label: str, dtype_case: dict) -> None:
    check_manifest_row(
        MoEGroupedGEMMMXFP4FwdOp, MoEGroupedGEMMMXFP4Workload, _ROWS[label], dtype_case
    )


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("max_m", "dims", "counts", "dtype_case"),
    [
        # One K step, counts past max_m and an empty expert.
        pytest.param(
            64,
            {"N": 128, "K": 128},
            [64, 0, 1, 99],
            _E8M0,
            marks=pytest.mark.smoke,
            id="max_m-64-k128",
        ),
        # A slab whose rows end inside a row tile, and a negative count.
        pytest.param(50, {}, [50, 17, 0, -5], _F32, marks=pytest.mark.full, id="max_m-50-float32"),
        pytest.param(0, {"N": 128, "K": 128}, [0, 0], _E8M0, marks=pytest.mark.full, id="max_m-0"),
        # K a multiple of 2048, so the e8m0 code and token tables come by TMA: slabs ending
        # inside a row tile (token rows past max_m zero-filled) and N past the last weight tile.
        pytest.param(
            20,
            {"N": 328, "K": 2048},
            [20, 3, 0, 13],
            _E8M0,
            marks=pytest.mark.full,
            id="max_m-20-k2048-tables",
        ),
        # K = 6144: rows of 192 code bytes, which the table copies in three 64-byte boxes.
        pytest.param(
            20,
            {"N": 256, "K": 6144},
            [20, 3, 0, 13],
            _E8M0,
            marks=pytest.mark.full,
            id="max_m-20-k6144-tables",
        ),
        # Seventeen row tiles of a slab, past the per-count unrolled task walk.
        pytest.param(
            272,
            {"N": 128, "K": 128},
            [272, 17, 0, 255] + [0] * 30,
            _E8M0,
            marks=pytest.mark.full,
            id="max_m-272-tiles",
        ),
    ],
)
def test_mxfp4_grouped_gemm_valid_rows_at_tile_and_slab_boundaries(
    max_m: int, dims: dict, counts: list, dtype_case: dict
) -> None:
    dims = {"N": 256, "K": 512, **dims}
    workload = _workload(max_m, dtype_case, E=len(counts), **dims)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=max_m))
    run_into_guarded_out(op, workload, *with_counts(workload, counts))


@pytest.mark.sm90
@pytest.mark.parametrize(
    "dtype_case",
    [
        pytest.param(_E8M0, marks=pytest.mark.smoke, id="e8m0"),
        pytest.param(_F32, marks=pytest.mark.full, id="float32"),
    ],
)
def test_mxfp4_grouped_gemm_tiles_past_n_over_persistent_waves(dtype_case: dict) -> None:
    """More row and weight tiles than one wave of SMs, the last weight tile past N, and eleven
    K steps, which no ring depth divides: the ring's slots carry over from step to step and
    from task to task."""
    counts = [64, 0, 50, 64, 17, -1, 99, 33]
    workload = _workload(64, dtype_case, E=len(counts), N=1184, K=1408)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=64))
    out = run_into_guarded_out(op, workload, *with_counts(workload, counts))
    assert bool((out[1] == SENTINEL).all()) and bool((out[5] == SENTINEL).all())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "k",
    [
        pytest.param(128, marks=pytest.mark.smoke, id="k128"),
        # The e8m0 code tables do not fit beside the ring: the scales come a stage at a time
        # and every task, its check read from global memory, contracts sub-block by sub-block.
        pytest.param(16384, marks=pytest.mark.full, id="k16384-per-stage"),
    ],
)
def test_mxfp4_grouped_gemm_far_sub_block_alone(k: int) -> None:
    """The rows' only nonzero products lie in a sub-block thirteen binades under its weight
    row's largest scale: they keep their full value (32 * 2 ** 10 * 2 ** -13 = 4)."""
    workload = _workload(16, E=1, N=128, K=k)
    a, a_scale, b, b_scale, metadata = with_counts(workload, [16])
    a = torch.zeros_like(a.float())
    a[..., 32:64] = 1.0
    a = a.to(torch.float8_e4m3fn)
    a_scale = torch.full_like(a_scale.view(torch.uint8), 137).view(a_scale.dtype)
    b = torch.zeros_like(b)
    b[..., 16:32] = 0x22
    codes = torch.tensor([127, 114, 127, 127], dtype=torch.uint8, device=b.device).repeat(k // 128)
    b_scale = codes.expand_as(b_scale.view(torch.uint8)).contiguous().view(b_scale.dtype)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    out = run_into_guarded_out(op, workload, a, a_scale, b, b_scale, metadata)
    assert bool((out == 4).all())


@pytest.mark.sm90
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_scale_code_zero() -> None:
    """An e8m0 weight scale of code 0 is 2 ** -127, a float32 subnormal: under row scales of
    code 254 each product is 1, not flushed to zero."""
    workload = _workload(16, E=1, N=128, K=256)
    a, a_scale, b, b_scale, metadata = with_counts(workload, [16])
    a = torch.ones_like(a.float()).to(a.dtype)
    a_scale = torch.full_like(a_scale.view(torch.uint8), 254).view(a_scale.dtype)
    b = torch.full_like(b, 0x22)
    b_scale = torch.zeros_like(b_scale.view(torch.uint8)).view(b_scale.dtype)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    out = run_into_guarded_out(op, workload, a, a_scale, b, b_scale, metadata)
    assert bool((out == 256).all())


@pytest.mark.sm90
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_row_scale_code_zero() -> None:
    """An a_scale of code 0 (2 ** -127) on fast tiles may flush to zero: each output, here
    K * 2 ** 63 * 2 ** -127, is within the documented ``K * 2 ** -52`` of its value."""
    workload = _workload(16, E=1, N=128, K=128)
    a, a_scale, b, b_scale, metadata = with_counts(workload, [16])
    a = torch.ones_like(a.float()).to(a.dtype)
    a_scale = torch.zeros_like(a_scale.view(torch.uint8)).view(a_scale.dtype)
    b = torch.full_like(b, 0x22)
    b_scale = torch.full_like(b_scale.view(torch.uint8), 190).view(b_scale.dtype)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    out = op(a, a_scale, b, b_scale, metadata)
    assert bool(((out.float() - 128 * 2.0**-64).abs() <= 128 * 2.0**-52).all())


@pytest.mark.sm90
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_weight_dequantized_past_float32() -> None:
    """A weight of 2 under a scale of 2 ** 127 dequantizes past float32's range, where the
    reference is infinite; under a_scale 2 ** -27 the output is the products' finite sum,
    128 * 2 * 2 ** 127 * 2 ** -27 = 2 ** 108."""
    workload = _workload(16, E=1, N=128, K=128)
    a, a_scale, b, b_scale, metadata = with_counts(workload, [16])
    a = torch.ones_like(a.float()).to(a.dtype)
    a_scale = torch.full_like(a_scale.view(torch.uint8), 100).view(a_scale.dtype)
    b = torch.full_like(b, 0x44)
    b_scale = torch.full_like(b_scale.view(torch.uint8), 254).view(b_scale.dtype)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    out = op(a, a_scale, b, b_scale, metadata)
    assert bool((out == 2.0**108).all())


@pytest.mark.sm90
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_scale_code_nan() -> None:
    """An e8m0 scale of code 255 is NaN: a weight row's makes its column NaN, a token's makes
    its row NaN, and no other output."""
    workload = _workload(16, E=1, N=128, K=128)
    a, a_scale, b, b_scale, metadata = with_counts(workload, [16])
    a_codes = torch.full_like(a_scale.view(torch.uint8), 127)
    b_codes = torch.full_like(b_scale.view(torch.uint8), 127)
    a_codes[0, 3, 0] = 255
    b_codes[0, 5, 2] = 255
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    out = op(a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), metadata)[0]
    expected = torch.zeros_like(out, dtype=torch.bool)
    expected[3, :] = True
    expected[:, 5] = True
    assert torch.equal(out.isnan(), expected)


@pytest.mark.sm90
@pytest.mark.parametrize(
    "dtype_case",
    [
        pytest.param(_E8M0, marks=pytest.mark.smoke, id="e8m0"),
        pytest.param(_F32, marks=pytest.mark.smoke, id="float32"),
    ],
)
def test_mxfp4_grouped_gemm_scales_whose_product_overflows(dtype_case: dict) -> None:
    """Both scales 2 ** 64, whose product overflows float32, on operands of 0.5: each output,
    2 ** 126, is finite and comes out exact."""
    workload = _workload(16, dtype_case, E=1, N=128, K=128)
    a, a_scale, b, b_scale, metadata = with_counts(workload, [16])
    a = torch.zeros_like(a.float())
    a[..., 0] = 0.5
    a = a.to(torch.float8_e4m3fn)
    b = torch.zeros_like(b)
    b[..., 0] = 0x01
    if dtype_case is _E8M0:
        a_scale = torch.full_like(a_scale.view(torch.uint8), 191).view(a_scale.dtype)
        b_scale = torch.full_like(b_scale.view(torch.uint8), 191).view(b_scale.dtype)
    else:
        a_scale = torch.full_like(a_scale, 2.0**64)
        b_scale = torch.full_like(b_scale, 2.0**64)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    out = run_into_guarded_out(op, workload, a, a_scale, b, b_scale, metadata)
    assert bool((out == 2.0**126).all())


@pytest.mark.sm90
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_folded_and_split_tasks_on_one_cta() -> None:
    """Persistent CTAs running several tasks each, one weight tile of one expert holding a row
    whose step scales span seven binades: that task contracts its sub-blocks alone, the
    others fold, through the same ring and token-scale slices."""
    workload = _workload(64, E=8, N=3072, K=512)
    a, a_scale, b, b_scale, metadata = workload.gen_inputs()
    codes = b_scale.view(torch.uint8).clone()
    codes[3, 1000, 1] = codes[3, 1000, 0] - 7
    inputs = (a, a_scale, b, codes.view(torch.float8_e8m0fnu), metadata)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=64))
    run_into_guarded_out(op, workload, *inputs)


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("layout", "dtype_case", "n", "k", "sizes"),
    [
        pytest.param(
            contiguous_layout("tight", "physical_psum"),
            _E8M0,
            256,
            512,
            SIZES,
            marks=pytest.mark.smoke,
            id="tight-psum",
        ),
        pytest.param(
            contiguous_layout("aligned", "per_row", 32),
            _F32,
            256,
            512,
            SIZES,
            marks=pytest.mark.full,
            id="aligned-per-row-32-float32",
        ),
        # 128-row tiles, where each float32 sub-block takes the one accumulator in turn.
        pytest.param(
            contiguous_layout("aligned", "per_row", 128),
            _F32,
            256,
            512,
            SIZES,
            marks=pytest.mark.full,
            id="aligned-per-row-128-float32",
        ),
        # The config program at K a multiple of 2048 (the e8m0 tables by TMA), at most four rows
        # an expert: a 150-row run over three 64-row tiles, its last tile's token rows past m
        # zero-filled.
        pytest.param(
            contiguous_layout("tight", "per_row"),
            _E8M0,
            256,
            2048,
            [1] * 63 + [150],
            marks=pytest.mark.full,
            id="tight-per-row-k2048",
        ),
        # Tight tails stored by rows, clipped at an N tail.
        pytest.param(
            contiguous_layout("tight", "per_row"),
            _F32,
            136,
            512,
            SIZES,
            marks=pytest.mark.full,
            id="tight-per-row-n136",
        ),
    ],
)
def test_mxfp4_grouped_gemm_contiguous_rows_of_every_expert(
    layout: dict, dtype_case: dict, n: int, k: int, sizes: list
) -> None:
    workload = _contiguous_workload(layout, sizes, dtype_case, N=n, K=k)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"])
    run_into_guarded_out(op, workload, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("layout", "sizes"),
    [
        pytest.param(
            contiguous_layout("tight", "physical_psum"),
            "empty-first-middle-last",
            marks=pytest.mark.smoke,
            id="tight-psum-empty-first-middle-last",
        ),
        *(
            pytest.param(
                contiguous_layout("tight", "physical_psum"),
                name,
                marks=pytest.mark.full,
                id=f"tight-psum-{name}",
            )
            for name in ("decode-e256", "e2100", "prefill-e256")
        ),
        pytest.param(
            contiguous_layout("tight", "per_row"),
            "two-runs",
            marks=pytest.mark.full,
            id="tight-per-row-two-runs",
        ),
        pytest.param(
            contiguous_layout("aligned", "physical_psum", 128),
            "e2100",
            marks=pytest.mark.full,
            id="aligned-psum-e2100",
        ),
        pytest.param(
            {"masked": {}},
            "empty-first-middle-last",
            marks=pytest.mark.full,
            id="masked-empty-first-middle-last",
        ),
        pytest.param({"masked": {}}, "e2100", marks=pytest.mark.full, id="masked-e2100"),
    ],
)
def test_mxfp4_grouped_gemm_finds_each_tasks_expert(layout: dict, sizes: str) -> None:
    """Each task finds its expert and row tile among the expert row counts *sizes* names."""
    sizes = LOOKUP_SIZES[sizes]
    if "masked" in layout:
        workload = _workload(max(sizes), E=len(sizes), N=256, K=512)
        op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=max(sizes)))
        run_into_guarded_out(op, workload, *with_counts(workload, sizes))
        return
    workload = _contiguous_workload(layout, sizes, N=256, K=512)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"])
    run_into_guarded_out(op, workload, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op=_OP)
@pytest.mark.parametrize(
    ("captured", "replayed"),
    [
        pytest.param(
            [17, 17, 17, 128, 128, 254],
            [3, 40, 97, 128, 200, 255],
            marks=pytest.mark.smoke,
            id="one-token",
        ),
        pytest.param(
            [17, 17, 17, 128, 128, 254] * 8,
            [(37 * i + 3) % 256 for i in range(48)],
            marks=pytest.mark.full,
            id="eight-tokens",
        ),
    ],
)
def test_moe_grouped_gemm_mxfp4_graph_replay(captured: list, replayed: list) -> None:
    """DeepSeek-V4-Flash's decode up and down projections of one token's routes, or eight
    tokens' routes, on one op over shared expert ends, replay with the routes spread over more
    experts than at the capture: more runs over the captured grid of one token, more tasks
    for the persistent CTAs of eight. Each row takes its own expert's product."""
    captured, replayed = (torch.tensor(ids).bincount(minlength=256) for ids in (captured, replayed))
    up, down = (
        _contiguous_workload(
            contiguous_layout("tight", "physical_psum"), captured.tolist(), N=4096, K=k
        )
        for k in (4096, 2048)
    )
    op = MoEGroupedGEMMMXFP4FwdOp(**up.call.arguments())
    *up_operands, ends = up.gen_inputs()
    *down_operands, _ = down.gen_inputs()
    graph = CapturedGraph((op, (*up_operands, ends)), (op, (*down_operands, ends)))
    # Rewritten in place: a new draw would hold the experts' weights a third time.
    for a, a_scale, b, b_scale in (up_operands, down_operands):
        a.copy_((-a.float()).to(a.dtype))
        a_scale.view(torch.uint8).add_(1)
        b.bitwise_not_()
        b_scale.view(torch.uint8).sub_(1)
    ends.copy_(replayed.cumsum(0))
    graph.replay()
    owners = replayed.nonzero().flatten()
    for workload, (a, a_scale, b, b_scale), out in zip(
        (up, down), (up_operands, down_operands), graph.outputs, strict=True
    ):
        # The replayed output against the experts that own rows; check() cannot read a replay.
        inputs = (a, a_scale, b[owners], b_scale[owners], ends[owners])
        compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


def _aligned_workload(
    n: int, k: int, metadata_kind: str = "per_row", sizes: list = SIZES
) -> MoEGroupedGEMMMXFP4Workload:
    """Every expert's rows of ``sizes``, runs aligned to 128 rows, under e8m0 scales."""
    return _contiguous_workload(contiguous_layout("aligned", metadata_kind, 128), sizes, N=n, K=k)


def _shared_decode_op(workload: MoEGroupedGEMMMXFP4Workload, inputs: tuple):
    """The op on *workload*'s layout, built on *inputs*, which decode to shared memory."""
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    op(*inputs)
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMMXFP4SharedDecodeKernel)
    return op


def _prefill_op(workload: MoEGroupedGEMMMXFP4Workload, inputs: tuple):
    """The op on *workload*'s layout, built on *inputs*, which take the prefill program."""
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    op(*inputs)
    assert next(op.iter_kernels()).prefill_tile(inputs[0].shape[0]) is not None
    return op


# Tight runs of mean 14 rows over 136 experts: the prefill program's 32-row tiles, 16- and
# 32-token tasks, runs over two tiles and empty experts; a 256-column weight tile of each expert
# gives every SM a task, so the program runs 256-row weight tiles of two 64-row blocks a
# warp-group.
WIDE_SIZES = [5, 0, 13, 1, 30, 9, 40, 16] * 17


def _wide_prefill_op(workload: MoEGroupedGEMMMXFP4Workload, inputs: tuple):
    """``_prefill_op``, whose plan takes 256-row weight tiles."""
    op = _prefill_op(workload, inputs)
    assert next(op.iter_kernels()).prefill_tile(inputs[0].shape[0])[1] == 256
    return op


def _row_reference_case(path: str, n: int, k: int):
    """``SIZES``' rows, one expert id a row, that fold each weight row to one reference: in
    aligned 128-row runs, which decode into shared memory, or in tight runs, which take the
    prefill program; ``WIDE_SIZES``' and ``wide-64``'s tight runs take it on 256-row weight
    tiles, on 32- and 64-row tiles. The workload and the builder of the op that serves them."""
    if path == "shared-decode":
        return _aligned_workload(n, k), _shared_decode_op
    layout = contiguous_layout("tight", "per_row")
    if path == "prefill-wide":
        return _contiguous_workload(layout, WIDE_SIZES, N=n, K=k), _wide_prefill_op
    if path == "prefill-wide-64":
        sizes = PREFILL_SIZES["wide-64"]
        return _contiguous_workload(layout, sizes, N=n, K=k), _wide_prefill_op
    return _contiguous_workload(layout, SIZES, N=n, K=k), _prefill_op


_ROW_REFERENCE_PATHS = [
    pytest.param("shared-decode", marks=pytest.mark.smoke, id="shared-decode"),
    pytest.param("prefill", marks=pytest.mark.full, id="prefill"),
]
# The paths and the prefill program on 256-row weight tiles: each block's references and the
# sub-block contraction of a block's task accumulators.
_BLOCK_REFERENCE_PATHS = [
    *_ROW_REFERENCE_PATHS,
    pytest.param("prefill-wide", marks=pytest.mark.full, id="prefill-wide"),
]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("metadata_kind", "n", "k", "sizes"),
    [
        # 64-byte code-table rows; the last weight tile holds 72 of N's columns.
        pytest.param("per_row", 328, 2048, SIZES, marks=pytest.mark.smoke, id="per-row-n328-k2048"),
        # 128-byte code-table rows; experts found from their physical row ends.
        pytest.param("physical_psum", 256, 4096, SIZES, marks=pytest.mark.full, id="psum-k4096"),
        pytest.param(
            "physical_psum",
            256,
            2048,
            LOOKUP_SIZES["e2100"],
            marks=pytest.mark.full,
            id="psum-e2100-k2048",
        ),
        # Code tables that leave room for three token and decoded stages (48 steps).
        pytest.param("per_row", 256, 6144, SIZES, marks=pytest.mark.full, id="per-row-k6144"),
        # The largest K whose shallowest ring, two stages, fits beside its code tables.
        pytest.param("per_row", 256, 10240, SIZES, marks=pytest.mark.full, id="per-row-k10240"),
    ],
)
def test_mxfp4_grouped_gemm_decodes_aligned_rows_into_shared_memory(
    metadata_kind: str, n: int, k: int, sizes: list
) -> None:
    """Aligned 128-row runs under e8m0 scales, K a multiple of 2048, decode each weight tile once
    into shared memory and match the reference."""
    workload = _aligned_workload(n, k, metadata_kind, sizes)
    inputs = workload.gen_inputs()
    run_into_guarded_out(_shared_decode_op(workload, inputs), workload, *inputs)


PREFILL_SIZES = {
    "sizes": SIZES,
    "tile-128": [16 * w - 3 for w in range(1, 9)] + [0, 300],
    "tile-32": [5, 13, 30, 0, 9, 40, 16, 7],
    "tile-64": [20, 50, 40, 3, 0, 70, 24],
    "wide-32": WIDE_SIZES,
    "wide-64": [20, 50, 40, 3, 70, 0, 24] * 21,
}


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("sizes", "metadata_kind", "n", "k", "tile"),
    [
        pytest.param(
            "sizes",
            "physical_psum",
            256,
            2048,
            (128, 128),
            marks=pytest.mark.smoke,
            id="sizes-psum-k2048",
        ),
        pytest.param(
            "wide-32",
            "physical_psum",
            256,
            2048,
            (32, 256),
            marks=pytest.mark.full,
            id="wide-32-k2048",
        ),
        pytest.param(
            "wide-32",
            "physical_psum",
            200,
            2048,
            (32, 256),
            marks=pytest.mark.full,
            id="wide-32-n200",
        ),
        pytest.param(
            "tile-128",
            "physical_psum",
            256,
            2048,
            (128, 128),
            marks=pytest.mark.full,
            id="tile-128-psum-k2048",
        ),
        pytest.param(
            "tile-32",
            "per_row",
            256,
            4096,
            (32, 128),
            marks=pytest.mark.full,
            id="tile-32-per-row-k4096",
        ),
        pytest.param(
            "tile-64",
            "physical_psum",
            328,
            2048,
            (64, 128),
            marks=pytest.mark.full,
            id="tile-64-n328",
        ),
        pytest.param(
            "wide-64", "per_row", 256, 4096, (64, 256), marks=pytest.mark.full, id="wide-64-k4096"
        ),
    ],
)
def test_mxfp4_grouped_gemm_prefill_runs_tasks_of_every_width(
    sizes: str, metadata_kind: str, n: int, k: int, tile: tuple[int, int]
) -> None:
    """Tight runs of more than four rows an expert under e8m0 scales, K a multiple of 2048,
    take the prefill program on row tiles holding twice the mean run: each task contracts its
    rows rounded up to a quarter of the tile (16 tokens on 32-row tiles), which the producer
    loads in 16-row boxes, and stores only its own rows, so tasks of every width, runs over
    several row tiles and an empty expert match the reference and leave the next expert's rows
    as they are. ``sizes`` (``SIZES``, mean 82): 32-, 64-, 96- and 128-token tasks of 128-row
    tiles, an empty expert and runs over two and three tiles; ``tile-128``: 3 rows under each
    multiple of 16 up to 128 (every 32-token width and rows within one), an empty expert and
    300 rows over three tiles (mean 85); ``tile-32``: 16- and 32-token tasks and 40 rows over
    two tiles (mean 15); ``tile-64``: 16-, 32-, 48- and 64-token tasks of 64-row tiles (40 rows
    take the 48-token width and three 16-row boxes), a run over two tiles (mean 30) and a last
    weight tile holding 72 of N's columns; ``wide-32``: 16- and 32-token tasks, a run over two
    tiles and empty experts over 136 experts (mean 14), and at N = 200 a last 64-row block
    holding 8 of N's columns; ``wide-64``: ``tile-64``'s runs, reordered, over 147 experts; their
    256-row weight tiles, two 64-row blocks a warp-group, give every SM a task."""
    layout = contiguous_layout("tight", metadata_kind)
    workload = _contiguous_workload(layout, PREFILL_SIZES[sizes], N=n, K=k)
    inputs = workload.gen_inputs()
    op = _prefill_op(workload, inputs)
    assert next(op.iter_kernels()).prefill_tile(inputs[0].shape[0])[:2] == tile
    run_into_guarded_out(op, workload, *inputs)


def _tight_kernel(
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
    k: int = 4096,
    num_groups: int = 256,
    n: int = 4096,
):
    """The register-fragment kernel the op selects for a 4096-token prefill of
    DeepSeek-V4-Flash's 256 experts in tight runs, N = 4096, unless given."""
    call = MGroupedGEMMMXFP4Call(
        device=torch.device(run_device()),
        kind="contiguous",
        packing="tight",
        metadata_kind="physical_psum",
        alignment=1,
        scale_dtype=scale_dtype,
        num_groups=num_groups,
        m=4096 * 6,
        n=n,
        k=k,
    )
    layout = ContiguousLayoutSpec.tight_physical_psum()
    op = MoEGroupedGEMMMXFP4FwdOp(layout, target=BUILTIN)
    return op.kernel_for("grouped_gemm_mxfp4", lambda: call)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_takes_the_prefill_program_past_four_rows_an_expert() -> None:
    """Up to four rows an expert on average (decode) a tight launch runs the config's program;
    past that, the prefill program on the shortest of 32-, 64- and 128-row tiles holding twice
    the mean run, on the deepest ring that fits, divides the K steps, keeps a quarter of them
    and unrolls at most 16 steps over the tile's widths: the tile's bounds at 16 and 32 rows
    an expert, and the down projection's 16 steps. Its weight tile is 256 rows where a step's
    accumulator set and the second block's task accumulators fit 64 registers (32- and 64-row
    tiles), 256-row tiles pad N no further than 128-row ones and give every SM a task, and
    their ring holds as many weight bytes as a 128-row tile's; else 128. Float32 scales, and K
    off a multiple of 2048, keep the config's program. The kernel keys its entry on the call
    without its rows, so one tuned entry serves the launches of every row count it takes, and
    its config does not reach the prefill plan."""
    kernel, down = _tight_kernel(), _tight_kernel(k=2048)
    assert kernel.prefill_tile(4 * 256) is None
    assert kernel.prefill_tile(4 * 256 + 1) == (32, 256, 4)
    assert kernel.prefill_tile(16 * 256) == (32, 256, 4)
    assert down.prefill_tile(16 * 256) == (32, 256, 4)
    assert kernel.prefill_tile(16 * 256 + 1) == (64, 256, 4)
    assert kernel.prefill_tile(32 * 256) == (64, 256, 4)
    assert kernel.prefill_tile(32 * 256 + 1) == (128, 128, 4)
    assert down.prefill_tile(4096 * 6) == (128, 128, 4)
    # 128-row weight tiles: one expert fewer than the 256-row tiles (16 an expert) need to give
    # every SM a task leaves SMs idle; 384 and 640 columns pad a 256-row tile further than
    # 128-row ones.
    enough = -(-kernel.sm_count // 16)
    assert _tight_kernel(num_groups=enough - 1).prefill_tile((enough - 1) * 12) == (32, 128, 8)
    assert _tight_kernel(num_groups=enough).prefill_tile(enough * 12) == (32, 256, 4)
    for n in (384, 640):
        assert _tight_kernel(n=n).prefill_tile(16 * 256) == (32, 128, 8)
    # At K = 8192 a 256-row tile's deepest ring holds half the weight bytes of a 128-row one's
    # (32-row tiles), or none fits (64-row tiles).
    long_k = _tight_kernel(k=8192)
    assert long_k.prefill_tile(16 * 256) == (32, 128, 8)
    assert long_k.prefill_tile(24 * 256) == (64, 128, 4)
    assert _tight_kernel(torch.float32).prefill_tile(4096 * 6) is None
    assert _tight_kernel(k=1408).prefill_tile(4096 * 6) is None
    identity, _ = type(kernel).entry_for(kernel.call)
    assert type(kernel).entry_for(dataclasses.replace(kernel.call, m=6))[0] == identity


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_prefill_refuses_row_tiles_off_its_widths() -> None:
    """The prefill program takes 32-, 64- and 128-row tiles, whose task widths are whole 16-row
    TMA boxes and whole 16-token promotions, and 128- or 256-row weight tiles, one or two
    64-row blocks a warp-group; a 16-row tile, which the config's program takes, and a 64-row
    weight tile are refused for it before anything is built."""
    limits = {"sm_count": 132, "smem_limit": 220 * 1024, "scale_bytes": 1, "scale_k": 32}

    def refusal(block_m: int, block_n: int = 128) -> str | None:
        config = {"block_m": block_m, "block_n": block_n, "num_stages": 4, "num_sms": 132}
        return MoEGroupedGEMMMXFP4Kernel.config_refusal(config, **limits, prefill=True)

    assert [refusal(block_m) for block_m in (32, 64, 128)] == [None, None, None]
    assert refusal(32, 256) is None
    assert "block_m" in refusal(16)
    assert "block_n" in refusal(32, 64)
    assert (
        MoEGroupedGEMMMXFP4Kernel.config_refusal(
            {"block_m": 16, "block_n": 128, "num_stages": 4, "num_sms": 132}, **limits
        )
        is None
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("k", "block_m"),
    [
        pytest.param(4096, 128, marks=pytest.mark.smoke, id="k4096-tile-128"),
        pytest.param(2048, 32, marks=pytest.mark.full, id="k2048-tile-32"),
    ],
)
def test_mxfp4_grouped_gemm_prefill_smem_model_matches_the_build(k: int, block_m: int) -> None:
    """``_prefill_smem_bytes``, which the prefill ring's depth reads, counts the shared memory
    the built prefill program takes beside the task walk's ``walk_smem_bytes``, plus 1024
    bytes of code-table alignment."""
    kernel = _tight_kernel(k=k)
    _, block_n, stages = kernel.prefill_tile(block_m * 256 // 2)
    program = kernel._compile_prefill(kernel.config, block_m, block_n, stages)
    modelled = _prefill_smem_bytes(block_m, block_n, stages, kernel.scale_k)
    modelled += walk_smem_bytes(256, "tight", "physical_psum")
    assert modelled - _compiled_smem(program) == 1024


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("path", "row"),
    [
        pytest.param("shared-decode", 700, marks=pytest.mark.smoke, id="shared-decode"),
        pytest.param("prefill", 700, marks=pytest.mark.full, id="prefill"),
        pytest.param("prefill-wide", 700, marks=pytest.mark.full, id="prefill-wide"),
        pytest.param("prefill-wide", 760, marks=pytest.mark.full, id="prefill-wide-second-block"),
        pytest.param("prefill-wide-64", 700, marks=pytest.mark.full, id="prefill-wide-64"),
    ],
)
def test_mxfp4_grouped_gemm_row_reference_unfolded_tasks(path: str, row: int) -> None:
    """Persistent CTAs running several tasks each reuse code tables, flags and column scales:
    weight row ``row`` spanning twelve binades contracts sub-block by sub-block and keeps its
    sub-block's full value, the others fold. On 256-row weight tiles row 700 lies in a
    warp-group's first 64-row block and row 760 in its second, whose scan alone then fails the
    fold. Tokens fill the four sub-blocks of K step 2, which a split step contracts in one, two
    or four passes (one, two or four accumulator sets); the row's weights are zero there outside
    sub-block 9, so its output holds sub-block 9 alone."""
    workload, make_op = _row_reference_case(path, 4096, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.zeros_like(a.float())
    a[:, 256:384] = 1.0
    a = a.to(torch.float8_e4m3fn)
    b = torch.full_like(b, 0x11)
    b[4, row, 128:144] = 0
    b[4, row, 160:192] = 0
    a_codes = torch.full_like(a_scale.view(torch.uint8), 127)
    steps = torch.arange(b.shape[1], device=b.device).div(128, rounding_mode="floor").remainder(7)
    steps = steps.to(torch.uint8)
    b_codes = torch.randint_like(b_scale.view(torch.uint8), 0, 4) + 115 + steps[:, None]
    b_codes[4, row, 9] = b_codes[4, row].max() - 12
    inputs = (a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), ids)
    out = run_into_guarded_out(make_op(workload, inputs), workload, *inputs)
    assert bool((out[ids == 4, row] == 2.0 ** (int(b_codes[4, row, 9]) - 123)).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path", _ROW_REFERENCE_PATHS)
def test_mxfp4_grouped_gemm_row_reference_folds_a_row_spanning_eleven_binades(path: str) -> None:
    """Weight row 77's codes span eleven binades over K, the most a fold takes: its lowest
    sub-block sits five binades under the row's reference, its highest six over. Even tokens'
    only nonzero products lie in the lowest sub-block, odd tokens' in the highest, and each
    keeps its exact value: 32 * 0.5 * 2 ** -12 and 32 * 0.5 * 2 ** -1."""
    workload, make_op = _row_reference_case(path, 256, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.zeros_like(a.float())
    a[0::2, 288:320] = 1.0
    a[1::2, 1280:1312] = 1.0
    a = a.to(torch.float8_e4m3fn)
    b = torch.full_like(b, 0x11)
    a_codes = torch.full_like(a_scale.view(torch.uint8), 127)
    b_codes = torch.full_like(b_scale.view(torch.uint8), 120)
    b_codes[:, 77, 9] = 115
    b_codes[:, 77, 40] = 126
    inputs = (a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), ids)
    out = make_op(workload, inputs)(*inputs)
    owned = ids < len(SIZES)
    even = owned & (torch.arange(ids.numel(), device=ids.device) % 2 == 0)
    assert bool((out[even, 77] == 2.0**-8).all())
    assert bool((out[owned & ~even, 77] == 8.0).all())
    assert bool((out[owned][:, :77] == 2.0**-3).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path", _BLOCK_REFERENCE_PATHS)
def test_mxfp4_grouped_gemm_row_reference_rows_of_distinct_references(path: str) -> None:
    """Weight row r's codes are all 120 + r % 5, so neighbouring rows fold to different
    references and a sub-block decoded under another row's reference lands binades off. Every
    product is 0.5 * 2 ** (code - 127) under unit token scales, and each column's exact sum over
    K = 2048 is 2 ** (code - 117)."""
    workload, make_op = _row_reference_case(path, 256, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.ones_like(a.float()).to(a.dtype)
    b = torch.full_like(b, 0x11)
    a_codes = torch.full_like(a_scale.view(torch.uint8), 127)
    rows = torch.arange(b.shape[1], device=b.device)
    codes = (120 + rows % 5).to(torch.uint8)
    b_codes = codes[None, :, None].expand_as(b_scale.view(torch.uint8)).contiguous()
    inputs = (a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), ids)
    out = make_op(workload, inputs)(*inputs)[ids < b.shape[0]]
    expected = torch.exp2(codes.float() - 117).to(out.dtype)
    assert bool((out == expected[None, :]).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path", _ROW_REFERENCE_PATHS)
def test_mxfp4_grouped_gemm_row_reference_weight_scales_past_the_fold(path: str) -> None:
    """Whole weight rows under e8m0 codes the fold does not take, each on the sub-block
    contraction with the other rows of its tile: code 255 (NaN) makes its column NaN, and
    codes 0 (2 ** -127, subnormal), 30 and 200 give the exact sums 2048 * 2 ** -127,
    2048 * 2 ** -97 and 2048 * 2 ** 73; the second weight tile folds."""
    workload, make_op = _row_reference_case(path, 256, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.ones_like(a.float()).to(a.dtype)
    b = torch.full_like(b, 0x22)
    a_codes = torch.full_like(a_scale.view(torch.uint8), 127)
    b_codes = torch.full_like(b_scale.view(torch.uint8), 127)
    for row, code in ((3, 255), (7, 0), (11, 30), (13, 200)):
        b_codes[:, row, :] = code
    inputs = (a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), ids)
    out = make_op(workload, inputs)(*inputs)[ids < len(SIZES)]
    assert bool(out[:, 3].isnan().all())
    for row, value in ((7, 2.0**-116), (11, 2.0**-86), (13, 2.0**84)):
        assert bool((out[:, row] == value).all())
    assert bool((out[:, 128:] == 2048).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path", _ROW_REFERENCE_PATHS)
def test_mxfp4_grouped_gemm_row_reference_token_scale_past_the_fold(path: str) -> None:
    """A token scale of 2 ** 123 beside weight scales of 2 ** -63: folded to the row's
    reference, a step's products under the token scale alone overflow float32. The task
    contracts sub-block by sub-block instead, and each output is the products' finite sum,
    2048 * 448 * 6 * 2 ** 60."""
    workload, make_op = _row_reference_case(path, 256, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.full_like(a.float(), 448.0).to(a.dtype)
    b = torch.full_like(b, 0x77)
    a_scale = torch.full_like(a_scale.view(torch.uint8), 250).view(a_scale.dtype)
    b_scale = torch.full_like(b_scale.view(torch.uint8), 64).view(b_scale.dtype)
    inputs = (a, a_scale, b, b_scale, ids)
    out = make_op(workload, inputs)(*inputs)
    expected = torch.tensor(2048 * 448 * 6 * 2.0**60, dtype=torch.bfloat16)
    assert bool((out[ids < len(SIZES)] == expected.to(out.device)).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path", _ROW_REFERENCE_PATHS)
def test_mxfp4_grouped_gemm_row_reference_keeps_terms_a_step_fold_flushes(path: str) -> None:
    """Weight and token scales of 2 ** -63 and one nonzero product a K step, 1 * 0.5: each
    step's term is 2 ** -127, which a step folded to its own largest scale forms on its own
    and flushes to zero. Folded to the row's reference, the steps add six binades up and the
    reference scales their sum once: each output is the exact 16 * 2 ** -127 = 2 ** -123 over
    K = 2048."""
    workload, make_op = _row_reference_case(path, 256, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.zeros_like(a.float())
    a[:, ::128] = 1.0
    a = a.to(torch.float8_e4m3fn)
    b = torch.full_like(b, 0x11)
    a_codes = torch.full_like(a_scale.view(torch.uint8), 64)
    b_codes = torch.full_like(b_scale.view(torch.uint8), 64)
    inputs = (a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), ids)
    out = make_op(workload, inputs)(*inputs)[ids < len(SIZES)]
    assert bool((out == 2.0**-123).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("path", _ROW_REFERENCE_PATHS)
def test_mxfp4_grouped_gemm_row_reference_token_code_zero(path: str) -> None:
    """A token code of 0 (2 ** -127), an all-zero block's, keeps its task folded, where the
    scale flushes to zero as the register path's does: each output, K * 2 ** 63 * 2 ** -127,
    comes out 0, within the documented ``K * 2 ** -52``; the unfolded contraction would keep
    it."""
    workload, make_op = _row_reference_case(path, 256, 2048)
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.ones_like(a.float()).to(a.dtype)
    a_scale = torch.zeros_like(a_scale.view(torch.uint8)).view(a_scale.dtype)
    b = torch.full_like(b, 0x22)
    b_scale = torch.full_like(b_scale.view(torch.uint8), 190).view(b_scale.dtype)
    inputs = (a, a_scale, b, b_scale, ids)
    out = make_op(workload, inputs)(*inputs)[ids < len(SIZES)]
    assert bool((out == 0).all())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "align",
    [
        # Runs of whole 128-row tiles: the shared-decode kernel.
        pytest.param(256, marks=pytest.mark.smoke, id="shared-decode"),
        # 64-row tiles: the register-fragment kernel.
        pytest.param(64, marks=pytest.mark.full, id="register-fragments"),
    ],
)
def test_mxfp4_grouped_gemm_skips_trailing_padding_tiles(align: int) -> None:
    """Aligned per-row ids ending in padding row tiles marked E: those tiles are skipped, and
    with more tasks than SMs (64 weight tiles a row tile) each CTA meets skipped tasks after
    the ones it runs, which load no code table."""
    sizes, pad = [5, 300, 0, 77], 512
    workload = _contiguous_workload(
        contiguous_layout("aligned", "per_row", align), sizes, N=8192, K=2048
    )
    a, a_scale, b, b_scale, ids = workload.gen_inputs()
    a = torch.cat([a, a[:pad]])
    a_scale = torch.cat([a_scale, a_scale[:pad]])
    ids = torch.cat([ids, torch.full((pad,), len(sizes), dtype=ids.dtype, device=ids.device)])
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"])
    run_into_guarded_out(op, workload, a, a_scale, b, b_scale, ids)


@pytest.mark.sm90
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_tune_picks_a_correct_config() -> None:
    """The config a tuning picks computes the GEMM correctly."""
    workload = _workload(64, E=4, N=256, K=256)
    inputs = with_counts(workload, [64, 0, 33, 10])
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=64))
    op.request_tune()
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_shared_decode_tune_picks_a_correct_config() -> None:
    """Tuning aligned rows under e8m0 scales, which decode into shared memory, picks a config
    that computes the GEMM correctly."""
    workload = _aligned_workload(256, 2048)
    inputs = workload.gen_inputs()
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    op.request_tune()
    run_into_guarded_out(op, workload, *inputs)
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMMXFP4SharedDecodeKernel)


@pytest.mark.smoke
def test_mxfp4_grouped_gemm_rejects_scales_of_two_dtypes() -> None:
    """Both scales take one dtype: an e8m0 a_scale beside a float32 b_scale is refused."""
    workload = _workload(16, E=2, N=128, K=128)
    a, a_scale, b, _, metadata = workload.gen_inputs()
    b_scale = torch.ones(2, 128, 4, dtype=torch.float32, device=a.device)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    with pytest.raises(ValueError, match="b_scale"):
        op(a, a_scale, b, b_scale, metadata)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_refuses_n_off_the_store_unit() -> None:
    """The output's TMA store moves whole 16-byte units: N off a multiple of 8 is refused
    before anything is built."""
    workload = _workload(16, E=2, N=100, K=128)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    with pytest.raises(Exception, match="multiple of 8"):
        op(*workload.gen_inputs())
    assert not list(op.iter_kernels())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_refuses_an_empty_contraction() -> None:
    """K = 0 satisfies the signature (K a multiple of 128) but leaves no K step to contract: it
    is refused before anything is built."""
    device = run_device()
    a = torch.empty(2, 16, 0, dtype=torch.float8_e4m3fn, device=device)
    a_scale = torch.empty(2, 16, 0, dtype=torch.float32, device=device)
    b = torch.empty(2, 128, 0, dtype=torch.uint8, device=device)
    b_scale = torch.empty(2, 128, 0, dtype=torch.float32, device=device)
    metadata = torch.tensor([16, 3], dtype=torch.int32, device=device)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    with pytest.raises(ValueError, match="positive multiple of 128"):
        op(a, a_scale, b, b_scale, metadata)
    assert not list(op.iter_kernels())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    "metadata_kind",
    [
        pytest.param("per_row", id="per-row"),
        pytest.param("physical_psum", id="psum"),
        pytest.param(None, id="masked"),
    ],
)
def test_mxfp4_grouped_gemm_refuses_experts_whose_walk_state_overflows_shared_memory(
    metadata_kind: str | None,
) -> None:
    """The task walk keeps each expert's tile end in shared memory, and under tight per-row ids
    each expert's row end too: 65536 experts, over tight runs or 8-row slabs, leave no room
    beside the default tile, and the call is refused before anything is built."""
    experts = 65536
    if metadata_kind is None:
        workload = _workload(8, E=experts, N=8, K=128)
    else:
        workload = _contiguous_workload(
            contiguous_layout("tight", metadata_kind), [0] * (experts - 1) + [16], N=8, K=128
        )
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"])
    with pytest.raises(ValueError, match="task-walk state in shared memory.*beside the default"):
        op(*workload.gen_inputs())
    assert not list(op.iter_kernels())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("kernel_type", "scale_dtype", "k"),
    [
        pytest.param(MoEGroupedGEMMMXFP4Kernel, torch.float8_e8m0fnu, 128, id="e8m0"),
        pytest.param(MoEGroupedGEMMMXFP4Kernel, torch.float32, 128, id="float32"),
        pytest.param(
            MoEGroupedGEMMMXFP4SharedDecodeKernel, torch.float8_e8m0fnu, 2048, id="decode"
        ),
    ],
)
def test_mxfp4_grouped_gemm_refuses_experts_past_the_default_tiles_walk_bound(
    kernel_type: type, scale_dtype: torch.dtype, k: int
) -> None:
    """Aligned psum runs take the tallest default tile their alignment allows: the most experts
    the refusal names fit beside its shallowest ring and get a default config, one more
    expert's table would not fit, and one more expert is refused."""

    def call(experts: int) -> MGroupedGEMMMXFP4Call:
        return MGroupedGEMMMXFP4Call(
            device=torch.device(run_device()),
            kind="contiguous",
            packing="aligned",
            metadata_kind="physical_psum",
            alignment=128,
            scale_dtype=scale_dtype,
            num_groups=experts,
            m=128,
            n=128,
            k=k,
        )

    named = re.search(r"at most (\d+) experts", kernel_type.refusal(call(1 << 20)))
    most = int(named.group(1))
    assert most > 32
    assert kernel_type.refusal(call(most)) is None
    kernel = kernel_type(call(most))
    shallowest = {**kernel.default_config, "num_stages": min(kernel_type._NUM_STAGES)}
    assert shallowest["block_m"] == 128
    tighter = kernel.smem_limit - walk_smem_bytes(1, "aligned", "physical_psum")
    assert kernel.config_refusal(shallowest, **{**kernel._refusal_inputs(), "smem_limit": tighter})
    assert f"at most {most} experts" in kernel_type.refusal(call(most + 1))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_refuses_runs_aligned_off_the_row_tile() -> None:
    """Aligned runs are tiled in whole 8-row tiles: alignment 4 is refused before anything is
    built."""
    workload = _contiguous_workload(
        contiguous_layout("aligned", "per_row", 4), [5, 3], N=128, K=128
    )
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"])
    with pytest.raises(ValueError, match="aligned runs"):
        op(*workload.gen_inputs())
    assert not list(op.iter_kernels())


def _compiled_smem(program) -> int:
    """The dynamic shared memory a built program launches with plus its static arrays."""
    host = program.get_host_source()
    # The launch's last integer argument is its dynamic shared memory.
    dynamic = int(
        re.findall(r"\(\(int64_t\)(\d+)\)", host[: host.rfind("_kernel_packed == NULL")])[-1]
    )
    element_bytes = {"uint64_t": 8, "float": 4, "int": 4, "uchar": 1}
    arrays = re.findall(
        r"__shared__ (?:__align__\(\d+\) )?(\w+) \w+\[(\d+)\]", program.get_kernel_source()
    )
    return dynamic + sum(element_bytes[dtype] * int(count) for dtype, count in arrays)


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("k", "scale_dtype", "block_m", "block_n", "layout"),
    [
        pytest.param(
            2048,
            torch.float8_e8m0fnu,
            64,
            256,
            MaskedLayoutSpec(max_m=64),
            marks=pytest.mark.smoke,
            id="tma-tables",
        ),
        # Code-table rows of 176 bytes come by one bulk copy and take no token table.
        pytest.param(
            1408,
            torch.float8_e8m0fnu,
            64,
            192,
            MaskedLayoutSpec(max_m=64),
            marks=pytest.mark.full,
            id="bulk-tables",
        ),
        pytest.param(
            512,
            torch.float32,
            64,
            192,
            MaskedLayoutSpec(max_m=64),
            marks=pytest.mark.full,
            id="scales-a-stage",
        ),
        pytest.param(
            2048,
            torch.float8_e8m0fnu,
            64,
            256,
            ContiguousLayoutSpec.tight_per_row(),
            marks=pytest.mark.full,
            id="tight-per-row-ends",
        ),
    ],
)
def test_mxfp4_grouped_gemm_smem_model_matches_the_build(
    k: int, scale_dtype: torch.dtype, block_m: int, block_n: int, layout
) -> None:
    """``_smem_bytes``, which the config refusal and the stage choice read, counts the shared
    memory the built program takes beside the task walk's ``walk_smem_bytes``, plus 1024 bytes
    of code-table alignment under the tables."""
    call = MGroupedGEMMMXFP4Call(
        device=torch.device(run_device()),
        **layout_call_fields(layout),
        scale_dtype=scale_dtype,
        num_groups=4,
        m=256,
        n=256,
        k=k,
    )
    kernel = MoEGroupedGEMMMXFP4FwdOp(layout).kernel_for("grouped_gemm_mxfp4", lambda: call)
    config = {"block_m": block_m, "block_n": block_n, "num_stages": 4, "num_sms": 4}
    scale_bytes, scale_k = kernel.scale_bytes, kernel.scale_k
    tables = _uses_tables(block_m, block_n, 4, scale_bytes, scale_k, kernel.smem_limit)
    assert tables == (scale_bytes == 1)
    modelled = _smem_bytes(block_m, block_n, 4, scale_bytes, scale_k, tables)
    modelled += walk_smem_bytes(call.num_groups, call.packing, call.metadata_kind)
    assert modelled - _compiled_smem(kernel.kernel(**config)) == (1024 if tables else 0)


# SM90's opt-in shared memory a block, less the kernels' headroom.
_SM90_SMEM_LIMIT = (
    BLOCK_SHARED_BYTES_OPT_IN[90] - MoEGroupedGEMMMXFP4SharedDecodeKernel._SMEM_HEADROOM
)


def _shared_decode_refusal(num_stages: int, scale_k: int, smem_limit: int) -> str | None:
    """Why a 128 x 128 shared-decode config of ``num_stages`` is refused on 132 SMs."""
    config = {"block_m": 128, "block_n": 128, "num_stages": num_stages, "num_sms": 132}
    return MoEGroupedGEMMMXFP4SharedDecodeKernel.config_refusal(
        config, sm_count=132, smem_limit=smem_limit, scale_k=scale_k, alignment=128
    )


def _aligned_kernel(k: int):
    """The implementation the op selects for 512 rows of four experts in aligned 128-row runs
    under e8m0 scales, N = 256."""
    call = MGroupedGEMMMXFP4Call(
        device=torch.device(run_device()),
        kind="contiguous",
        packing="aligned",
        metadata_kind="per_row",
        alignment=128,
        scale_dtype=torch.float8_e8m0fnu,
        num_groups=4,
        m=512,
        n=256,
        k=k,
    )
    layout = _aligned_workload(256, k).call.arguments()["layout"]
    op = MoEGroupedGEMMMXFP4FwdOp(layout, target=BUILTIN)
    return op.kernel_for("grouped_gemm_mxfp4", lambda: call)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "k",
    [
        pytest.param(2048, marks=pytest.mark.smoke, id="k2048"),
        pytest.param(4096, marks=pytest.mark.full, id="k4096"),
    ],
)
def test_mxfp4_grouped_gemm_shared_decode_smem_model_matches_the_build(k: int) -> None:
    """``_shared_decode_smem_bytes``, which the dispatch, the config refusal and the stage choice
    read, counts the shared memory the built program takes, plus 1024 bytes of code-table
    alignment."""
    kernel = _aligned_kernel(k)
    assert isinstance(kernel, MoEGroupedGEMMMXFP4SharedDecodeKernel)
    config = kernel.default_config
    modelled = _shared_decode_smem_bytes(config["block_n"], config["num_stages"], kernel.scale_k)
    assert modelled - _compiled_smem(kernel.kernel(**config)) == 1024


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_shared_decode_takes_the_modelled_shared_memory() -> None:
    """A shared-decode config is refused one byte under the shared memory
    ``_shared_decode_smem_bytes`` models and taken at it; a call whose shallowest ring does not
    fit (K = 16384, whose code tables alone pass 160 KiB) keeps the register-fragment kernel."""
    scale_k = 4096 // 128
    need = _shared_decode_smem_bytes(128, 4, scale_k)
    assert "shared memory" in _shared_decode_refusal(4, scale_k, need - 1)
    assert _shared_decode_refusal(4, scale_k, need) is None
    # The tuning candidates at K = 2048 are the ring depths that fit beside the tiles and whose
    # unrolled loop tiles its 16 steps; depth 8 tiles them but does not fit.
    assert [c["num_stages"] for c in _aligned_kernel(2048).autotune_configs] == [2, 4]
    assert not isinstance(_aligned_kernel(16384), MoEGroupedGEMMMXFP4SharedDecodeKernel)


@pytest.mark.smoke
def test_mxfp4_grouped_gemm_shared_decode_refuses_a_ring_its_unrolled_loop_cannot_tile() -> None:
    """Each task of the shared decode starts every ring at its first stage, which holds while its
    K loop, unrolled by twice the ring depths' least common multiple, tiles the K steps: a token
    ring 3 deep at K = 2048 (16 steps, an unroll of 12) is refused, the refusal naming the
    unroll, and rings 2 and 4 deep are taken."""
    scale_k = 2048 // 128
    assert "unrolls the K steps by 12" in _shared_decode_refusal(3, scale_k, _SM90_SMEM_LIMIT)
    assert _shared_decode_refusal(2, scale_k, _SM90_SMEM_LIMIT) is None
    assert _shared_decode_refusal(4, scale_k, _SM90_SMEM_LIMIT) is None


@pytest.mark.smoke
def test_mxfp4_grouped_gemm_takes_bulk_tables_under_the_tma_bound() -> None:
    """A code table whose rows no TMA box divides comes by one bulk copy without token code
    tables; it is taken only where those token tables would fit beside it too. On a 128 x 128
    tile and a 7-deep ring, K = 1792's tables fit by their own size but not with token tables,
    so the scales come a stage at a time; a smaller tile takes them."""
    smem_limit = _SM90_SMEM_LIMIT
    scale_k = 1792 // 128
    assert _smem_bytes(128, 128, 7, 1, scale_k, True) <= smem_limit
    assert not _uses_tables(128, 128, 7, 1, scale_k, smem_limit)
    assert _uses_tables(64, 128, 4, 1, scale_k, smem_limit)


_TIGHT_PSUM = contiguous_layout("tight", "physical_psum")


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("sizes", "n", "k", "token_codes"),
    [
        pytest.param(
            LOOKUP_SIZES["decode-e256"], 256, 2048, None, marks=pytest.mark.smoke, id="decode-e256"
        ),
        pytest.param(
            [0, 0, 0, 16, 0, 0, 0, 0], 128, 1024, None, marks=pytest.mark.full, id="one-expert"
        ),
        pytest.param([9, 0, 1, 3, 2, 1], 192, 1024, None, marks=pytest.mark.full, id="runs"),
        pytest.param(
            LOOKUP_SIZES["decode-e256"],
            256,
            2048,
            (1, 4),
            marks=pytest.mark.full,
            id="subnormal-products",
        ),
    ],
)
def test_mxfp4_grouped_gemm_decode_matches_the_general_kernel_bitwise(
    sizes: list, n: int, k: int, token_codes: tuple | None
) -> None:
    """Few rows in all take the decode kernel, whose output equals the general kernel's bit for
    bit: the same folded steps contracted on the same fp8 WGMMA, promoted by the same fused
    multiply-adds in the same order. The general kernel serves the same call with a 64-row tile
    of rows that no expert owns appended. The rows: DeepSeek-V4-Flash's decode, one in each of
    six experts spread over 256; all on one expert; runs of one to nine; and DeepSeek-V4-Flash's
    decode under token scales of ``2 ** -126`` to ``2 ** -124``, whose products with a step fall
    below float32's normal range, where an unfused multiply flushes them to zero."""
    workload = _contiguous_workload(_TIGHT_PSUM, sizes, N=n, K=k)
    a, a_scale, b, b_scale, ends = workload.gen_inputs()
    if token_codes is not None:
        codes = torch.randint(*token_codes, a_scale.shape, dtype=torch.uint8, device=a.device)
        a_scale = codes.view(a_scale.dtype)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    out = run_into_guarded_out(op, workload, a, a_scale, b, b_scale, ends)
    unowned = 64
    a_bytes, scale_codes = a.view(torch.uint8), a_scale.view(torch.uint8)
    wide = op(
        torch.cat([a_bytes, a_bytes[:1].repeat(unowned, 1)]).view(a.dtype),
        torch.cat([scale_codes, scale_codes[:1].repeat(unowned, 1)]).view(a_scale.dtype),
        b,
        b_scale,
        ends,
    )
    kinds = {type(kernel) for kernel in op.iter_kernels()}
    assert kinds == {MoEGroupedGEMMMXFP4DecodeKernel, MoEGroupedGEMMMXFP4Kernel}
    assert torch.equal(out.view(torch.int16), wide[: a.shape[0]].view(torch.int16))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_decode_stores_each_run_and_no_other_row() -> None:
    """Few tight runs: one of nine rows, which one CTA's WGMMA takes as two 8-row tiles, the
    second of one row; one of three; single rows; empty experts; and two rows past the last run
    that no expert owns. Each run's rows match the reference; the unowned rows keep what the
    output held."""
    sizes = [9, 0, 1, 3] + [0] * 251 + [1]
    workload = _contiguous_workload(_TIGHT_PSUM, sizes, N=256, K=2048)
    a, a_scale, b, b_scale, ends = workload.gen_inputs()
    extra = 2
    a = torch.cat([a, a[:extra]])
    a_scale = torch.cat([a_scale, a_scale[:extra]])
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    out = torch.full((a.shape[0], b.shape[1]), SENTINEL, dtype=torch.bfloat16, device=a.device)
    # The reference leaves the rows past the last run out of the comparison.
    check(workload, op, a, a_scale, b, b_scale, ends, runs=functools.partial(op, out=out))
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMMXFP4DecodeKernel)
    assert bool((out[-extra:] == SENTINEL).all()), "a row no expert owns was stored"


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("row", "step"),
    [
        pytest.param(70, 2, id="row-g-box-0"),
        pytest.param(78, 13, id="row-g8-box-3"),
    ],
)
@pytest.mark.parametrize(
    ("sizes", "n", "k", "expert"),
    [
        pytest.param(
            LOOKUP_SIZES["decode-e256"], 256, 2048, 51, marks=pytest.mark.smoke, id="decode-e256"
        ),
        pytest.param(
            [0, 0, 0, 0, 0, 13, 0, 0], 128, 3072, 5, marks=pytest.mark.full, id="one-expert"
        ),
    ],
)
def test_mxfp4_grouped_gemm_decode_splits_a_tile_that_does_not_fold(
    sizes: list, n: int, k: int, expert: int, row: int, step: int
) -> None:
    """One weight row whose codes at K step ``step`` span six binades, one past what a fold
    keeps in e4m3's normal range, its other weights zero and its weights at the far sub-block
    0.5: under a fold those would encode as zero. Row 70 is a thread's first row, its step in
    code box 0; row 78 is the same thread's second row, its step in code box 3, which another
    lane of the row quad folds. Its 64-row tile is streamed again and contracted sub-block by
    sub-block, while the tiles beside it fold, and every row matches the reference."""
    workload = _contiguous_workload(_TIGHT_PSUM, sizes, N=n, K=k)
    a, a_scale, b, b_scale, ends = workload.gen_inputs()
    b = b.clone()
    b[expert, row] = 0
    b[expert, row, 16 * (4 * step + 1) : 16 * (4 * step + 2)] = 0x11
    codes = b_scale.view(torch.uint8).clone()
    codes[expert, row, 4 * step : 4 * step + 4] = torch.tensor(
        [134, 128, 134, 134], dtype=torch.uint8
    )
    inputs = (a, a_scale, b, codes.view(torch.float8_e8m0fnu), ends)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    run_into_guarded_out(op, workload, *inputs)
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMMXFP4DecodeKernel)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("weights", "weight_code", "token_code", "expected"),
    [
        pytest.param(0x22, 0, 254, 2048.0, marks=pytest.mark.smoke, id="weight-code-0"),
        pytest.param(0x44, 254, 100, 2.0**112, marks=pytest.mark.full, id="weight-past-float32"),
    ],
)
def test_mxfp4_grouped_gemm_decode_scale_codes_outside_the_fold_range(
    weights: int, weight_code: int, token_code: int, expected: float
) -> None:
    """Few rows under e8m0 weight codes past those a fold's float32 holds: a scale of
    2 ** -127, a subnormal, under token scales of 2 ** 127, and weights of 2 under a scale of
    2 ** 127, past float32, under token scales of 2 ** -27. Ones times weights of 1 or 2 give
    each output its exact value."""
    workload = _contiguous_workload(_TIGHT_PSUM, LOOKUP_SIZES["decode-e256"], N=256, K=2048)
    a, a_scale, b, b_scale, ends = workload.gen_inputs()
    a = torch.ones_like(a.float()).to(a.dtype)
    a_scale = torch.full_like(a_scale.view(torch.uint8), token_code).view(a_scale.dtype)
    b = torch.full_like(b, weights)
    b_scale = torch.full_like(b_scale.view(torch.uint8), weight_code).view(b_scale.dtype)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    out = op(a, a_scale, b, b_scale, ends)
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMMXFP4DecodeKernel)
    assert bool((out == expected).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_decode_scale_code_nan() -> None:
    """DeepSeek-V4-Flash's decode under e8m0 scales of code 255, NaN: one weight row's over a
    whole K step, which a fold would read as infinite, and one row's token scale. That weight
    row's column in its expert's row and that row are NaN, and no other output."""
    workload = _contiguous_workload(_TIGHT_PSUM, LOOKUP_SIZES["decode-e256"], N=256, K=2048)
    a, a_scale, b, b_scale, ends = workload.gen_inputs()
    a_codes = torch.full_like(a_scale.view(torch.uint8), 127)
    b_codes = torch.full_like(b_scale.view(torch.uint8), 127)
    a_codes[4, 2] = 255
    b_codes[153, 5, 8:12] = 255
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    out = op(a, a_codes.view(a_scale.dtype), b, b_codes.view(b_scale.dtype), ends)
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMMXFP4DecodeKernel)
    expected = torch.zeros_like(out, dtype=torch.bool)
    expected[4, :] = True
    expected[3, 5] = True
    assert torch.equal(out.isnan(), expected)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("sizes", "layout", "dtype_case", "n", "k", "kernel_type"),
    [
        pytest.param(
            [0, 0, 0, 16] + [0] * 252,
            _TIGHT_PSUM,
            _E8M0,
            256,
            2048,
            MoEGroupedGEMMMXFP4DecodeKernel,
            marks=pytest.mark.smoke,
            id="one-cta-holds-the-rows",
        ),
        pytest.param(
            [0, 0, 0, 17] + [0] * 252,
            _TIGHT_PSUM,
            _E8M0,
            256,
            2048,
            MoEGroupedGEMMMXFP4Kernel,
            marks=pytest.mark.full,
            id="one-row-past",
        ),
        pytest.param(
            LOOKUP_SIZES["decode-e256"],
            _TIGHT_PSUM,
            _E8M0,
            256,
            1536,
            MoEGroupedGEMMMXFP4Kernel,
            marks=pytest.mark.full,
            id="k-past-a-whole-ring",
        ),
        pytest.param(
            [int(g % 683 == 5) for g in range(4096)],
            _TIGHT_PSUM,
            _E8M0,
            128,
            1024,
            MoEGroupedGEMMMXFP4Kernel,
            marks=pytest.mark.full,
            id="experts-past-the-lookup",
        ),
        pytest.param(
            [1, 0, 2, 0, 3, 0, 0, 1],
            _TIGHT_PSUM,
            _E8M0,
            72,
            1024,
            MoEGroupedGEMMMXFP4Kernel,
            marks=pytest.mark.full,
            id="n-past-whole-weight-tiles",
        ),
        pytest.param(
            [1, 0, 2, 0, 3, 0, 0, 1],
            contiguous_layout("tight", "per_row"),
            _E8M0,
            128,
            1024,
            MoEGroupedGEMMMXFP4Kernel,
            marks=pytest.mark.full,
            id="per-row-metadata",
        ),
        pytest.param(
            [1, 0, 2, 0, 3, 0, 0, 1],
            _TIGHT_PSUM,
            _F32,
            128,
            1024,
            MoEGroupedGEMMMXFP4Kernel,
            marks=pytest.mark.full,
            id="float32-scales",
        ),
    ],
)
def test_mxfp4_grouped_gemm_takes_the_decode_kernel_while_one_cta_holds_a_run(
    sizes: list, layout: dict, dtype_case: dict, n: int, k: int, kernel_type: type
) -> None:
    """Tight psum rows under e8m0 scales take the decode kernel while one CTA's WGMMA
    accumulators, which share a thread's registers with its weight fragments, hold every run
    whole, all rows on one expert included, and the general kernel at one row more. Few rows
    take the general kernel when K is not a whole number of the decode kernel's rings, whose
    redo round restarts the ring; when they lie over more experts than its run lookup holds;
    when N is not a whole number of its 64-row weight tiles; when the metadata is per row,
    not the run ends its lookup reads; and under float32 scales, which it does not fold. Each
    matches the reference."""
    workload = _contiguous_workload(layout, sizes, dtype_case, N=n, K=k)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    run_into_guarded_out(op, workload, *workload.gen_inputs())
    assert type(next(op.iter_kernels())) is kernel_type


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_mxfp4_grouped_gemm_decode_tune_picks_a_correct_config() -> None:
    """Tuning DeepSeek-V4-Flash's decode picks a config of the decode kernel that computes the
    GEMM correctly, and offers no ring shallower than two code boxes' eight K steps, which the
    redo round's code-box wait needs to return."""
    workload = _contiguous_workload(_TIGHT_PSUM, LOOKUP_SIZES["decode-e256"], N=256, K=2048)
    op = MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    op.request_tune()
    run_into_guarded_out(op, workload, *workload.gen_inputs())
    kernel = next(op.iter_kernels())
    assert isinstance(kernel, MoEGroupedGEMMMXFP4DecodeKernel)
    assert min(config["num_stages"] for config in kernel.autotune_configs) >= 8
    assert kernel.config["num_stages"] >= 8


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("dtype_case", "first", "second", "n", "k"),
    [
        pytest.param(
            _E8M0,
            LOOKUP_SIZES["decode-e256"],
            [0, 0, 0, 16] + [0] * 252,
            256,
            2048,
            marks=pytest.mark.smoke,
            id="decode",
        ),
        pytest.param(_F32, [2] * 8, [8] * 8, 128, 512, marks=pytest.mark.full, id="general"),
    ],
)
def test_mxfp4_grouped_gemm_row_counts_share_one_built_kernel(
    dtype_case: dict, first: list, second: list, n: int, k: int
) -> None:
    """Calls of two row counts that one kernel serves, the rows its program's dynamic extent,
    build that kernel once: the decode kernel's few rows, and the general kernel's rows under
    float32 scales, which the decode kernel refuses."""
    op = None
    for sizes in (first, second):
        workload = _contiguous_workload(_TIGHT_PSUM, sizes, dtype_case, N=n, K=k)
        op = op or MoEGroupedGEMMMXFP4FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
        run_into_guarded_out(op, workload, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1
