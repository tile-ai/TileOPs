"""Tests for the MXFP4 M-grouped GEMM op."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.ops.moe_grouped_gemm_helpers import (
    SENTINEL,
    SIZES,
    check_manifest_row,
    contiguous_layout,
    run_into_guarded_out,
    with_counts,
)
from tests.ops.moe_grouped_gemm_mxfp4_helpers import (
    LOOKUP_SIZES,
    mxfp4_contiguous_workload,
    mxfp4_workload,
)
from tests.workload_test_base import check
from tileops._ops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp
from tileops.manifest import load_workloads
from tileops.validation.workloads.moe import MoEGroupedGEMMMXFP4Workload
from tileops.validation.workloads.numerics import compare_outputs

_OP = "MoEGroupedGEMMMXFP4FwdOp"
_E8M0 = {"S": "float8_e8m0fnu"}
_F32 = {"S": "float32"}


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
    workload = mxfp4_workload(max_m, dtype_case, E=len(counts), **dims)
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
    workload = mxfp4_workload(64, dtype_case, E=len(counts), N=1184, K=1408)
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
    workload = mxfp4_workload(16, E=1, N=128, K=k)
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
    workload = mxfp4_workload(16, E=1, N=128, K=256)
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
    workload = mxfp4_workload(16, E=1, N=128, K=128)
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
    workload = mxfp4_workload(16, E=1, N=128, K=128)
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
    workload = mxfp4_workload(16, E=1, N=128, K=128)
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
    workload = mxfp4_workload(16, dtype_case, E=1, N=128, K=128)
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
    workload = mxfp4_workload(64, E=8, N=3072, K=512)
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
    workload = mxfp4_contiguous_workload(layout, sizes, dtype_case, N=n, K=k)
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
        workload = mxfp4_workload(max(sizes), E=len(sizes), N=256, K=512)
        op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=max(sizes)))
        run_into_guarded_out(op, workload, *with_counts(workload, sizes))
        return
    workload = mxfp4_contiguous_workload(layout, sizes, N=256, K=512)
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
        mxfp4_contiguous_workload(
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
    workload = mxfp4_contiguous_workload(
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
    workload = mxfp4_workload(64, E=4, N=256, K=256)
    inputs = with_counts(workload, [64, 0, 33, 10])
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=64))
    op.request_tune()
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_mxfp4_grouped_gemm_rejects_scales_of_two_dtypes() -> None:
    """Both scales take one dtype: an e8m0 a_scale beside a float32 b_scale is refused."""
    workload = mxfp4_workload(16, E=2, N=128, K=128)
    a, a_scale, b, _, metadata = workload.gen_inputs()
    b_scale = torch.ones(2, 128, 4, dtype=torch.float32, device=a.device)
    op = MoEGroupedGEMMMXFP4FwdOp(MaskedLayoutSpec(max_m=16))
    with pytest.raises(ValueError, match="b_scale"):
        op(a, a_scale, b, b_scale, metadata)
