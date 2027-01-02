import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_replay
from tests.ops.gemm_helpers import leave_nan_in_free_blocks, repacked_weights
from tests.workload_test_base import FixtureBase, check, misaligned
from tileops._utils import device_facts
from tileops.elementwise import SiLUAndMulFwdOp
from tileops.gemm import GEMMFP8FwdOp, GEMMFwdOp, GEMMINT8W8A8FwdOp, GEMMW4A8FwdOp, GEMMW4A16FwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.gemm import (
    GEMMFP8Workload,
    GEMMINT8W8A8Workload,
    GEMMW4A8MixedSignWorkload,
    GEMMW4A8Workload,
    GEMMW4A16BasisWorkload,
    GEMMW4A16Workload,
    GEMMWorkload,
    repack_w4a16_weight,
)
from tileops.validation.workloads.numerics import compare_outputs


class GEMMFixture(FixtureBase):
    PARAMS = [
        (
            "m, n, k, dtype, trans_a, trans_b, tune",
            [
                pytest.param(
                    1024,
                    1024,
                    1024,
                    torch.float16,
                    False,
                    False,
                    False,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="gemm")],
                    id="smoke-fp16-square",
                ),
                pytest.param(
                    1024,
                    1024,
                    1024,
                    torch.bfloat16,
                    False,
                    False,
                    False,
                    marks=pytest.mark.smoke,
                    id="smoke-bf16-square",
                ),
                pytest.param(
                    256,
                    512,
                    128,
                    torch.float16,
                    True,
                    False,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-tn-trans-a",
                ),
                pytest.param(
                    1,
                    7168,
                    16384,
                    torch.float16,
                    False,
                    True,
                    True,
                    marks=pytest.mark.full,
                    id="full-fp16-tuned-wide",
                ),
                pytest.param(
                    4,
                    3000,
                    2048,
                    torch.float16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-small-m4-swap-ab-ntail",
                ),
                pytest.param(
                    8,
                    2112,
                    7168,
                    torch.float16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-small-m8-splitk",
                ),
                pytest.param(
                    1440,
                    2080,
                    256,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-coop2-mn-tail",
                ),
                # The layouts whose A or B tile is MN-major, on the same M / N tails.
                pytest.param(
                    1440,
                    4600,
                    512,
                    torch.bfloat16,
                    True,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-coop2-tt-mn-tail",
                ),
                pytest.param(
                    1440,
                    4600,
                    512,
                    torch.bfloat16,
                    False,
                    False,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-coop2-nn-mn-tail",
                ),
                pytest.param(
                    1400,
                    2112,
                    256,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-coop2-176-wide-m-tail",
                ),
                pytest.param(
                    2800,
                    2112,
                    1024,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-pingpong-176-m-tail",
                ),
                pytest.param(
                    2840,
                    2080,
                    1024,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-pingpong-192-mn-tail",
                ),
                # The last 20 row tiles start with 40 tiles 144 wide; the full rows end in
                # a 128-column tail tile, and the last K step is partial.
                pytest.param(
                    4000,
                    7168,
                    1032,
                    torch.float16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-pingpong-176-narrow-144-mnk-tail",
                ),
                # 192-wide tiles whose last 24 row tiles start with 39 tiles 160 wide and
                # end in a 160-column tail tile.
                pytest.param(
                    3000,
                    7168,
                    1024,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-pingpong-192-narrow-160-mn-tail",
                ),
                # 256-wide coop2 tiles whose last 8 row tiles start with 16 tiles 240 wide;
                # the last K step is partial.
                pytest.param(
                    4000,
                    4096,
                    1032,
                    torch.float16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-coop2-256-narrow-240-mk-tail",
                ),
                # Every tile 144 wide: 30 narrow columns fill all 8 row tiles.
                pytest.param(
                    1000,
                    4320,
                    1024,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-pingpong-176-all-narrow-m-tail",
                ),
                # Every row tile narrow, each ending in 176-wide tiles and an N tail.
                pytest.param(
                    1000,
                    5504,
                    1024,
                    torch.float16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-pingpong-176-narrow-rows-only-mn-tail",
                ),
                # Every tile 240 wide on the coop2 256 grid.
                pytest.param(
                    1000,
                    6720,
                    1024,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-coop2-256-all-narrow-m-tail",
                ),
                pytest.param(
                    4000,
                    2090,
                    512,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-coop2-unaligned-n",
                ),
                pytest.param(
                    192,
                    6144,
                    128,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-basic-192-one-wave",
                ),
                pytest.param(
                    16,
                    24576,
                    512,
                    torch.bfloat16,
                    False,
                    False,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-basic-192-one-wave-nn",
                ),
                pytest.param(
                    128,
                    8448,
                    2048,
                    torch.bfloat16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-bf16-simple-cluster",
                ),
                # One-wave fill tiles, a width no basic tile has, two M tiles as a cluster: a
                # partial second M tile, an N tail and a K tail.
                pytest.param(
                    120,
                    7000,
                    1032,
                    torch.float16,
                    False,
                    True,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp16-fill-tails",
                ),
            ],
        ),
    ]


class GEMMFP8Fixture(FixtureBase):
    PARAMS = [
        (
            "m, n, k, dtype, scale_mode, out_dtype, bias",
            [
                pytest.param(
                    128,
                    128,
                    128,
                    torch.float8_e4m3fn,
                    "per_tensor",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.smoke,
                    id="smoke-fp8-e4m3-per-tensor",
                ),
                pytest.param(
                    128,
                    128,
                    128,
                    torch.float8_e5m2,
                    "per_tensor",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.smoke,
                    id="smoke-fp8-e5m2-per-tensor",
                ),
                pytest.param(
                    128,
                    256,
                    256,
                    torch.float8_e4m3fn,
                    "block128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128",
                ),
                pytest.param(
                    128,
                    256,
                    512,
                    torch.float8_e4m3fn,
                    "block128x128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128x128",
                ),
                pytest.param(
                    4096,
                    256,
                    256,
                    torch.float8_e4m3fn,
                    "block128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128-large-m",
                ),
                pytest.param(
                    8,
                    256,
                    128,
                    torch.float8_e4m3fn,
                    "per_tensor",
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-per-tensor-small-m-bias",
                ),
                pytest.param(
                    5,
                    200,
                    272,
                    torch.float8_e4m3fn,
                    "per_tensor",
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-per-tensor-swap-ab-tail",
                ),
                pytest.param(
                    256,
                    256,
                    6144,
                    torch.float8_e4m3fn,
                    "block128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128-split-k",
                ),
                pytest.param(
                    256,
                    256,
                    6144,
                    torch.float8_e4m3fn,
                    "per_tensor",
                    torch.bfloat16,
                    True,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-per-tensor-split-k-bias",
                ),
                pytest.param(
                    200,
                    300,
                    1536,
                    torch.float8_e4m3fn,
                    "block128x128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128x128-mn-tail",
                ),
                pytest.param(
                    512,
                    8580,
                    512,
                    torch.float8_e4m3fn,
                    "block128x128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128x128-multi-wave",
                ),
                pytest.param(
                    8,
                    300,
                    256,
                    torch.float8_e4m3fn,
                    "block128x128",
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128x128-general-kernel",
                ),
                pytest.param(
                    64,
                    256,
                    6144,
                    torch.float8_e4m3fn,
                    "block128x128",
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="full-fp8-e4m3-block128x128-general-split-k",
                ),
            ],
        ),
    ]


class GEMMW4A16Fixture(FixtureBase):
    PARAMS = [
        (
            "m, n, k, dtype",
            [
                pytest.param(
                    64,
                    64,
                    128,
                    torch.float16,
                    marks=pytest.mark.smoke,
                    id="smoke-w4a16-square",
                ),
                pytest.param(
                    1,
                    35,
                    384,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-w4a16-decode-short-k-n-tail",
                ),
                pytest.param(
                    1,
                    65,
                    1024,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-w4a16-decode-n-tail",
                ),
                pytest.param(
                    17,
                    65,
                    256,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-w4a16-small-mn-tail",
                ),
                pytest.param(
                    40,
                    4096,
                    1024,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-w4a16-deferred-scale-32-rows",
                ),
            ],
        ),
    ]


class GEMMW4A8Fixture(FixtureBase):
    PARAMS = [
        (
            "m, n, k",
            [
                pytest.param(1, 256, 512, marks=pytest.mark.smoke, id="smoke-w4a8-m1"),
                pytest.param(64, 256, 512, marks=pytest.mark.smoke, id="smoke-w4a8-m64"),
                pytest.param(
                    385, 2560, 128, marks=pytest.mark.full, id="full-w4a8-m385-n2560-k128"
                ),
                # The largest token count the decode kernel serves.
                pytest.param(32, 512, 1024, marks=pytest.mark.full, id="full-w4a8-m32"),
                # 112 row tiles on 132 SMs run a tile a CTA, with a ragged last tile and an odd
                # K-group count.
                pytest.param(
                    65, 14320, 384, marks=pytest.mark.full, id="full-w4a8-m65-one-wave-ragged-odd-k"
                ),
                # Short-K model projections at small token counts: one CTA per 64-row tile,
                # its 256-K items split over two units in the CTA.
                pytest.param(16, 7168, 2304, marks=pytest.mark.full, id="full-w4a8-decode-ds-m16"),
                pytest.param(32, 7168, 2304, marks=pytest.mark.full, id="full-w4a8-decode-ds-m32"),
                # Past 2048 K a unit: two-warpgroup units on 128-row tiles split across CTAs,
                # with a short last item.
                pytest.param(
                    16,
                    4096,
                    4224,
                    marks=pytest.mark.full,
                    id="full-w4a8-decode-two-warpgroup-units",
                ),
                pytest.param(128, 256, 512, marks=pytest.mark.full, id="full-w4a8-m128"),
                pytest.param(512, 512, 1024, marks=pytest.mark.full, id="full-w4a8-m512"),
                # N with 16, 32 or 48 rows past the last 64-row block, and an odd count of
                # 128-wide K blocks, at token counts on each side of 32: one and three compact
                # 16-row units for the decode kernel, each tail for the prefill tiles.
                pytest.param(1, 16, 128, marks=pytest.mark.full, id="full-w4a8-m1-n16-k128"),
                pytest.param(8, 112, 384, marks=pytest.mark.full, id="full-w4a8-m8-n112-k384"),
                pytest.param(33, 16, 128, marks=pytest.mark.full, id="full-w4a8-m33-n16-k128"),
                pytest.param(80, 80, 384, marks=pytest.mark.full, id="full-w4a8-m80-n80-k384"),
                pytest.param(96, 96, 640, marks=pytest.mark.full, id="full-w4a8-m96-n96-k640"),
                # A 6-stage CTA past twice its stage count: wraps the slot and flips the phase.
                pytest.param(
                    128, 16896, 3712, marks=pytest.mark.full, id="full-w4a8-m128-six-stage-wrap"
                ),
                pytest.param(64, 112, 384, marks=pytest.mark.full, id="full-w4a8-m64-n112-k384"),
                # N a multiple of 64 but not of 128.
                pytest.param(64, 192, 384, marks=pytest.mark.full, id="full-w4a8-m64-n192-k384"),
                # A large token count on a narrow output projection.
                pytest.param(
                    4096, 2304, 128, marks=pytest.mark.full, id="full-w4a8-m4096-n2304-k128"
                ),
                # Contraction sizes with an uneven count of 128-element groups.
                pytest.param(32, 272, 6784, marks=pytest.mark.full, id="full-w4a8-m32-n272-k6784"),
                pytest.param(
                    1, 4096, 16512, marks=pytest.mark.full, id="full-w4a8-m1-n4096-k16512"
                ),
                # The K of an eight-way tensor-parallel DeepSeek-R1 down projection.
                pytest.param(64, 7168, 2304, marks=pytest.mark.full, id="full-w4a8-m64-k2304"),
            ],
        ),
    ]


@GEMMFixture
def test_gemm(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    trans_a: bool,
    trans_b: bool,
    tune: bool,
) -> None:
    workload = GEMMWorkload(m, n, k, dtype, trans_a, trans_b)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_a_float32_gemm_output_rejects_one_rounded_to_bfloat16() -> None:
    workload = GEMMWorkload(4, 8, 64, torch.bfloat16, out_dtype=torch.float32)
    a, b = torch.randn(4, 64, dtype=torch.bfloat16), torch.randn(64, 8, dtype=torch.bfloat16)
    exact = workload.ref_program(a, b)
    compare_outputs(exact, exact, workload.verification(a, b))
    with pytest.raises(AssertionError):
        compare_outputs(exact.bfloat16().float(), exact, workload.verification(a, b))


_SILU_AND_MUL = "silu_and_mul"


@pytest.mark.parametrize(
    "m, n, dtype",
    [
        pytest.param(2048, 1000, torch.bfloat16, marks=pytest.mark.smoke, id="m2048-n-tail"),
        pytest.param(2048, 1000, torch.float16, marks=pytest.mark.smoke, id="fp16"),
        pytest.param(2049, 1024, torch.bfloat16, marks=pytest.mark.full, id="m-tail"),
    ],
)
def test_gemm_silu_and_mul_equals_the_gemm_then_silu_and_mul(
    m: int, n: int, dtype: torch.dtype
) -> None:
    workload = GEMMWorkload(m, n, 256, dtype, trans_b=True, activation=_SILU_AND_MUL)
    inputs = workload.gen_inputs()
    fused = GEMMFwdOp(activation=_SILU_AND_MUL)(*inputs)
    chain = SiLUAndMulFwdOp()(GEMMFwdOp()(*inputs))
    assert torch.equal(fused, chain)


@pytest.mark.parametrize(
    "m, n, k, trans_b, bias, tune",
    [
        pytest.param(1, 1024, 512, True, False, False, marks=pytest.mark.smoke, id="gemv"),
        pytest.param(2048, 1024, 512, True, False, False, marks=pytest.mark.full, id="fused"),
        pytest.param(300, 1000, 256, True, True, False, marks=pytest.mark.full, id="bias"),
        pytest.param(300, 1000, 256, False, False, False, marks=pytest.mark.full, id="nn"),
        pytest.param(
            2048,
            8,
            64,
            True,
            False,
            True,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="fused-tuned",
        ),
    ],
)
def test_gemm_silu_and_mul(m: int, n: int, k: int, trans_b: bool, bias: bool, tune: bool) -> None:
    workload = GEMMWorkload(
        m, n, k, torch.bfloat16, trans_b=trans_b, bias=bias, activation=_SILU_AND_MUL
    )
    op = GEMMFwdOp(trans_b=trans_b, activation=_SILU_AND_MUL)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_gemm_silu_and_mul_refuses_an_odd_b_width() -> None:
    a = torch.randn(4, 64, dtype=torch.bfloat16, device=run_device())
    b = torch.randn(9, 64, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(ValueError, match="2 \\* N"):
        GEMMFwdOp(activation=_SILU_AND_MUL)(a, b)


@pytest.mark.smoke
def test_gemm_refuses_an_activation_other_than_silu_and_mul() -> None:
    a = torch.randn(4, 64, dtype=torch.bfloat16, device=run_device())
    b = torch.randn(128, 64, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(ValueError, match="gelu_and_mul"):
        GEMMFwdOp(activation="gelu_and_mul")(a, b)


@GEMMFP8Fixture
def test_gemm_fp8(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    scale_mode: str,
    out_dtype: torch.dtype,
    bias: bool,
) -> None:
    workload = GEMMFP8Workload(m, n, k, dtype, scale_mode, out_dtype=out_dtype, bias=bias)
    op = GEMMFP8FwdOp(out_dtype=out_dtype)
    inputs = workload.gen_inputs()
    if dtype != torch.float8_e4m3fn:
        with pytest.raises(ValueError, match=r"outside \['float8_e4m3fn'\]"):
            op(*inputs)
        return
    check(workload, op, *inputs)


@GEMMW4A16Fixture
def test_gemm_w4a16(m: int, n: int, k: int, dtype: torch.dtype) -> None:
    workload = GEMMW4A16Workload(m, n, k, dtype)
    op = GEMMW4A16FwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "k_index",
    [pytest.param(0, marks=pytest.mark.smoke)]
    + [pytest.param(i, marks=pytest.mark.full) for i in (1, 127, 128, 200, 383)],
)
def test_gemm_w4a16_is_exact_on_a_basis_vector(k_index: int) -> None:
    """A basis vector selects the exact signed-INT4 value, group scale and zero point."""
    workload = GEMMW4A16BasisWorkload(k_index)
    check(workload, GEMMW4A16FwdOp(), *workload.gen_inputs())


@pytest.mark.smoke
def test_gemm_fp8_block128_single_k_block_uses_block_kernel() -> None:
    workload = GEMMFP8Workload(128, 256, 128, torch.float8_e4m3fn, "block128")
    op = GEMMFP8FwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm89
@pytest.mark.parametrize(
    "scale_mode",
    [
        pytest.param("per_tensor", marks=pytest.mark.smoke),
        pytest.param("block128", marks=pytest.mark.full),
        pytest.param("block128x128", marks=pytest.mark.full),
    ],
)
def test_gemm_fp8_without_tma_or_wgmma(scale_mode: str) -> None:
    """SM89 has FP8 tensor cores but no TMA or WGMMA, so every scale grid runs without them."""
    workload = GEMMFP8Workload(256, 512, 1024, torch.float8_e4m3fn, scale_mode)
    check(workload, GEMMFP8FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "n, k",
    [
        pytest.param(4096, 7168, marks=pytest.mark.smoke, id="column-run"),
        pytest.param(24576, 1536, marks=pytest.mark.full, id="scale-span"),
    ],
)
def test_gemm_fp8_1d2d_wave_column_run_matches_reference(n: int, k: int) -> None:
    """Column-scale blocks and reused row-scale spans preserve every output."""
    workload = GEMMFP8Workload(4096, n, k, torch.float8_e4m3fn, "block128x128")
    check(workload, GEMMFP8FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "n, scale_mode",
    [
        pytest.param(1024, "per_tensor", marks=pytest.mark.smoke, id="per-tensor"),
        pytest.param(576, "block128x128", marks=pytest.mark.full, id="block128x128"),
    ],
)
def test_gemm_fp8_single_row_tile_matches_reference(n: int, scale_mode: str) -> None:
    """Per-tensor and per-block scale grids both preserve narrow-row projections."""
    workload = GEMMFP8Workload(128, n, 7168, torch.float8_e4m3fn, scale_mode)
    check(workload, GEMMFP8FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_1d2d_deepest_ring_launches() -> None:
    """Repeated scale groups preserve every output across the contraction."""
    workload = GEMMFP8Workload(128, 4096, 2560, torch.float8_e4m3fn, "block128x128")
    check(workload, GEMMFP8FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_per_tensor_176_wide_matches_reference() -> None:
    """Per-tensor scaling preserves ragged row and column boundaries."""
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    workload = GEMMFP8Workload(
        248, 176 * (sm_count // 2) - 16, 256, torch.float8_e4m3fn, "per_tensor"
    )
    check(workload, GEMMFP8FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_per_tensor_192_wide_matches_reference() -> None:
    """Per-tensor scaling preserves a projection with a partial column boundary."""
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    workload = GEMMFP8Workload(
        256, 192 * (sm_count // 2) - 128, 256, torch.float8_e4m3fn, "per_tensor"
    )
    check(workload, GEMMFP8FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "scale_mode",
    [
        pytest.param("per_tensor", marks=pytest.mark.smoke),
        pytest.param("block128", marks=pytest.mark.full),
    ],
)
def test_gemm_fp8_bias_is_added_before_the_single_rounding(scale_mode: str) -> None:
    """The bias joins the float32 sum before the one cast: 257 + 0.75 rounds to 258 in bfloat16,
    where 257 rounded first (to 256) plus 0.75 rounds back to 256."""
    m = n = k = 128
    device = run_device()
    a = torch.zeros((m, k), device=device)
    b = torch.zeros((n, k), device=device)
    a[:, :2] = torch.tensor([16.0, 1.0], device=device)
    b[:, :2] = torch.tensor([16.0, 1.0], device=device)
    scale_shape = ((1, 1), (1, 1)) if scale_mode == "per_tensor" else ((m, 1), (n, 1))
    scale_a, scale_b = (torch.ones(shape, device=device) for shape in scale_shape)
    bias = torch.full((n,), 0.75, dtype=torch.bfloat16, device=device)
    out = GEMMFP8FwdOp(out_dtype=torch.bfloat16)(
        a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn), scale_a, scale_b, bias
    )
    assert torch.equal(out, torch.full_like(out, 258.0))


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        pytest.param(128, 128, 128, marks=pytest.mark.smoke, id="persistent"),
        pytest.param(17, 2112, 7168, marks=pytest.mark.full, id="split-k"),
    ],
)
def test_gemm_fp8_bias_joins_the_rounded_scaled_sum(m: int, n: int, k: int) -> None:
    """Every warp-specialized program rounds the scaled sum before the bias joins it: 3 times
    float32(1 / 3) rounds to 1, and minus 1 leaves 0, where a fused multiply-add leaves 2**-25."""
    device = run_device()
    a = torch.zeros((m, k), device=device)
    b = torch.zeros((n, k), device=device)
    a[:, 0], b[:, 0] = 1.5, 2.0
    scale_a = torch.full((1, 1), 1 / 3, device=device)
    bias = torch.full((n,), -1.0, dtype=torch.bfloat16, device=device)
    out = GEMMFP8FwdOp(out_dtype=torch.bfloat16)(
        a.to(torch.float8_e4m3fn),
        b.to(torch.float8_e4m3fn),
        scale_a,
        torch.ones_like(scale_a),
        bias,
    )
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "scale_mode", "out_dtype", "tune"),
    [
        # Blocks short of the SMs and a long K: K split in two, the slices summed over a
        # cluster pair into an output whose rows TMA cannot store; 12 rows of a padded to 16.
        pytest.param(
            12,
            1003,
            3072,
            "block128x128",
            torch.float16,
            False,
            marks=pytest.mark.smoke,
            id="split",
        ),
        # More 64-row blocks than SMs: CTAs stream several blocks each and the last CTA's
        # last one is past N; a partial last block and 128-row scale block; 16 rows of a.
        pytest.param(
            16, None, 512, "block128x128", torch.bfloat16, False, marks=pytest.mark.full, id="units"
        ),
        # One row of a over one K step: a's block scale is (1, 1), b's tell the grids apart;
        # a ring of one stage.
        pytest.param(
            1,
            256,
            128,
            "block128x128",
            torch.bfloat16,
            False,
            marks=pytest.mark.full,
            id="one-step",
        ),
        pytest.param(
            4,
            1024,
            3072,
            "per_tensor",
            torch.bfloat16,
            False,
            marks=pytest.mark.full,
            id="pair-pt",
        ),
        # Per-tensor scales on every K slice of a split past a pair, reduced by a second kernel,
        # tuned over the deepest ring and shallower ones: the in-flight ring on a device with a GPU
        # profile, otherwise 8 and 16 stages.
        pytest.param(
            5,
            1280,
            16384,
            "per_tensor",
            torch.bfloat16,
            True,
            marks=pytest.mark.full,
            id="split-pt",
        ),
        # Scales staged for a long K hold the ring to its shallowest depth.
        pytest.param(
            16,
            64,
            393216,
            "block128x128",
            torch.bfloat16,
            False,
            marks=pytest.mark.full,
            id="scales-fill-smem",
        ),
        # Scales staged for a longer K leave no room for the ring: another kernel serves it.
        pytest.param(
            16,
            64,
            524288,
            "block128x128",
            torch.bfloat16,
            False,
            marks=pytest.mark.full,
            id="scales-past-smem",
        ),
    ],
)
def test_gemm_fp8_short_call_streams_b_in_64_row_blocks(
    m: int, n: int | None, k: int, scale_mode: str, out_dtype: torch.dtype, tune: bool
) -> None:
    """A call of few rows runs as c^T = b @ a^T: WGMMA's 64-row M axis takes b's rows and its
    N axis, a multiple of 8, takes a's."""
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    n = 64 * (sm_count + 9) - 24 if n is None else n
    workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, scale_mode, out_dtype=out_dtype)
    op = GEMMFP8FwdOp(out_dtype=out_dtype)
    if tune:
        op.request_tune()
        # The first call tunes and returns the untuned result; the check reads the tuned one.
        op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="GEMMFP8FwdOp")
@pytest.mark.parametrize(
    "n, k",
    [
        pytest.param(1024 + 512, 4096, marks=pytest.mark.smoke, id="deepseek-v4-flash-wq-a-wkv"),
        pytest.param(64 * 512, 1024, marks=pytest.mark.full, id="deepseek-v4-flash-wq-b"),
        pytest.param(
            64 * 512 + 64 * 128,
            1024,
            marks=pytest.mark.full,
            id="deepseek-v4-flash-wq-b-indexer-wq-b",
        ),
        pytest.param(4096, 8 * 1024, marks=pytest.mark.full, id="deepseek-v4-flash-wo-b"),
        pytest.param(2 * 2048, 4096, marks=pytest.mark.full, id="deepseek-v4-flash-shared-w13"),
        pytest.param(4096, 2048, marks=pytest.mark.full, id="deepseek-v4-flash-shared-w2"),
    ],
)
def test_gemm_fp8_graph_replay(n: int, k: int) -> None:
    """The block-scaled FP8 GEMMs of one DeepSeek-V4-Flash decode token: the stacked ``wq_a``
    and ``wkv``, the stacked ``wq_b`` and indexer ``wq_b``, ``wq_b`` alone where a layer has no
    indexer, ``wo_b`` and the shared expert's two."""
    check_replay(GEMMFP8Workload(1, n, k, torch.float8_e4m3fn, "block128x128"), GEMMFP8FwdOp())


@pytest.mark.smoke
def test_gemm_coop2_epilogue_staged_in_two_chunks() -> None:
    """A wide output preserves every column across the epilogue."""
    workload = GEMMWorkload(704, 5440, 128, torch.bfloat16, False, True)
    check(workload, GEMMFwdOp(trans_b=True), *workload.gen_inputs())


@pytest.mark.smoke
def test_gemm_k_tail_shorter_than_one_k_block() -> None:
    """A contraction of two elements preserves every output without alignment padding."""
    workload = GEMMWorkload(32, 64, 2, torch.bfloat16, False, True)
    check(workload, GEMMFwdOp(trans_b=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    ("m", "n"),
    [
        # DeepSeek-V4-Flash's router and LM head over 64 decode tokens.
        pytest.param(64, 256, marks=pytest.mark.smoke, id="router-decode"),
        pytest.param(64, 129280, marks=pytest.mark.full, id="lm-head-decode"),
        # Its LM head over 24 decode tokens, which streams the weight 64 rows at a time.
        pytest.param(24, 129280, marks=pytest.mark.full, id="lm-head-stream"),
        # Its KV compressor over an 8192-token prefill.
        pytest.param(8192, 512, marks=pytest.mark.full, id="compressor-512"),
    ],
)
def test_gemm_float32_output_on_pilot_model_rows(m: int, n: int) -> None:
    """The tile selected for a pilot model's float32 logits, whose staging tile takes twice
    the shared memory of a 16-bit one, builds and stores the unrounded float32 sum."""
    workload = GEMMWorkload(m, n, 4096, torch.bfloat16, False, True, out_dtype=torch.float32)
    op = GEMMFwdOp(out_dtype=torch.float32)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="GEMMFwdOp")
@pytest.mark.parametrize(
    ("n", "k", "out_dtype"),
    [
        pytest.param(64, 4096, None, marks=pytest.mark.smoke, id="deepseek-v4-flash-indexer"),
        pytest.param(
            256, 4096, torch.float32, marks=pytest.mark.full, id="deepseek-v4-flash-router"
        ),
        pytest.param(
            2 * 2 * 512,
            4096,
            torch.float32,
            marks=pytest.mark.full,
            id="deepseek-v4-flash-ratio-4-compressor",
        ),
        pytest.param(
            2 * 2 * 128,
            4096,
            torch.float32,
            marks=pytest.mark.full,
            id="deepseek-v4-flash-indexer-compressor",
        ),
        pytest.param(
            2 * 512,
            4096,
            torch.float32,
            marks=pytest.mark.full,
            id="deepseek-v4-flash-ratio-128-compressor",
        ),
        pytest.param(
            129280, 4096, torch.float32, marks=pytest.mark.full, id="deepseek-v4-flash-lm-head"
        ),
        pytest.param(
            2 * 16 * 128 + 2 * 48 * 128 + 2 * 48,
            5120,
            None,
            marks=pytest.mark.full,
            id="qwen3.8-27b-deltanet-in",
        ),
        pytest.param(
            (24 + 2 * 4 + 24) * 256,
            5120,
            None,
            marks=pytest.mark.full,
            id="qwen3.8-27b-attention-qkv-gate",
        ),
        pytest.param(5120, 24 * 256, None, marks=pytest.mark.full, id="qwen3.8-27b-mixer-out"),
        pytest.param(2 * 17408, 5120, None, marks=pytest.mark.full, id="qwen3.8-27b-mlp-gate-up"),
        pytest.param(5120, 17408, None, marks=pytest.mark.full, id="qwen3.8-27b-mlp-down"),
        pytest.param(248320, 5120, torch.float32, marks=pytest.mark.full, id="qwen3.8-27b-lm-head"),
    ],
)
def test_gemm_graph_replay(n: int, k: int, out_dtype: torch.dtype | None) -> None:
    """A one-token bfloat16 NT projection of a decode step."""
    workload = GEMMWorkload(1, n, k, torch.bfloat16, trans_b=True, out_dtype=out_dtype)
    check_replay(workload, GEMMFwdOp(out_dtype=out_dtype))


@pytest.mark.sm90
@GEMMW4A8Fixture
def test_gemm_w4a8(m: int, n: int, k: int) -> None:
    workload = GEMMW4A8Workload(m, n, k, 128)
    op = GEMMW4A8FwdOp()
    check(workload, op, *workload.gen_inputs(), runs=repacked_weights(op))


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        pytest.param(8, 80, 384, marks=pytest.mark.smoke, id="m8"),
        pytest.param(64, 80, 384, marks=pytest.mark.smoke, id="m64"),
    ],
)
def test_gemm_w4a8_takes_group_scales_of_either_sign(m: int, n: int, k: int) -> None:
    workload = GEMMW4A8MixedSignWorkload(m, n, k, 128)
    op = GEMMW4A8FwdOp()
    check(workload, op, *workload.gen_inputs(), runs=repacked_weights(op))


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        # Ragged N and odd K require partial transport; the last stmatrix group has
        # only its first eight-token half live.
        pytest.param(33, 272, 384, marks=pytest.mark.smoke, id="single-pass-half-group"),
        # Both halves of the final live group are present, with a whole group to zero.
        pytest.param(105, 272, 384, marks=pytest.mark.full, id="single-pass-whole-group"),
        # A later pass uses pass-relative scales and a global accumulator offset.
        pytest.param(129, 272, 7296, marks=pytest.mark.full, id="three-pass-half-group"),
        pytest.param(137, 272, 7296, marks=pytest.mark.full, id="three-pass-whole-group"),
        # Four passes alternate output buffers without the odd-pass wraparound.
        pytest.param(193, 272, 7296, marks=pytest.mark.full, id="four-pass-half-group"),
    ],
)
def test_gemm_w4a8_prefill_prefix_edges(m: int, n: int, k: int) -> None:
    """Clipped accumulator groups produce fresh, scaled results through the public op."""
    workload = GEMMW4A8MixedSignWorkload(m, n, k, 128)
    op = GEMMW4A8FwdOp()
    check(workload, op, *workload.gen_inputs(), runs=repacked_weights(op))


@pytest.mark.sm90
@pytest.mark.parametrize(
    "run_mode",
    ["repeat", pytest.param("graph", marks=pytest.mark.cuda_graph(op="GEMMW4A8FwdOp"))],
)
@pytest.mark.parametrize(
    "token_counts, n, k",
    [
        pytest.param((129,), 272, 384, marks=pytest.mark.smoke, id="ragged-n"),
        pytest.param(
            (385, 4097, 385),
            2560,
            2176,
            marks=pytest.mark.full,
            id="short-k-repeated-token-count",
        ),
        pytest.param(
            (129, 192, 193, 129),
            7168,
            7296,
            marks=pytest.mark.full,
            id="first-token-tile-edges-odd-k",
        ),
        # Resume the same cached entry after a multi-M-tile call. Odd K and ragged N
        # retain split-K contributors and their physical workspace pitch.
        pytest.param((129, 257, 129), 272, 7296, marks=pytest.mark.full, id="split-k-entry-reuse"),
        # More output tiles than resident CTAs reuse buffers across waves, with an
        # odd/even number of passes per tile respectively. N follows the real device.
        pytest.param((129,), None, 128, marks=pytest.mark.full, id="odd-pass-wave-reuse"),
        pytest.param((193,), None, 128, marks=pytest.mark.full, id="even-pass-wave-reuse"),
        # On a 132-SM H200, 2-CTA cluster pairs split a partial wave four ways a tile,
        # each CTA of a pair with its own counter.
        pytest.param((4096,), 2304, 1024, marks=pytest.mark.full, id="cluster-stream-k"),
        # Reuse a small-token entry after serving another token count. On a 132-SM H200
        # this exercises the decode kernel's independent flag workspace.
        pytest.param(
            (33, 40, 33), 18432, 7168, marks=pytest.mark.full, id="small-token-entry-reuse"
        ),
        # A 132-SM H200 runs these on the 40-token tile with each CTA's item run spanning
        # three tiles.
        pytest.param(
            (33, 40), 280 * 128, 2048, marks=pytest.mark.full, id="forty-token-past-two-waves"
        ),
    ],
)
def test_gemm_w4a8_reuses_prefill_state_with_changed_inputs(
    token_counts: tuple[int, ...],
    n: int | None,
    k: int,
    run_mode: str,
) -> None:
    """Changed inputs survive entry reuse, persistent waves and poisoned graph replays. A replay
    holds the packed weight and scales, which every call shares, and every other replay the
    activation, which alternates back to its captured values."""
    op = GEMMW4A8FwdOp()
    if n is None:
        group_size = op.group_size
        n = (2 * device_facts(torch.device(run_device()).index).sm_count + 1) * group_size
    repeats = 20 if len(token_counts) == 1 else 3
    for m in token_counts:
        workload = GEMMW4A8MixedSignWorkload(m, n, k, 128)
        raw = workload.gen_inputs()
        check(workload, op, *raw, runs=repacked_weights(op))
        alternate = (-raw[0].float()).to(raw[0].dtype)
        logical_inputs = (raw, (alternate, *raw[1:]))
        references = tuple(workload.ref_program(*args) for args in logical_inputs)
        evidence = tuple(workload.verification(*args) for args in logical_inputs)
        activation = raw[0].clone()
        inputs = (activation, op.repack(raw[1], weight_group_scale=raw[2]), *raw[2:])
        compare_outputs(op(*inputs), references[0], evidence[0])
        torch.cuda.synchronize()
        if run_mode == "graph":
            graph = CapturedGraph((op, inputs))
        for iteration in range(repeats):
            index = (iteration + 1) % 2
            activation.copy_(logical_inputs[index][0])
            if run_mode == "graph":
                graph.replay(held=inputs[1:] if index else inputs)
                actual = graph.outputs[0]
            else:
                actual = op(*inputs)
            torch.cuda.synchronize()
            compare_outputs(actual, references[index], evidence[index])


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a8_request_tune_keeps_results() -> None:
    """A tuned op serves new token counts and serves a repeated one again."""
    op = GEMMW4A8FwdOp()
    op.request_tune()
    for m in (1, 64, 1):
        workload = GEMMW4A8Workload(m, 256, 512, 128)
        check(workload, op, *workload.gen_inputs(), runs=repacked_weights(op))


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        # A full 256-token tile in a 2-CTA cluster loads the tables by TMA, one WGMMA group
        # per K32 slice.
        pytest.param(256, 256, 1024, marks=pytest.mark.smoke, id="sliced"),
        # A 48-token tile loads them by TMA and issues a whole K step at once.
        pytest.param(48, 256, 1024, marks=pytest.mark.smoke, id="whole-step"),
    ],
)
def test_gemm_w4a8_gives_the_same_result_with_and_without_tables(m: int, n: int, k: int) -> None:
    """A prefill tile that loads the repack's tables gives the output, bit for bit, of the
    same weight without tables, whose table warps build them."""
    workload = GEMMW4A8MixedSignWorkload(m, n, k, 128)
    activation, packed, group_scale, *scales = workload.gen_inputs()
    op = GEMMW4A8FwdOp()
    weight = op.repack(packed, weight_group_scale=group_scale)

    with_tables = op(activation, weight, group_scale, *scales)
    without = op(activation, op.repack(packed), group_scale, *scales)

    assert torch.equal(with_tables, without)


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "n, k", [pytest.param(24, 128, id="n24"), pytest.param(16, 192, id="k192")]
)
def test_gemm_w4a8_repack_refuses_a_partial_unit(n: int, k: int) -> None:
    with pytest.raises(ValueError, match="multiple of"):
        GEMMW4A8FwdOp().repack(torch.zeros((n, k // 2), dtype=torch.uint8, device=run_device()))


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a8_repack_refuses_group_scales_of_another_shape() -> None:
    packed = torch.zeros((16, 64), dtype=torch.uint8, device=run_device())
    scales = torch.ones((8, 1), device=run_device()).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="group scales"):
        GEMMW4A8FwdOp().repack(packed, weight_group_scale=scales)


@pytest.mark.parametrize(
    "m, n, k, rule",
    [
        pytest.param(0, 16, 128, "M > 0", marks=pytest.mark.smoke, id="m0"),
        pytest.param(1, 0, 128, "N > 0", marks=pytest.mark.smoke, id="n0"),
        pytest.param(1, 16, 0, "K > 0", marks=pytest.mark.smoke, id="k0"),
        pytest.param(1, 15, 128, "N % 16", marks=pytest.mark.full, id="n15"),
        pytest.param(1, 16, 127, "K % 128", marks=pytest.mark.full, id="k127"),
    ],
)
def test_gemm_w4a8_rejects_a_shape_outside_the_signature(m: int, n: int, k: int, rule: str) -> None:
    device = run_device()
    inputs = (
        torch.zeros((m, k), device=device).to(torch.float8_e4m3fn),
        torch.zeros((n, k // 2), dtype=torch.uint8, device=device),
        torch.ones((n, k // 128), device=device).to(torch.float8_e4m3fn),
        torch.ones(n, device=device),
        torch.ones(m, device=device),
    )
    with pytest.raises(ValueError, match=rule):
        GEMMW4A8FwdOp()(*inputs)


@pytest.mark.parametrize(
    "m, n, dtype",
    [
        pytest.param(64, 64, torch.float16, marks=pytest.mark.smoke),
        pytest.param(64, 64, torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(63, 65, torch.float16, marks=pytest.mark.full),
        pytest.param(65, 63, torch.float16, marks=pytest.mark.full),
    ],
)
def test_gemm_tn_single_contraction(m: int, n: int, dtype: torch.dtype) -> None:
    """A narrow contraction still has wide physical rows in TN layout."""
    a = (torch.arange(m, device=run_device()) % 7 - 3).to(dtype).reshape(1, m)
    b = (torch.arange(n, device=run_device()) % 5 - 2).to(dtype).reshape(1, n)
    op = GEMMFwdOp(trans_a=True, trans_b=False)
    actual = op(a, b)
    torch.testing.assert_close(actual, a.T @ b, rtol=0, atol=0)


def _gemm_offset_case():
    a = torch.randn(256, 512, device=run_device()).bfloat16()
    b = torch.randn(384, 512, device=run_device()).bfloat16()
    return GEMMFwdOp(trans_b=True), [a, b]


def _gemm_fp8_block_scaled_offset_case():
    a = torch.randn(256, 512, device=run_device()).to(torch.float8_e4m3fn)
    b = torch.randn(384, 512, device=run_device()).to(torch.float8_e4m3fn)
    a_scale = torch.rand(256, 4, device=run_device()) + 0.5
    b_scale = torch.rand(3, 4, device=run_device()) + 0.5
    return GEMMFP8FwdOp(), [a, b, a_scale, b_scale]


@pytest.mark.smoke
@pytest.mark.parametrize(
    "case, shifted",
    [
        pytest.param(_gemm_offset_case, 0, id="gemm-a"),
        pytest.param(_gemm_offset_case, 1, id="gemm-b"),
        pytest.param(_gemm_fp8_block_scaled_offset_case, 2, id="gemm-fp8-a_scale"),
    ],
)
def test_gemm_offset_operand_runs_as_an_aligned_one(case, shifted: int) -> None:
    """An operand whose storage starts off a 16-byte boundary gives the aligned result."""
    op, inputs = case()
    expected = op(*inputs)
    inputs[shifted] = misaligned(inputs[shifted])
    torch.testing.assert_close(op(*inputs), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "m, n, dtype, bias, trans_a",
    [
        # Rows filling one 64-row tile, and rows filling two, each served a one-wave grid.
        pytest.param(
            48, 4616, torch.bfloat16, True, False, marks=pytest.mark.smoke, id="bf16-one-tile"
        ),
        pytest.param(
            128, 7168, torch.float16, False, False, marks=pytest.mark.smoke, id="fp16-two-tiles"
        ),
        # Rows the warp-specialized TMA kernel would serve, which at K = 0 never clears its
        # accumulator.
        pytest.param(
            1024, 1024, torch.bfloat16, False, False, marks=pytest.mark.full, id="bf16-no-bias"
        ),
        # TMA cannot address 63 transposed rows, so every architecture takes the cp.async kernel.
        pytest.param(63, 65, torch.float16, True, True, marks=pytest.mark.full, id="cp-async"),
    ],
)
def test_gemm_empty_contraction_is_the_bias(
    m: int, n: int, dtype: torch.dtype, bias: bool, trans_a: bool
) -> None:
    """A product over K = 0 sums nothing: each element is its column's bias, or zero."""
    workload = GEMMWorkload(m, n, 0, dtype, trans_a, True, bias=bias)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=True)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m", [pytest.param(100, marks=pytest.mark.smoke), pytest.param(257, marks=pytest.mark.full)]
)
def test_gemm_w4a16_kernel_predicates_a_ragged_token_count(m: int) -> None:
    workload = GEMMW4A16Workload(m, 1024, 512, torch.float16)
    op = GEMMW4A16FwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "n, k",
    [
        # A one-row projection on two warpgroups split six ways unevenly.
        pytest.param(2176, 8192, id="paired-split-k-6-uneven", marks=pytest.mark.smoke),
        # A long contraction with a final 128-element group, on two warpgroups split four
        # ways.
        pytest.param(4224, 32896, id="paired-split-k-4-k-tail", marks=pytest.mark.full),
    ],
)
def test_gemm_w4a16_decode_partitions_match_the_reference(n: int, k: int) -> None:
    workload = GEMMW4A16Workload(1, n, k, torch.float16)
    check(workload, GEMMW4A16FwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a16_long_k_stages_metadata_per_tile() -> None:
    workload = GEMMW4A16Workload(1, 64, 32896, torch.float16)
    op = GEMMW4A16FwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        pytest.param(1, 1024, 8192, id="kept-short-slice", marks=pytest.mark.smoke),
        pytest.param(1, 8192, 8192, id="paired-split-1", marks=pytest.mark.full),
        pytest.param(11, 8192, 8192, id="paired-m11", marks=pytest.mark.full),
        pytest.param(1, 4288, 32896, id="kept-odd-n-tiles", marks=pytest.mark.full),
        # The slots no CTA of a streamed tile writes are zeroed: 69 tiles with a partial
        # last K tile, 67 tiles of whole K tiles.
        pytest.param(1, 4416, 32896, id="kept-stream-k-tail", marks=pytest.mark.full),
        pytest.param(1, 4288, 81920, id="kept-stream-whole-k", marks=pytest.mark.full),
        pytest.param(8, 5056, 32896, id="kept-stream-eight-rows", marks=pytest.mark.full),
    ],
)
def test_gemm_w4a16_deferred_scale_tiles_match_the_reference(m: int, n: int, k: int) -> None:
    """Few rows over a long K, uneven N and a partial K tail, with NaN in the free memory a
    kernel may take as its workspace."""
    workload = GEMMW4A16Workload(m, n, k, torch.float16)
    inputs = workload.gen_inputs()
    leave_nan_in_free_blocks()
    check(workload, GEMMW4A16FwdOp(), *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a16_split_wide_tile_matches_the_reference() -> None:
    """Uneven contraction partitions preserve affine group scales and zero points."""
    workload = GEMMW4A16Workload(128, 5120, 25600, torch.float16)
    check(workload, GEMMW4A16FwdOp(), *workload.gen_inputs())


@pytest.mark.parametrize(
    ("n", "k"),
    [
        pytest.param(64, 256, marks=pytest.mark.smoke),
        pytest.param(1024, 512, marks=pytest.mark.full),
    ],
)
@pytest.mark.in_tree_kernels
def test_w4a16_repack_kernel_matches_the_reference(n: int, k: int) -> None:
    """The kernel and the tensor-expression repack agree bit for bit."""
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=run_device())
    op = GEMMW4A16FwdOp()

    actual = op.repack(packed)

    assert actual.dtype == torch.uint8
    assert actual.shape == packed.shape
    assert torch.equal(actual, repack_w4a16_weight(packed))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gemm_w4a16_repack_feeds_forward() -> None:
    workload = GEMMW4A16Workload(64, 1024, 512, torch.float16)
    activation, _, scale, zero = workload.gen_inputs()
    packed = workload.row_major_weight

    prepacked = GEMMW4A16FwdOp().repack(packed)
    actual = GEMMW4A16FwdOp()(activation, prepacked, scale, zero)

    compare_outputs(
        actual, workload.ref_program(activation, prepacked, scale, zero), workload.verification()
    )


@pytest.mark.parametrize(
    "per_token, per_channel, out_dtype, bias",
    [
        pytest.param(True, True, torch.bfloat16, True, marks=pytest.mark.smoke, id="bf16-bias"),
        pytest.param(False, False, torch.float16, False, marks=pytest.mark.smoke, id="fp16"),
    ],
)
def test_gemm_int8_w8a8_matches_the_reference(per_token, per_channel, out_dtype, bias) -> None:
    """Both granularities of the two scales, on sizes no power-of-two tile divides."""
    workload = GEMMINT8W8A8Workload(
        37, 1000, 1040, per_token, per_channel, out_dtype=out_dtype, bias=bias
    )
    check(workload, GEMMINT8W8A8FwdOp(out_dtype=out_dtype), *workload.gen_inputs())
