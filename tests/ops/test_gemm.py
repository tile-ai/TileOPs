import re
import warnings
from types import SimpleNamespace

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_pdl_replay, check_replay
from tests.ops.gemm_template_helpers import record_specs
from tests.workload_test_base import FixtureBase, check, misaligned, op_preferring
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._utils import calibration_key, device_facts
from tileops.backend import BUILTIN, OpNotAvailableError
from tileops.contracts.gemm import GEMMCall, GEMMINT8W8A8Call, GEMMW4A8Call, GEMMW4A16Call
from tileops.elementwise import SiLUAndMulFwdOp
from tileops.gemm import GEMMFP8FwdOp, GEMMFwdOp, GEMMINT8W8A8FwdOp, GEMMW4A8FwdOp, GEMMW4A16FwdOp
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.gemm import (
    GEMMFP8Workload,
    GEMMINT8W8A8Workload,
    GEMMW4A8MixedSignWorkload,
    GEMMW4A8Workload,
    GEMMW4A16BasisWorkload,
    GEMMW4A16Workload,
    GEMMWorkload,
    repack_w4a8_weight,
    repack_w4a16_weight,
    w4a8_scale_tables,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops_nvidia_h200.gemm.dense import GEMMCpAsyncKernel, GEMMTMAKernel, GemvKernel
from tileops_nvidia_h200.gemm.fp8 import _GEMMFP8Kernel
from tileops_nvidia_h200.gemm.fp8_1d2d import GEMMFP8Block128WaveFwdKernel, GEMMFP81D2DFwdKernel
from tileops_nvidia_h200.gemm.fp8_swap_ab import GEMMFP8SwapABKernel, _stream_config
from tileops_nvidia_h200.gemm.heuristics import (
    _ring_config,
    best_config,
    gemv_config,
    gemv_registers,
    int8_pingpong_grid,
)
from tileops_nvidia_h200.gemm.w4a8_decode import _select_config as select_w4a8_decode_config
from tileops_nvidia_h200.gemm.w4a8_prefill import GEMMW4A8PrefillKernel
from tileops_nvidia_h200.gemm.w4a8_repack import stored_scale_tables
from tileops_nvidia_h200.gemm.w4a16 import (
    GEMMW4A16Kernel,
    _cross_tile_wgmma,
    _drained_ring,
    _meta_window,
    _pair_reduced,
    _select_config,
)
from tileops_nvidia_h200.gemm.w4a16_repack import W4A16RepackKernel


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


class GemvBoundaryFixture(FixtureBase):
    # n: the free extent, the output columns (lhs_row) or rows (rhs_col). Both bands run one
    # program on reshaped operands, so bfloat16 runs on one band.
    _ROWS = (
        (3000, 1024, torch.float16, ("lhs_row", "rhs_col"), pytest.mark.smoke),
        (3000, 1024, torch.bfloat16, ("lhs_row",), pytest.mark.smoke),
        (1024, 3000, torch.float16, ("lhs_row", "rhs_col"), pytest.mark.full),
    )
    PARAMS = [
        (
            "n, k, dtype, band, arch",
            [
                pytest.param(
                    n,
                    k,
                    dtype,
                    band,
                    arch,
                    marks=[tier, arch_mark],
                    id=f"{n}-{k}-dtype{row}-{band}-{arch}",
                )
                for row, (n, k, dtype, bands, tier) in enumerate(_ROWS)
                for band in bands
                for arch, arch_mark in ((89, pytest.mark.sm89), (90, pytest.mark.sm90))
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


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n, k, out_dtype",
    [
        pytest.param(64, 8192, None, marks=pytest.mark.smoke, id="split-k-narrow-deep"),
        pytest.param(1000, 256, torch.float32, marks=pytest.mark.full, id="float32-out"),
        pytest.param(1004, 256, None, marks=pytest.mark.full, id="n-off-16-columns"),
    ],
)
def test_gemm_silu_and_mul_falls_back_to_the_gemm_then_silu_and_mul(
    n: int, k: int, out_dtype: "torch.dtype | None"
) -> None:
    """At 2048 rows, a GEMM the plain op splits over K, a float32 output and gate and up
    halves not in whole 16-byte rows run unfused."""
    workload = GEMMWorkload(
        2048, n, k, torch.bfloat16, trans_b=True, out_dtype=out_dtype, activation=_SILU_AND_MUL
    )
    a, b = workload.gen_inputs()
    op = GEMMFwdOp(out_dtype=out_dtype, activation=_SILU_AND_MUL)
    call = GEMMCall(
        m=2048,
        n=2 * n,
        k=k,
        dtype=torch.bfloat16,
        trans_b=True,
        out_dtype=out_dtype,
        activation=_SILU_AND_MUL,
        device=a.device,
    )
    assert op.key_for("gemm", call) != "gemm_silu_and_mul"
    chain = SiLUAndMulFwdOp()(GEMMFwdOp(out_dtype=out_dtype)(a, b))
    assert torch.equal(op(a, b), chain)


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


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "ms, n, tiles",
    [
        pytest.param((2048,), 1000, {16}, marks=pytest.mark.smoke, id="n-tail"),
        pytest.param(
            (2049, 2176, 2049, 2177), 1024, {17, 18}, marks=pytest.mark.full, id="dynamic-m"
        ),
    ],
)
def test_gemm_silu_and_mul_reuses_a_dynamic_m_spec(
    monkeypatch: pytest.MonkeyPatch, ms: tuple[int, ...], n: int, tiles: set[int]
) -> None:
    specs = record_specs(monkeypatch)
    op = GEMMFwdOp(activation=_SILU_AND_MUL, target=BUILTIN)
    for m in ms:
        workload = GEMMWorkload(m, n, 256, torch.bfloat16, trans_b=True, activation=_SILU_AND_MUL)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == len(tiles)
    assert len(set(specs)) == len(tiles)
    assert {spec.gate_m_tiles for spec in specs} == tiles
    assert all(spec.shape_m == 0 for spec in specs)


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


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, activation, key",
    [
        pytest.param(2048, _SILU_AND_MUL, "gemm_silu_and_mul", marks=pytest.mark.smoke),
        pytest.param(2048, None, "gemm_tma", marks=pytest.mark.full),
        pytest.param(1, _SILU_AND_MUL, "gemv", marks=pytest.mark.full),
        pytest.param(512, _SILU_AND_MUL, "gemm_tma", marks=pytest.mark.full),
    ],
)
def test_gemm_silu_and_mul_dispatch_on_qwen3_8_gate_up(
    m: int, activation: "str | None", key: str
) -> None:
    """Qwen3.8-27B's gate-up GEMM runs fused under the activation at prefill row counts, and
    never without it."""
    call = GEMMCall(
        m=m,
        n=34816,
        k=5120,
        dtype=torch.bfloat16,
        trans_b=True,
        activation=activation,
        device=run_device(),
    )
    assert GEMMFwdOp(activation=activation, target=BUILTIN).key_for("gemm", call) == key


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


_INT8_WS, _INT8_PP, _INT8_SIMPLE = (
    "gemm_int8_w8a8",
    "gemm_int8_w8a8_pingpong",
    "gemm_int8_w8a8_simple",
)


_INT8_ROWS = [
    # Each output dtype, on the 64-row kernel's 256-wide K step (m = 64).
    pytest.param(
        64,
        512,
        1024,
        True,
        True,
        torch.bfloat16,
        False,
        _INT8_WS,
        marks=pytest.mark.smoke,
        id="smoke-bf16",
    ),
    pytest.param(
        64,
        512,
        1024,
        True,
        True,
        torch.float16,
        False,
        _INT8_WS,
        marks=pytest.mark.smoke,
        id="smoke-fp16",
    ),
    # Ping-pong, 192 wide with 160-wide narrow tiles over more than two waves: tails,
    # per-channel scales, a bias.
    pytest.param(
        2200,
        3720,
        1040,
        True,
        True,
        torch.bfloat16,
        True,
        _INT8_PP,
        marks=pytest.mark.full,
        id="full-pingpong-tails",
    ),
    # One-wave tiles 80, 112 and 192 wide on 132 SMs, each with an N tail: a one-row
    # A box (m = 1, tensor activation scale), a K tail, a partial row tile.
    pytest.param(
        1,
        10008,
        1040,
        False,
        True,
        torch.bfloat16,
        True,
        _INT8_WS,
        marks=pytest.mark.full,
        id="full-80-wide",
    ),
    pytest.param(
        64,
        13000,
        1040,
        True,
        True,
        torch.float16,
        False,
        _INT8_WS,
        marks=pytest.mark.full,
        id="full-112-wide",
    ),
    pytest.param(
        37,
        22000,
        1040,
        True,
        False,
        torch.bfloat16,
        True,
        _INT8_WS,
        marks=pytest.mark.full,
        id="full-192-wide",
    ),
    # The simple kernel: K off TMA's 16-byte unit.
    pytest.param(
        37,
        104,
        200,
        True,
        True,
        torch.bfloat16,
        True,
        _INT8_SIMPLE,
        marks=pytest.mark.full,
        id="full-unaligned-k",
    ),
    # A row box shorter than a tile, N and K tails.
    pytest.param(
        37,
        520,
        1040,
        True,
        True,
        torch.bfloat16,
        True,
        _INT8_WS,
        marks=pytest.mark.full,
        id="full-row-box-n-k-tails",
    ),
    # A partial second row tile: the staged store's elementwise branch.
    pytest.param(
        100,
        512,
        1024,
        True,
        True,
        torch.bfloat16,
        False,
        _INT8_WS,
        marks=pytest.mark.full,
        id="full-partial-row-tile",
    ),
    # Ping-pong, 192 wide with 32-wide narrow tiles: fp16, tensor scales, tails.
    pytest.param(
        2400,
        2568,
        1040,
        False,
        False,
        torch.float16,
        True,
        _INT8_PP,
        marks=pytest.mark.full,
        id="full-pingpong-tensor-scales-bias",
    ),
    # Ping-pong, 192 wide uniform: 64-column store boxes, one K step, tails, a bias.
    pytest.param(
        1900,
        1032,
        16,
        True,
        True,
        torch.bfloat16,
        True,
        _INT8_PP,
        marks=pytest.mark.full,
        id="full-pingpong-192-uniform-bias",
    ),
    # Ping-pong, 192 wide with 96-wide narrow tiles in one wave: M and K tails.
    pytest.param(
        400,
        2208,
        1040,
        True,
        True,
        torch.bfloat16,
        False,
        _INT8_PP,
        marks=pytest.mark.full,
        id="full-pingpong-narrow-96",
    ),
    # Ping-pong, 128 wide over more than two waves: fp16, tensor scales, a bias, tails.
    pytest.param(
        1700,
        3464,
        1040,
        False,
        False,
        torch.float16,
        True,
        _INT8_PP,
        marks=pytest.mark.full,
        id="full-pingpong-128-tails-bias",
    ),
    # The simple kernel: N off the output's 16-byte TMA row pitch.
    pytest.param(
        37,
        101,
        208,
        True,
        True,
        torch.bfloat16,
        False,
        _INT8_SIMPLE,
        marks=pytest.mark.full,
        id="full-unaligned-n",
    ),
]

# SM89 runs every row on the simple kernel. The other rows cover its dtypes, scale modes,
# bias, a single K step and aligned and unaligned M, N and K tails.
_INT8_SM90_ONLY = frozenset(
    {
        "full-pingpong-tails",
        "full-112-wide",
        "full-partial-row-tile",
        "full-pingpong-narrow-96",
        "full-pingpong-128-tails-bias",
    }
)


class GEMMINT8W8A8Fixture(FixtureBase):
    PARAMS = [
        (
            "m, n, k, per_token, per_channel, out_dtype, bias, key, arch",
            [
                pytest.param(
                    *row.values, arch, marks=[*row.marks, arch_mark], id=f"{row.id}-{arch}"
                )
                for row in _INT8_ROWS
                for arch, arch_mark in ((89, pytest.mark.sm89), (90, pytest.mark.sm90))
                if arch == 90 or row.id not in _INT8_SM90_ONLY
            ],
        ),
    ]


@pytest.mark.in_tree_kernels
@GEMMINT8W8A8Fixture
def test_gemm_int8_w8a8(
    m: int,
    n: int,
    k: int,
    per_token: bool,
    per_channel: bool,
    out_dtype: torch.dtype,
    bias: bool,
    key: str,
    arch: int,
) -> None:
    workload = GEMMINT8W8A8Workload(m, n, k, per_token, per_channel, out_dtype=out_dtype, bias=bias)
    op = GEMMINT8W8A8FwdOp(out_dtype=out_dtype)
    call = GEMMINT8W8A8Call(
        m=m,
        n=n,
        k=k,
        per_token=per_token,
        per_channel=per_channel,
        out_dtype=out_dtype,
        has_bias=bias,
        device=run_device(),
    )
    assert op.key_for("gemm_int8_w8a8", call) == (_INT8_SIMPLE if arch == 89 else key)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "m, n, grid",
    [
        # 160-, 96- and 32-wide narrow tiles, and 192 with none.
        pytest.param(2200, 3720, (192, 160, 8, 14), marks=pytest.mark.smoke, id="narrow-160"),
        pytest.param(400, 2208, (192, 96, 4, 23), marks=pytest.mark.smoke, id="narrow-96"),
        pytest.param(2400, 2568, (192, 32, 8, 3), marks=pytest.mark.smoke, id="narrow-32"),
        pytest.param(1900, 1032, (192, 0, 0, 0), marks=pytest.mark.full, id="uniform-192"),
        # Equal busiest-CTA columns, but 192-wide tiles give one consumer more epilogue columns.
        pytest.param(1700, 3464, (128, 0, 0, 0), marks=pytest.mark.full, id="uniform-128"),
        pytest.param(2048, 4096, (128, 0, 0, 0), marks=pytest.mark.full, id="consumer-tie"),
        # 192-wide tiles give the busiest CTA more columns: 192 against 128.
        pytest.param(300, 512, (128, 0, 0, 0), marks=pytest.mark.full, id="cta-more"),
    ],
)
def test_int8_pingpong_grid_on_132_sms(m: int, n: int, grid: tuple) -> None:
    """The ping-pong grid's tile width and narrow tiles on a 132-SM H200, which
    ``GEMMINT8W8A8Fixture``'s ping-pong cases rely on to reach each path."""
    got = int8_pingpong_grid(m, n, 132, 16)
    assert (got["block_n"], got["narrow_n"], got["narrow_rows"], got["narrow_cols"]) == grid


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "shape, scales, out_dtype, bias, tile",
    [
        pytest.param(
            (128, 520, 1040),
            (True, True),
            torch.bfloat16,
            False,
            (96, 128),
            marks=pytest.mark.smoke,
            id="smoke-96-k128",
        ),
        pytest.param(
            (64, 520, 1040),
            (False, False),
            torch.float16,
            True,
            (96, 256),
            marks=pytest.mark.full,
            id="full-96-k256-tensor-scales",
        ),
        pytest.param(
            (37, 1000, 1040),
            (True, True),
            torch.bfloat16,
            True,
            (160, 128),
            marks=pytest.mark.full,
            id="full-160-k128-row-box",
        ),
        pytest.param(
            (64, 1000, 1040),
            (True, False),
            torch.bfloat16,
            False,
            (160, 256),
            marks=pytest.mark.full,
            id="full-160-k256",
        ),
    ],
)
def test_gemm_int8_w8a8_native_width_tiles(
    shape: tuple, scales: tuple, out_dtype: torch.dtype, bias: bool, tile: tuple
) -> None:
    """Pin native tiles to cover K atoms, tail stores, scale modes and bias on any SM90."""
    workload = GEMMINT8W8A8Workload(*shape, *scales, out_dtype=out_dtype, bias=bias)
    op = GEMMINT8W8A8FwdOp(out_dtype=out_dtype, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = [kern for kern in op.iter_kernels() if type(kern).__name__ == "GEMMINT8W8A8Kernel"]
    kernel.config = {"block_n": tile[0], "num_stages": 2, "group_size_m": 8, "block_k": tile[1]}
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    "key, n",
    [
        pytest.param(_INT8_WS, 512, marks=pytest.mark.sm90),
        pytest.param(_INT8_PP, 512, marks=pytest.mark.sm90),
        pytest.param(_INT8_SIMPLE, 512, marks=pytest.mark.sm89),
        # n off a multiple of 8, which the TMA kernels refuse.
        pytest.param(_INT8_SIMPLE, 510, marks=pytest.mark.sm90),
    ],
)
def test_gemm_int8_w8a8_operands_off_a_16_byte_boundary(key: str, n: int) -> None:
    """A contiguous view that starts one byte into its allocation: no TMA descriptor can
    address it, including the one SM90 lowers the simple kernel's copies to, and SM89's
    vectorized loads fault on it; each kernel is selected and still runs the call."""
    m = 64 if key == _INT8_WS else 300
    workload = GEMMINT8W8A8Workload(m, n, 1024, True, True)
    a, b, a_scale, b_scale = workload.gen_inputs()
    a_off, b_off = misaligned(a), misaligned(b)
    assert a_off.data_ptr() % 16
    op = GEMMINT8W8A8FwdOp()
    call = GEMMINT8W8A8Call(
        m=m,
        n=n,
        k=1024,
        per_token=True,
        per_channel=True,
        out_dtype=torch.bfloat16,
        device=run_device(),
    )
    assert op.key_for("gemm_int8_w8a8", call) == key
    check(workload, op, a_off, b_off, a_scale, b_scale)


def _h200_w4a8_call(m: int, n: int, k: int) -> GEMMW4A8Call:
    """A W4A8 call stating the facts of a 132-SM H200, the board its selection is calibrated
    for, so that selection runs on any host."""
    device = torch.device("cuda", 0)  # lint: device-literal allow: facts are stated
    return GEMMW4A8Call(
        m=m,
        n=n,
        k=k,
        group_size=128,
        arch=90,
        sm_count=132,
        calibration="h200",
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=device,
    )


@pytest.mark.parametrize(
    "m, n, k, key",
    [
        pytest.param(
            32,
            512,
            1024,
            "gemm_w4a8_decode",
            marks=pytest.mark.smoke,
            id="base-decode-upper-endpoint",
        ),
        # Past one wave of 128-row tiles, 512-K items split unevenly: the 40-token tile.
        pytest.param(
            33,
            133 * 128,
            7168,
            "gemm_w4a8_decode",
            marks=pytest.mark.smoke,
            id="one-tile-past-a-wave",
        ),
        # 64 KiB power-of-two weight blocks, below the stride that slows the 40-token tile.
        pytest.param(
            40, 288 * 128, 2048, "gemm_w4a8_decode", marks=pytest.mark.smoke, id="past-two-waves"
        ),
        pytest.param(
            33,
            144 * 128,
            17408,
            "gemm_w4a8_decode",
            marks=pytest.mark.full,
            id="non-power-of-two-k",
        ),
        # Within one wave, a token count past the tile, ragged N, 256-K items, items that
        # divide evenly over the SMs, and power-of-two weight blocks stay with prefill.
        pytest.param(
            33, 131 * 128, 7168, "gemm_w4a8_prefill", marks=pytest.mark.full, id="within-one-wave"
        ),
        pytest.param(
            41,
            144 * 128,
            7168,
            "gemm_w4a8_prefill",
            marks=pytest.mark.full,
            id="token-past-the-tile",
        ),
        pytest.param(
            33, 144 * 128 + 64, 7168, "gemm_w4a8_prefill", marks=pytest.mark.full, id="ragged-n"
        ),
        pytest.param(
            33, 144 * 128, 7296, "gemm_w4a8_prefill", marks=pytest.mark.full, id="k-off-512"
        ),
        pytest.param(
            33,
            231 * 128,
            8192,
            "gemm_w4a8_prefill",
            marks=pytest.mark.full,
            id="items-divide-evenly",
        ),
        pytest.param(
            33, 144 * 128, 16384, "gemm_w4a8_prefill", marks=pytest.mark.full, id="power-of-two-k"
        ),
    ],
)
def test_w4a8_forty_token_dispatch(m: int, n: int, k: int, key: str) -> None:
    """The 40-token selection on a 132-SM H200."""
    assert GEMMW4A8FwdOp(target=BUILTIN).key_for("gemm_w4a8", _h200_w4a8_call(m, n, k)) == key


@pytest.mark.parametrize(
    "m, n, k, grid",
    [
        # One CTA per 64-row tile. Nine 256-K items over two units, five on the busier one;
        # a sixth ring stage would push the partial sums out of shared memory.
        pytest.param(32, 7168, 2304, (1, 112, 5), marks=pytest.mark.smoke, id="k-off-512"),
        # Eight 512-K items: 2048 K a unit at the limit, 2560 one item past it.
        pytest.param(16, 4096, 4096, (1, 64, 3), marks=pytest.mark.smoke, id="unit-k-at-limit"),
        pytest.param(16, 4096, 4608, (2, 132, 3), marks=pytest.mark.smoke, id="unit-k-past-limit"),
        pytest.param(1, 4096, 4096, (1, 64, 4), marks=pytest.mark.full, id="eight-token-tile"),
        # The 8-token tile meets the same limit: a rule exempting it fails only this case.
        pytest.param(
            8, 4096, 4608, (1, 132, 4), marks=pytest.mark.full, id="eight-token-unit-k-past-limit"
        ),
        # 132 row tiles are one wave; 133 are not, and split tiles across CTAs.
        pytest.param(
            32, 132 * 64, 2048, (1, 132, 2), marks=pytest.mark.full, id="one-wave-of-row-tiles"
        ),
        pytest.param(
            32, 133 * 64, 2048, (1, 132, 2), marks=pytest.mark.full, id="row-tiles-past-a-wave"
        ),
    ],
)
def test_w4a8_decode_exchange_free_grid(m: int, n: int, k: int, grid: tuple[int, int, int]) -> None:
    """One CTA per 64-row tile with the partial sums in shared memory; ``grid`` is the
    dispatched unit warpgroups, CTAs and ring stages on a 132-SM H200."""
    call = _h200_w4a8_call(m, n, k)
    assert GEMMW4A8FwdOp(target=BUILTIN).key_for("gemm_w4a8", call) == "gemm_w4a8_decode"
    cfg = select_w4a8_decode_config(m, n, k, call.smem_budget, call.sm_count)
    assert (cfg["unit_warpgroups"], cfg["num_ctas"], cfg["num_stages"]) == grid


@pytest.mark.parametrize(
    "m, n, k, stream_k",
    [
        # 99 of 132 SMs hold a tile (exactly three quarters), 8 idle K groups an SM.
        pytest.param(33, 99 * 128, 4096, 0, marks=pytest.mark.smoke, id="three-quarters-full"),
        pytest.param(33, 98 * 128, 4096, 2, marks=pytest.mark.smoke, id="under-three-quarters"),
        # 99 tiles: 64 K groups leave exactly 16 idle groups an SM, 65 leave 16.25.
        pytest.param(33, 99 * 128, 64 * 128, 0, marks=pytest.mark.smoke, id="idle-groups-at-16"),
        pytest.param(33, 99 * 128, 65 * 128, 2, marks=pytest.mark.full, id="idle-groups-over-16"),
        pytest.param(33, 132 * 128, 4096, 2, marks=pytest.mark.full, id="whole-wave"),
    ],
)
def test_gemm_w4a8_prefill_runs_a_full_one_wave_grid_a_tile_a_cta(
    m: int, n: int, k: int, stream_k: int
) -> None:
    """The cases count row tiles and idle K groups against the 132 SMs of an H200, the board
    the schedule selection is calibrated for."""
    call = _h200_w4a8_call(m, n, k)
    assert GEMMW4A8FwdOp(target=BUILTIN).key_for("gemm_w4a8", call) == "gemm_w4a8_prefill"
    # The default config reads only the shape and the SM count; building the kernel compiles it.
    kernel = object.__new__(GEMMW4A8PrefillKernel)
    kernel.m, kernel.n, kernel.k = m, n, k
    kernel.build_target = SimpleNamespace(sm_count=call.sm_count)
    assert kernel.default_config["stream_k"] == stream_k


@GEMMW4A16Fixture
def test_gemm_w4a16(m: int, n: int, k: int, dtype: torch.dtype) -> None:
    workload = GEMMW4A16Workload(m, n, k, dtype)
    op = GEMMW4A16FwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_gemm_w4a16_a_published_tile_height_pads_m_for_itself() -> None:
    """The M padding follows the published tile: a whole-tile height after the narrow decode
    tile pads M to its own extent, and a return to the narrow tile runs on logical M."""
    workload = GEMMW4A16Workload(8, 256, 512, torch.float16)
    op = GEMMW4A16FwdOp()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = [k for k in op.iter_kernels() if type(k).__name__ == "GEMMW4A16Kernel"]
    narrow = dict(kernel.config)
    assert narrow["block_m"] == 8
    for block_m, padded in ((64, 64), (8, 8)):
        kernel.config = {**narrow, "block_m": block_m}
        check(workload, op, *inputs)
        ((_, m_pad),) = kernel._generation.programs.values()
        assert m_pad == padded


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


def _check_consumer_barriers(op: GEMMFP8FwdOp) -> None:
    """Each consumer warpgroup of the block-scaled FP8 programs ``op`` ran reaches no barrier in
    its K loop; in the wave program, the consumers meet right after the TMA store wait.

    Barrier 10, before the 1D2D K loop, publishes ``scale_b`` staged for fewer than 16 K blocks.
    """
    checked = 0
    for kernel in op.iter_kernels():
        if type(kernel) not in (GEMMFP81D2DFwdKernel, GEMMFP8Block128WaveFwdKernel):
            continue
        checked += 1
        source = kernel.program(kernel._compile).get_kernel_source()
        for consumer in source.split("warpgroup_reg_alloc")[1:]:
            k_loop = consumer[: consumer.rindex("wgmma")]
            k_loop = k_loop.rpartition("__sync_thread_partial(10, ")[2]
            assert "__sync_thread" not in k_loop and "__syncthreads" not in k_loop
            if type(kernel) is GEMMFP8Block128WaveFwdKernel:
                epilogue = consumer.split("tl::tma_store_wait<0, true>();", 1)[1]
                assert epilogue.lstrip().startswith("tl::__sync_thread_partial(")
    assert checked, "no block-scaled FP8 program served the call"


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_1d2d_shared_epilogue_matches_reference() -> None:
    """Per-block scales preserve the complete output of a narrow projection."""
    workload = GEMMFP8Workload(128, 2112, 7168, torch.float8_e4m3fn, "block128x128")
    op = GEMMFP8FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    _check_consumer_barriers(op)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        pytest.param(4096, 576, 7168, marks=pytest.mark.smoke, id="one-wave"),
        pytest.param(4096, 7168, 16384, marks=pytest.mark.full, id="two-wave"),
    ],
)
def test_gemm_fp8_1d1d_wave_matches_reference(m: int, n: int, k: int) -> None:
    """Per-row weight scales preserve every output on tall projections."""
    workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, "block128")
    op = GEMMFP8FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    _check_consumer_barriers(op)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        pytest.param(128, 32768, 512, marks=pytest.mark.smoke, id="one-row-tile"),
        pytest.param(4096, 32768, 512, marks=pytest.mark.full, id="two-wave"),
        pytest.param(128, 7168, 16384, marks=pytest.mark.full, id="k-split-pair"),
        pytest.param(4096, 2112, 7168, marks=pytest.mark.full, id="176-wide"),
    ],
)
def test_gemm_fp8_1d2d_wave_matches_reference(m: int, n: int, k: int) -> None:
    """Per-block weight scales preserve every output on tall and wide projections."""
    workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, "block128x128")
    op = GEMMFP8FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    _check_consumer_barriers(op)


_FITTED_WAVE = {
    "64-wide-row-tail": (300, 1024, 4096, pytest.mark.smoke, (1, 64, 0)),
    "64-wide-column-tail-prefetch": (512, 584, 1536, pytest.mark.full, (1, 64, 1)),
    "one-wave-column-tail": (400, 4104, 1024, pytest.mark.full, (1, 128, 1)),
    "one-wave-partial-k-block": (512, 4096, 1008, pytest.mark.full, (1, 128, 1)),
    "two-wave-row-tail-prefetch": (1000, 8192, 1024, pytest.mark.full, (2, 128, 1)),
    "two-wave-row-tail": (640, 4096, 2048, pytest.mark.full, (2, 128, 0)),
}
_ONE_ROUND_OF_NARROW_TILES = (200, 512, 4096)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        *(
            pytest.param(m, n, k, marks=tier, id=name)
            for name, (m, n, k, tier, _) in _FITTED_WAVE.items()
        ),
        pytest.param(
            *_ONE_ROUND_OF_NARROW_TILES, marks=pytest.mark.full, id="one-round-of-narrow-tiles"
        ),
        pytest.param(200, 512, 2048, marks=pytest.mark.full, id="one-scale-a-group"),
        pytest.param(128, 256, 512, marks=pytest.mark.full, id="scale-b-before-k-loop"),
    ],
)
def test_gemm_fp8_1d2d_uncalibrated_matches_reference(m: int, n: int, k: int) -> None:
    """Block-scaled calls on shapes no board calibrated keep every output across row and column
    tails, a partial last K block, short and long contractions, grids of one round whose
    ``scale_a`` is staged in several groups or in one, and a contraction short enough that the
    1D2D program stages ``scale_b`` before its K loop."""
    workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, "block128x128")
    op = GEMMFP8FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    _check_consumer_barriers(op)


@pytest.mark.parametrize(
    "m, n, k, schedule",
    [
        pytest.param(
            m, n, k, schedule, marks=pytest.mark.smoke if i < 3 else pytest.mark.full, id=name
        )
        for i, (name, (m, n, k, _, schedule)) in enumerate(_FITTED_WAVE.items())
    ],
)
def test_gemm_fp8_1d2d_uncalibrated_case_runs_the_schedule_it_names(
    m: int, n: int, k: int, schedule: tuple[int, int, int]
) -> None:
    """On 132 SMs each fitted-wave case above runs the wave tile and B prefetch its name
    states, as ``(waves, block_n, prefetch_b)``."""
    kernel = GEMMFP8Block128WaveFwdKernel._fitted_schedule(m, n, k, 132)["kernel"]
    assert (kernel["waves"], kernel["block_n"], kernel["prefetch_b"]) == schedule


@pytest.mark.smoke
def test_gemm_fp8_1d2d_one_round_of_narrow_tiles_stays_on_the_1d2d_kernel() -> None:
    """On 132 SMs a call that one round of wave tiles holds, where one round of the 1D2D
    kernel's tiles, which load fewer rows per K step, holds it too, gets no fitted schedule."""
    fitted = GEMMFP8Block128WaveFwdKernel._fitted_schedule(*_ONE_ROUND_OF_NARROW_TILES, 132)
    assert isinstance(fitted, str)


@pytest.mark.parametrize(
    "m, n, tile",
    [
        pytest.param(200, 512, (64, 32), marks=pytest.mark.smoke, id="64-row-in-as-many-rounds"),
        pytest.param(
            450, 522, (128, 16), marks=pytest.mark.smoke, id="128-row-where-64-take-more-rounds"
        ),
        pytest.param(512, 2048, (128, 64), marks=pytest.mark.full, id="64-wide"),
        pytest.param(128, 512, (64, 16), marks=pytest.mark.full, id="one-128-row-tile"),
    ],
)
def test_gemm_fp8_1d2d_uncalibrated_case_runs_the_tile_it_names(
    m: int, n: int, tile: tuple[int, int]
) -> None:
    """On 132 SMs the 1D2D kernel tiles each uncalibrated case in the ``(block_m, block_n)``
    given: past one 128-row tile, a 128-row tile narrower than 64 columns gives way to 64 rows
    and twice the columns only where those take no more rounds."""
    assert GEMMFP81D2DFwdKernel._analytic_tile(m, n, 132) == tile


@pytest.mark.in_tree_kernels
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
    check(workload, GEMMFP8FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
    check(workload, GEMMFP8FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_1d2d_deepest_ring_launches() -> None:
    """Repeated scale groups preserve every output across the contraction."""
    workload = GEMMFP8Workload(128, 4096, 2560, torch.float8_e4m3fn, "block128x128")
    check(workload, GEMMFP8FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_per_tensor_176_wide_matches_reference() -> None:
    """Per-tensor scaling preserves ragged row and column boundaries."""
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    workload = GEMMFP8Workload(
        248, 176 * (sm_count // 2) - 16, 256, torch.float8_e4m3fn, "per_tensor"
    )
    check(workload, GEMMFP8FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_fp8_per_tensor_192_wide_matches_reference() -> None:
    """Per-tensor scaling preserves a projection with a partial column boundary."""
    sm_count = device_facts(torch.device(run_device()).index).sm_count
    workload = GEMMFP8Workload(
        256, 192 * (sm_count // 2) - 128, 256, torch.float8_e4m3fn, "per_tensor"
    )
    check(workload, GEMMFP8FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
    out = GEMMFP8FwdOp(out_dtype=torch.bfloat16, target=BUILTIN)(
        a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn), scale_a, scale_b, bias
    )
    assert torch.equal(out, torch.full_like(out, 258.0))


@pytest.mark.in_tree_kernels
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
    out = GEMMFP8FwdOp(out_dtype=torch.bfloat16, target=BUILTIN)(
        a.to(torch.float8_e4m3fn),
        b.to(torch.float8_e4m3fn),
        scale_a,
        torch.ones_like(scale_a),
        bias,
    )
    assert torch.equal(out, torch.zeros_like(out))


def _counting_fp8_programs(monkeypatch: pytest.MonkeyPatch, kernel: type, build: str) -> list[int]:
    """Record the entry of every program *kernel*'s method *build* builds from now on."""
    built: list[int] = []
    compile_program = getattr(kernel, build)

    def counted(self, *args):
        built.append(id(self))
        return compile_program(self, *args)

    monkeypatch.setattr(kernel, build, counted)
    return built


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("n", "k", "ms", "scales", "programs"),
    [
        pytest.param(
            1003, 3072, (65, 127, 17, 64), "block128x128", 1, marks=pytest.mark.smoke, id="split-k"
        ),
        pytest.param(
            1024,
            2048,
            (127, 17, 64, 65, 40),
            "block128x128",
            2,
            marks=pytest.mark.full,
            id="one-and-two-row-tiles",
        ),
        pytest.param(
            256,
            6144,
            (257, 129, 300, 256),
            "block128",
            1,
            marks=pytest.mark.full,
            id="split-k-any-m",
        ),
        pytest.param(
            None, 512, (385, 200, 256, 257, 1100), "block128", 2, marks=pytest.mark.full, id="waves"
        ),
        pytest.param(
            17408, 512, (60, 17, 64, 100), "block128", 2, marks=pytest.mark.full, id="short-waves"
        ),
        pytest.param(
            2112, 1024, (2049, 1920, 2048), "per_tensor", 1, marks=pytest.mark.full, id="per-tensor"
        ),
        pytest.param(
            67600, 512, (64, 17), "per_tensor", 1, marks=pytest.mark.full, id="one-consumer-native"
        ),
        pytest.param(
            300, 1000, (129, 17, 128, 300), "block128", 1, marks=pytest.mark.full, id="without-tma"
        ),
    ],
)
def test_gemm_fp8_general_kernels_build_a_program_per_config(
    monkeypatch: pytest.MonkeyPatch,
    n: int | None,
    k: int,
    ms: tuple[int, ...],
    scales: str,
    programs: int,
) -> None:
    """The Ms that share a configuration run one program, in any order, and each M's result is
    its own: Ms at the edges of a consumer's rows, a tile, a wave of tiles and a tile group.
    An N of None is the one whose grid at M = 256 fills one wave of the device."""
    n = 64 * device_facts(torch.device(run_device()).index).sm_count if n is None else n
    built = _counting_fp8_programs(monkeypatch, _GEMMFP8Kernel, "_launcher")
    op = GEMMFP8FwdOp(target=BUILTIN)
    for m in ms:
        workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, scales)
        check(workload, op, *workload.gen_inputs())
    assert len(built) == len(set(built)) == programs


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("ms", "n", "k", "scales"),
    [
        pytest.param((17, 60), 1536, 4096, "block128x128", marks=pytest.mark.smoke, id="split-k"),
        pytest.param((200, 600), 1024, 512, "block128", marks=pytest.mark.full, id="run-time-grid"),
    ],
)
def test_gemm_fp8_general_kernel_graphs_of_two_ms_replay_one_program(
    monkeypatch: pytest.MonkeyPatch, ms: tuple[int, int], n: int, k: int, scales: str
) -> None:
    """Two graphs, captured at two Ms, replay one program, each over its own M and grid."""
    built = _counting_fp8_programs(monkeypatch, _GEMMFP8Kernel, "_launcher")
    op = GEMMFP8FwdOp(target=BUILTIN)
    workloads = [GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, scales) for m in ms]
    _check_graph_replays(op, workloads)
    assert len(built) == 1


@pytest.mark.in_tree_kernels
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


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k, scale_mode, ring, candidates, blind_candidates",
    [
        # Rings are the H200's; blind_candidates are the tuning rings without a GPU profile. The
        # split smoke shape, K split in two: the deepest ring, all 12 K steps a CTA streams, keeps
        # too few bytes loading, and a block-scaled ring rounds it down to 8.
        pytest.param(
            12,
            1003,
            3072,
            "block128x128",
            8,
            [8, 12],
            [8, 12],
            marks=pytest.mark.smoke,
            id="split",
        ),
        # A whole-K stream: 15 in-flight stages across its 80 CTAs, rounded up to 16; tuning
        # also tries the 15 and the 24 stages the shared memory holds.
        pytest.param(
            8,
            10240,
            5120,
            "block128x128",
            16,
            [15, 16, 24],
            [8, 16, 24],
            marks=pytest.mark.full,
            id="whole-k",
        ),
        # 12 in-flight stages across 96 CTAs, midway between 8 and 16: the tie rounds down.
        pytest.param(
            8,
            6144,
            4096,
            "block128x128",
            8,
            [8, 12, 24],
            [8, 16, 24],
            marks=pytest.mark.full,
            id="tie",
        ),
        # 14 in-flight stages, but a CTA streams only 14 K steps: 16 is past the deepest ring,
        # so the ring rounds down to 8.
        pytest.param(
            8,
            1003,
            3584,
            "block128x128",
            8,
            [8, 14],
            [8, 14],
            marks=pytest.mark.full,
            id="past-deepest",
        ),
        # Block scales over 6 K steps: a ring below 8 stages, all 6, not rounded.
        pytest.param(
            12, 1003, 768, "block128x128", 6, [6], [6], marks=pytest.mark.full, id="short-ring"
        ),
        # Per-tensor scales: 11 in-flight stages, not rounded.
        pytest.param(
            16,
            6144,
            4096,
            "per_tensor",
            11,
            [11, 22],
            [8, 16, 22],
            marks=pytest.mark.full,
            id="per-tensor",
        ),
        # A K split in four, whose reduce follows the stream: the deepest ring, 14 stages; tuning
        # also tries the 8 in-flight stages.
        pytest.param(
            16,
            2112,
            7168,
            "block128x128",
            14,
            [8, 14],
            [8, 14],
            marks=pytest.mark.full,
            id="split-past-a-pair",
        ),
    ],
)
def test_gemm_fp8_short_call_ring_depth(
    m: int,
    n: int,
    k: int,
    scale_mode: str,
    ring: int,
    candidates: list[int],
    blind_candidates: list[int],
) -> None:
    """The ring a few-row call streams b on and the rings tuning tries, with the H200's profile
    and without one, where the default is the deepest ring."""
    workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, scale_mode)
    op = GEMMFP8FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    # Without a GPU profile's HBM rate, the default is the deepest ring.
    device = torch.device(run_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    block_scaled = scale_mode != "per_tensor"
    assert _stream_config(m, n, k, sm_count, block_scaled, 0.0) == _stream_config(
        m, n, k, sm_count, block_scaled, 0.0, ring="deepest"
    )
    if calibration_key(torch.cuda.get_device_name(device)) != "h200":
        return
    (kernel,) = op.iter_kernels()
    assert isinstance(kernel, GEMMFP8SwapABKernel)
    hbm_rate = kernel.hbm_rate
    kernel.hbm_rate = 0.0
    assert [c["num_stages"] for c in kernel.autotune_configs] == blind_candidates
    kernel.hbm_rate = hbm_rate
    # The rings below are the H200 profile's; an H200 SKU without one keeps the deepest.
    if not kernel.hbm_rate:
        return
    assert kernel.config["num_stages"] == ring
    assert [c["num_stages"] for c in kernel.autotune_configs] == candidates


def _check_graph_replays(
    op: GEMMFwdOp | GEMMFP8FwdOp, workloads: list[GEMMWorkload] | list[GEMMFP8Workload]
) -> None:
    """Capture *op* on each workload, then replay every graph on new inputs and check it."""
    graphs = [CapturedGraph((op, w.gen_inputs())) for w in workloads]
    for workload, graph in zip(workloads, graphs, strict=True):
        fresh = workload.gen_inputs()
        graph.renew(fresh)
        graph.replay()
        check(workload, op, *fresh, runs=lambda *args, graph=graph: graph.outputs[0])


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("n", "k", "ms", "scales"),
    [
        pytest.param(
            1536,
            4096,
            (3, 8, 16, 1, 9, 5, 12),
            "block128x128",
            marks=pytest.mark.smoke,
            id="tma-store",
        ),
        pytest.param(
            1003, 1024, (16, 9, 8, 1), "block128x128", marks=pytest.mark.full, id="row-store"
        ),
        pytest.param(
            256, 6144, (1, 16, 8, 9, 5), "per_tensor", marks=pytest.mark.full, id="split-reduce"
        ),
        pytest.param(
            4096, 512, (8, 5, 1, 8), "block128x128", marks=pytest.mark.full, id="short-panels"
        ),
    ],
)
def test_gemm_fp8_short_calls_build_a_program_per_padded_width(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int, ms: tuple[int, ...], scales: str
) -> None:
    """Calls of 1 to 16 rows build one program for each width, 8 or 16, their rows pad to, in
    any order, and each M's result is its own. The one shape short panels serve builds its
    own program beside the stream's."""
    built = _counting_fp8_programs(monkeypatch, GEMMFP8SwapABKernel, "_compile")
    op = GEMMFP8FwdOp(target=BUILTIN)
    for m in ms:
        workload = GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, scales)
        check(workload, op, *workload.gen_inputs())
    assert len(built) == len(set(built)) == 2


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("n", "k"),
    [
        pytest.param(1536, 4096, marks=pytest.mark.smoke, id="tma-store"),
        pytest.param(256, 6144, marks=pytest.mark.full, id="split-reduce"),
    ],
)
def test_gemm_fp8_graphs_of_two_ms_replay_one_program(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int
) -> None:
    """Two graphs, captured at one row and at five, replay one program, each with its own M."""
    built = _counting_fp8_programs(monkeypatch, GEMMFP8SwapABKernel, "_compile")
    op = GEMMFP8FwdOp(target=BUILTIN)
    workloads = [GEMMFP8Workload(m, n, k, torch.float8_e4m3fn, "block128x128") for m in (1, 5)]
    _check_graph_replays(op, workloads)
    assert len(built) == 1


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


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="GEMMFP8FwdOp")
@pytest.mark.smoke
@pytest.mark.parametrize("fp8_pdl", [True, False], ids=["fp8-pdl", "fp8-without-pdl"])
def test_gemm_fp8_pdl_graph_replay(fp8_pdl: bool) -> None:
    """Block-scaled one-token FP8 projections captured between one-row GEMVs that launch
    under ``pdl=True``, the projections under ``pdl=True`` or without it. A long float32
    GEMV, all its CTAs in one wave, writes the first projection's scales and its activation,
    as the bytes of small whole numbers, which hold no FP8 NaN, so the first's consumer and
    its TMA producer each read what the kernel before it wrote. The first's K splits in two
    across a cluster; its output quantized feeds the second, whose K does not split; and a
    GEMV reads the second's output. An SM90 programmatic dependent launch waits for the
    kernel it may overlap, and so does the first's K-split pair without ``pdl``, which
    TileLang launches the same way as a cluster: the replay equals the calls without it
    bitwise."""
    first = GEMMFP8Workload(1, 4096, 6144, torch.float8_e4m3fn, "block128x128")
    second = GEMMFP8Workload(1, 6144, 4096, torch.float8_e4m3fn, "block128x128")
    tail = GEMMWorkload(1, 1024, 6144, torch.bfloat16, trans_b=True)
    quant = FP8QuantPerTokenGroupFwdOp(128, eps=1e-4, use_ue8m0=False)
    width, scales, codes = 32768, first.k // 128, first.k // 4

    def chain(pdl: bool):
        op = GEMMFP8FwdOp(pdl=pdl and fp8_pdl)
        gemv, gemv_f32 = GEMMFwdOp(pdl=pdl), GEMMFwdOp(out_dtype=torch.float32, pdl=pdl)

        def run(x, w, b1, b1_scale, b2, b2_scale, w_tail):
            out = gemv_f32(x, w)
            a_scale, a = out[:, :scales], out[:, scales:].view(torch.float8_e4m3fn)
            q, q_scale = quant(op(a, b1, a_scale, b1_scale))[:2]
            return gemv(op(q, b2, q_scale, b2_scale), w_tail)

        return run

    def signs(rows: int, density: float) -> torch.Tensor:
        """Entries of 0 and +-1, each nonzero with probability *density*."""
        shape, device = (rows, width), run_device()
        sign = torch.randint(0, 2, shape, device=device) * 2 - 1
        return (sign * (torch.rand(shape, device=device) < density)).to(torch.bfloat16)

    def draw():
        # Outputs are sums of about 128 (scales) and 16 (codes) +-1 terms: a whole number
        # below 128 in size has at most 7 significant bits, so no byte of its float32 is an
        # FP8 NaN (0x7F, 0xFF).
        x = (torch.randint(0, 2, (1, width), device=run_device()) * 2 - 1).to(torch.bfloat16)
        w = torch.cat([signs(scales, 1 / 256), signs(codes, 1 / 2048)])
        _, b1, _, b1_scale = first.gen_inputs()
        _, b2, _, b2_scale = second.gen_inputs()
        return x, w, b1, b1_scale, b2, b2_scale, tail.gen_inputs()[1]

    inputs = draw()
    producer = GEMMFwdOp(out_dtype=torch.float32, pdl=True)
    producer(*inputs[:2])
    (kernel,) = (k for k in producer.iter_kernels() if isinstance(k, GemvKernel))
    if not kernel.pdl or kernel.staged:
        pytest.skip("the producer GEMV runs without PDL on this device's SM count")
    projection = GEMMFP8FwdOp(pdl=fp8_pdl)
    projection(*first.gen_inputs())
    (stream,) = (k for k in projection.iter_kernels() if isinstance(k, GEMMFP8SwapABKernel))
    if stream._uses_short_panels() or stream.config["split_k"] != 2:
        pytest.skip("the first projection does not split K in a pair on this device's SM count")
    check_pdl_replay(chain, inputs, draw())


@pytest.mark.in_tree_kernels
@GemvBoundaryFixture
def test_gemv_boundary(n: int, k: int, dtype: torch.dtype, band: str, arch: int) -> None:
    """A single activation row (``lhs_row``) or output column (``rhs_col``) supports a free
    extent and a contraction off the vector width."""
    lhs_row = band == "lhs_row"
    workload = GEMMWorkload(
        *((1, n) if lhs_row else (n, 1)), k, dtype, trans_a=False, trans_b=lhs_row
    )
    op = GEMMFwdOp(trans_a=False, trans_b=lhs_row)
    check(workload, op, *workload.gen_inputs())
    assert all(
        isinstance(entry, GemvKernel) and entry.band == band
        for entry in op._entries_built("gemm").values()
    )


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gemm_coop2_epilogue_staged_in_two_chunks() -> None:
    """A wide output preserves every column across the epilogue."""
    workload = GEMMWorkload(704, 5440, 128, torch.bfloat16, False, True)
    check(workload, GEMMFwdOp(trans_b=True, target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("dtype", "trans_a", "trans_b", "block_n", "options"),
    [
        pytest.param(torch.bfloat16, True, False, 160, {}, marks=pytest.mark.smoke),
        pytest.param(torch.float16, True, False, 160, {}, marks=pytest.mark.smoke),
        # Raster groups of 4 row blocks.
        pytest.param(torch.bfloat16, True, True, 128, {"group_size_m": 4}, marks=pytest.mark.full),
        pytest.param(torch.bfloat16, False, False, 128, {}, marks=pytest.mark.full),
        pytest.param(torch.bfloat16, False, True, 160, {}, marks=pytest.mark.full),
        # Row blocks of 6 wide and 1 narrow tile, then of 4 wide and 3 narrow.
        pytest.param(
            torch.bfloat16,
            True,
            False,
            160,
            {"narrow_n": 128, "row_mix": [2, 6, 1, 4, 3]},
            marks=pytest.mark.full,
        ),
        pytest.param(
            torch.bfloat16,
            False,
            False,
            160,
            {"narrow_n": 128, "row_mix": [2, 6, 1, 4, 3]},
            marks=pytest.mark.full,
        ),
        # Narrow tiles of whole 64-column swizzle atoms in a 128-wide stage.
        pytest.param(
            torch.bfloat16,
            True,
            False,
            128,
            {"narrow_n": 64, "row_mix": [2, 7, 2, 6, 4]},
            marks=pytest.mark.full,
        ),
    ],
)
def test_gemm_coop2_swap_matches_reference(
    dtype: torch.dtype, trans_a: bool, trans_b: bool, block_n: int, options: dict
) -> None:
    """The transposed 256-row tile stores every output past M, N and K tails, in each layout,
    with and without narrow tiles."""
    workload = GEMMWorkload(1000, 1032, 1048, dtype, trans_a, trans_b)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = [k for k in op.iter_kernels() if type(k).__name__ == "GEMMTMAKernel"]
    kernel.config = {
        "coop2_swap": True,
        "block_n": block_n,
        "num_stages": 4,
        "group_size_m": 1,
        **options,
    }
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_a", "trans_b", "dtype", "uniform_192"),
    [
        # A wider tile removes a scheduling wave on 132-SM H200.
        pytest.param(4224, 1528, 512, True, False, torch.bfloat16, True, marks=pytest.mark.smoke),
        pytest.param(4224, 1528, 512, True, False, torch.float16, True, marks=pytest.mark.smoke),
        pytest.param(4224, 1528, 512, False, False, torch.bfloat16, True, marks=pytest.mark.full),
        pytest.param(4224, 1528, 512, True, True, torch.bfloat16, True, marks=pytest.mark.full),
        # Long K must retain uniform tiles.
        pytest.param(2112, 3072, 1048, True, False, torch.bfloat16, True, marks=pytest.mark.full),
        # Partial row tiles must exclude this candidate.
        pytest.param(4200, 1528, 512, True, False, torch.bfloat16, False, marks=pytest.mark.full),
    ],
)
def test_gemm_192_wide_transposed_tiles_match_reference(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: torch.dtype,
    uniform_192: bool,
) -> None:
    """Hopper supports these tiles; only 132-SM H200 has the asserted calibrated ranking."""
    workload = GEMMWorkload(m, n, k, dtype, trans_a, trans_b)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = [kern for kern in op.iter_kernels() if type(kern).__name__ == "GEMMTMAKernel"]
    cfg = kernel.config
    runs_192 = bool(cfg.get("coop2_swap")) and cfg["block_n"] == 192
    device = torch.device(run_device())
    board = calibration_key(torch.cuda.get_device_name(device))
    if board == "h200" and device_facts(device.index).sm_count == 132:
        assert runs_192 == uniform_192
    if not uniform_192:
        assert not runs_192, "the 192-wide candidate needs whole row tiles on every board"
    if runs_192:
        assert cfg["num_stages"] == 3 and "narrow_n" not in cfg
    if uniform_192:
        kernel.config = {
            "coop2_swap": True,
            "block_n": 192,
            "num_stages": 3,
            "group_size_m": 1,
        }
        check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_coop2_swap_rejects_a_narrow_tile_splitting_a_swizzle_atom() -> None:
    """With trans_a, a 128-wide stage holds 64-column atoms, so a 96-wide tile is refused."""
    workload = GEMMWorkload(1000, 1032, 1048, torch.bfloat16, True, False)
    op = GEMMFwdOp(trans_a=True, trans_b=False, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = [k for k in op.iter_kernels() if type(k).__name__ == "GEMMTMAKernel"]
    kernel.config = {
        "coop2_swap": True,
        "block_n": 128,
        "num_stages": 4,
        "group_size_m": 1,
        "narrow_n": 96,
        "row_mix": [2, 7, 2, 7, 2],
    }
    with pytest.raises(ValueError, match="multiple of 64"):
        op(*inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gemm_k_tail_shorter_than_one_k_block() -> None:
    """A contraction of two elements preserves every output without alignment padding."""
    workload = GEMMWorkload(32, 64, 2, torch.bfloat16, False, True)
    check(workload, GEMMFwdOp(trans_b=True, target=BUILTIN), *workload.gen_inputs())


_WS = {"block_m": 128, "block_n": 128, "block_k": 64, "num_stages": 4, "panel_size": 16}
_COOP2 = {"block_k": 64, "num_stages": 3, "group_size_m": 8}
_PINGPONG = {"pingpong": True, "block_k": 64, "num_stages": 4, "group_size_m": 8}
_COOP2_SWAP = {"coop2_swap": True, "block_n": 160, "num_stages": 4}


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_a", "trans_b", "dtype", "config"),
    [
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            torch.bfloat16,
            {"coop2": True, "block_n": 176, **_COOP2},
            marks=pytest.mark.smoke,
            id="coop2-176",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            torch.float16,
            {**_PINGPONG, "block_n": 176, "stage_n": 16, "epi_bufs": 2},
            marks=pytest.mark.smoke,
            id="pingpong-176",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            True,
            False,
            torch.bfloat16,
            {**_COOP2_SWAP, "group_size_m": 1},
            marks=pytest.mark.full,
            id="coop2-swap",
        ),
        pytest.param(
            1000,
            1001,
            1048,
            False,
            True,
            torch.bfloat16,
            {**_WS, "split_k": 1},
            marks=pytest.mark.full,
            id="ws-row-store",
        ),
        pytest.param(
            1000,
            1032,
            1024,
            False,
            True,
            torch.bfloat16,
            {"coop2_splitk": True, "block_n": 64, "block_k": 128, "num_stages": 4, "split_k": 2},
            marks=pytest.mark.full,
            id="coop2-split-k",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            torch.bfloat16,
            {**_PINGPONG, "block_n": 128},
            marks=pytest.mark.full,
            id="pingpong",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            True,
            False,
            torch.bfloat16,
            {**_COOP2_SWAP, "group_size_m": 2, "narrow_n": 128, "row_mix": [2, 6, 1, 4, 3]},
            marks=pytest.mark.full,
            id="coop2-swap-narrow",
        ),
        pytest.param(
            1024,
            1024,
            1024,
            False,
            True,
            torch.bfloat16,
            {"simple": True, "block_m": 64, "block_n": 128, "block_k": 64, "num_stages": 3},
            marks=pytest.mark.full,
            id="simple",
        ),
        pytest.param(
            8,
            1032,
            1048,
            False,
            True,
            torch.bfloat16,
            {"swap_ab": True, "block_nn": 64, "block_k": 128, "num_stages": 4},
            marks=pytest.mark.full,
            id="swap-ab",
        ),
        pytest.param(
            1024,
            1024,
            1024,
            False,
            False,
            torch.bfloat16,
            {"coop2s": True, "block_n": 64, "block_k": 64, "num_stages": 4},
            marks=pytest.mark.full,
            id="coop2s",
        ),
    ],
)
def test_gemm_bias_on_each_structure(
    m: int, n: int, k: int, trans_a: bool, trans_b: bool, dtype: torch.dtype, config: dict
) -> None:
    """Each structure adds a column's bias to every row of it, past M, N and K tails."""
    workload = GEMMWorkload(m, n, k, dtype, trans_a, trans_b, bias=True)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b, target=BUILTIN)
    call = GEMMCall(
        m=m,
        n=n,
        k=k,
        dtype=dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        has_bias=True,
        device=run_device(),
    )
    op.kernel_for("gemm", lambda: call).config = config
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("out_dtype", [None, torch.float32], ids=["bf16-out", "float32-out"])
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_b", "kernel"),
    [
        pytest.param(1, 4608, 3584, True, GemvKernel, marks=pytest.mark.smoke, id="lhs-row"),
        pytest.param(1000, 1, 1000, False, GemvKernel, marks=pytest.mark.full, id="rhs-col"),
        # Rows TMA cannot address.
        pytest.param(
            1000, 1001, 1003, True, GEMMCpAsyncKernel, marks=pytest.mark.full, id="cp-async"
        ),
    ],
)
def test_gemm_bias_on_selected_kernels(
    m: int, n: int, k: int, trans_b: bool, kernel: type, out_dtype: torch.dtype | None
) -> None:
    """The kernel selected for a shape adds the bias, a single one over a one-column output,
    to the float32 sum, and stores it in the output dtype."""
    workload = GEMMWorkload(m, n, k, torch.bfloat16, False, trans_b, bias=True, out_dtype=out_dtype)
    op = GEMMFwdOp(trans_b=trans_b, out_dtype=out_dtype, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    assert all(isinstance(entry, kernel) for entry in op.iter_kernels())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_a", "trans_b", "bias", "config"),
    [
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            True,
            {**_WS, "split_k": 1},
            marks=pytest.mark.smoke,
            id="ws-tma-store",
        ),
        # Rows of 1001 float32 values are no whole number of 16-byte units.
        pytest.param(
            1000,
            1001,
            1048,
            False,
            True,
            False,
            {**_WS, "split_k": 1},
            marks=pytest.mark.full,
            id="ws-row-store",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            True,
            {
                "block_m": 64,
                "block_n": 112,
                "block_k": 64,
                "num_stages": 4,
                "panel_size": 0,
                "split_k": 1,
                "cluster_m": 2,
            },
            marks=pytest.mark.full,
            id="ws-fill-cluster",
        ),
        pytest.param(
            1000,
            1032,
            1024,
            False,
            True,
            True,
            {**_WS, "split_k": 2},
            marks=pytest.mark.full,
            id="split-k",
        ),
        pytest.param(
            1024,
            1024,
            1024,
            False,
            True,
            True,
            {"simple": True, "block_m": 64, "block_n": 128, "block_k": 64, "num_stages": 3},
            marks=pytest.mark.full,
            id="simple",
        ),
        pytest.param(
            8,
            1032,
            1048,
            False,
            True,
            True,
            {"swap_ab": True, "block_nn": 64, "block_k": 128, "num_stages": 4},
            marks=pytest.mark.full,
            id="swap-ab",
        ),
        # A 64-column staging chunk leaves the ring its three stages beside two float32 halves.
        pytest.param(
            1000,
            1032,
            1048,
            False,
            False,
            True,
            {"coop2": True, "block_n": 256, **_COOP2, "stage_n": 64},
            marks=pytest.mark.full,
            id="coop2",
        ),
        # Twenty-four rows of A, a WGMMA width 256 does not divide, run the helper's own.
        pytest.param(
            24,
            8456,
            1040,
            False,
            True,
            True,
            {"stream": True, "block_k": 128, "num_stages": 8, "blocks": 2},
            marks=pytest.mark.full,
            id="stream-helper",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            True,
            # The ring best_config selects for a float32 output: five stages and two
            # staging buffers fill all but a few KiB of the shared memory.
            {**_PINGPONG, "block_n": 176, "num_stages": 5, "stage_n": 16, "epi_bufs": 2},
            marks=pytest.mark.full,
            id="pingpong-176",
        ),
        pytest.param(
            1000,
            1032,
            1024,
            False,
            True,
            False,
            {"coop2_splitk": True, "block_n": 64, "block_k": 128, "num_stages": 4, "split_k": 2},
            marks=pytest.mark.full,
            id="coop2-split-k",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            False,
            {"coop2": True, "block_n": 176, **_COOP2, "stage_n": 88},
            marks=pytest.mark.full,
            id="coop2-176",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            True,
            {
                "coop2": True,
                "block_n": 256,
                **_COOP2,
                "stage_n": 16,
                "narrow_n": 240,
                "narrow_rows": 2,
                "narrow_cols": 2,
            },
            marks=pytest.mark.full,
            id="coop2-narrow",
        ),
        pytest.param(
            32,
            8456,
            1040,
            False,
            True,
            False,
            {"stream": True, "block_k": 128, "num_stages": 8, "blocks": 2},
            marks=pytest.mark.full,
            id="stream",
        ),
        pytest.param(
            1000,
            1032,
            1048,
            False,
            True,
            False,
            # 64-column chunks: both consumers' float32 staging fits beside the ring.
            {**_PINGPONG, "block_n": 128, "stage_n": 64},
            marks=pytest.mark.full,
            id="pingpong",
        ),
        pytest.param(
            2200,
            3720,
            1048,
            False,
            True,
            False,
            {
                **_PINGPONG,
                "block_n": 192,
                "stage_n": 32,
                "epi_bufs": 1,
                "narrow_n": 160,
                "narrow_rows": 8,
                "narrow_cols": 14,
            },
            marks=pytest.mark.full,
            id="pingpong-192-narrow",
        ),
        # The 128-wide tile on its deepest ring, past M, N and K tails.
        pytest.param(
            12200,
            504,
            4104,
            False,
            True,
            False,
            {**_PINGPONG, "block_n": 128, "num_stages": 6, "stage_n": 16, "epi_bufs": 2},
            marks=pytest.mark.full,
            id="pingpong-128-6-stage",
        ),
        pytest.param(
            1024,
            1024,
            1024,
            False,
            False,
            True,
            # The eight-stage ring best_config selects, beside two float32 staging tiles.
            {"coop2s": True, "block_n": 64, "block_k": 64, "num_stages": 8},
            marks=pytest.mark.full,
            id="coop2s",
        ),
        # 17 K steps a CTA, a ragged last K step and an M tail.
        pytest.param(
            1000,
            288,
            2120,
            False,
            True,
            True,
            {
                "block_m": 64,
                "block_n": 144,
                "block_k": 64,
                "num_stages": 6,
                "panel_size": 0,
                "cluster_k": 2,
            },
            marks=pytest.mark.full,
            id="pair-144",
        ),
        pytest.param(
            200,
            1152,
            1024,
            False,
            True,
            False,
            {
                "block_m": 64,
                "block_n": 192,
                "block_k": 64,
                "num_stages": 5,
                "panel_size": 0,
                "cluster_k": 2,
            },
            marks=pytest.mark.full,
            id="pair-192",
        ),
    ],
)
def test_gemm_float32_output_on_each_structure(
    m: int, n: int, k: int, trans_a: bool, trans_b: bool, bias: bool, config: dict
) -> None:
    """Each structure writing a float32 output stores the unrounded float32 sum of bf16
    products, past M, N and K tails."""
    workload = GEMMWorkload(
        m, n, k, torch.bfloat16, trans_a, trans_b, bias=bias, out_dtype=torch.float32
    )
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b, out_dtype=torch.float32, target=BUILTIN)
    call = GEMMCall(
        m=m,
        n=n,
        k=k,
        dtype=torch.bfloat16,
        trans_a=trans_a,
        trans_b=trans_b,
        has_bias=bias,
        out_dtype=torch.float32,
        device=run_device(),
    )
    op.kernel_for("gemm", lambda: call).config = config
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_coop2_swap_refuses_a_float32_output() -> None:
    """The coop2_swap tile, whose transposed store writes 16-bit elements only, refuses a
    float32 output when it is built, rather than rounding it."""
    workload = GEMMWorkload(1000, 1032, 1048, torch.bfloat16, True, False, out_dtype=torch.float32)
    op = GEMMFwdOp(trans_a=True, trans_b=False, out_dtype=torch.float32, target=BUILTIN)
    call = GEMMCall(
        m=1000,
        n=1032,
        k=1048,
        dtype=torch.bfloat16,
        trans_a=True,
        out_dtype=torch.float32,
        device=run_device(),
    )
    op.kernel_for("gemm", lambda: call).config = {**_COOP2_SWAP, "group_size_m": 1}
    with pytest.raises(ValueError, match="coop2_swap"):
        op(*workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
    op = GEMMFwdOp(out_dtype=torch.float32, target=BUILTIN)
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
@pytest.mark.cuda_graph(op="GEMMFwdOp")
@pytest.mark.smoke
def test_gemm_pdl_graph_replay() -> None:
    """Two one-token projections captured back to back under ``pdl=True``, the second reading
    the first's output, as GLM-5.3-Flash's KDA output projection reads its 8192 inputs: an
    SM90 programmatic dependent launch waits for the kernel it may overlap, so the replay
    equals the calls without it bitwise. Only the one-row band takes the option; a column
    vector ``b`` builds the program it builds without it."""
    first = GEMMWorkload(1, 8192, 8192, torch.bfloat16, trans_b=True)
    second = GEMMWorkload(1, 4096, 8192, torch.bfloat16, trans_b=True)

    def chain(pdl: bool):
        op = GEMMFwdOp(pdl=pdl)
        return lambda a, b1, b2: op(op(a, b1), b2)

    def draw():
        return (*first.gen_inputs(), second.gen_inputs()[1])

    check_pdl_replay(chain, draw(), draw())
    row, col = GEMMFwdOp(pdl=True), GEMMFwdOp(trans_b=False, pdl=True)
    row(*first.gen_inputs())
    col(*GEMMWorkload(4096, 1, 8192, torch.bfloat16).gen_inputs())
    bands = {
        k.band: k.pdl for op in (row, col) for k in op.iter_kernels() if isinstance(k, GemvKernel)
    }
    assert bands == {"lhs_row": True, "rhs_col": False}


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_bias_on_a_tile_wider_than_its_producer() -> None:
    """On H200 a short, wide NT call runs the one-wave 64 x 192 tile, whose 128 producer
    threads stage its bias in two passes; every column adds its bias past M, N and K tails."""
    workload = GEMMWorkload(76, 8456, 1040, torch.bfloat16, False, True, bias=True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) != "h200":
        return
    (kernel,) = op.iter_kernels()
    assert kernel.config["block_n"] > 128 and kernel.config["split_k"] == 1
    assert not kernel.config.get("simple")


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_bias_on_a_two_tile_fill_ring() -> None:
    """On H200 a biased NT call whose rows fill two 64-row tiles runs the clustered fill
    tile, whose ring the shared memory holds beside its staged bias row."""
    workload = GEMMWorkload(128, 5280, 4096, torch.bfloat16, False, True, bias=True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) != "h200":
        return
    (kernel,) = op.iter_kernels()
    assert kernel.config["cluster_m"] == 2 and kernel.config["block_n"] not in (64, 128, 192, 256)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "dtype", "bias"),
    [
        # A 40-wide tile, which TileLang would issue as n8 WGMMAs, over output rows TMA
        # cannot store.
        pytest.param(
            36, 8455, 1048, torch.bfloat16, True, marks=pytest.mark.smoke, id="native-width"
        ),
        # A 32-wide tile TileLang issues as one WGMMA, stored by TMA.
        pytest.param(30, 8456, 1048, torch.float16, True, marks=pytest.mark.smoke, id="tma-store"),
        # The widest tile offered, through the helper and the TMA store.
        pytest.param(70, 8456, 1048, torch.float16, True, marks=pytest.mark.full, id="widest"),
        # A 24-wide tile, whose ring and two staged tiles fill the shared memory; no bias.
        pytest.param(20, 8456, 1048, torch.bfloat16, False, marks=pytest.mark.full, id="full-smem"),
    ],
)
def test_gemm_short_wide_call_streams_b_in_64_row_blocks(
    m: int, n: int, k: int, dtype: torch.dtype, bias: bool
) -> None:
    """On a 132-SM H200 an NT call this short and wide runs the stream tile with two 64-row
    blocks of B a CTA, the last CTA's second block past N; M, N and K all end inside a
    tile."""
    workload = GEMMWorkload(m, n, k, dtype, False, True, bias=bias)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    call = GEMMCall(m=m, n=n, k=k, dtype=dtype, trans_b=True, has_bias=bias, device=run_device())
    if call.calibration != "h200" or call.sm_count != 132:
        return
    (kernel,) = op.iter_kernels()
    assert kernel.config.get("stream") and kernel.config["blocks"] == 2


def _counting_launcher(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Record the program facts of every GEMMTMAKernel program built from now on."""
    built: list[tuple] = []
    launcher = GEMMTMAKernel._launcher

    def counted(self, cfg, traced, has_bias, m, facts):
        built.append((id(self), m, facts))
        return launcher(self, cfg, traced, has_bias, m, facts)

    monkeypatch.setattr(GEMMTMAKernel, "_launcher", counted)
    return built


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("trans_a", "n", "k", "ms"),
    [
        # One 128-row basic tile on H200; A loads 80, 104 and 128 rows.
        pytest.param(
            False, 16480, 5120, (80, 75, 100, 128, 121, 80), marks=pytest.mark.smoke, id="a-rows"
        ),
        # One 64-row basic tile; B is evicted first up to two M tiles.
        pytest.param(
            False, 8192, 5120, (300, 73, 257, 100), marks=pytest.mark.smoke, id="b-eviction"
        ),
        # One stream config over the widths 48 and 56.
        pytest.param(
            False, 5120, 6144, (41, 56, 49, 48), marks=pytest.mark.full, id="stream-width"
        ),
        # A K-major A, whose TMA box strides by the call's M.
        pytest.param(True, 4096, 1024, (136, 256, 200), marks=pytest.mark.full, id="tt"),
    ],
)
def test_gemm_builds_an_entry_per_config_and_a_program_per_m_facts(
    monkeypatch: pytest.MonkeyPatch, trans_a: bool, n: int, k: int, ms: tuple[int, ...]
) -> None:
    """Calls of one op build an entry per basic or stream config and a program per facts of
    M, and each M's result is its own."""
    built = _counting_launcher(monkeypatch)
    dtype = torch.bfloat16
    op = GEMMFwdOp(trans_a=trans_a, trans_b=True, target=BUILTIN)
    programs = set()
    for m in ms:
        workload = GEMMWorkload(m, n, k, dtype, trans_a, True)
        check(workload, op, *workload.gen_inputs())
        call = GEMMCall(
            m=m, n=n, k=k, dtype=dtype, trans_a=trans_a, trans_b=True, device=run_device()
        )
        cfg = GEMMTMAKernel.selected_config(m, n, k, trans_a, True, dtype, call)
        facts = GEMMTMAKernel.m_facts(cfg, m, dtype, trans_a)
        programs.add((GEMMTMAKernel.entry_for(call)[0], m if facts is None else facts))
    entries = len(list(op.iter_kernels()))
    assert len(built) == len(programs)
    assert len({kernel for kernel, _, _ in built}) == entries
    if call.calibration == "h200":
        assert len(programs) < len(set(ms))
        assert entries == 1 and (trans_a or len(programs) > 1)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_split_k_respects_launcher_precedence() -> None:
    """With coop2_splitk set, a launcher tried first keeps its own facts: the exact M for a
    static one, B's eviction for a persistent grid."""
    for flag in ("coop2s", "coop2_swap", "coop2", "pingpong"):
        cfg = {flag: True, "coop2_splitk": True}
        facts = GEMMTMAKernel.m_facts(cfg, 129, torch.bfloat16, False)
        assert facts == (None if flag in ("coop2s", "coop2_swap") else ("evict_first",)), flag


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_swap_ab_launch_ignores_a_persistent_flag() -> None:
    """A swap_ab config that also sets coop2 launches the swap_ab tile, without the coop2
    grid's schedule."""
    workload = GEMMWorkload(8, 256, 256, torch.bfloat16, False, True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    call = GEMMCall(m=8, n=256, k=256, dtype=torch.bfloat16, trans_b=True, device=run_device())
    config = {"swap_ab": True, "block_nn": 64, "block_k": 128, "num_stages": 2, "coop2": True}
    op.kernel_for("gemm", lambda: call).config = config
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("config", "trans_a", "ms", "short_grid", "n", "bias"),
    [
        pytest.param(
            {**_WS, "split_k": 2},
            False,
            (9, 16, 17, 128, 129, 256, 257, 384, 11),
            ((16, None), (16, 16), (24, None), (128, 128), (128, None), (128, 256)),
            288,
            False,
            marks=pytest.mark.smoke,
            id="nt",
        ),
        pytest.param(
            {**_WS, "split_k": 2},
            True,
            (16, 32, 256, 264, 24),
            ((128, None), (128, 256)),
            1032,
            True,
            marks=pytest.mark.full,
            id="tt",
        ),
        pytest.param(
            {"coop2_splitk": True, "block_n": 64, "block_k": 128, "num_stages": 4, "split_k": 2},
            False,
            (65, 128, 129, 256, 257, 127),
            ((128, None),),
            1032,
            False,
            marks=pytest.mark.full,
            id="coop2",
        ),
    ],
)
def test_gemm_split_k_reuses_programs_across_m(
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    trans_a: bool,
    ms: tuple[int, ...],
    short_grid: tuple[tuple[int, int | None], ...],
    n: int,
    bias: bool,
) -> None:
    """Check the A load, B eviction and static M of each distinct split-K program."""
    monkeypatch.setattr(GEMMTMAKernel, "selected_config", staticmethod(lambda *args: config))
    built = _counting_launcher(monkeypatch)
    op = GEMMFwdOp(trans_a=trans_a, trans_b=True, target=BUILTIN)
    for m in ms:
        workload = GEMMWorkload(m, n, 1024, torch.bfloat16, trans_a, True, bias=bias)
        check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    expected = [(rows, "evict_first", m) for rows, m in short_grid] + [(128, None, None)]
    assert built == [(id(kernel), None, facts) for facts in expected]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_entry_shared_across_ms_serves_each_m_after_its_config_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M=36 and M=39 share a partial load after the switch. M=40 fills it exactly."""
    n, k, dtype = 5120, 6144, torch.bfloat16
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    first = GEMMWorkload(40, n, k, dtype, False, True)
    check(first, op, *first.gen_inputs())
    call = GEMMCall(m=40, n=n, k=k, dtype=dtype, trans_b=True, device=run_device())
    split_k = {"block_m": 64, "block_n": 128, "block_k": 64, "num_stages": 4, "panel_size": 8}
    op.kernel_for("gemm", lambda: call).config = {**split_k, "split_k": 2}
    built = _counting_launcher(monkeypatch)
    for m in (36, 40, 39):
        workload = GEMMWorkload(m, n, k, dtype, False, True)
        check(workload, op, *workload.gen_inputs())
    if call.calibration == "h200":
        assert [facts for _, _, facts in built] == [
            (40, "evict_first", None),
            (40, "evict_first", 40),
        ]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("flag", "trans_a", "n", "k", "ms"),
    [
        # Narrow tiles over 7, 12 and 8 rows: three schedules of one program.
        pytest.param(
            "coop2", False, 8192, 5120, (1409, 772, 1927), marks=pytest.mark.smoke, id="coop2"
        ),
        # B is evicted first over up to two row tiles.
        pytest.param(
            "coop2",
            False,
            16480,
            5120,
            (256, 385, 193),
            marks=pytest.mark.full,
            id="coop2-eviction",
        ),
        pytest.param(
            "pingpong", False, 8192, 5120, (1542, 1283, 2305), marks=pytest.mark.full, id="pingpong"
        ),
        pytest.param("swap_ab", False, 5120, 6144, (8, 3, 5), marks=pytest.mark.full, id="swap-ab"),
        # A uniform grid 28 tiles wide.
        pytest.param("coop2", True, 7168, 4096, (688, 928), marks=pytest.mark.full, id="coop2-tn"),
    ],
)
def test_gemm_entry_runs_each_m_on_a_program_per_m_facts(
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
    trans_a: bool,
    n: int,
    k: int,
    ms: tuple[int, ...],
) -> None:
    """Calls whose selector configs differ only in a persistent grid's schedule, or not at
    all, run one entry and a program per facts of M, each M's result its own."""
    built = _counting_launcher(monkeypatch)
    dtype = torch.bfloat16
    trans_b = not trans_a
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b, target=BUILTIN)
    facts = set()
    for m in ms:
        workload = GEMMWorkload(m, n, k, dtype, trans_a, trans_b)
        check(workload, op, *workload.gen_inputs())
        call = GEMMCall(
            m=m, n=n, k=k, dtype=dtype, trans_a=trans_a, trans_b=trans_b, device=run_device()
        )
        cfg = GEMMTMAKernel.selected_config(m, n, k, trans_a, trans_b, dtype, call)
        facts.add(GEMMTMAKernel.m_facts(cfg, m, dtype, trans_a))
    if call.calibration != "h200" or call.sm_count != 132:
        return
    (kernel,) = op.iter_kernels()
    value = kernel.config.get(flag)
    assert value > 1 if flag == "split_k" else value is True
    assert len(built) == len(facts) < len(ms)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_keeps_the_launches_of_at_most_1024_ms() -> None:
    """A kernel launched over more distinct Ms than it keeps launches for still serves the
    first M again."""
    n, k, dtype = 256, 256, torch.bfloat16
    basic = {"block_m": 64, "block_n": 128, "block_k": 64, "num_stages": 2, "panel_size": 0}
    kernel = GEMMTMAKernel(  # lint: test-placement allow: the op spreads Ms over entries
        1, n, k, dtype, config=basic, trans_b=True
    )
    b = torch.randn(n, k, dtype=dtype, device=run_device())
    for m in range(1, 1100):
        kernel.forward(torch.randn(m, k, dtype=dtype, device=run_device()), b)
    assert len(kernel._launches[2]) <= 1024
    a = torch.randn(1, k, dtype=dtype, device=run_device())
    torch.testing.assert_close(kernel.forward(a, b), a @ b.T, rtol=1e-2, atol=1e-2)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("n", "k", "ms"),
    [
        pytest.param(8192, 5120, (100, 121), marks=pytest.mark.smoke, id="basic"),
        pytest.param(5120, 17408, (11, 9), marks=pytest.mark.full, id="split-k"),
        # One coop2 program, its narrow schedule bound into each graph.
        pytest.param(8192, 5120, (772, 1409), marks=pytest.mark.full, id="coop2"),
    ],
)
def test_gemm_graphs_of_two_ms_replay_one_program(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int, ms: tuple[int, int]
) -> None:
    """Two captures share one program on H200, including the split-K reduction."""
    built = _counting_launcher(monkeypatch)
    dtype = torch.bfloat16
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    workloads = [GEMMWorkload(m, n, k, dtype, False, True) for m in ms]
    _check_graph_replays(op, workloads)
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) == "h200":
        assert len(built) == 1


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_short_grid_runs_the_whole_smem_ring() -> None:
    """On H200 the basic tile a short NT grid runs takes every ring stage the shared memory
    holds, with a bias."""
    workload = GEMMWorkload(96, 4096, 12288, torch.bfloat16, False, True, bias=True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) != "h200":
        return
    (kernel,) = op.iter_kernels()
    cfg = kernel.config
    assert "block_m" in cfg and not any(cfg.get(f) for f in GEMMTMAKernel._STRUCTURE_FLAGS)
    stage = (cfg["block_m"] + cfg["block_n"]) * cfg["block_k"] * 2
    staging = cfg["block_m"] * cfg["block_n"] * 2
    assert (cfg["num_stages"] + 1) * stage + staging > BLOCK_SHARED_BYTES_OPT_IN[90]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize("out_dtype", [None, torch.float32], ids=["bf16-out", "float32-out"])
def test_gemm_bias_on_two_row_gemv(out_dtype: torch.dtype | None) -> None:
    """Both rows of the two-row GEMV band, which only H200 is calibrated to take, add the bias,
    in either output dtype."""
    workload = GEMMWorkload(
        2, 256, 4096, torch.bfloat16, False, True, bias=True, out_dtype=out_dtype
    )
    op = GEMMFwdOp(trans_b=True, out_dtype=out_dtype, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) == "h200":
        (kernel,) = op.iter_kernels()
        assert isinstance(kernel, GemvKernel) and kernel.band == "lhs_rows"


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "n, k, dtype",
    [
        # Two K steps, the second a tail, on the 6-deep ring.
        pytest.param(1536, 1000, torch.float16, marks=pytest.mark.smoke, id="ring-past-k"),
        # The manifest's two-row shape: the narrowest weight the calibration still gives the
        # GEMV, so a lower GEMV rate loses it to a tile grid.
        pytest.param(2112, 7168, torch.bfloat16, marks=pytest.mark.smoke, id="crossover"),
    ],
)
def test_gemm_two_rows_run_the_gemv_where_it_streams_faster(
    n: int, k: int, dtype: torch.dtype
) -> None:
    """A two-row NT call runs the GEMV on a 6-deep ring where the H200 calibration ranks it
    above every tile grid."""
    workload = GEMMWorkload(2, n, k, dtype, False, True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) != "h200":
        return
    (kernel,) = op.iter_kernels()
    assert isinstance(kernel, GemvKernel) and kernel.band == "lhs_rows"
    assert kernel.config["num_stages"] == 6


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_two_rows_of_a_wide_weight_run_a_tile_grid() -> None:
    """A two-row NT call over a wide weight, which the operand-swapped tile grid streams
    faster, runs that grid on H200."""
    workload = GEMMWorkload(2, 3584, 6144, torch.bfloat16, False, True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    if calibration_key(torch.cuda.get_device_name(torch.device(run_device()))) != "h200":
        return
    (kernel,) = op.iter_kernels()
    assert isinstance(kernel, GEMMTMAKernel)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "m, n, k, dtype, structure, tile",
    [
        # Three waves of swapped 64-column tiles with 16 steps along K.
        pytest.param(8, 25344, 4096, torch.float16, "swap_ab", (64, 256, 4), id="wide-swap"),
        # Eight columns past one 256-wide wave, at the first eligible K step count.
        pytest.param(128, 33800, 1024, torch.bfloat16, "coop2", (144, 64, 5), id="two-waves"),
    ],
)
def test_gemm_wide_nt_grid_with_bias(
    m: int, n: int, k: int, dtype: torch.dtype, structure: str, tile: tuple
) -> None:
    """The wide NT tiles selected on H200 leave room for bias and handle the N tail."""
    call = GEMMCall(m=m, n=n, k=k, dtype=dtype, trans_b=True, has_bias=True, device=run_device())
    if call.calibration != "h200" or call.sm_count != 132:
        pytest.skip("the wide grids above are counted on a 132-SM H200")
    workload = GEMMWorkload(m, n, k, dtype, False, True, bias=True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    config = op.kernel_for("gemm", lambda: call).config
    assert config.get(structure)
    width = config["block_nn" if structure == "swap_ab" else "block_n"]
    assert (width, config["block_k"], config["num_stages"]) == tile
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k, dtype, bias, width, stages",
    [
        # An M tail, a 16-column N tail and a K tail; 17 K steps wrap the 8-deep ring.
        pytest.param(
            40,
            9016,
            1032,
            torch.bfloat16,
            True,
            72,
            8,
            marks=pytest.mark.smoke,
            id="bf16-bias-tails",
        ),
        # Whole 80-wide tiles; 11 stages fit, so the ring is 8 deep.
        pytest.param(
            64, 10560, 1032, torch.float16, False, 80, 8, marks=pytest.mark.smoke, id="fp16-ring-8"
        ),
    ],
)
def test_gemm_rows_of_one_tile_run_a_one_wave_column_grid(
    m: int, n: int, k: int, dtype: torch.dtype, bias: bool, width: int, stages: int
) -> None:
    """On a 132-SM H200 rows that fit one 64-row tile run the narrowest column tiles whose grid
    fits one wave, on the deepest power-of-two ring the shared memory holds."""
    call = GEMMCall(m=m, n=n, k=k, dtype=dtype, trans_b=True, has_bias=bias, device=run_device())
    if call.calibration != "h200" or call.sm_count != 132:
        pytest.skip("the one-wave column grids above are counted on a 132-SM H200")
    workload = GEMMWorkload(m, n, k, dtype, False, True, bias=bias)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    config = op.kernel_for("gemm", lambda: call).config
    assert (config["block_n"], config["num_stages"], config.get("cluster_m")) == (width, stages, 1)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k, dtype, out_dtype, bias, tile",
    [
        # At M = 8150 the last of the 64 row tiles holds 86 rows: both 64-row consumers have rows.
        # 64 row tiles take three 128-wide column tiles, 192 CTAs, or two 144 wide, 128. With one
        # tile per CTA, a float32 tile with 16-byte rows is staged in two chunks or more; other
        # tiles keep the widest chunk that leaves the deepest ring.
        pytest.param(
            8150,
            280,
            1032,
            torch.bfloat16,
            torch.float32,
            True,
            (144, 48),
            marks=pytest.mark.smoke,
            id="f32-144-bias-n-tail",
        ),
        pytest.param(
            8150,
            288,
            1032,
            torch.float16,
            torch.float32,
            False,
            (144, 48),
            marks=pytest.mark.smoke,
            id="fp16-f32-144",
        ),
        # Rows of 281 float32 values are no whole number of 16-byte units: no TMA store.
        pytest.param(
            8150,
            281,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (144, 144),
            marks=pytest.mark.full,
            id="f32-144-unaligned-rows",
        ),
        pytest.param(
            8150,
            288,
            1032,
            torch.bfloat16,
            None,
            False,
            (144, 144),
            marks=pytest.mark.full,
            id="bf16-144",
        ),
        # The other widths the helper issues, each the narrowest whose two column tiles fit
        # one wave. Rows of 332 values take no ping-pong tile.
        pytest.param(
            8150,
            320,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (160, 32),
            marks=pytest.mark.full,
            id="f32-160",
        ),
        pytest.param(
            8150,
            332,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (176, 16),
            marks=pytest.mark.full,
            id="f32-176-n-tail",
        ),
        # Rows of 330 float32 values are no whole number of 16-byte units: no TMA store, and
        # the tile keeps the chunk that leaves the deepest ring.
        pytest.param(
            8150,
            330,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (176, 88),
            marks=pytest.mark.full,
            id="f32-176-unaligned-rows",
        ),
        pytest.param(
            8150,
            440,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (224, 32),
            marks=pytest.mark.full,
            id="f32-224",
        ),
        pytest.param(
            8150,
            472,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (240, 80),
            marks=pytest.mark.full,
            id="f32-240",
        ),
        # Two 128-wide column tiles, 128 CTAs: a float32 tile stages 64-column chunks beside a
        # six-stage ring, one stage deeper than the 128 x 128 basic tile's beside its whole
        # staged tile.
        pytest.param(
            8150,
            256,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (128, 64),
            marks=pytest.mark.full,
            id="f32-128-deep-ring",
        ),
        # Rows of 250 float32 values leave through predicated row stores.
        pytest.param(
            8150,
            250,
            1032,
            torch.bfloat16,
            torch.float32,
            True,
            (128, 64),
            marks=pytest.mark.full,
            id="f32-128-bias-unaligned-rows",
        ),
        # Two 256-wide column tiles, 128 CTAs, where 128-wide ones take 256.
        pytest.param(
            8150,
            500,
            1032,
            torch.bfloat16,
            torch.float32,
            False,
            (256, 64),
            marks=pytest.mark.full,
            id="f32-256-n-tail",
        ),
    ],
)
def test_gemm_one_wave_grid_runs_the_narrowest_coop2_tile(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    out_dtype: torch.dtype | None,
    bias: bool,
    tile: tuple,
) -> None:
    """On a 132-SM H200 a call whose 128-row tiles fit one wave at a coop2 width runs coop2 at
    the narrowest such width, staged in the columns *tile* names, past M, N and K tails."""
    call = GEMMCall(
        m=m,
        n=n,
        k=k,
        dtype=dtype,
        trans_b=True,
        has_bias=bias,
        out_dtype=out_dtype,
        device=run_device(),
    )
    if call.calibration != "h200" or call.sm_count != 132:
        pytest.skip("the one-wave grids above are counted on a 132-SM H200")
    workload = GEMMWorkload(m, n, k, dtype, False, True, bias=bias, out_dtype=out_dtype)
    op = GEMMFwdOp(trans_b=True, out_dtype=out_dtype, target=BUILTIN)
    config = op.kernel_for("gemm", lambda: call).config
    staged = config.get("stage_n") or config["block_n"]
    assert (config.get("coop2"), config["block_n"], staged) == (True, *tile)
    check(workload, op, *workload.gen_inputs())


# An H200's L2, which sets only the raster group of a persistent tile.
_H200_L2_BYTES = 60 * 2**20


@pytest.mark.parametrize(
    "m, n, k, out_bytes, basic",
    [
        # The second of two row tiles holds 64 rows: one coop2 consumer would compute none.
        pytest.param(
            192, 10240, 1032, 2, None, marks=pytest.mark.smoke, id="half-empty-last-row-tile"
        ),
        # The narrowest one-wave grid, 48 row tiles by two 256-wide column tiles, fills 96 SMs.
        pytest.param(6144, 512, 1032, 4, None, marks=pytest.mark.smoke, id="under-15-16-of-a-wave"),
        # One row tile of 65 K steps: 128 columns of 224 fit one wave, and the 128 x 128 basic
        # tile scores best of the others.
        pytest.param(
            96,
            28672,
            4160,
            2,
            (128, 128),
            marks=pytest.mark.smoke,
            id="one-row-tile-past-64-k-steps",
        ),
        # A bfloat16 128-wide coop2 tile holds no deeper ring than the basic tile.
        pytest.param(
            8150, 256, 1032, 2, (128, 128), marks=pytest.mark.full, id="bf16-128-equal-ring"
        ),
        # Grids of one row tile, or of one column tile, at 128 wide.
        pytest.param(
            96, 16032, 2048, 4, (128, 128), marks=pytest.mark.full, id="f32-128-one-row-tile"
        ),
        pytest.param(
            16350, 128, 1032, 4, (128, 128), marks=pytest.mark.full, id="f32-128-one-column-tile"
        ),
    ],
)
def test_gemm_one_wave_grid_keeps_other_tiles_where_coop2_gains_nothing(
    m: int, n: int, k: int, out_bytes: int, basic: tuple | None
) -> None:
    """On a 132-SM H200 the one-wave coop2 tile is not offered where it gains nothing; each
    case's comment names why, and *basic* the basic tile that keeps the call."""
    cfg = best_config(
        m, n, k, False, True, 132, "h200", l2_bytes=_H200_L2_BYTES, out_bytes=out_bytes
    )
    assert not cfg.get("coop2")
    if basic is not None:
        assert (cfg["block_m"], cfg["block_n"]) == basic


@pytest.mark.parametrize(
    ("m", "n", "k", "pair_n"),
    [
        # GLM-5.3-Flash router, 2048 tokens: two 144-wide tiles.
        pytest.param(2048, 288, 4096, 144, marks=pytest.mark.smoke, id="router-2k"),
        # No helper width divides 1024 columns.
        pytest.param(768, 1024, 4096, None, marks=pytest.mark.full, id="padded"),
        # 65 K steps do not split over two CTAs.
        pytest.param(2048, 288, 4160, None, marks=pytest.mark.full, id="odd-k-steps"),
    ],
)
def test_gemm_pair_tile_runs_where_its_width_divides_n_in_one_wave(
    m: int, n: int, k: int, pair_n: int | None
) -> None:
    """A float32-output NT call runs the K-pair tile only at a helper width dividing ``n``
    whose pair grid fits one wave on a 132-SM H200, where it scores below every other tile;
    *pair_n* is that width, or None."""
    cfg = best_config(m, n, k, False, True, 132, "h200", l2_bytes=_H200_L2_BYTES, out_bytes=4)
    assert (cfg["block_n"] if cfg.get("cluster_k") else None) == pair_n


@pytest.mark.parametrize(
    ("m", "n", "k", "out_bytes", "tile"),
    [
        # 384 tiles 128 wide: the busiest CTA computes 384 columns; coop2's, narrow tiles
        # counted, computes 496.
        pytest.param(12288, 512, 4096, 4, ("pingpong", 128), marks=pytest.mark.smoke, id="fewer"),
        # 1664 columns against coop2's 1696: under the 8% clock ping-pong loses, so coop2 stays.
        pytest.param(
            5120, 5120, 7168, 2, ("coop2", 256), marks=pytest.mark.full, id="within-clock-loss"
        ),
        # Coop2's narrow tiles bring its busiest CTA to 4224 columns, ping-pong's count.
        pytest.param(8704, 8192, 4096, 4, ("coop2", 256), marks=pytest.mark.full, id="narrow-tie"),
        # Under 8 K steps, under 4 row tiles, or without 16-byte bfloat16 output rows, coop2 stays.
        pytest.param(12288, 512, 448, 4, ("coop2", 256), marks=pytest.mark.full, id="7-k-steps"),
        pytest.param(384, 34816, 4096, 2, ("coop2", 256), marks=pytest.mark.full, id="3-rows"),
        pytest.param(12288, 508, 4096, 2, ("coop2", 256), marks=pytest.mark.full, id="unaligned"),
    ],
)
def test_gemm_pingpong_128_runs_where_its_busiest_cta_computes_8_percent_fewer_columns(
    m: int, n: int, k: int, out_bytes: int, tile: tuple
) -> None:
    """On a 132-SM H200 an NT call runs the 128-wide ping-pong tile in place of coop2 only
    where its busiest CTA computes more than 8% fewer columns."""
    cfg = best_config(
        m, n, k, False, True, 132, "h200", l2_bytes=_H200_L2_BYTES, out_bytes=out_bytes
    )
    assert ("pingpong" if cfg.get("pingpong") else "coop2", cfg["block_n"]) == tile


@pytest.mark.smoke
def test_gemm_coop2_several_tiles_a_cta_stage_the_widest_chunk_of_the_deepest_ring() -> None:
    """A coop2 grid whose CTAs each run several tiles, 2 row tiles by 108 column tiles 176 wide
    on 132 SMs, hides each tile's epilogue under the next tile's mainloop, so it stages the
    widest chunk that leaves the deepest ring."""
    cfg = best_config(
        256, 19008, 1032, False, True, 132, "h200", l2_bytes=_H200_L2_BYTES, out_bytes=4
    )
    assert (cfg.get("coop2"), cfg["block_n"], cfg.get("stage_n")) == (True, 176, 88)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "tile"),
    [
        pytest.param(400, 9480, 512, ("pingpong", 176), marks=pytest.mark.smoke, id="fills-better"),
        pytest.param(400, 5808, 512, ("coop2", 176), marks=pytest.mark.full, id="fills-alike"),
        pytest.param(400, 9480, 520, ("coop2", 192), marks=pytest.mark.full, id="k-tail"),
        pytest.param(
            384, 12000, 1024, ("coop2", 192), marks=pytest.mark.full, id="three-row-tiles"
        ),
    ],
)
def test_gemm_four_row_tiles_run_ping_pong_tiles_where_they_fill_the_waves_better(
    m: int, n: int, k: int, tile: tuple
) -> None:
    """On a 132-SM H200 a grid of four row tiles, the last one 16 rows, runs 176-wide ping-pong
    tiles where they fill the waves better than the coop2 tile and K is whole 64-wide steps;
    where they fill them alike, or K ends in a partial step, it keeps the coop2 tile. A grid
    of three row tiles keeps the coop2 tile though 176-wide ping-pong tiles would fill its
    waves better. Every stored output matches the reference."""
    call = GEMMCall(m=m, n=n, k=k, dtype=torch.bfloat16, trans_b=True, device=run_device())
    workload = GEMMWorkload(m, n, k, torch.bfloat16, False, True)
    op = GEMMFwdOp(target=BUILTIN)
    config = op.kernel_for("gemm", lambda: call).config
    if call.calibration == "h200" and call.sm_count == 132:
        assert (config.get(tile[0]), config["block_n"]) == (True, tile[1])
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "out_dtype", "tile"),
    [
        # A bfloat16 output: at float32, N = 288 takes the cluster_k = 2 pair tile.
        pytest.param(1936, 288, 4096, None, (128, 64, 1), marks=pytest.mark.smoke, id="n288"),
        pytest.param(720, 160, 4096, None, (128, 64, 4), marks=pytest.mark.full, id="split-k"),
        pytest.param(129, 2888, 2048, None, (64, 128, 1), marks=pytest.mark.full, id="along-n"),
        pytest.param(464, 320, 4096, None, (64, 128, 4), marks=pytest.mark.full, id="half-filled"),
        pytest.param(
            73, 8000, 1024, None, (64, 128, 1), marks=pytest.mark.full, id="along-already"
        ),
        pytest.param(300, 257, 7168, None, (64, 128, 8), marks=pytest.mark.full, id="pads-alike"),
        pytest.param(1667, 257, 1024, None, (64, 128, 1), marks=pytest.mark.full, id="light"),
        pytest.param(1905, 400, 4096, None, (64, 128, 1), marks=pytest.mark.full, id="four-tiles"),
    ],
)
def test_gemm_tied_tiles_take_the_one_padding_less_along_the_longer_side(
    m: int, n: int, k: int, out_dtype: torch.dtype | None, tile: tuple
) -> None:
    """On a 132-SM H200, of a 64 x 128 and a 128 x 64 tile that score alike, a loaded grid runs
    the one along the output's longer side where the other's last tile along the shorter side
    is mostly TMA zero-fill; every other case keeps the first-ranked tile."""
    call = GEMMCall(
        m=m, n=n, k=k, dtype=torch.bfloat16, trans_b=True, out_dtype=out_dtype, device=run_device()
    )
    workload = GEMMWorkload(m, n, k, torch.bfloat16, False, True, out_dtype=out_dtype)
    op = GEMMFwdOp(trans_b=True, out_dtype=out_dtype, target=BUILTIN)
    config = op.kernel_for("gemm", lambda: call).config
    if call.calibration == "h200" and call.sm_count == 132:
        assert (config["block_m"], config["block_n"], config["split_k"]) == tile
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_b", "tile"),
    [
        # Split-K over 128-wide K steps: 100 rows load as 104, two swizzle atoms a step.
        pytest.param(
            100, 2112, 7168, True, (128, 128, 4), marks=pytest.mark.smoke, id="splitk-k128"
        ),
        # Split-K over 32-wide K steps, narrower than one swizzle atom: 12 rows load as 16.
        pytest.param(12, 1032, 512, False, (64, 32, 4), marks=pytest.mark.full, id="splitk-k32"),
    ],
)
def test_gemm_one_tile_grid_loads_only_the_rows_of_a(
    m: int, n: int, k: int, trans_b: bool, tile: tuple
) -> None:
    """A split-K grid of one M tile taller than M loads A's rows rounded up to a whole 8-row
    atom; the tile's other rows hold stale data, and every stored output matches the
    reference."""
    call = GEMMCall(m=m, n=n, k=k, dtype=torch.bfloat16, trans_b=trans_b, device=run_device())
    workload = GEMMWorkload(m, n, k, torch.bfloat16, False, trans_b)
    op = GEMMFwdOp(trans_b=trans_b, target=BUILTIN)
    config = op.kernel_for("gemm", lambda: call).config
    if call.calibration == "h200" and call.sm_count == 132:
        assert (config["block_m"], config["block_k"], config["split_k"]) == tile
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_rows_of_half_a_tile_keep_tiles_at_least_64_wide() -> None:
    """Rows filling half of a 64-row tile run no one-wave fill tile, whose width is none of
    the basic widths, though the scorer would rank its 72-wide grid first here."""
    m, n, k = 32, 9016, 1032
    call = GEMMCall(m=m, n=n, k=k, dtype=torch.bfloat16, trans_b=True, device=run_device())
    if call.calibration != "h200" or call.sm_count != 132:
        pytest.skip("the one-wave column grid is counted on a 132-SM H200")
    workload = GEMMWorkload(m, n, k, torch.bfloat16, False, True)
    op = GEMMFwdOp(trans_b=True, target=BUILTIN)
    # The stream tile has no block_n.
    assert op.kernel_for("gemm", lambda: call).config.get("block_n") in (None, 64, 128, 192, 256)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
    op = GEMMFwdOp(trans_a=trans_a, trans_b=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_b"),
    [
        pytest.param(1, 129, 1024, True, marks=pytest.mark.smoke, id="lhs-row"),
        pytest.param(129, 1, 1024, False, marks=pytest.mark.full, id="rhs-col"),
        pytest.param(2, 256, 4096, True, marks=pytest.mark.full, id="lhs-rows"),
    ],
)
def test_gemv_bias_survives_cancelling_products(m: int, n: int, k: int, trans_b: bool) -> None:
    """The GEMV bands add the bias after the K reduction, where cancelling products cannot
    absorb it."""
    device = torch.device(run_device())
    a = torch.full((m, k), 4096, dtype=torch.float16, device=device)
    signs = torch.ones(k, dtype=torch.float16, device=device)
    signs[k // 2 :] = -1
    b = (4096 * signs).expand(n, k) if trans_b else (4096 * signs)[:, None].expand(k, n)
    bias = torch.ones(n, dtype=torch.float16, device=device)
    op = GEMMFwdOp(trans_b=trans_b, target=BUILTIN)
    out = op(a, b.contiguous(), bias)
    torch.testing.assert_close(out, torch.ones(m, n, dtype=torch.float16, device=device))
    if m == 1 or n == 1:
        assert all(isinstance(entry, GemvKernel) for entry in op.iter_kernels())


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize("out_dtype", [None, torch.float32], ids=["bf16-out", "float32-out"])
def test_gemm_cp_async_split_k_adds_the_bias_in_the_reduction(
    out_dtype: torch.dtype | None,
) -> None:
    """The pipelined kernel's split slices leave the bias to their reduction, which writes the
    output dtype."""

    class Pinned(GEMMCpAsyncKernel):
        general = False
        preferred_over = frozenset(GEMMFwdOp.kernel_types) - {"silu_and_mul"}

    op = op_preferring(
        GEMMFwdOp, "gemm_cp_async_pinned", Pinned, out_dtype=out_dtype, target=BUILTIN
    )
    workload = GEMMWorkload(
        256, 512, 1024, torch.bfloat16, False, True, bias=True, out_dtype=out_dtype
    )
    inputs = workload.gen_inputs()
    op(*inputs)
    (kernel,) = op.iter_kernels()
    assert isinstance(kernel, Pinned)
    kernel.config = {**kernel.default_config, "split_k": 2}
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m", [pytest.param(100, marks=pytest.mark.smoke), pytest.param(257, marks=pytest.mark.full)]
)
def test_gemm_w4a16_kernel_predicates_a_ragged_token_count(m: int) -> None:
    workload = GEMMW4A16Workload(m, 1024, 512, torch.float16)
    op = GEMMW4A16FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
    check(workload, GEMMW4A16FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a16_long_k_stages_metadata_per_tile() -> None:
    workload = GEMMW4A16Workload(1, 64, 32896, torch.float16)
    op = GEMMW4A16FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())


def _w4a16_config(
    block_m: int, block_n: int, block_k: int, num_stages: int, threads: int, split_k: int
) -> dict:
    warp_specialized = threads > 128
    return {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "num_stages": num_stages,
        "threads": threads,
        "producer_reg": 32 if warp_specialized else 0,
        "consumer_reg": 224 if warp_specialized else 0,
        "split_k": split_k,
        "stream_ctas": 0,
    }


def _check_w4a16_config(m: int, n: int, k: int, config: dict) -> None:
    """Check the selected config, then ``config``, against the reference."""
    workload = GEMMW4A16Workload(m, n, k, torch.float16)
    op = GEMMW4A16FwdOp(target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = [kern for kern in op.iter_kernels() if type(kern).__name__ == "GEMMW4A16Kernel"]
    kernel.config = config
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a16_two_stage_ring_refills_after_the_last_sub_step() -> None:
    """Repeated K-tile refills preserve every sub-step's input until its MMA completes."""
    _check_w4a16_config(384, 2048, 4096, _w4a16_config(64, 128, 512, 2, 256, 1))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k, config",
    [
        # Split slices stage their own groups; the last K tile is partial.
        pytest.param(
            64,
            1024,
            14464,
            _w4a16_config(64, 128, 256, 3, 256, 4),
            id="k-tail-split-staged",
            marks=pytest.mark.smoke,
        ),
        # A two-way split runs as a cluster pair: uneven slices over a partial last K tile,
        # even slices on a 64-row tile, and a deferred-scale tile.
        pytest.param(
            64,
            1024,
            14464,
            _w4a16_config(128, 128, 256, 2, 256, 2),
            id="pair-split-uneven-k-tail",
            marks=pytest.mark.full,
        ),
        # The cross-tile mainloop paired over uneven slices (odd and even K-tile counts) and
        # padded rows.
        pytest.param(
            72,
            1024,
            1408,
            _w4a16_config(128, 128, 128, 3, 256, 2),
            id="cross-tile-pair-uneven",
            marks=pytest.mark.full,
        ),
        pytest.param(
            40,
            2048,
            8192,
            _w4a16_config(64, 128, 128, 4, 256, 2),
            id="pair-split-64-rows",
            marks=pytest.mark.full,
        ),
        pytest.param(
            40,
            1024,
            14464,
            _w4a16_config(32, 128, 512, 2, 256, 2),
            id="pair-split-deferred-scale",
            marks=pytest.mark.full,
        ),
        # The cross-tile mainloop whole over padded rows.
        pytest.param(
            96,
            2048,
            4096,
            _w4a16_config(128, 128, 128, 4, 256, 1),
            id="cross-tile",
            marks=pytest.mark.full,
        ),
        pytest.param(
            1,
            96,
            8192,
            _w4a16_config(8, 64, 512, 4, 128, 8),
            id="decode-split-staged",
            marks=pytest.mark.full,
        ),
        pytest.param(
            20,
            4096,
            1024,
            _w4a16_config(16, 64, 512, 2, 128, 1),
            id="deferred-scale-16-rows",
            marks=pytest.mark.full,
        ),
        pytest.param(
            40,
            2048,
            14336,
            _w4a16_config(16, 64, 512, 4, 128, 4),
            id="deferred-scale-16-rows-split-k",
            marks=pytest.mark.full,
        ),
        pytest.param(
            96,
            2048,
            14336,
            _w4a16_config(32, 64, 512, 4, 128, 4),
            id="deferred-scale-32-rows-split-k",
            marks=pytest.mark.full,
        ),
        # Stream-K over exactly two CTAs per N tile: 66 N tiles on 132 CTAs. The selector picks
        # it only where N tiles numbering half the SMs do not pair up, which no 132-SM board has.
        pytest.param(
            1,
            4224,
            32896,
            {**_w4a16_config(8, 64, 512, 4, 128, 1), "stream_ctas": 132},
            id="stream-k-two-way",
            marks=pytest.mark.full,
        ),
    ],
)
def test_gemm_w4a16_pinned_tile_matches_the_reference(m: int, n: int, k: int, config: dict) -> None:
    """Each pinned tile matches the reference."""
    _check_w4a16_config(m, n, k, config)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k",
    [
        # One K tile, so the output is staged in the stage it used; M pads to the tile.
        pytest.param(300, 8192, 128, id="one-k-tile", marks=pytest.mark.smoke),
        # Three stages, the output staged in the second; the last N tile is half outside N.
        pytest.param(2048, 1088, 384, id="three-stages-n-tail", marks=pytest.mark.full),
        # A two-stage ring refilled 30 times.
        pytest.param(300, 8192, 4096, id="refilled-ring", marks=pytest.mark.full),
    ],
)
def test_gemm_w4a16_drained_ring_serves_whole_k_two_warpgroup_tiles(m: int, n: int, k: int) -> None:
    """On 132 SMs a two-warpgroup tile of 128-wide K tiles over whole K builds the drained
    ring, which matches the reference."""
    if device_facts(torch.device(run_device()).index).sm_count != 132:
        pytest.skip("the op selects on the device's SMs, and the programs checked count 132")
    workload = GEMMW4A16Workload(m, n, k, torch.float16)
    op = GEMMW4A16FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    (kernel,) = [kern for kern in op.iter_kernels() if type(kern).__name__ == "GEMMW4A16Kernel"]
    cfg = kernel.config
    source = kernel._builder(kernel._padded_m(cfg))(**cfg).get_kernel_source()
    assert "void drained_main_kernel(" in source


@pytest.mark.smoke
def test_gemm_w4a16_drained_ring_keeps_split_unaligned_and_one_stage_tiles_off() -> None:
    """The 256-row two-warpgroup tile keeps its other program split, with N off a multiple of 8,
    which the ring's TMA store cannot write, or on a one-stage ring, whose last K tile refills
    the stage the output is staged in."""
    fields = ("block_m", "block_n", "block_k", "num_stages", "threads")
    # Split four ways on 132 SMs.
    cfg = _select_config(129, 4096, 4096, 128, 132)
    assert cfg["split_k"] == 4
    assert not _drained_ring(*(cfg[f] for f in fields), 4096, 4096, 128, cfg["split_k"])
    # N = 1090; the same tile at N = 1088 takes the ring.
    cfg = _select_config(2048, 1090, 384, 128, 132)
    assert not _drained_ring(*(cfg[f] for f in fields), 1090, 384, 128, 1)
    assert _drained_ring(*(cfg[f] for f in fields), 1088, 384, 128, 1)
    # Arguments: block_m, block_n, block_k, num_stages, threads, N, K, group, split_k.
    assert not _drained_ring(256, 128, 128, 1, 256, 8192, 4096, 128, 1)


@pytest.mark.smoke
def test_gemm_w4a16_selector_moves_128_row_tiles_onto_the_cross_tile_ring() -> None:
    """A 128-row tile split at most two ways takes 128-wide K tiles on a four-stage ring; one
    whose slice metadata does not fit beside that ring stays on the pipelined mainloop."""
    for m, n, k, split_k in ((128, 8192, 8192, 2), (96, 14336, 4096, 1)):
        cfg = _select_config(m, n, k, 128, 132)
        tile = (cfg["block_m"], cfg["block_k"], cfg["num_stages"], cfg["split_k"])
        assert tile == (128, 128, 4, split_k)
    cfg = _select_config(65, 14336, 25600, 128, 132)
    assert not _cross_tile_wgmma(
        cfg["block_m"],
        cfg["block_n"],
        cfg["block_k"],
        cfg["num_stages"],
        cfg["threads"],
        25600,
        128,
        cfg["split_k"],
    )


def _leave_nan_in_free_blocks() -> None:
    """Free blocks the caching allocator hands out next for outputs under 1 MiB, holding NaN:
    an output element no kernel writes then reads NaN, not a fresh block's zeros."""
    blocks = [torch.full((1 << 17,), float("nan"), device=run_device()) for _ in range(16)]
    del blocks


@pytest.mark.parametrize(
    "m, n, k, tile",
    [
        # Kept: a doubled split leaves a slice under two K tiles; the paired tile does not
        # fit in shared memory.
        pytest.param(
            1, 1024, 8192, (64, 128, 8, False), marks=pytest.mark.smoke, id="kept-short-slice"
        ),
        pytest.param(
            32, 8192, 8192, (64, 128, 1, False), marks=pytest.mark.smoke, id="kept-no-fit"
        ),
        pytest.param(
            1, 8192, 8192, (128, 256, 2, False), marks=pytest.mark.smoke, id="paired-split-1"
        ),
        pytest.param(
            1, 4096, 14336, (128, 256, 4, False), marks=pytest.mark.full, id="paired-split-2"
        ),
        # A ragged token count on the 16-row tile.
        pytest.param(11, 8192, 8192, (128, 256, 2, False), marks=pytest.mark.full, id="paired-m11"),
        # Paired slices the four-stage ring holds. A cluster pair is kept where the pick's
        # own slice of four K tiles fits the ring, and where its 384 CTAs take more than one
        # wave; it pairs where the pick's eight refill the ring in one wave.
        pytest.param(
            16, 8192, 2048, (64, 128, 1, False), marks=pytest.mark.full, id="kept-cluster-in-ring"
        ),
        pytest.param(
            16, 24576, 4096, (64, 128, 1, False), marks=pytest.mark.full, id="kept-cluster-waves"
        ),
        pytest.param(
            16, 6144, 4096, (128, 256, 2, False), marks=pytest.mark.full, id="paired-cluster"
        ),
        # A split is kept where it adds K tiles to the longest slice (56 K tiles over 8
        # slices pair into slices of three and four), and pairs where it adds none.
        pytest.param(
            16, 1024, 28672, (64, 128, 8, False), marks=pytest.mark.full, id="kept-uneven-in-ring"
        ),
        pytest.param(
            16, 4096, 4096, (128, 256, 4, False), marks=pytest.mark.full, id="paired-even-in-ring"
        ),
        # 50 K tiles: slices of 17 pair into slices of 9, which still refill the ring.
        pytest.param(
            8, 5120, 25600, (128, 256, 6, False), marks=pytest.mark.full, id="paired-uneven-refills"
        ),
        # Stream-K picks: the 132 streamed CTAs become 64 paired N tiles split two ways (128
        # CTAs); 67 N tiles do not pair up and keep the stream.
        pytest.param(
            1, 8192, 81920, (128, 256, 2, False), marks=pytest.mark.full, id="paired-stream-k"
        ),
        pytest.param(
            1, 4288, 32896, (64, 128, 1, True), marks=pytest.mark.full, id="kept-odd-n-tiles"
        ),
        # Kept streams whose N tiles two or three CTAs share.
        pytest.param(
            1, 4416, 32896, (64, 128, 1, True), marks=pytest.mark.full, id="kept-stream-k-tail"
        ),
        pytest.param(
            1, 4288, 81920, (64, 128, 1, True), marks=pytest.mark.full, id="kept-stream-whole-k"
        ),
        pytest.param(
            8, 5056, 32896, (64, 128, 1, True), marks=pytest.mark.full, id="kept-stream-eight-rows"
        ),
        # Stream-K is not offered to a two-warpgroup tile; the cost model would stream this one.
        pytest.param(
            1,
            12288,
            12288,
            (128, 256, 4, False),
            marks=pytest.mark.full,
            id="two-warpgroups-unstreamed",
        ),
    ],
)
def test_gemm_w4a16_pairs_deferred_scale_tiles(m: int, n: int, k: int, tile: tuple) -> None:
    """On 132 SMs a deferred-scale tile on one consumer warpgroup pairs into twice its weight
    rows on two warpgroups, or keeps its tile; each case's comment names why."""
    cfg = _select_config(m, n, k, 128, 132)
    assert (cfg["block_n"], cfg["threads"], cfg["split_k"], cfg["stream_ctas"] > 0) == tile


@pytest.mark.in_tree_kernels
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
    """On 132 SMs the paired two-way split, the kept split, the kept and paired stream-K picks
    and ragged rows of the deferred-scale selection match the reference."""
    if device_facts(torch.device(run_device()).index).sm_count != 132:
        pytest.skip("the op selects on the device's SMs, and the programs checked count 132")
    workload = GEMMW4A16Workload(m, n, k, torch.float16)
    inputs = workload.gen_inputs()
    _leave_nan_in_free_blocks()
    check(workload, GEMMW4A16FwdOp(target=BUILTIN), *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "m, n, k, paired",
    [
        # One consumer warpgroup split two ways, on at most 72 CTAs: a deferred-scale 16-row
        # tile over padded rows, a partial last N tile and a partial last K tile.
        pytest.param(9, 2248, 1792, True, id="pair-deferred-scale", marks=pytest.mark.smoke),
        # A scale-in-decode 64-row tile over padded rows and the same tails.
        pytest.param(48, 2248, 1792, True, id="pair-64-rows", marks=pytest.mark.full),
        # The narrow tile at a logical M under its eight rows.
        pytest.param(1, 1672, 1792, True, id="pair-narrow", marks=pytest.mark.full),
        # Deferred-scale 32-row and scale-in-decode 64-row pairs whose 256-wide K tiles copy
        # metadata as four-group windows, starting at groups 0 and 2 of a window.
        pytest.param(33, 2048, 1024, True, id="pair-two-group-tiles", marks=pytest.mark.full),
        pytest.param(33, 3072, 1536, True, id="pair-scale-in-decode", marks=pytest.mark.full),
        # A split whose landing area does not fit beside its ring keeps the reduction launch,
        # on 96 CTAs so that the landing alone decides it.
        pytest.param(128, 3072, 4096, False, id="landing-unfit", marks=pytest.mark.full),
    ],
)
def test_gemm_w4a16_one_warpgroup_split_matches_the_reference(
    m: int, n: int, k: int, paired: bool
) -> None:
    """A one-warpgroup tile split two ways sums its K slices over a two-CTA cluster, the
    second CTA sending its whole partial to the first, which stores every row of the tile."""
    # On 132 SMs each case picks a one-warpgroup two-way split and runs the program `paired`
    # names: the cluster pair, or the reduction launch.
    cfg = _select_config(m, n, k, 128, 132)
    assert (cfg["block_n"], cfg["threads"], cfg["split_k"]) == (64, 128, 2)
    m_pad = m if cfg["block_m"] == 8 else -(-m // cfg["block_m"]) * cfg["block_m"]
    assert _pair_reduced(m_pad, n, k, 128, 132, cfg) == paired
    if device_facts(torch.device(run_device()).index).sm_count != 132:
        pytest.skip("the op selects on the device's SMs, and the program checked counts 132")
    workload = GEMMW4A16Workload(m, n, k, torch.float16)
    inputs = workload.gen_inputs()
    _leave_nan_in_free_blocks()
    check(workload, GEMMW4A16FwdOp(target=BUILTIN), *inputs)


@pytest.mark.smoke
def test_gemm_w4a16_pairs_a_one_warpgroup_split_in_one_wave() -> None:
    """On 132 SMs a one-warpgroup tile split two ways sums its slices over a cluster pair
    where every cluster launches in the first wave, and keeps the reduction launch past it."""
    narrow = _select_config(1, 2176, 1024, 128, 132)
    assert _pair_reduced(1, 2176, 1024, 128, 132, narrow)
    # 141 N tiles split two ways: 282 CTAs.
    assert not _pair_reduced(1, 9000, 1024, 128, 132, narrow)


@pytest.mark.smoke
def test_gemm_w4a16_keeps_plain_metadata_copies_off_the_unrefilled_one_warpgroup_ring() -> None:
    """A per-K-tile metadata copy stays plain on two consumer warpgroups, on a refilled or
    streamed ring, where K's groups are not a multiple of four, where the slice is staged once
    and where a K tile's groups do not divide the window."""
    # Arguments: block_m, block_n, block_k, num_stages, threads, split_k, stream_ctas, K, group.
    # Two consumer warpgroups, slices of four 512-wide K tiles on a four-stage ring.
    assert _meta_window(16, 128, 512, 4, 256, 2, 0, 4096, 128) == 0
    # Slices of six 256-wide K tiles refill a three-stage ring.
    assert _meta_window(64, 64, 256, 3, 128, 2, 0, 3072, 128) == 0
    # A streamed ring, whose slice of four 256-wide K tiles would otherwise fit its four stages.
    assert _meta_window(8, 64, 256, 4, 128, 1, 132, 1024, 128) == 0
    # 14 groups: a window at a multiple of four is not 4-byte aligned in every row.
    assert _meta_window(64, 64, 256, 4, 128, 2, 0, 1792, 128) == 0
    # 512-wide K tiles of a 128-thread tile stage their small slice once before the ring.
    assert _meta_window(32, 64, 512, 3, 128, 1, 0, 1536, 128) == 0
    # 384-wide K tiles of an explicit config: three groups a K tile do not divide the window.
    assert _meta_window(8, 64, 384, 4, 128, 24, 0, 36864, 128) == 0


@pytest.mark.smoke
@pytest.mark.parametrize("m, n, k", [(33, 2048, 1024), (33, 3072, 1536)])
def test_gemm_w4a16_copies_metadata_windows_where_the_one_warpgroup_ring_holds_the_slice(
    m: int, n: int, k: int
) -> None:
    """On 132 SMs a one-warpgroup tile whose ring holds its slice copies each K tile's metadata
    as a four-group window, on the 32-row deferred-scale tile and on the 64-row tile."""
    cfg = _select_config(m, n, k, 128, 132)
    fields = ("block_m", "block_n", "block_k", "num_stages", "threads", "split_k", "stream_ctas")
    assert _meta_window(*(cfg[field] for field in fields), k, 128) == 4


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a16_split_wide_tile_matches_the_reference() -> None:
    """Uneven contraction partitions preserve affine group scales and zero points."""
    workload = GEMMW4A16Workload(128, 5120, 25600, torch.float16)
    check(workload, GEMMW4A16FwdOp(target=BUILTIN), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a16_request_tune_keeps_the_calibrated_config() -> None:
    """The WGMMA kernel refuses generic tuning, so tuned mode keeps its calibrated config."""
    workload = GEMMW4A16Workload(1, 1024, 8192, torch.float16)
    inputs = workload.gen_inputs()
    op = GEMMW4A16FwdOp(target=BUILTIN)
    expected = op(*inputs)

    with pytest.warns(UserWarning, match="does not support generic autotuning"):
        op.request_tune()

    assert torch.equal(op(*inputs), expected)

    next_workload = GEMMW4A16Workload(2, 1024, 8192, torch.float16)
    next_inputs = next_workload.gen_inputs()
    with pytest.warns(UserWarning, match="does not support generic autotuning"):
        check(next_workload, op, *next_inputs)

    fresh = GEMMW4A16FwdOp(target=BUILTIN)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fresh.request_tune()
    with pytest.warns(UserWarning, match="does not support generic autotuning"):
        assert torch.equal(fresh(*inputs), expected)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("n", "k"),
    [
        pytest.param(64, 256, marks=pytest.mark.smoke),
        pytest.param(1024, 512, marks=pytest.mark.full),
    ],
)
def test_w4a16_repack_kernel_matches_the_reference(n: int, k: int) -> None:
    """The kernel and the tensor-expression repack agree bit for bit."""
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=run_device())
    op = GEMMW4A16FwdOp(target=BUILTIN)

    actual = op.repack(packed)

    assert actual.dtype == torch.uint8
    assert actual.shape == packed.shape
    assert torch.equal(actual, repack_w4a16_weight(packed))


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "n",
    [
        pytest.param(48, marks=pytest.mark.smoke),
        pytest.param(96, marks=pytest.mark.full),
    ],
)
def test_w4a16_repack_tunes_only_tiles_that_divide_n(n: int) -> None:
    """Tuning times only row tiles that divide ``n``, so the tuned repack stays exact."""
    packed = torch.randint(0, 256, (n, 128), dtype=torch.uint8, device=run_device())
    op = GEMMW4A16FwdOp(target=BUILTIN)
    op.request_tune()

    assert torch.equal(op.repack(packed), repack_w4a16_weight(packed))
    (kernel,) = (k for k in op.iter_kernels() if isinstance(k, W4A16RepackKernel))
    candidates = kernel.tuning_candidates(kernel.autotune_configs)
    assert candidates and all(n % config["block_n"] == 0 for config in candidates)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gemm_w4a16_repack_feeds_forward() -> None:
    workload = GEMMW4A16Workload(64, 1024, 512, torch.float16)
    activation, _, scale, zero = workload.gen_inputs()
    packed = workload.row_major_weight

    prepacked = GEMMW4A16FwdOp().repack(packed)
    actual = GEMMW4A16FwdOp()(activation, prepacked, scale, zero)

    compare_outputs(
        actual, workload.ref_program(activation, prepacked, scale, zero), workload.verification()
    )


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gemm_w4a16_repack_refuses_a_partial_k_step() -> None:
    with pytest.raises(ValueError, match="multiple of 64"):
        GEMMW4A16FwdOp().repack(torch.zeros((8, 96), dtype=torch.uint8, device=run_device()))


@pytest.mark.smoke
def test_gemm_w4a16_wgmma_kernel_refuses_a_bfloat16_call() -> None:
    """Its decode helpers and drained-ring store produce float16 only."""
    call = GEMMW4A16Call(
        m=8, n=256, k=256, dtype=torch.bfloat16, group_size=128, device=run_device()
    )
    reason = GEMMW4A16Kernel.refusal(call)
    assert reason is not None and "float16" in reason


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_gemm_w4a16_refuses_an_empty_contraction_before_building() -> None:
    """SM90 runs only the WGMMA W4A16 programs, and none has a K tile to run at K = 0."""
    workload = GEMMW4A16Workload(8, 256, 0, torch.float16)
    op = GEMMW4A16FwdOp()
    with pytest.raises(OpNotAvailableError, match="no tile covers"):
        op(*workload.gen_inputs())
    assert not op._entries_built("gemm_w4a16")


def _repacked(op: GEMMW4A8FwdOp):
    """The op as a caller runs it on a row-major weight: ``repack`` with the group scales,
    then ``forward``."""

    def run(activation, packed_weight, group_scale, *scales):
        weight = op.repack(packed_weight, weight_group_scale=group_scale)
        return op(activation, weight, group_scale, *scales)

    return run


@pytest.mark.sm90
@GEMMW4A8Fixture
def test_gemm_w4a8(m: int, n: int, k: int) -> None:
    workload = GEMMW4A8Workload(m, n, k, 128)
    op = GEMMW4A8FwdOp()
    check(workload, op, *workload.gen_inputs(), runs=_repacked(op))


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gemm_w4a8_decode_publishes_a_grid_with_the_workspace_it_sizes() -> None:
    """A published config with more CTAs launches with partial sums and flags for each, and
    a graph captured before it still replays on the workspace it captured."""
    import gc
    import weakref

    from tileops_nvidia_h200.gemm.w4a8_decode import GEMMW4A8DecodeKernel

    # One CTA per 64-row tile by default; every SM then splits tiles across CTAs, and a
    # sixth stage pushes the units' partial sums out of shared memory.
    workload = GEMMW4A8Workload(32, 7168, 2304, 128)
    op = GEMMW4A8FwdOp()
    inputs = workload.gen_inputs()
    run = _repacked(op)
    check(workload, op, *inputs, runs=run)
    activation, weight, *scales = inputs
    repacked = op.repack(weight)
    expected = op(activation, repacked, *scales)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(activation, repacked, *scales)
    (kernel,) = [k for k in op.iter_kernels() if isinstance(k, GEMMW4A8DecodeKernel)]
    ((_, *workspace),) = kernel._generation.programs.values()
    captured_workspace = [weakref.ref(t) for t in workspace]
    del workspace
    ctas = device_facts(kernel.device_index).sm_count
    assert kernel.config["num_ctas"] < ctas
    kernel.config = {**kernel.config, "num_ctas": ctas, "num_stages": 6}
    check(workload, op, *inputs, runs=run)
    ((_, _, flags, _),) = kernel._generation.programs.values()
    assert flags.numel() == ctas * kernel.config["unit_warpgroups"]
    # More CTAs than tiles hand partial sums across CTAs; each reader clears its ready flag,
    # so a repeat or a graph replay waits for fresh partial sums.
    assert not flags.any()
    gc.collect()
    assert all(ref() is not None for ref in captured_workspace)
    captured.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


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
    check(workload, op, *workload.gen_inputs(), runs=_repacked(op))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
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
    op = GEMMW4A8FwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs(), runs=_repacked(op))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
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
    op = GEMMW4A8FwdOp(target=BUILTIN)
    if n is None:
        group_size = op.group_size
        n = (2 * device_facts(torch.device(run_device()).index).sm_count + 1) * group_size
    repeats = 20 if len(token_counts) == 1 else 3
    for m in token_counts:
        workload = GEMMW4A8MixedSignWorkload(m, n, k, 128)
        raw = workload.gen_inputs()
        check(workload, op, *raw, runs=_repacked(op))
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
        check(workload, op, *workload.gen_inputs(), runs=_repacked(op))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "n, k",
    [
        pytest.param(16, 128, marks=pytest.mark.smoke, id="n16-k128"),
        pytest.param(112, 384, marks=pytest.mark.full, id="n112-k384"),
        pytest.param(7184, 2304, marks=pytest.mark.full, id="n7184-k2304"),
    ],
)
def test_w4a8_repack_kernel_matches_the_reference(n: int, k: int) -> None:
    """The op's repack and the tensor-expression repack agree bit for bit, weight and tables."""
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=run_device())
    scale_bytes = torch.randint(0, 256, (n, k // 128), dtype=torch.uint8, device=run_device())
    group_scale = scale_bytes.view(torch.float8_e4m3fn)

    actual = GEMMW4A8FwdOp(target=BUILTIN).repack(packed, weight_group_scale=group_scale)

    assert actual.dtype == torch.uint8
    assert actual.shape == packed.shape
    assert torch.equal(actual, repack_w4a8_weight(packed))
    assert torch.equal(stored_scale_tables(actual), w4a8_scale_tables(group_scale))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_w4a8_repack_tables_match_the_reference_for_every_scale_byte() -> None:
    """Every one of the 256 scale bytes, NaNs, zeros and saturating scales included, gets the
    reference table bit for bit; the rows past N repeat the last row."""
    n, k = 272, 128
    scale_bytes = (torch.arange(n, dtype=torch.int32, device=run_device()) % 256).to(torch.uint8)
    group_scale = scale_bytes[:, None].view(torch.float8_e4m3fn)
    packed = torch.zeros((n, k // 2), dtype=torch.uint8, device=run_device())

    weight = GEMMW4A8FwdOp(target=BUILTIN).repack(packed, weight_group_scale=group_scale)
    tables = stored_scale_tables(weight)

    assert tables.shape == (1, 384, 16)
    assert torch.equal(tables, w4a8_scale_tables(group_scale))
    assert torch.equal(tables[0, n:], tables[0, n - 1 : n].expand(384 - n, 16))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_w4a8_repack_stores_tables_only_with_the_group_scales() -> None:
    """A repack without group scales stores no tables, and a copy of a weight drops them."""
    packed = torch.randint(0, 256, (256, 256), dtype=torch.uint8, device=run_device())
    group_scale = torch.ones((256, 4), device=run_device()).to(torch.float8_e4m3fn)
    op = GEMMW4A8FwdOp(target=BUILTIN)

    plain = op.repack(packed)
    with_tables = op.repack(packed, weight_group_scale=group_scale)

    assert stored_scale_tables(plain) is None
    assert stored_scale_tables(with_tables) is not None
    assert stored_scale_tables(with_tables.clone()) is None
    assert torch.equal(plain, with_tables)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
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
    op = GEMMW4A8FwdOp(target=BUILTIN)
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


@pytest.mark.sm90
@pytest.mark.smoke
def test_gemm_w4a8_refuses_a_group_other_than_128() -> None:
    """``group_size`` 64 is in the signature, and no in-tree kernel serves it."""
    workload = GEMMW4A8Workload(1, 256, 512, 64)
    op = GEMMW4A8FwdOp(group_size=64, target=BUILTIN)
    with pytest.raises(ValueError, match="group_size"):
        op(*workload.gen_inputs())
    assert not op._entries_built("gemm_w4a8")


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize("n, k", [(0, 128), (16, 0)])
def test_gemm_w4a8_repack_refuses_an_empty_axis(n: int, k: int) -> None:
    op = GEMMW4A8FwdOp(target=BUILTIN)
    with pytest.raises(ValueError, match="positive N and K"):
        op.repack(torch.empty(n, k // 2, dtype=torch.uint8, device=run_device()))
    assert not op._entries_built("w4a8_repack")


@pytest.mark.in_tree_kernels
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
    op = GEMMFwdOp(trans_a=True, trans_b=False, target=BUILTIN)
    actual = op(a, b)
    torch.testing.assert_close(actual, a.T @ b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "m,n,k,ta,tb,short",
    [
        pytest.param(64, 64, 1, False, False, "k", marks=pytest.mark.smoke),
        pytest.param(64, 64, 1, False, True, "k", marks=pytest.mark.full),
        pytest.param(64, 64, 1, True, True, "k", marks=pytest.mark.full),
        pytest.param(1, 64, 1, True, False, "m", marks=pytest.mark.full),
        pytest.param(64, 1, 1, True, False, "n", marks=pytest.mark.full),
        pytest.param(64, 64, 1, True, False, None, marks=pytest.mark.full),
        pytest.param(1, 64, 2, True, False, None, marks=pytest.mark.full),
        pytest.param(64, 1, 2, True, False, None, marks=pytest.mark.full),
        pytest.param(64, 64, 0, True, False, None, marks=pytest.mark.full),
    ],
)
def test_gemm_narrow_eligibility(m, n, k, ta, tb, short) -> None:
    """A refusal names the operand row too short to load; ``None`` is admitted. The rule
    reads only the element size, which float16 and bfloat16 share."""
    call = GEMMCall(
        arch=89, sm_count=128, m=m, n=n, k=k, dtype=torch.float16, trans_a=ta, trans_b=tb
    )
    reason = GEMMCpAsyncKernel.refusal(call)
    if short is None:
        assert reason is None
    else:
        assert f"{short} must span at least one" in reason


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


@pytest.mark.in_tree_kernels
@pytest.mark.sm89
@pytest.mark.parametrize(
    "reduce_threads, block_n, dtype",
    [
        pytest.param(64, 16, torch.float16, marks=pytest.mark.smoke),
        pytest.param(64, 16, torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(128, 8, torch.float16, marks=pytest.mark.full),
        pytest.param(256, 4, torch.float16, marks=pytest.mark.full),
    ],
)
def test_gemv_largest_tuning_ring(reduce_threads: int, block_n: int, dtype: torch.dtype) -> None:
    """The largest admitted staged ring compiles and preserves GEMV outputs."""
    workload = GEMMWorkload(1, 256, 16384, dtype, trans_b=True)
    inputs = workload.gen_inputs()
    op = GEMMFwdOp(trans_b=True)
    op(*inputs)
    entries = tuple(op._entries_built("gemm").values())
    assert len(entries) == 1 and isinstance(entries[0], GemvKernel)
    kernel = entries[0]
    budget = torch.cuda.get_device_properties(kernel.device_index).shared_memory_per_block_optin
    # A reduce thread stages one 16-byte vector per stage.
    assert all(
        cfg["block_n"] * cfg["reduce_threads"] * 16 * cfg["num_stages"] <= budget
        for cfg in kernel.autotune_configs
    )
    config = {"block_n": block_n, "reduce_threads": reduce_threads, "num_stages": 6}
    assert config in kernel.autotune_configs
    kernel.init_config(config)
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "m, n, k",
    [
        pytest.param(1, 8192, 128, marks=pytest.mark.smoke, id="row-of-128"),
        pytest.param(1, 1001, 72, marks=pytest.mark.full, id="row-of-nine-vectors"),
        pytest.param(1, 1001, 8, marks=pytest.mark.full, id="row-of-one-vector"),
        pytest.param(1001, 1, 512, marks=pytest.mark.full, id="column-of-512"),
    ],
)
def test_gemv_short_rows_keep_the_full_ring_bits(m: int, n: int, k: int) -> None:
    """Rows of whole vectors that fewer lanes than the full ring cover in one pass run on those
    lanes, several rows a block with a last block past the rows, and give the full ring's
    float32 sums."""
    f32 = torch.float32
    workload = GEMMWorkload(m, n, k, torch.bfloat16, trans_b=m == 1, out_dtype=f32)
    inputs = workload.gen_inputs()
    op = GEMMFwdOp(trans_b=m == 1, out_dtype=f32)
    check(workload, op, *inputs)
    (kernel,) = op._entries_built("gemm").values()
    assert isinstance(kernel, GemvKernel) and kernel.staged
    assert kernel.config["reduce_threads"] < _ring_config(k)["reduce_threads"]
    short = op(*inputs)
    kernel.init_config(_ring_config(k))
    torch.testing.assert_close(op(*inputs), short, rtol=0, atol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.parametrize(
    "lhs_row, operand, dtype",
    [
        pytest.param(True, 0, torch.float16, marks=pytest.mark.smoke),
        pytest.param(True, 0, torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(True, 1, torch.float16, marks=pytest.mark.full),
        pytest.param(False, 0, torch.float16, marks=pytest.mark.full),
        pytest.param(False, 1, torch.float16, marks=pytest.mark.full),
    ],
)
def test_gemv_offset_storage(lhs_row: bool, operand: int, dtype: torch.dtype, arch: int) -> None:
    """Contiguous inputs with an element offset retain the public GEMV contract."""
    m, n = (1, 3001) if lhs_row else (3001, 1)
    workload = GEMMWorkload(m, n, 1024, dtype, trans_b=lhs_row)
    inputs = workload.gen_inputs()
    source = inputs[operand]
    backing = torch.empty(source.numel() + 2, dtype=dtype, device=source.device)
    backing.fill_(17)
    shifted = backing[1:-1].view_as(source)
    shifted.copy_(source)
    assert shifted.is_contiguous() and shifted.storage_offset() == 1
    actual_inputs = tuple(shifted if i == operand else value for i, value in enumerate(inputs))
    before = backing.clone()
    op = GEMMFwdOp(trans_b=lhs_row)
    output = op(*actual_inputs)
    entries = tuple(op._entries_built("gemm").values())
    assert entries and all(isinstance(entry, GemvKernel) for entry in entries)
    compare_outputs(
        output, workload.ref_program(*actual_inputs), workload.verification(*actual_inputs)
    )
    torch.testing.assert_close(backing, before, rtol=0, atol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("m", "n", "k", "trans_b", "bias", "out_dtype", "dtype"),
    [
        pytest.param(
            1,
            257,
            4100,
            True,
            False,
            None,
            torch.bfloat16,
            marks=[pytest.mark.smoke, pytest.mark.sm90],
            id="bf16",
        ),
        pytest.param(
            1,
            257,
            4100,
            True,
            False,
            None,
            torch.float16,
            marks=[pytest.mark.smoke, pytest.mark.sm90],
            id="fp16",
        ),
        pytest.param(
            1,
            257,
            10240,
            True,
            False,
            None,
            torch.bfloat16,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="256-lane-rows",
        ),
        pytest.param(
            1,
            257,
            17408,
            True,
            False,
            torch.float32,
            torch.bfloat16,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="bursts-float32-out",
        ),
        pytest.param(
            1,
            257,
            5120,
            True,
            True,
            None,
            torch.bfloat16,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="column-bias",
        ),
        pytest.param(
            257,
            1,
            5120,
            False,
            True,
            None,
            torch.bfloat16,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="rhs-col-scalar-bias",
        ),
        pytest.param(
            1,
            257,
            24576,
            True,
            False,
            None,
            torch.bfloat16,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="three-unrolled-bursts",
        ),
        pytest.param(
            1,
            257,
            24577,
            True,
            False,
            None,
            torch.bfloat16,
            marks=pytest.mark.full,
            id="three-rolled-bursts",
        ),
    ],
)
def test_gemv_register_body(
    m: int,
    n: int,
    k: int,
    trans_b: bool,
    bias: bool,
    out_dtype: torch.dtype | None,
    dtype: torch.dtype,
) -> None:
    """One-row calls dispatch reads into registers: a K tail, a K off the vector width,
    rows reduced over 256 lanes, a second burst with a float32 output, a column bias, the
    one-column band with its scalar bias, and three bursts of aligned rows, unrolled, and of
    odd rows, in a loop."""
    workload = GEMMWorkload(m, n, k, dtype, trans_b=trans_b, bias=bias, out_dtype=out_dtype)
    op = GEMMFwdOp(trans_b=trans_b, out_dtype=out_dtype)
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op._entries_built("gemm").values()
    assert isinstance(kernel, GemvKernel) and not kernel.staged


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("per_sm", "extra", "k", "rows"),
    [
        pytest.param(0, 7, 49156, None, marks=pytest.mark.smoke, id="ring-8-byte-copies"),
        pytest.param(8, 0, 12289, 2, marks=pytest.mark.full, id="two-odd-rows-a-warp-rolled"),
    ],
)
def test_gemv_dispatched_body(per_sm: int, extra: int, k: int, rows: int | None) -> None:
    """The staged ring on rows it copies 8 bytes at a time, and odd rows two a warp in a loop."""
    n = per_sm * device_facts(torch.device(run_device()).index).sm_count + extra
    workload = GEMMWorkload(1, n, k, torch.bfloat16, trans_b=True)
    op = GEMMFwdOp()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op._entries_built("gemm").values()
    assert isinstance(kernel, GemvKernel) and kernel.staged is (rows is None)
    assert kernel.config.get("rows") == rows


@pytest.mark.smoke
def test_gemv_register_dispatch() -> None:
    """Which one-row calls an SM90 device of 132 SMs reads into registers, and how many rows a
    warp then holds (``None``: the staged ring)."""
    sm_count = 132
    # (rows an SM, extra rows, k, dtype, rows a warp)
    cases = [
        (0, 7, 4096, "bfloat16", None),  # row-of-4096
        (15, 0, 24576, "float16", 1),  # fp16-in-the-window
        (0, 7, 4097, "bfloat16", 1),  # row-of-4097
        (15, 0, 10240, "bfloat16", 1),  # mid-rows-at-15-an-sm
        (12, 0, 24576, "bfloat16", 1),  # long-rows-at-12-an-sm
        (12, 1, 24576, "bfloat16", None),  # long-rows-past-12-an-sm
        (18, 0, 24576, "bfloat16", None),  # long-rows-at-18-an-sm
        (18, 1, 24576, "bfloat16", 1),  # long-rows-past-18-an-sm
        (15, 0, 12800, "bfloat16", None),  # window-at-a-stage-multiple
        (15, 0, 12928, "bfloat16", 1),  # window-off-the-stage-width
        (15, 0, 12288, "bfloat16", 1),  # window-not-at-12288
        (15, 0, 24580, "bfloat16", 1),  # unaligned-in-the-window
        (0, 7, 49152, "bfloat16", 1),  # row-of-49152
        (0, 7, 49160, "bfloat16", None),  # aligned-row-past-49152
        (0, 7, 49156, "bfloat16", None),  # 8-byte-row-past-49152
        (0, 7, 49154, "bfloat16", 1),  # 4-byte-row-past-49152
        (2, 0, 6143, "bfloat16", 1),  # odd-rows-at-2-an-sm
        (2, 1, 6143, "bfloat16", None),  # odd-rows-past-2-an-sm
        (12, -1, 6143, "bfloat16", None),  # odd-rows-under-12-an-sm
        (12, 0, 6143, "bfloat16", 2),  # odd-rows-at-12-an-sm
        (8, -1, 12289, "bfloat16", 1),  # odd-long-rows-under-8-an-sm
        (8, 0, 12289, "bfloat16", 2),  # odd-long-rows-at-8-an-sm
    ]
    for per_sm, extra, k, dtype, rows in cases:
        n = per_sm * sm_count + extra
        registers = gemv_registers(n, k, sm_count, dtype)
        got = gemv_config(n, k, sm_count, registers, dtype)["rows"] if registers else None
        assert got == rows, (n, k, dtype)


@pytest.mark.smoke
def test_gemv_rows_of_64_lanes_take_one_warp_where_its_blocks_leave_fewer_slots_idle() -> None:
    """Which one-row calls an SM90 device of 132 SMs reads into registers a warp a row rather
    than split over the two warps of their 64 reducing lanes: bfloat16 rows within two waves
    of one-warp blocks, where their last wave leaves fewer row slots idle, whose bursts
    unroll. Rows of more reducing lanes keep their split."""
    sm_count = 132
    # (rows an SM, extra rows, k, dtype, warps a row)
    cases = [
        (12, 0, 12288, "bfloat16", 2),  # one-wave-of-split-rows
        (12, 1, 12288, "bfloat16", 1),  # past-one-wave-of-split-rows
        (20, 1, 12288, "bfloat16", 2),  # past-one-wave-of-one-warp-rows
        (36, 1, 17408, "bfloat16", 1),  # past-three-waves-of-split-rows
        (72, 1, 17408, "bfloat16", 2),  # past-two-waves-of-one-warp-rows
        (36, 1, 28672, "bfloat16", 2),  # rolled-one-warp-row
        (36, 1, 17412, "bfloat16", 2),  # unaligned-one-warp-row
        (36, 1, 17408, "float16", 2),  # float16-row
        (36, 1, 8192, "bfloat16", 8),  # row-of-256-lanes
    ]
    for per_sm, extra, k, dtype, warps in cases:
        n = per_sm * sm_count + extra
        assert gemv_registers(n, k, sm_count, dtype), (n, k, dtype)
        assert gemv_config(n, k, sm_count, True, dtype)["warps"] == warps, (n, k, dtype)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("arch", "k", "staged"),
    [
        pytest.param(89, 5120, True, marks=pytest.mark.smoke, id="sm89-keeps-the-ring"),
        pytest.param(90, 5120, False, marks=pytest.mark.full, id="sm90-reads-registers"),
        pytest.param(89, 12289, False, marks=pytest.mark.full, id="sm89-odd-two-row-k"),
    ],
)
def test_gemv_register_body_serves_sm90_only(arch: int, k: int, staged: bool) -> None:
    """The register body is calibrated on SM90: a one-row call an SM90 build target reads
    into registers stays on the staged ring for an SM89 build target, unless its rows are
    odd and the ring's two-row blocks cannot copy them."""
    kernel = object.__new__(GemvKernel)
    kernel.band, kernel.out_len, kernel.k, kernel.dtype = "lhs_row", 4096, k, torch.bfloat16
    kernel.build_target = SimpleNamespace(arch=arch, sm_count=128)
    assert kernel.staged is staged


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("k", "config"),
    [
        pytest.param(
            4100,
            {"reduce_threads": 128, "warps": 8, "rows": 1, "depth": 32, "split": 4},
            marks=pytest.mark.smoke,
            id="two-rows-of-four-warps",
        ),
        pytest.param(
            24576,
            {"reduce_threads": 64, "warps": 4, "rows": 1, "depth": 32, "split": 2},
            marks=pytest.mark.full,
            id="two-rows-of-two-warps",
        ),
    ],
)
def test_gemv_tuned_register_body_splits_two_rows_a_block(
    monkeypatch: pytest.MonkeyPatch, k: int, config: dict
) -> None:
    """Tuning a one-row call the SM90 register body serves may publish a block that holds
    two split rows, whose warps find their row and their slots by their place in the block."""

    def pick(self, _builder, candidates, seed_config, **_kwargs):
        assert config in candidates
        return SimpleNamespace(config=config)

    monkeypatch.setattr(GemvKernel, "tune_jit_kernel", pick)
    workload = GEMMWorkload(1, 257, k, torch.bfloat16, trans_b=True)
    op = GEMMFwdOp()
    op.request_tune()
    op(*workload.gen_inputs())
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op._entries_built("gemm").values()
    assert isinstance(kernel, GemvKernel) and not kernel.staged and kernel.config == config


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("per_sm", "extra", "k", "bodies"),
    [
        pytest.param(
            2, 1, 8191, ((8, 1), None), marks=pytest.mark.smoke, id="split-row-of-eight-warps"
        ),
        pytest.param(12, -1, 8191, ((1, 1), None), marks=pytest.mark.full, id="two-rows-a-warp"),
        pytest.param(
            12, 1, 24576, ((2, 1), None), marks=pytest.mark.full, id="split-row-of-two-warps"
        ),
        pytest.param(12, 1, 12288, ((2, 1), (1, 20)), marks=pytest.mark.full, id="one-warp-row"),
    ],
)
def test_gemv_register_body_keeps_the_ring_bits(
    per_sm: int, extra: int, k: int, bodies: tuple
) -> None:
    """On SM90 the register body gives each row the staged ring's bits: the same bf16 rows,
    read into registers at ``per_sm`` rows an SM and through the ring with ``extra`` rows more (one
    fewer at -1), agree exactly on the rows both calls hold, for a row split over eight
    warps, two rows a warp and a row split over two warps; a row read a warp a row agrees
    with the row split over two warps. *bodies* gives each call's warps and the blocks an SM
    its build asks for (``__launch_bounds__``), or ``None`` for the ring. The output is
    float32, so a sum taken in another order shows."""
    n = per_sm * device_facts(torch.device(run_device()).index).sm_count
    rows = (n, n + extra)
    a, b = GEMMWorkload(1, max(rows), k, torch.bfloat16, trans_b=True).gen_inputs()
    outputs = []
    for count, body in zip(rows, bodies, strict=True):
        op = GEMMFwdOp(out_dtype=torch.float32)
        outputs.append(op(a, b[:count]))
        (kernel,) = op._entries_built("gemm").values()
        assert isinstance(kernel, GemvKernel) and kernel.staged is (body is None)
        assert kernel.config.get("warps") == (body and body[0])
        if body is not None:
            sources = [p.get_kernel_source() for p in kernel._generation.programs.values()]
            bounds = re.findall(r"__launch_bounds__\((\d+), (\d+)\)", "".join(sources))
            assert bounds == [(str(32 * body[0]), str(body[1]))]
    shared = min(rows)
    assert torch.equal(outputs[0][:, :shared], outputs[1][:, :shared])
