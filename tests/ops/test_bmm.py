import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_replay
from tests.tuning_stubs import (
    FAIL_ON_SKIPPED_CANDIDATE,
)
from tests.workload_test_base import FixtureBase, check, misaligned
from tileops.gemm import BMMFP8FwdOp, BMMFwdOp, BMMW8A16FwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.gemm import (
    BMMBatchStridedWorkload,
    BMMFP8Workload,
    BMMW8A16BasisWorkload,
    BMMW8A16BatchStridedWorkload,
    BMMW8A16Workload,
    BMMWorkload,
)
from tileops.validation.workloads.numerics import compare_outputs

# Covering the [B,K,N] path is the point of these tests, so the perf hint
# BMMFP8FwdOp emits for it is expected output, not a signal.
pytestmark = pytest.mark.filterwarnings("ignore:BMMFP8FwdOp")


class BMMFixture(FixtureBase):
    PARAMS = [
        (
            "batch, m, n, k, dtype",
            [
                pytest.param(
                    4,
                    128,
                    128,
                    128,
                    torch.float16,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="gemm")],
                    id="smoke-fp16-b4-128",
                ),
                pytest.param(
                    4,
                    128,
                    128,
                    128,
                    torch.bfloat16,
                    marks=pytest.mark.smoke,
                    id="smoke-bf16-b4-128",
                ),
                pytest.param(
                    8,
                    512,
                    512,
                    512,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-fp16-b8-512",
                ),
                pytest.param(
                    32,
                    256,
                    256,
                    1024,
                    torch.bfloat16,
                    marks=pytest.mark.full,
                    id="full-bf16-b32-moe",
                ),
                pytest.param(
                    4,
                    200,
                    300,
                    128,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-fp16-b4-mn-nonaligned",
                ),
            ],
        ),
    ]


@BMMFixture
def test_bmm(batch: int, m: int, n: int, k: int, dtype: torch.dtype) -> None:
    workload = BMMWorkload(batch, m, n, k, dtype)
    check(workload, BMMFwdOp(), *workload.gen_inputs())


@pytest.mark.parametrize(
    "fp8",
    [
        # Enough tiles that the calibrated board would take the persistent template.
        pytest.param(False, marks=pytest.mark.smoke, id="bf16"),
        # The default layout passes b as an empty transposed view.
        pytest.param(True, marks=pytest.mark.smoke, id="fp8-kn"),
    ],
)
def test_bmm_empty_contraction_is_zero(fp8: bool) -> None:
    """A product over K = 0 sums nothing: every element is zero."""
    if fp8:
        workload = BMMFP8Workload(4, 1024, 1024, 0, torch.float8_e4m3fn)
        op = BMMFP8FwdOp(out_dtype=torch.bfloat16)
    else:
        workload = BMMWorkload(4, 1024, 1024, 0, torch.bfloat16)
        op = BMMFwdOp()
    inputs = workload.gen_inputs()
    # Not check(): the FP8 verification's zeroed-operand control cannot fail at K = 0.
    # assert_close also compares dtype, shape and device.
    torch.testing.assert_close(op(*inputs), workload.ref_program(*inputs), rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch, m, n, k, dtype",
    [
        # K past the ping-pong band keeps these on the persistent 128x256 tile.
        pytest.param(16, 512, 512, 1280, torch.bfloat16, marks=pytest.mark.smoke, id="one-wave"),
        pytest.param(
            16, 512, 512, 1280, torch.float16, marks=pytest.mark.smoke, id="one-wave-fp16"
        ),
        pytest.param(
            64, 384, 512, 256, torch.bfloat16, marks=pytest.mark.full, id="column-differs-by-wave"
        ),
        pytest.param(32, 512, 512, 1280, torch.bfloat16, marks=pytest.mark.full, id="two-waves"),
        # CTAs run unequal tile counts: the last held tile stores after the wave loop.
        pytest.param(36, 512, 512, 256, torch.bfloat16, marks=pytest.mark.full, id="uneven-waves"),
        # K shorter than the ring: each tile stores as it finishes.
        pytest.param(
            32, 128, 2048, 128, torch.bfloat16, marks=pytest.mark.full, id="short-k-two-waves"
        ),
        # Neither output extent is a whole number of tiles.
        pytest.param(
            3, 1000, 1000, 1024, torch.bfloat16, marks=pytest.mark.full, id="ragged-tiles"
        ),
    ],
)
def test_bmm_wave_filling_shapes_match_the_reference(
    batch: int, m: int, n: int, k: int, dtype: torch.dtype
) -> None:
    """Shapes whose whole tiles fill a persistent wave on the calibrated board. Where a CTA's column
    differs by wave, a tile stored in the next wave wrote all but its first 64 columns at the next
    tile's."""
    workload = BMMWorkload(batch, m, n, k, dtype)
    op = BMMFwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "batch, m, n, k",
    [
        pytest.param(4, 128, 128, 128, marks=pytest.mark.smoke, id="general"),
        pytest.param(32, 512, 512, 1280, marks=pytest.mark.full, id="persistent-two-waves"),
    ],
)
def test_bmm_takes_operands_of_any_strides(batch: int, m: int, n: int, k: int):
    """``a`` and ``out`` whose rows lie four elements past their width, 8 bytes, which the
    general kernel reads and writes where they lie and the persistent one, whose TMA row
    pitch and asynchronous stores take whole 16-byte steps, through contiguous copies; ``a``
    of every other element, which the op copies; and ``out`` transposed in its last two axes.
    Each gives the contiguous call's product."""
    workload = BMMWorkload(batch, m, n, k, torch.bfloat16)
    a, b = workload.gen_inputs()
    op = BMMFwdOp()
    expected = op(a, b)
    a_rows = torch.zeros(batch, m, k + 4, dtype=a.dtype, device=a.device)
    a_rows[..., :k] = a
    out_rows = torch.full((batch, m, n + 4), float("nan"), dtype=a.dtype, device=a.device)
    out = out_rows[..., :n]
    assert op(a_rows[..., :k], b, out=out) is out
    assert torch.equal(out, expected)
    assert out_rows[..., n:].isnan().all()
    a_wide = torch.zeros(batch, m, 2 * k, dtype=a.dtype, device=a.device)
    a_wide[..., ::2] = a
    out = torch.full((batch, n, m), float("nan"), dtype=a.dtype, device=a.device).mT
    assert op(a_wide[..., ::2], b, out=out) is out
    assert torch.equal(out, expected)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="BMMFwdOp")
@pytest.mark.parametrize(
    "batch, m, n, k",
    [
        pytest.param(1, 64, 1024, 128, marks=pytest.mark.smoke, id="whole-tiles"),
        pytest.param(1, 64, 1032, 128, marks=pytest.mark.full, id="partial-n-tile"),
        pytest.param(1, 1, 1024, 64, marks=pytest.mark.full, id="one-row"),
    ],
)
def test_bmm_graph_replay(batch: int, m: int, n: int, k: int) -> None:
    """A one-batch product on ``BMMKernel``: its 64x64x64 tiles over two K steps, a last N
    tile of 8 columns, and, on SM90, its 16-row tile over one row and one K step."""
    check_replay(BMMWorkload(batch, m, n, k, torch.bfloat16), BMMFwdOp())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="BMMFwdOp")
@pytest.mark.parametrize(
    "batch, m, n, k",
    [
        pytest.param(4, 128, 128, 128, marks=pytest.mark.smoke, id="two-panels"),
        pytest.param(8, 1, 1024, 4096, marks=pytest.mark.full, id="one-row"),
        pytest.param(16, 512, 512, 1280, marks=pytest.mark.full, id="persistent"),
    ],
)
def test_bmm_graph_replay_into_batch_strided_views(batch: int, m: int, n: int, k: int) -> None:
    """A replay reading ``a`` and writing ``out`` as batch-strided views, the views
    DeepSeek-V4-Flash's grouped output projection passes on calls of more than 64 tokens:
    ``a`` the group-major view of the attention output, ``out`` that of the token-major buffer
    ``wo_b`` reads. The cases reach ``BMMKernel``'s two-panel program, its 16-row tile over one
    row on SM90, and ``BMMPersistentKernel``."""
    workload = BMMBatchStridedWorkload(batch, m, n, k, torch.bfloat16)
    op = BMMFwdOp()
    a, b = workload.gen_inputs()
    out = torch.empty(m, batch, n, dtype=a.dtype, device=a.device).transpose(0, 1)
    graph = CapturedGraph((lambda *inputs: op(*inputs, out=out), (a, b)))
    assert graph.outputs[0] is out
    fresh = workload.gen_inputs()
    graph.renew(fresh)
    graph.replay()
    compare_outputs(out, workload.ref_program(*fresh), workload.verification(*fresh))


class BMMFP8Fixture(FixtureBase):
    PARAMS = [
        (
            "batch, m, n, k, dtype, out_dtype",
            [
                pytest.param(
                    4,
                    128,
                    128,
                    128,
                    torch.float8_e4m3fn,
                    torch.bfloat16,
                    marks=pytest.mark.smoke,
                    id="smoke-fp8-b4-per-tensor",
                ),
                pytest.param(
                    8,
                    128,
                    256,
                    128,
                    torch.float8_e4m3fn,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="full-fp8-b8-per-tensor",
                ),
                pytest.param(
                    16,
                    128,
                    128,
                    2048,
                    torch.float8_e4m3fn,
                    torch.bfloat16,
                    marks=pytest.mark.full,
                    id="full-fp8-b16-mha-pv-per-tensor",
                ),
            ],
        ),
    ]


@BMMFP8Fixture
def test_bmm_fp8(
    batch: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> None:
    workload = BMMFP8Workload(batch, m, n, k, dtype, out_dtype=out_dtype)
    op = BMMFP8FwdOp(out_dtype=out_dtype, trans_b=False)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)


@pytest.mark.smoke
def test_bmm_fp8_rejects_e5m2() -> None:
    """BMMFP8FwdOp advertises fp8_e4m3fn only; e5m2 inputs must be rejected."""
    workload = BMMFP8Workload(4, 128, 128, 128, torch.float8_e5m2)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    with pytest.raises(ValueError, match=r"outside \['float8_e4m3fn'\]"):
        op(*workload.gen_inputs())


@pytest.mark.smoke
def test_bmm_fp8_nk_view_when_k_eq_n() -> None:
    batch, m, n, k = 4, 128, 128, 128
    workload = BMMFP8Workload(batch, m, n, k, torch.float8_e4m3fn)
    a, b_kn, a_scale, b_scale = workload.gen_inputs()
    b_nk_view = b_kn.transpose(-2, -1)
    assert b_nk_view.shape == (batch, n, k)
    assert b_nk_view.stride(-2) == 1
    op_kn = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    op_nk = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=True)
    out_kn = op_kn(a, b_kn, a_scale, b_scale).clone()
    out_nk = op_nk(a, b_nk_view, a_scale, b_scale)
    torch.testing.assert_close(out_kn, out_nk, atol=0.0, rtol=0.0)


@pytest.mark.smoke
def test_bmm_fp8_contiguous_nk_square_when_k_eq_n() -> None:
    batch, m, n, k = 4, 128, 128, 128
    workload = BMMFP8Workload(batch, m, n, k, torch.float8_e4m3fn)
    a, b_kn, a_scale, b_scale = workload.gen_inputs()
    b_nk = b_kn.transpose(-2, -1).contiguous()
    assert b_nk.is_contiguous()
    assert b_nk.shape == (batch, n, k)
    assert b_nk.stride(-2) == k
    op_nk = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=True)
    out_nk = op_nk(a, b_nk, a_scale, b_scale).clone()
    op_kn = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    out_kn = op_kn(a, b_kn, a_scale, b_scale)
    torch.testing.assert_close(out_nk, out_kn, atol=0.0, rtol=0.0)


@pytest.mark.smoke
def test_bmm_fp8_kn_transpose_handles_tile_tail() -> None:
    """A contiguous [B, N, K] b gives the [B, K, N] result, on extents that leave a tail
    under every staging tile."""
    batch, m, n, k = 3, 128, 80, 160
    workload = BMMFP8Workload(batch, m, n, k, torch.float8_e4m3fn)
    a, b_kn, a_scale, b_scale = workload.gen_inputs()
    b_nk = b_kn.transpose(-2, -1).contiguous()

    op_kn = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    op_nk = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=True)
    out_kn = op_kn(a, b_kn, a_scale, b_scale).clone()
    out_nk = op_nk(a, b_nk, a_scale, b_scale)
    torch.testing.assert_close(out_kn, out_nk, atol=0.0, rtol=0.0)


@pytest.mark.smoke
def test_bmm_fp8_no_transpose_when_b_already_k_innermost() -> None:
    """What decides the copy is ``b``'s strides, not ``trans_b``."""
    batch, m, n, k = 4, 128, 256, 128
    workload = BMMFP8Workload(batch, m, n, k, torch.float8_e4m3fn)
    a, b_kn, a_scale, b_scale = workload.gen_inputs()
    # [B, K, N] by shape, K-innermost in memory.
    b_kn_view = b_kn.transpose(-2, -1).contiguous().transpose(-2, -1)
    assert b_kn_view.stride(-2) == 1

    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    out_view = op(a, b_kn_view, a_scale, b_scale).clone()

    out_kn = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)(a, b_kn, a_scale, b_scale)
    torch.testing.assert_close(out_view, out_kn, atol=0.0, rtol=0.0)


@pytest.mark.smoke
def test_bmm_fp8_one_32_wide_k_step() -> None:
    batch, m, n, k = 8, 64, 64, 32
    workload = BMMFP8Workload(batch, m, n, k, torch.float8_e4m3fn)
    a, b_kn, a_scale, b_scale = workload.gen_inputs()
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)

    check(workload, op, a, b_kn, a_scale, b_scale)


@FAIL_ON_SKIPPED_CANDIDATE
@pytest.mark.parametrize(
    "tune",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
)
def test_bmm_fp8_under_tuning(tune: bool, uncached_tuning) -> None:
    workload = BMMFP8Workload(2, 128, 144, 96, torch.float8_e4m3fn)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("shifted", [0, 1], ids=["a", "b"])
def test_bmm_offset_operand_runs_as_an_aligned_one(shifted: int) -> None:
    """An operand whose storage starts off a 16-byte boundary gives the aligned result."""
    inputs = [
        torch.randn(4, 256, 512, device=run_device()).bfloat16(),
        torch.randn(4, 512, 384, device=run_device()).bfloat16(),
    ]
    op = BMMFwdOp()
    expected = op(*inputs)
    inputs[shifted] = misaligned(inputs[shifted])
    torch.testing.assert_close(op(*inputs), expected, rtol=0, atol=0)


class BMMW8A16Fixture(FixtureBase):
    PARAMS = [
        (
            "batch, m, n, k",
            [
                pytest.param(
                    8,
                    1,
                    1024,
                    4096,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="gemm")],
                    id="ds-v4-flash-wo-a-decode",
                ),
                pytest.param(2, 3, 136, 384, marks=pytest.mark.full, id="more-k-parts-than-steps"),
                pytest.param(2, 64, 192, 512, marks=pytest.mark.full, id="widest-split-k-tile"),
                pytest.param(3, 17, 200, 384, marks=pytest.mark.full, id="ragged-rows-and-n"),
                pytest.param(2, 130, 520, 640, marks=pytest.mark.full, id="few-64-row-units"),
                pytest.param(2, 260, 4232, 256, marks=pytest.mark.full, id="two-weight-warpgroups"),
                pytest.param(1, 300, 72, 256, marks=pytest.mark.full, id="n-in-one-block"),
                pytest.param(7, 2, 2432, 1408, marks=pytest.mark.full, id="split-k-units-per-cta"),
                pytest.param(
                    8, 40, 1024, 4096, marks=pytest.mark.full, id="wrapping-ring-ksplit-4"
                ),
                pytest.param(
                    8, 64, 1024, 4096, marks=pytest.mark.full, id="wrapping-ring-ksplit-2"
                ),
                pytest.param(
                    1,
                    2**21 + 128,
                    1024,
                    128,
                    marks=pytest.mark.nightly,
                    id="output-past-2-31-elements",
                ),
            ],
        ),
    ]


@BMMW8A16Fixture
def test_bmm_w8a16(batch: int, m: int, n: int, k: int) -> None:
    workload = BMMW8A16Workload(batch, m, n, k)
    check(workload, BMMW8A16FwdOp(), *workload.gen_inputs())


@pytest.mark.parametrize(
    "batch, m, n, k",
    [
        pytest.param(8, 1, 1024, 4096, marks=pytest.mark.smoke, id="ds-v4-flash-wo-a-decode"),
        pytest.param(2, 64, 192, 512, marks=pytest.mark.full, id="split-k-tile"),
        pytest.param(2, 200, 520, 1024, marks=pytest.mark.full, id="64-row-tiles"),
        pytest.param(2, 260, 4232, 256, marks=pytest.mark.full, id="two-weight-warpgroups"),
        pytest.param(1, 512, 128, 16512, marks=pytest.mark.full, id="k-past-128-scale-steps"),
    ],
)
def test_bmm_w8a16_dequantizes_each_weight_exactly(batch: int, m: int, n: int, k: int) -> None:
    """Basis-vector rows select single weights, so each output is one weight as the reference
    dequantizes it, the code times its block's scale rounded to bfloat16, bit for bit: every
    e4m3 code, every 16-byte chunk of a K step, scales that are not powers of two."""
    workload = BMMW8A16BasisWorkload(batch, m, n, k)
    check(workload, BMMW8A16FwdOp(), *workload.gen_inputs())


@pytest.mark.parametrize(
    "batch, m, n, k",
    [
        pytest.param(8, 1, 1024, 4096, marks=pytest.mark.smoke, id="ds-v4-flash-wo-a-decode"),
        pytest.param(2, 260, 4232, 256, marks=pytest.mark.full, id="two-weight-warpgroups"),
    ],
)
def test_bmm_w8a16_reads_and_writes_batch_strided_views(batch: int, m: int, n: int, k: int) -> None:
    """DeepSeek-V4-Flash's grouped output projection: ``activation`` and ``out`` are the
    batch-major views of ``[M, B, K]`` and ``[M, B, N]`` tensors, read and written where they
    lie, the product equal bit for bit to the contiguous call's."""
    workload = BMMW8A16BatchStridedWorkload(batch, m, n, k)
    op = BMMW8A16FwdOp()
    check(workload, op, *workload.gen_inputs())
    a, weight, scale = workload.gen_inputs()
    rows = torch.full((m, batch, n), float("nan"), dtype=a.dtype, device=a.device)
    out = rows.transpose(0, 1)
    assert op(a, weight, scale, out=out) is out
    assert torch.equal(out, op(a.contiguous(), weight, scale))


@pytest.mark.smoke
def test_bmm_w8a16_takes_operands_of_any_strides() -> None:
    """Operands at the decode shape: ``activation`` whose rows lie four elements past their
    width, 8 bytes, which TMA cannot address, and ``out`` likewise; ``out`` whose rows lie eight
    elements past their width, which the kernel writes in place; ``activation`` of every other
    element; ``out`` transposed in its last two axes. Each gives the contiguous call's product,
    and every padding element stays untouched."""
    batch, m, n, k = 8, 1, 1024, 4096
    workload = BMMW8A16Workload(batch, m, n, k)
    a, weight, scale = workload.gen_inputs()
    op = BMMW8A16FwdOp()
    expected = op(a, weight, scale)
    a_rows = torch.zeros(batch, m, k + 4, dtype=a.dtype, device=a.device)
    a_rows[..., :k] = a
    for pad in (4, 8):
        out_rows = torch.full((batch, m, n + pad), float("nan"), dtype=a.dtype, device=a.device)
        out = out_rows[..., :n]
        assert op(a_rows[..., :k], weight, scale, out=out) is out
        assert torch.equal(out, expected)
        assert out_rows[..., n:].isnan().all()
    a_wide = torch.zeros(batch, m, 2 * k, dtype=a.dtype, device=a.device)
    a_wide[..., ::2] = a
    out = torch.full((batch, n, m), float("nan"), dtype=a.dtype, device=a.device).mT
    assert op(a_wide[..., ::2], weight, scale, out=out) is out
    assert torch.equal(out, expected)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="BMMW8A16FwdOp")
@pytest.mark.parametrize(
    "batch, m, n, k",
    [
        pytest.param(8, 1, 1024, 4096, marks=pytest.mark.smoke, id="ds-v4-flash-wo-a-decode"),
        pytest.param(2, 260, 4232, 256, marks=pytest.mark.full, id="two-weight-warpgroups"),
    ],
)
def test_bmm_w8a16_graph_replay_into_batch_strided_views(
    batch: int, m: int, n: int, k: int
) -> None:
    """A replay reading ``activation`` and writing ``out`` as batch-strided views, as
    DeepSeek-V4-Flash's decode step calls ``wo_a``, on new activations, weights and scales.
    Every draw repeats, so the replay changes each input itself."""
    workload = BMMW8A16BatchStridedWorkload(batch, m, n, k)
    op = BMMW8A16FwdOp()
    a, weight, scale = workload.gen_inputs()
    out = torch.empty(m, batch, n, dtype=a.dtype, device=a.device).transpose(0, 1)
    graph = CapturedGraph((lambda *inputs: op(*inputs, out=out), (a, weight, scale)))
    assert graph.outputs[0] is out
    # The expected product is -4 times the captured one; no subset of stale inputs reproduces it.
    fresh = (a * 2, (-weight.float()).to(weight.dtype), scale * 2)
    graph.renew(fresh)
    graph.replay()
    compare_outputs(out, workload.ref_program(*fresh), workload.verification(*fresh))
