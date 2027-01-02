import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import FixtureBase, check, check_strided_in_place
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.quantization.fp8_quant import (
    FP8QuantScaleFloorWorkload,
    FP8QuantTiesWorkload,
    FP8QuantViewWorkload,
    FP8QuantWorkload,
)


class FP8QuantFixture(FixtureBase):
    PARAMS = [
        (
            "shape, group_size, dtype",
            [
                pytest.param((8192, 64), 64, torch.float16, marks=pytest.mark.smoke),
                pytest.param((8192, 64), 64, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param((8192, 64), 64, torch.float32, marks=pytest.mark.smoke),
                pytest.param((2, 64, 512), 128, torch.bfloat16, marks=pytest.mark.full),
                pytest.param((4096, 128), 128, torch.float32, marks=pytest.mark.full),
                pytest.param((16384, 32), 32, torch.float32, marks=pytest.mark.full),
            ],
        ),
    ]


@FP8QuantFixture
def test_fp8_quant_op(shape, group_size: int, dtype: torch.dtype) -> None:
    workload = FP8QuantWorkload(shape, group_size, dtype)
    check(workload, FP8QuantPerTokenGroupFwdOp(group_size), *workload.gen_inputs())


@pytest.mark.parametrize(
    "shape, dtype",
    [
        # 79 rows leave a last block the block does not fill.
        pytest.param((79, 512), torch.float16, marks=pytest.mark.smoke),
        pytest.param((79, 512), torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param((79, 512), torch.float32, marks=pytest.mark.smoke),
        # An input large enough for the wide launch.
        pytest.param((32768, 128), torch.bfloat16, marks=pytest.mark.full),
    ],
)
def test_fp8_quant_float32_scales_equal_the_reference(shape, dtype) -> None:
    """Float32 scales equal the reference's bit for bit.

    A scale is the floored maximum times the float32 nearest ``1 / 448``, as the reference's
    divide by 448.0 computes it on CUDA.
    """
    workload = FP8QuantWorkload(shape, 128, dtype)
    (x,) = workload.gen_inputs()
    _q, scale, _output = FP8QuantPerTokenGroupFwdOp(128)(x)
    _ref_q, ref_scale, _ref_output = workload.ref_program(x)
    assert torch.equal(scale, ref_scale)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(torch.float32, marks=pytest.mark.smoke),
    ],
)
def test_fp8_quant_codes_hold_across_the_float32_exponent_range(dtype) -> None:
    """Float32-scale codes stay within one code of the reference across float32's exponents.

    Group ``g`` of the 316 peaks at ``2 ** (g % 247 - 119)``: each power of two from the first
    above ``448 / 3.4e38``, the smallest maximum whose scale has a finite reciprocal, to
    ``2 ** 127``, whose reciprocal is subnormal. ``eps=0`` leaves each maximum unfloored. 79
    rows leave a last block the block does not fill.
    """
    workload = FP8QuantWorkload((79, 512), 128, dtype, eps=0.0)
    groups = torch.randn(316, 128, device=run_device())
    exponents = torch.arange(316, device=groups.device) % 247 - 119
    peaks = torch.exp2(exponents.to(torch.float32))
    groups = groups / groups.abs().amax(dim=1, keepdim=True) * peaks[:, None]
    x = groups.reshape(79, 512).to(dtype)
    check(workload, FP8QuantPerTokenGroupFwdOp(128, eps=0.0), x)


@pytest.mark.smoke
def test_fp8_quant_writes_out_q_and_returns_it() -> None:
    workload = FP8QuantWorkload((64, 256), 128, torch.bfloat16, out_q=True)
    x, out_q = workload.gen_inputs()
    q, _scale, _output = FP8QuantPerTokenGroupFwdOp(128)(x, out_q)
    assert q is out_q
    check(workload, FP8QuantPerTokenGroupFwdOp(128), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_quant_refuses_column_major_scales() -> None:
    from tileops.backend import OpNotAvailableError

    x = torch.randn(4, 128, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(OpNotAvailableError, match="column-major"):
        FP8QuantPerTokenGroupFwdOp(128, column_major_scales=True)(x)


# DeepSeek-V4-Flash's act_quant: the 1e-4 floor and power-of-two scales.
_UE8M0 = {"eps": 1e-4, "use_ue8m0": True}


@pytest.mark.parametrize(
    "shape, group_size, dtype, scale_dtype",
    [
        # A DeepSeek-V4-Flash GEMM input with e8m0 scales, and the float32 ones.
        pytest.param(
            (256, 4096), 128, torch.bfloat16, torch.float8_e8m0fnu, marks=pytest.mark.smoke
        ),
        pytest.param((64, 1024), 128, torch.float16, torch.float8_e8m0fnu, marks=pytest.mark.smoke),
        pytest.param((64, 1024), 128, torch.float32, torch.float32, marks=pytest.mark.smoke),
        # An input large enough for the wide launch.
        pytest.param(
            (3000, 2048), 128, torch.bfloat16, torch.float8_e8m0fnu, marks=pytest.mark.full
        ),
        # Leading axes folded into the rows.
        pytest.param((3, 5, 512), 64, torch.bfloat16, torch.float32, marks=pytest.mark.full),
    ],
)
def test_fp8_quant_rounds_scales_up_to_a_power_of_two(
    shape, group_size, dtype, scale_dtype
) -> None:
    workload = FP8QuantWorkload(shape, group_size, dtype, scale_dtype=scale_dtype, **_UE8M0)
    op = FP8QuantPerTokenGroupFwdOp(group_size, scale_dtype=scale_dtype, **_UE8M0)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "dtype, inplace",
    [
        pytest.param(torch.bfloat16, False, marks=pytest.mark.smoke),
        pytest.param(torch.bfloat16, True, marks=pytest.mark.smoke),
        pytest.param(torch.float16, False, marks=pytest.mark.smoke),
        pytest.param(torch.float32, True, marks=pytest.mark.smoke),
    ],
)
def test_fp8_quant_ue8m0_rounds_ties_to_even_and_keeps_signed_zeros(dtype, inplace) -> None:
    """Codes on the midpoint of two e4m3 values round to the even one, a negative value
    rounding to zero keeps its sign, and an all-zero group takes the ``eps`` floor."""
    workload = FP8QuantTiesWorkload((64, 512), 128, dtype, inplace=inplace, **_UE8M0)
    check(
        workload, FP8QuantPerTokenGroupFwdOp(128, inplace=inplace, **_UE8M0), *workload.gen_inputs()
    )


@pytest.mark.parametrize(
    "dtype, eps, scale_dtype, inplace",
    [
        pytest.param(torch.bfloat16, 0.0, torch.float32, False, marks=pytest.mark.smoke),
        pytest.param(torch.float32, 1e-36, torch.float8_e8m0fnu, False, marks=pytest.mark.smoke),
        pytest.param(torch.float16, 0.0, torch.float8_e8m0fnu, False, marks=pytest.mark.smoke),
        pytest.param(torch.bfloat16, 1e-36, torch.float32, True, marks=pytest.mark.full),
        pytest.param(torch.float32, 0.0, torch.float32, True, marks=pytest.mark.full),
    ],
)
def test_fp8_quant_ue8m0_floors_scales_at_two_to_the_minus_126(
    dtype, eps, scale_dtype, inplace
) -> None:
    """A group whose ``max(amax, eps) / 448`` is subnormal or zero takes the scale
    ``2 ** -126``, as ``act_quant`` gives a subnormal one."""
    params = {"eps": eps, "use_ue8m0": True, "scale_dtype": scale_dtype, "inplace": inplace}
    # 79 rows leave a last block the block does not fill.
    workload = FP8QuantScaleFloorWorkload((79, 512), 128, dtype, **params)
    op = FP8QuantPerTokenGroupFwdOp(128, **params)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "shape, dtype",
    [
        # DeepSeek-V4-Flash's KV rows, 448 columns per 64.
        pytest.param((4096, 448), torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param((37, 448), torch.float16, marks=pytest.mark.smoke),
        pytest.param((37, 448), torch.float32, marks=pytest.mark.smoke),
        # An input large enough for the wide launch.
        pytest.param((10000, 448), torch.bfloat16, marks=pytest.mark.full),
    ],
)
def test_fp8_quant_fake_quantizes_in_place(shape, dtype) -> None:
    workload = FP8QuantWorkload(shape, 64, dtype, inplace=True, **_UE8M0)
    op = FP8QuantPerTokenGroupFwdOp(64, inplace=True, **_UE8M0)
    check(workload, op, *workload.gen_inputs())
    (x,) = workload.gen_inputs()
    q, scale, output = op(x)
    assert q is None and scale is None and output is x


@pytest.mark.parametrize(
    "wide_shape, index",
    [
        # DeepSeek-V4-Flash's kv[..., :448]: rows 512 apart, quantized without a copy.
        pytest.param((3, 50, 512), (..., slice(0, 448)), marks=pytest.mark.smoke, id="leading"),
        pytest.param((70, 512), (..., slice(64, 512)), marks=pytest.mark.full, id="trailing"),
        # Rows not evenly spaced go through a contiguous copy.
        pytest.param(
            (3, 60, 448), (slice(None), slice(0, 50)), marks=pytest.mark.full, id="uneven-rows"
        ),
    ],
)
def test_fp8_quant_fake_quantizes_a_strided_view_in_place(wide_shape, index) -> None:
    x_shape = torch.empty(wide_shape, device="meta")[index].shape
    workload = FP8QuantViewWorkload(
        wide_shape, index, x_shape, 64, torch.bfloat16, inplace=True, **_UE8M0
    )
    check_strided_in_place(workload, FP8QuantPerTokenGroupFwdOp(64, inplace=True, **_UE8M0))


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="FP8QuantPerTokenGroupFwdOp")
@pytest.mark.parametrize(
    "shape, scale_dtype",
    [
        pytest.param(
            (1, 4096),
            torch.float32,
            marks=pytest.mark.smoke,
            id="deepseek-v4-flash-wq-a-wkv-shared-w13",
        ),
        pytest.param(
            (1, 1024),
            torch.float32,
            marks=pytest.mark.full,
            id="deepseek-v4-flash-wq-b-indexer-wq-b",
        ),
        pytest.param(
            (6, 4096),
            torch.float8_e8m0fnu,
            marks=pytest.mark.full,
            id="deepseek-v4-flash-routed-w13",
        ),
    ],
)
def test_fp8_quant_graph_replay(shape, scale_dtype) -> None:
    """DeepSeek-V4-Flash's decode-step quantization of an FP8 GEMM input."""
    workload = FP8QuantWorkload(shape, 128, torch.bfloat16, scale_dtype=scale_dtype, **_UE8M0)
    check_replay(workload, FP8QuantPerTokenGroupFwdOp(128, scale_dtype=scale_dtype, **_UE8M0))


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="FP8QuantPerTokenGroupFwdOp")
@pytest.mark.smoke
@pytest.mark.parametrize("wide_shape", [pytest.param((1, 512), id="deepseek-v4-flash-kv")])
def test_fp8_quant_in_place_graph_replay(wide_shape) -> None:
    """DeepSeek-V4-Flash's decode-step fake quantization in place of a KV row's columns before
    its RoPE dimensions; its compressed KV, ``(1, 1, 512)``, folds into the same rows."""
    index = (..., slice(None, -64))
    x_shape = torch.empty(wide_shape, device="meta")[index].shape
    workload = FP8QuantViewWorkload(
        wide_shape, index, x_shape, 64, torch.bfloat16, inplace=True, **_UE8M0
    )
    check_replay(workload, FP8QuantPerTokenGroupFwdOp(64, inplace=True, **_UE8M0))


@pytest.mark.smoke
def test_fp8_quant_reads_tma_alignment_only_for_column_major_scales() -> None:
    workload = FP8QuantWorkload((64, 256), 128, torch.bfloat16)
    check(
        workload, FP8QuantPerTokenGroupFwdOp(128, tma_aligned_scales=True), *workload.gen_inputs()
    )


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_quant_serves_new_token_counts_from_one_kernel() -> None:
    op = FP8QuantPerTokenGroupFwdOp(128)
    for tokens in (3, 70):
        workload = FP8QuantWorkload((tokens, 256), 128, torch.bfloat16)
        check(workload, op, *workload.gen_inputs())
    assert len(list(op.iter_kernels())) == 1


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_quant_refuses_a_group_past_the_register_budget() -> None:
    from tileops.backend import OpNotAvailableError

    x = torch.randn(4, 384, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(OpNotAvailableError, match="register budget"):
        FP8QuantPerTokenGroupFwdOp(384)(x)
