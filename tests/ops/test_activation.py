"""Tests for the unary activation elementwise ops."""

import pytest
import torch
import torch.nn.functional as F

from tests.cuda_graph_contract import check_replay
from tests.ops.activation_helpers import make_activation_test, randn
from tests.workload_test_base import FixtureBase, check, misaligned
from tileops._ops.elementwise import (
    ELUFwdOp,
    GELUFwdOp,
    HardsigmoidFwdOp,
    HardswishFwdOp,
    HardtanhFwdOp,
    LeakyReLUFwdOp,
    MishFwdOp,
    PReLUFwdOp,
    ReLUFwdOp,
    SELUFwdOp,
    SigmoidFwdOp,
    SiLUFwdOp,
    SoftplusFwdOp,
    TanhFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import (
    ElementwiseWorkload,
    Every16BitCase,
    Exhaustive16BitWorkload,
    Float32SpecialValuesWorkload,
    GELUSignWorkload,
    GELUTailWorkload,
    ReLUWorkload,
    SigmoidEdgeWorkload,
    UnaryActivationCase,
)
from tileops.validation.workloads.numerics import compare_outputs


class ReLUFixture(FixtureBase):
    PARAMS = [
        (
            "n_total, dtype",
            [
                pytest.param(
                    1_000_000,
                    torch.float16,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="elementwise")],
                ),
                pytest.param(1_000_000, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(1_000_000, torch.float32, marks=pytest.mark.smoke),
            ],
        ),
    ]


@ReLUFixture
def test_relu_op(n_total: int, dtype: torch.dtype) -> None:
    workload = ReLUWorkload(n_total, dtype)
    op = ReLUFwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "op_name, dtype",
    [
        # NaN payloads and signed zeros.
        ("ReLUFwdOp", torch.float16),
        ("ReLUFwdOp", torch.bfloat16),
        # x near -88, where the divisor passes 2**126.
        ("SiLUFwdOp", torch.bfloat16),
        ("SigmoidFwdOp", torch.float16),
        ("SigmoidFwdOp", torch.bfloat16),
    ],
)
def test_matches_torch_bit_for_bit_at_every_16bit_input(op_name: str, dtype: torch.dtype) -> None:
    """The op gives torch's result bit for bit at every 16-bit input."""
    import tileops._ops.elementwise as ops

    workload = Exhaustive16BitWorkload(op_name, dtype)
    check(workload, getattr(ops, op_name)(), *workload.gen_inputs())


@pytest.mark.smoke
def test_float32_relu_special_values_in_place() -> None:
    """Float32 special values match torch, except NaN payloads may differ.

    In place, because the out-of-place call returns the same kernel's result uncopied.
    """
    workload = Float32SpecialValuesWorkload("ReLUFwdOp", repeats=256)
    (x,) = workload.gen_inputs()
    expected = workload.ref_program(x.clone())
    y = ReLUFwdOp(inplace=True)(x)
    assert y is x
    compare_outputs(y, expected, workload.verification(x))


class ActivationFixture(FixtureBase):
    PARAMS = [
        (
            "n_total, dtype",
            [
                pytest.param(1_048_576, torch.float16, marks=pytest.mark.smoke),
                pytest.param(1_048_576, torch.bfloat16, marks=pytest.mark.smoke),
                pytest.param(1_048_576, torch.float32, marks=pytest.mark.smoke),
            ],
        ),
    ]


class ActivationEdgeFixture(FixtureBase):
    PARAMS = [
        (
            "n_total, dtype",
            [
                pytest.param(4096, torch.float32, marks=pytest.mark.smoke),
            ],
        ),
    ]


@pytest.mark.parametrize(
    "op_cls, op_kwargs",
    [
        pytest.param(GELUFwdOp, {"approximate": "none"}, id="gelu"),
        pytest.param(GELUFwdOp, {"approximate": "tanh"}, id="gelu-tanh"),
        pytest.param(SiLUFwdOp, {}, id="silu"),
        pytest.param(SigmoidFwdOp, {}, id="sigmoid"),
        pytest.param(TanhFwdOp, {}, id="tanh"),
        pytest.param(HardswishFwdOp, {}, id="hardswish"),
        pytest.param(HardsigmoidFwdOp, {}, id="hardsigmoid"),
        pytest.param(MishFwdOp, {}, id="mish"),
        pytest.param(SELUFwdOp, {}, id="selu"),
        pytest.param(LeakyReLUFwdOp, {}, id="leaky-relu"),
        pytest.param(ELUFwdOp, {}, id="elu"),
        pytest.param(HardtanhFwdOp, {}, id="hardtanh"),
        pytest.param(SoftplusFwdOp, {}, id="softplus"),
    ],
)
@ActivationFixture
def test_activation(op_cls, op_kwargs: dict, n_total: int, dtype: torch.dtype) -> None:
    make_activation_test(n_total, dtype, randn, op_cls, **op_kwargs)


@pytest.mark.smoke
def test_float16_silu_every_input() -> None:
    """Every float16 input, -65504 included, where the divisor overflows to infinity."""
    workload = Every16BitCase(torch.float16, "SiLUFwdOp")
    check(workload, SiLUFwdOp(), *workload.gen_inputs())


@ActivationEdgeFixture
def test_sigmoid_edge(n_total: int, dtype: torch.dtype) -> None:
    """Infinities, NaN, signed zeros, subnormals and a divisor past ``2**126``."""
    workload = SigmoidEdgeWorkload(n_total, dtype)
    check(workload, SigmoidFwdOp(), *workload.gen_inputs())


@pytest.mark.smoke
def test_sigmoid_partial_last_block() -> None:
    """A last block that ends one vector in: of a thread's two vectors, the second is past N."""
    # 2**18 float32 elements keep eight a thread, two 16-byte vectors; one more vector
    # leaves a 1024-element block holding only it.
    make_activation_test(2**18 + 4, torch.float32, randn, SigmoidFwdOp)


@pytest.mark.smoke
def test_sigmoid_input_off_a_vector_boundary() -> None:
    """A contiguous input starting one element past a 16-byte boundary matches the reference."""
    workload = UnaryActivationCase(4096, torch.float32, "SigmoidFwdOp", gen_fn=randn)
    (aligned,) = workload.gen_inputs()
    check(workload, SigmoidFwdOp(), misaligned(aligned))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_float32_sigmoid_past_l2() -> None:
    """A float32 input larger than the device's L2, with a partial last block."""
    l2_bytes = torch.cuda.get_device_properties(run_device()).L2_cache_size
    make_activation_test(l2_bytes // 4 + 4, torch.float32, randn, SigmoidFwdOp)


@pytest.mark.smoke
def test_sigmoid_tuned() -> None:
    """Tuned mode picks a launch whose result matches the reference."""
    workload = UnaryActivationCase(2**18 + 4, torch.float32, "SigmoidFwdOp", gen_fn=randn)
    op = SigmoidFwdOp()
    op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "op_type, n_total",
    [
        pytest.param(
            ReLUFwdOp,
            65536,
            marks=[pytest.mark.smoke, pytest.mark.cuda_graph(op="ReLUFwdOp")],
            id="relu-65536",
        ),
        pytest.param(
            SigmoidFwdOp,
            24 * 256,
            marks=[pytest.mark.full, pytest.mark.cuda_graph(op="SigmoidFwdOp")],
            id="qwen3.8-27b-attention-gate",
        ),
    ],
)
def test_activation_graph_replay(op_type, n_total: int) -> None:
    """A bfloat16 activation: ReLU over one wave held in L2, and sigmoid over Qwen3.8-27B's
    decode-step attention gate."""
    check_replay(UnaryActivationCase(n_total, torch.bfloat16, op_type.__name__), op_type())


@ActivationEdgeFixture
def test_tanh_edge(n_total: int, dtype: torch.dtype) -> None:
    """tanh saturates to +/-1 for large inputs."""

    def _extreme(n, dtype):
        x = torch.zeros(n, device=run_device(), dtype=dtype)
        x[: n // 2] = -50.0
        x[n // 2 :] = 50.0
        return x

    make_activation_test(n_total, dtype, _extreme, TanhFwdOp)


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gelu_tails_are_exact(dtype: torch.dtype) -> None:
    """GELU reaches exactly 0 below its tail and exactly x above it, infinities included."""
    workload = GELUTailWorkload(dtype)
    check(workload, GELUFwdOp(), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gelu_keeps_negative_inputs_nonpositive(dtype: torch.dtype) -> None:
    """GELU of a negative input is never positive, at every 16-bit input."""
    workload = GELUSignWorkload(dtype)
    check(workload, GELUFwdOp(), *workload.gen_inputs())


@ActivationFixture
def test_prelu(n_total: int, dtype: torch.dtype) -> None:
    C = 64
    shape = (1, C, n_total // C)
    x = torch.randn(shape, device=run_device(), dtype=dtype)
    weight = torch.randn(C, device=run_device(), dtype=dtype).abs() * 0.1 + 0.01
    check(ElementwiseWorkload("PReLUFwdOp", (x, weight)), PReLUFwdOp(), x, weight)


@pytest.mark.smoke
def test_prelu_batch_dim() -> None:
    """A leading batch of 2, so the channel index wraps past the weight."""
    x = torch.randn((2, 4, 8), device=run_device(), dtype=torch.float32)
    weight = torch.tensor([0.1, 0.2, 0.3, 0.4], device=run_device(), dtype=torch.float32)
    check(ElementwiseWorkload("PReLUFwdOp", (x, weight)), PReLUFwdOp(), x, weight)


@pytest.mark.smoke
def test_prelu_rejects_a_weight_that_does_not_match_the_channel_axis() -> None:
    """A weight whose length is not the channel extent (dim 1) is rejected."""
    dtype = torch.float32
    op = PReLUFwdOp()
    weight = torch.tensor([0.1, 0.2, 0.3, 0.4], device=run_device(), dtype=dtype)
    bad = torch.randn((2, 8, 4), device=run_device(), dtype=dtype)
    with pytest.raises(ValueError, match=r"shape_rules"):
        op(bad, weight)


@pytest.mark.parametrize(
    "tune",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
)
def test_gelu_short_row(tune: bool) -> None:
    """A row the grid-filling shrink reaches: two elements a thread, across a block and its tail.
    Tuned, a count launched by default as the count tuning timed, past a whole block."""
    n_total = 2**18 + 13 if tune else 257
    workload = UnaryActivationCase(n_total, torch.float32, "GELUFwdOp", gen_fn=randn)
    op = GELUFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "tune",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
)
def test_leaky_relu_under_tuning(tune: bool) -> None:
    # Tuned, a count launched by default as the count tuning timed, past a whole block.
    n_total = 2**18 + 13 if tune else 4096 * 7 + 13
    workload = UnaryActivationCase(n_total, torch.float16, "LeakyReLUFwdOp", gen_fn=randn)
    op = LeakyReLUFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_mish_float32_large_finite_values() -> None:
    """Mish is the identity for x >= 20 and must not overflow the intermediate ratio."""
    x = torch.tensor(
        [1e20, 1e21, 1e22, 1e25, 1e30, torch.finfo(torch.float32).max],
        device=run_device(),
        dtype=torch.float32,
    )
    y = MishFwdOp()(x)
    torch.testing.assert_close(y, torch.nn.functional.mish(x), rtol=1e-6, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("op_cls, reference", [(ELUFwdOp, F.elu), (SELUFwdOp, F.selu)])
def test_elu_keeps_an_input_far_below_one(op_cls, reference) -> None:
    """exp(x) - 1 is x here; a float32 exp(x) rounds to one."""
    for dtype in (torch.float32, torch.bfloat16):
        values = torch.tensor([-(2.0**-30)], device=run_device(), dtype=dtype)
        expected = reference(values.double()).to(dtype)
        torch.testing.assert_close(op_cls()(values), expected, atol=0, rtol=1e-2)


@pytest.mark.smoke
@pytest.mark.parametrize("dtype, rtol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_softplus_negative_tail(dtype: torch.dtype, rtol: float) -> None:
    """log1p keeps the negative tail that log(1 + exp(x)) rounds away in float32."""
    x = torch.tensor([-10.0, -15.0, -20.0, -30.0], device=run_device(), dtype=dtype)
    expected = torch.nn.functional.softplus(x.float()).to(dtype)
    torch.testing.assert_close(SoftplusFwdOp()(x), expected, atol=1e-15, rtol=rtol)
