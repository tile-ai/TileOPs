"""One op instance serves two element types, each on its own entry."""

import pytest
import torch

from tests.workload_test_base import failing_at
from tileops import elementwise
from tileops._ops.norm.layer_norm import LayerNormFwdOp
from tileops._ops.norm.rms_norm import RMSNormFwdOp
from tileops._ops.reduction.reduce import SumFwdOp
from tileops.manifest import load_manifest
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import ElementwiseWorkload
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.reduction import reduction_verification

_DTYPES = (torch.float16, torch.bfloat16)


@pytest.mark.smoke
def test_reduction_serves_two_dtypes_from_one_instance():
    op = SumFwdOp(dim=-1)
    for dtype in _DTYPES:
        x = torch.randn(8, 128, dtype=dtype, device=run_device())
        y = op(x)
        assert y.dtype == dtype
        compare_outputs(y, x.sum(-1), reduction_verification(x.dtype))


@pytest.mark.smoke
def test_rms_norm_serves_two_dtypes_from_one_instance():
    n = 256
    op = RMSNormFwdOp(normalized_shape=(n,))
    for dtype in _DTYPES:
        x = torch.randn(16, n, dtype=dtype, device=run_device())
        w = torch.randn(n, dtype=dtype, device=run_device())
        y = op(x, w)
        assert y.dtype == dtype


@pytest.mark.smoke
def test_layer_norm_keys_on_dtype():
    """A second dtype must not reuse the first entry."""
    n = 256
    op = LayerNormFwdOp(normalized_shape=(n,))
    for dtype in _DTYPES:
        x = torch.randn(16, n, dtype=dtype, device=run_device())
        w = torch.randn(n, dtype=dtype, device=run_device())
        b = torch.randn(n, dtype=dtype, device=run_device())
        assert op(x, w, b).dtype == dtype


@pytest.mark.smoke
def test_roofline_reports_the_most_recent_forward():
    """`self.dtype` is most-recent-forward, so bytes follow the last call."""
    op = SumFwdOp(dim=-1)
    op(torch.randn(8, 128, dtype=torch.float32, device=run_device()))
    _, bytes_fp32 = op.eval_roofline()
    op(torch.randn(8, 128, dtype=torch.float16, device=run_device()))
    _, bytes_fp16 = op.eval_roofline()
    assert bytes_fp16 < bytes_fp32


@pytest.mark.smoke
def test_moe_post_permute_serves_two_dtypes_from_one_instance():
    from tileops._ops.moe import ContiguousLayoutSpec, MoEPostPermuteFwdOp

    total_tokens, top_k, hidden = 16, 2, 128
    numel = total_tokens * top_k
    op = MoEPostPermuteFwdOp(ContiguousLayoutSpec.tight_physical_psum())
    fwd_idx = torch.arange(numel, device=run_device(), dtype=torch.int32)
    for dtype in _DTYPES:
        mm2_pad = torch.randn(numel, hidden, dtype=dtype, device=run_device())
        weights = torch.rand(total_tokens, top_k, dtype=torch.float32, device=run_device())
        assert op(mm2_pad, weights, fwd_idx).dtype == dtype


@pytest.mark.smoke
def test_mamba2_serves_two_dtypes_from_one_instance():
    from tileops._ops.mamba.mamba2_fwd import Mamba2FwdOp
    from tileops.validation.workloads.mamba import mamba2_fwd_ref, mamba2_verification

    batch, seqlen, heads, groups, chunk_len, d_state = 1, 128, 2, 1, 64, 64
    op = Mamba2FwdOp(chunk_len)
    dt = torch.rand(batch, seqlen, heads, device=run_device())
    a = -torch.rand(heads, device=run_device())
    for dtype in _DTYPES:
        x = torch.randn(batch, seqlen, heads, 64, dtype=dtype, device=run_device()) * 0.1
        c = torch.randn(batch, seqlen, groups, d_state, dtype=dtype, device=run_device()) * 0.1
        b = torch.randn(batch, seqlen, groups, d_state, dtype=dtype, device=run_device()) * 0.1
        expected = mamba2_fwd_ref(x, dt, a, b, c, None, chunk_len, dt_softplus=True)
        compare_outputs(op(x, dt, a, b, c), expected, mamba2_verification(dtype))


@pytest.mark.smoke
def test_mismatched_input_dtypes_are_rejected():
    """The anchor selects the kernel; the others must agree with it."""
    n = 256
    op = RMSNormFwdOp(normalized_shape=(n,))
    x = torch.randn(16, n, dtype=torch.float16, device=run_device())
    w = torch.randn(n, dtype=torch.bfloat16, device=run_device())
    with pytest.raises(ValueError):
        op(x, w)


# One instance alternating between bool and non-bool operands, served by different kernels.


@pytest.mark.smoke
def test_bitwise_alternates_between_bool_and_integer_storage():
    """bool -> int32 -> bool on one instance, each answered by its own kernel."""
    from tileops._ops.elementwise import BitwiseAndFwdOp

    op = BitwiseAndFwdOp()
    b = torch.tensor([True, False] * 32, device=run_device())
    i = torch.arange(64, device=run_device(), dtype=torch.int32)

    compare_outputs(op(b, ~b), b & ~b, ElementwiseWorkload(type(op).__name__, ()).verification())
    compare_outputs(
        op(i, i + 1), i & i + 1, ElementwiseWorkload(type(op).__name__, ()).verification()
    )
    compare_outputs(
        op(b, b), b & b, ElementwiseWorkload(type(op).__name__, ()).verification()
    )  # back to bool after the int kernel


@pytest.mark.smoke
def test_logical_and_output_stays_bool_across_input_storage():
    """A float input produces a bool output without disturbing the bool entry."""
    from tileops._ops.elementwise import LogicalAndFwdOp

    op = LogicalAndFwdOp()
    b = torch.tensor([True, False] * 32, device=run_device())
    f = torch.tensor([0.0, 1.0] * 32, device=run_device())

    compare_outputs(
        op(b, ~b),
        torch.logical_and(b, ~b),
        ElementwiseWorkload(type(op).__name__, ()).verification(),
    )
    compare_outputs(
        op(f, f), torch.logical_and(f, f), ElementwiseWorkload(type(op).__name__, ()).verification()
    )
    compare_outputs(
        op(b, b), torch.logical_and(b, b), ElementwiseWorkload(type(op).__name__, ()).verification()
    )


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_masked_fill_alternates_between_bool_and_float_input():
    """The scalar is re-validated per element type, the mask stays bool."""
    from tileops._ops.elementwise import MaskedFillFwdOp

    op = MaskedFillFwdOp()
    mask = torch.tensor([True, False] * 32, device=run_device())
    b = torch.zeros(64, device=run_device(), dtype=torch.bool)
    f = torch.zeros(64, device=run_device(), dtype=torch.float32)

    compare_outputs(
        op(b, mask, 1),
        b.masked_fill(mask, 1),
        ElementwiseWorkload(type(op).__name__, ()).verification(),
    )
    compare_outputs(
        op(f, mask, 1),
        f.masked_fill(mask, 1),
        ElementwiseWorkload(type(op).__name__, ()).verification(),
    )
    compare_outputs(
        op(b, mask, 1),
        b.masked_fill(mask, 1),
        ElementwiseWorkload(type(op).__name__, ()).verification(),
    )


def _single_tensor_elementwise_ops():
    """Every concrete elementwise op whose manifest entry declares one input and no params."""
    import inspect

    import tileops._ops.elementwise as ew
    from tileops._ops.elementwise._base import UnaryOp

    manifest = load_manifest()
    found = {}
    for name in dir(ew):
        cls = getattr(ew, name)
        if not (inspect.isclass(cls) and issubclass(cls, UnaryOp)):
            continue
        if name not in manifest:
            continue  # a template base, not a concrete op
        signature = manifest[name]["signature"]
        if len(signature.get("inputs", {})) == 1 and not signature.get("params"):
            found[name] = cls
    return found


_SINGLE_TENSOR_OPS = _single_tensor_elementwise_ops()


@pytest.mark.smoke
@pytest.mark.parametrize("name", sorted(_SINGLE_TENSOR_OPS))
def test_single_tensor_op_completes_every_declared_dtype(name):
    """Every declared dtype completes a call, on whichever path serves it."""
    union = load_manifest()[name]["signature"]["forall"]["T"]
    dtypes = [getattr(torch, d.strip()) for d in union[len("DType[") : -1].split("|")]

    for dtype in dtypes:
        op = _SINGLE_TENSOR_OPS[name]()
        if dtype == torch.bool:
            x = torch.tensor([True, False] * 32, device=run_device())
        elif dtype.is_floating_point:
            x = torch.rand(64, device=run_device(), dtype=dtype) + 0.5
        else:
            x = torch.arange(1, 65, device=run_device(), dtype=dtype)
        op(x)
        assert op.last_call.tensors["input"][1] == str(dtype).removeprefix("torch."), name


@pytest.mark.smoke
def test_enumeration_still_sees_the_family():
    """The sweep is worthless if the enumeration silently stops matching."""
    assert len(_SINGLE_TENSOR_OPS) >= 23, (
        f"only {len(_SINGLE_TENSOR_OPS)} single-tensor ops found; the filter broke"
    )
    for expected in (
        "AbsFwdOp",
        "ReciprocalFwdOp",
        "IsnanFwdOp",
        "LogicalNotFwdOp",
        "BitwiseNotFwdOp",
    ):
        assert expected in _SINGLE_TENSOR_OPS, f"{expected} dropped out of the sweep"


@pytest.mark.parametrize(
    "ops",
    [
        pytest.param(
            {
                "SubFwdOp": torch.sub,
                "MulFwdOp": torch.mul,
                "MaximumFwdOp": torch.maximum,
                "MinimumFwdOp": torch.minimum,
            },
            marks=pytest.mark.smoke,
            id="arithmetic",
        ),
        pytest.param(
            {
                "NeFwdOp": torch.ne,
                "GtFwdOp": torch.gt,
                "LtFwdOp": torch.lt,
                "GeFwdOp": torch.ge,
                "LeFwdOp": torch.le,
            },
            marks=pytest.mark.full,
            id="comparison",
        ),
        pytest.param(
            {
                "BitwiseAndFwdOp": torch.bitwise_and,
                "BitwiseOrFwdOp": torch.bitwise_or,
                "BitwiseXorFwdOp": torch.bitwise_xor,
                "LogicalOrFwdOp": torch.logical_or,
            },
            marks=pytest.mark.full,
            id="bits-and-logic",
        ),
        pytest.param({"RoundFwdOp": torch.round}, marks=pytest.mark.full, id="unary"),
    ],
)
def test_integer_dtypes_match_torch_over_their_whole_range(ops) -> None:
    """Every integer width, its extremes included: a result past the range wraps, and uint8
    compares unsigned."""
    for name, reference in ops.items():
        op = getattr(elementwise, name)()
        for dtype in (torch.int8, torch.uint8, torch.int16, torch.int64):
            info = torch.iinfo(dtype)
            inputs = [
                torch.randint(info.min, info.max, (4099,), dtype=dtype, device=run_device())
                for _ in range(1 if name == "RoundFwdOp" else 2)
            ]
            edges = [info.min, info.max, 0, 1]
            inputs[0][:16] = torch.tensor(edges * 4, dtype=dtype, device=run_device())
            inputs[-1][:16] = torch.tensor(
                [e for e in edges for _ in range(4)], dtype=dtype, device=run_device()
            )
            with failing_at((name, dtype)):
                compare_outputs(
                    op(*inputs), reference(*inputs), ElementwiseWorkload(name, ()).verification()
                )
