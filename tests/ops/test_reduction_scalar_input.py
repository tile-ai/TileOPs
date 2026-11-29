"""Reductions of a 0-D input: the op answers with a closed form, as PyTorch does.

The 0-D path returns before ``dim`` is read, so the value tests pass ``dim=None``; the roofline
test runs every op under each form of ``dim`` its signature admits.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from tileops.manifest import load_adts, load_manifest
from tileops.manifest._values import convert
from workloads.device import run_device, run_device_available
from workloads.numerics import compare_outputs
from workloads.reduction import reduction_reference, reduction_verification

pytestmark = pytest.mark.skipif(
    not run_device_available(), reason="the run device is not available"
)

_MANIFEST = load_manifest()
_ADTS = load_adts()

_WELFORD = ["VarFwdOp", "StdFwdOp", "VarMeanFwdOp"]
_LOGICAL = [
    pytest.param("AllFwdOp", torch.bool, id="all"),
    pytest.param("AnyFwdOp", torch.bool, id="any"),
    pytest.param("CountNonzeroFwdOp", torch.int64, id="count-nonzero"),
]


def _op(name: str, **kwargs):
    import tileops._ops.reduction as reduction

    return getattr(reduction, name)(**kwargs)


def _as_tuple(value):
    return value if isinstance(value, tuple) else (value,)


def _welford_ref(name: str, x, dim):
    return _as_tuple(reduction_reference(name, x, {"dim": dim, "correction": 1}))


@pytest.mark.smoke
# One op taking ``dtype`` and one not; ``prod`` takes no ``None`` dim and is asked below.
@pytest.mark.parametrize("op_name", ["SumFwdOp", "AmaxFwdOp"])
def test_an_arithmetic_reduction_of_one_element_is_that_element(op_name) -> None:
    x = torch.tensor(1.5, dtype=torch.float16, device=run_device())

    y = _op(op_name, dim=None)(x)

    ref = reduction_reference(op_name, x, {"dim": None})
    assert y.shape == ref.shape, f"{op_name}: {y.shape} vs {ref.shape}"
    compare_outputs(y, ref, reduction_verification(ref.dtype, scalar=True))


@pytest.mark.smoke
@pytest.mark.parametrize(
    "keepdim, dtype",
    [(False, torch.float16), (True, torch.bfloat16), (False, torch.float32)],
    ids=["keepdim=False-fp16", "keepdim=True-bf16", "keepdim=False-fp32"],
)
def test_the_scalar_path_honours_dtype_and_keepdim(dtype, keepdim) -> None:
    """Swept rather than crossed: neither reaches a branch ``dim`` does not."""
    x = torch.tensor(1.5, dtype=dtype, device=run_device())

    y = _op("SumFwdOp", dim=None, keepdim=keepdim)(x)

    ref = reduction_reference("SumFwdOp", x, {"dim": None, "keepdim": keepdim})
    assert y.shape == ref.shape
    assert y.dtype == dtype
    compare_outputs(y, ref, reduction_verification(ref.dtype, scalar=True))


@pytest.mark.smoke
@pytest.mark.parametrize("dim", [0, -1], ids=["dim=0", "dim=-1"])
def test_prod_of_one_element_is_that_element(dim) -> None:
    """``ProdFwdOp`` narrows ``dim`` to an int, so it is asked about the two it takes."""
    x = torch.tensor(1.5, dtype=torch.float16, device=run_device())

    y = _op("ProdFwdOp", dim=dim)(x)

    ref = reduction_reference("ProdFwdOp", x, {"dim": dim})
    assert y.shape == ref.shape
    compare_outputs(y, ref, reduction_verification(ref.dtype, scalar=True))


def _warns_dof(fn) -> tuple[object, bool]:
    """Call *fn*; return its result and whether it warned about degrees of freedom."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, any(
        issubclass(w.category, UserWarning) and "degrees of freedom" in str(w.message)
        for w in caught
    )


@pytest.mark.smoke
# std shares var's scalar path; var_mean overrides it.
@pytest.mark.parametrize("op_name", ["VarFwdOp", "VarMeanFwdOp"])
def test_a_welford_reduction_of_one_element_matches_torch(op_name) -> None:
    """``correction=1`` over one element is undefined: PyTorch warns and calls it ``nan``."""
    x = torch.tensor(1.5, dtype=torch.float16, device=run_device())

    got, op_warned = _warns_dof(lambda: _as_tuple(_op(op_name, dim=None)(x)))
    want, ref_warned = _warns_dof(lambda: _welford_ref(op_name, x, None))

    assert op_warned == ref_warned, f"{op_name}: warned {op_warned}, torch {ref_warned}"
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape, f"{op_name}: {g.shape} vs {w.shape}"
        compare_outputs(g, w, reduction_verification(w.dtype, scalar=True))


@pytest.mark.filterwarnings("ignore:.*degrees of freedom:UserWarning")
@pytest.mark.parametrize("op_name", _WELFORD)
@pytest.mark.parametrize(
    ("shape", "dim"),
    [
        pytest.param((1,), None, marks=pytest.mark.smoke, id="1d-full"),
        pytest.param((2, 1), -1, marks=pytest.mark.full, id="2d-inner-axis"),
    ],
)
def test_a_reduction_with_no_degrees_of_freedom_matches_torch(op_name, shape, dim) -> None:
    """A length-1 axis with ``correction=1``: the kernel cannot be built for it."""
    x = torch.ones(shape, dtype=torch.float32, device=run_device()).cumsum(0)

    got = _as_tuple(_op(op_name, dim=dim)(x))

    for g, w in zip(got, _welford_ref(op_name, x, dim), strict=True):
        compare_outputs(g, w, reduction_verification(w.dtype, scalar=True))


@pytest.mark.parametrize("op_name, out_dtype", _LOGICAL)
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(0.0, marks=pytest.mark.smoke, id="zero"),
        pytest.param(1.5, marks=pytest.mark.full, id="nonzero"),
    ],
)
def test_a_logical_reduction_of_one_element_matches_torch(op_name, out_dtype, value) -> None:
    """Both truth values, because the predicate is what these ops compute."""
    x = torch.tensor(value, dtype=torch.float16, device=run_device())

    y = _op(op_name, dim=None)(x)

    ref = reduction_reference(op_name, x, {"dim": None})
    assert y.dtype == out_dtype, f"{op_name}: {y.dtype}"
    assert y.shape == ref.shape, f"{op_name}: {y.shape} vs {ref.shape}"
    compare_outputs(y, ref, reduction_verification(ref.dtype, scalar=True))


@pytest.mark.smoke
@pytest.mark.parametrize(
    "dim",
    [[0, 0], [0, -1], [-1, -1]],
    ids=["dim=[0,0]", "dim=[0,-1]", "dim=[-1,-1]"],
)
def test_an_aliasing_dim_on_a_scalar_is_refused_as_torch_refuses_it(dim) -> None:
    x = torch.tensor(1.5, dtype=torch.float32, device=run_device())
    with pytest.raises(RuntimeError, match="appears multiple times"):
        torch.sum(x, dim=list(dim))
    with pytest.raises(ValueError, match="unique_axes"):
        _op("SumFwdOp", dim=list(dim))(x)


@pytest.mark.smoke
@pytest.mark.filterwarnings("ignore:.*degrees of freedom:UserWarning")
@pytest.mark.parametrize("op_name", ["VarFwdOp", "VarMeanFwdOp"])
def test_a_welford_scalar_keeps_autograd_history(op_name) -> None:
    """The ``nan`` fast path returns a tensor backward can run through, as PyTorch's does."""
    x = torch.tensor(0.5, dtype=torch.float32, device=run_device(), requires_grad=True)

    got = _as_tuple(_op(op_name, dim=None)(x))

    assert got[0].shape == () and torch.isnan(got[0]).item(), op_name
    assert all(g.requires_grad and g.grad_fn is not None for g in got), op_name


@pytest.mark.parametrize(
    "name, params",
    [
        pytest.param("SoftmaxFwdOp", {}, marks=pytest.mark.smoke, id="SoftmaxFwdOp-params0"),
        pytest.param("LogSumExpFwdOp", {}, marks=pytest.mark.smoke, id="LogSumExpFwdOp-params2"),
        pytest.param("ArgmaxFwdOp", {}, marks=pytest.mark.smoke, id="ArgmaxFwdOp-params3"),
        pytest.param("LogSoftmaxFwdOp", {}, marks=pytest.mark.full, id="LogSoftmaxFwdOp-params1"),
        pytest.param(
            "VectorNormFwdOp", {"ord": 2}, marks=pytest.mark.full, id="VectorNormFwdOp-params4"
        ),
    ],
)
def test_a_scalar_input_to_an_axis_op_matches_torch(name: str, params) -> None:
    x = torch.tensor(-1.5, dtype=torch.float32, device=run_device())
    want = reduction_reference(name, x, {"dim": 0, **params})
    compare_outputs(
        _op(name, dim=0, **params)(x), want, reduction_verification(want.dtype, scalar=True)
    )


#: How each op's manifest formula prices a scalar: one element read, then what it
#: writes. ``all``/``any`` write one byte, ``count_nonzero`` one int64, the rest one
#: element of the input dtype; ``var_mean`` writes two.
_SCALAR_WRITE_BYTES = {
    "SumFwdOp": lambda e: e,
    "MeanFwdOp": lambda e: e,
    "AmaxFwdOp": lambda e: e,
    "AminFwdOp": lambda e: e,
    "ProdFwdOp": lambda e: e,
    "VarFwdOp": lambda e: e,
    "StdFwdOp": lambda e: e,
    "VarMeanFwdOp": lambda e: 2 * e,
    "AllFwdOp": lambda e: 1,
    "AnyFwdOp": lambda e: 1,
    "CountNonzeroFwdOp": lambda e: 8,
}

#: One dim of each form ``reduced`` branches on: ``None``, an int, an empty sequence and a
#: singleton one. At rank 0 a negative axis normalizes as its non-negative twin, and a tuple
#: is read as a list.
_SCALAR_ROOFLINE_DIMS = [None, 0, [], [0]]
_SCALAR_ROOFLINE_DIM_IDS = ["dim=None", "dim=0", "dim=[]", "dim=[0]"]


def _dim_legal(op_name: str, dim) -> bool:
    """Whether the op's manifest ``dim`` type admits *dim*."""
    try:
        convert(dim, _MANIFEST[op_name]["signature"]["params"]["dim"]["type"], _ADTS)
    except ValueError:
        return False
    return True


# Smoke takes ``dim=None`` of each op; the other forms run in the full tier.
_SCALAR_ROOFLINE_CASES = [
    pytest.param(
        op_name,
        dim,
        id=f"{dim_id}-{op_name}",
        marks=pytest.mark.smoke if dim is None else pytest.mark.full,
    )
    for dim, dim_id in zip(_SCALAR_ROOFLINE_DIMS, _SCALAR_ROOFLINE_DIM_IDS, strict=True)
    for op_name in sorted(_SCALAR_WRITE_BYTES)
    if _dim_legal(op_name, dim)
]


@pytest.mark.filterwarnings("ignore:.*degrees of freedom:UserWarning")
@pytest.mark.parametrize("op_name, dim", _SCALAR_ROOFLINE_CASES)
def test_the_scalar_path_prices_one_element_whatever_dim_names(op_name, dim) -> None:
    """A 0-D input has no axis to reduce, so every legal ``dim`` form prices one element.

    The manifest formulas take ``dim % x.ndim``, which is a division by zero at this
    extent; the entries carry the guard that makes it one element instead.
    """
    op = _op(op_name, dim=dim)
    x = torch.tensor(3.0, device=run_device(), dtype=torch.float32)
    op(x)

    _, nbytes = op.eval_roofline()
    assert nbytes == x.element_size() + _SCALAR_WRITE_BYTES[op_name](x.element_size())
