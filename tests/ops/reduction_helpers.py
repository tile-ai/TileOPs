"""Inputs and the oracle check shared by the reduction op tests."""

import torch

from workloads.device import run_device
from workloads.numerics import Evidence, compare_outputs
from workloads.reduction import reduction_reference, reduction_verification


def reduction_input(shape: tuple, dtype: torch.dtype, values: str = "normal") -> torch.Tensor:
    """Gaussian values; ``"near_one"`` keeps a product finite, and ``"ternary"`` draws
    ``{-1, 0, 1}`` so a logical reduction sees both truths."""
    if values == "near_one":
        return torch.rand(*shape, dtype=dtype, device=run_device()) * 0.01 + 0.99
    if values == "ternary":
        return torch.randint(-1, 2, shape, device=run_device()).to(dtype)
    return torch.randn(*shape, dtype=dtype, device=run_device())


def check_reduction(
    op, x: torch.Tensor, verification: Evidence | None = None, *, ref=None, **params
) -> None:
    """Compare every output of *op* on *x* with *ref* under *verification*.

    *ref* defaults to the reduction oracle at *params*; *verification* defaults to the bound
    of each output's dtype."""
    out = op(x)
    if ref is None:
        ref = reduction_reference(type(op).__name__, x, params)
    pairs = zip(out, ref, strict=True) if isinstance(ref, tuple) else [(out, ref)]
    for got, want in pairs:
        compare_outputs(got, want, verification or reduction_verification(want.dtype))
