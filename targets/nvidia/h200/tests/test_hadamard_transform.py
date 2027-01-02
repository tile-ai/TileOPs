"""The H200 kernels behind hadamard_transform calls: selection, tuning and internals."""

import pytest

from tileops.contracts.transform import HadamardTransformCall
from tileops.transform import HadamardTransformFwdOp


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "base_order",
    [
        pytest.param(1, marks=pytest.mark.smoke),
        pytest.param(12, marks=pytest.mark.smoke),
        pytest.param(40, marks=pytest.mark.smoke),
        pytest.param(20, marks=pytest.mark.full),
        pytest.param(28, marks=pytest.mark.full),
    ],
)
def test_every_row_length_has_a_kernel(base_order: int) -> None:
    """Every row the manifest serves, base_order times 2**0 through 2**28, has an implementation."""
    op = HadamardTransformFwdOp(base_order)
    for exponent in range(29):
        call = HadamardTransformCall(n=base_order << exponent, base_order=base_order)
        op.key_for("hadamard_transform", call)
