"""The H200 kernels behind rope calls: selection, tuning and internals."""

import pytest

from tileops.rope import RoPECosSinFwdOp
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.rope import (
    RoPECosSinCall,
)
from tileops.validation.workloads.workload_base import manifest_call

_SMOKE, _FULL = pytest.mark.smoke, pytest.mark.full


# ---------------------------------------------------------------- caller-given cos and sin


_F32_TABLES = {"C": "float32", "Cs": "float32"}


def _dense(B, S, H, D, Rh, P=None, **row):
    return {"B": B, "S": S, "H": H, "D": D, "Rh": Rh, "P": P or S, **row}


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "extreme",
    [
        pytest.param(2**63 - 1, marks=_SMOKE, id="max"),
        pytest.param(-(2**63), marks=_FULL, id="min"),
        # P - S + 1: the last token alone reads past the tables, so its row P is clamped to P - 1.
        pytest.param(1, marks=_FULL, id="one-past"),
    ],
)
def test_rope_cos_sin_kernel_int_offset_at_its_extremes_reads_the_end_rows(extreme) -> None:
    """The op takes an int offset in [0, P - S]; the kernel clamps the row of any other to the
    nearest table row, and an int64 extreme reaches those rows without a wrapping sum."""
    row = _dense(1, 37, 4, 72, 36)
    call = manifest_call("RoPECosSinFwdOp", {"T": "float16", **_F32_TABLES}, **row)
    workload = RoPECosSinCall(call)
    x, cos, sin, cu_seqlens, seqlen_offsets = workload.gen_inputs()
    op = RoPECosSinFwdOp(**workload.arguments())
    op(x, cos, sin, cu_seqlens, seqlen_offsets)
    (kernel,) = op.iter_kernels()
    inputs = (x, cos, sin, cu_seqlens, extreme)
    got = kernel.forward(*inputs)
    result = compare_outputs(got, workload.ref_program(*inputs), workload.verification(*inputs))
    assert result.checked_outputs
