"""The H200 kernels behind moe_grouped_gate_up_fp8 calls: selection, tuning and internals."""

import pytest

from tests.ops.moe_grouped_gemm_helpers import SIZES, contiguous_call, contiguous_layout
from tileops.moe import MoEGroupedGateUpFP8FwdOp
from tileops.validation.workloads.moe import MoEGroupedGateUpFP8Workload

_OP = "MoEGroupedGateUpFP8FwdOp"


def _workload(layout: dict, sizes: list, **dims) -> MoEGroupedGateUpFP8Workload:
    dims = {"N": 512, "K": 512, "swiglu_limit": 10.0, "eps": 1e-4, **dims}
    return MoEGroupedGateUpFP8Workload(contiguous_call(_OP, layout, sizes, **dims))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_the_op_refuses_an_alignment_its_tiles_do_not_divide() -> None:
    """Runs aligned to 32 rows pass the signature, but the kernel's shortest tile is 64 rows,
    which must divide the alignment, so the op refuses before building anything."""
    workload = _workload(contiguous_layout("aligned", "per_row", 32), SIZES)
    op = MoEGroupedGateUpFP8FwdOp(**workload.call.arguments())
    with pytest.raises(ValueError, match="got alignment 32"):
        op(*workload.gen_inputs())
    for interface in MoEGroupedGateUpFP8FwdOp.interfaces:
        assert not op._entries_built(interface)
