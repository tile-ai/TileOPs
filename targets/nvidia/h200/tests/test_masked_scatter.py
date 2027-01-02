"""The H200 kernels behind masked_scatter calls: selection, tuning and internals."""

import math

import pytest
import torch

from tests.ops.masked_scatter_helpers import MASKED_SCATTER_CASES
from tileops.contracts.indexing import MaskedScatterCall, mask_runs
from tileops.indexing import MaskedScatterFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.constants import MAX_GRID_YZ_BLOCKS

_SMOKE = pytest.mark.smoke


# The kernel config each path-named case relies on, so a retune fails the case instead of
# moving it off its path: (cfg, runs, run_len, itemsize) -> on the path.
_ON_PATH = {
    "counted-elements": lambda cfg, runs, run_len, size: runs
    > 4 * cfg["block_runs"] * run_len * size,
    "col-tiles": lambda cfg, runs, run_len, size: cfg["block_runs"] == 1
    and run_len % cfg["col_tile"] != 0,
    "widest-run": lambda cfg, runs, run_len, size: -(-run_len // cfg["col_tile"])
    > MAX_GRID_YZ_BLOCKS,
}


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "A, M, R, dtype",
    # Smoke: reading a config allocates and launches nothing.
    [
        pytest.param(*case.values, marks=_SMOKE, id=case.id)
        for case in MASKED_SCATTER_CASES
        if case.id in _ON_PATH
    ],
)
def test_masked_scatter_cases_take_their_kernel_path(A, M, R, dtype, request) -> None:
    """Each named case selects its kernel path."""
    call = manifest_call("MaskedScatterFwdOp", {"T": dtype}, A=A, M=M, R=R)
    op = MaskedScatterFwdOp(**call.arguments())
    lead, run_len = mask_runs(tuple(A), tuple(M))
    spec = MaskedScatterCall(
        run_len=run_len, dtype=getattr(torch, dtype), device=torch.device(run_device())
    )
    cfg = op.kernel_for("masked_scatter", lambda: spec).config
    on_path = _ON_PATH[request.node.callspec.id]
    assert on_path(cfg, math.prod(A[:lead]), run_len, spec.dtype.itemsize), cfg
