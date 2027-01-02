import math

import pytest
import torch

from tests.workload_test_base import check
from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS
from tileops.contracts.indexing import MaskedScatterCall, mask_runs
from tileops.indexing import MaskedScatterFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.indexing import MaskedScatterWorkload
from tileops.validation.workloads.workload_base import manifest_call

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
# One case per dtype and per path: whole rows a block with the block offset read from the
# mask, column tiles of a row wider than a block with a tail, a row width off the 16-byte
# vector, broadcasts, and an elementwise mask past 4 * block_runs * run_len * itemsize runs
# (4 * 2048 * 1 * 2 = 16384 for bf16), which reads the block offset from a count pass.
_CASES = (
    pytest.param(
        [96, 2560],
        [96, 1],
        [96, 2560],
        "bfloat16",
        marks=[_SMOKE, pytest.mark.packaging(family="indexing")],
        id="bf16-rows",
    ),
    pytest.param([40, 4096], [40, 1], [50, 4096], "float16", marks=_SMOKE, id="fp16-rows"),
    pytest.param([33, 4096], [33, 1], [33 * 4096], "float32", marks=_SMOKE, id="fp32-rows"),
    pytest.param([16385], [16385], [16385], "bfloat16", marks=_FULL, id="counted-elements"),
    pytest.param([3, 20000], [3, 1], [3, 20000], "float32", marks=_FULL, id="col-tiles"),
    pytest.param([9, 7], [9, 1], [70], "float32", marks=_FULL, id="odd-width"),
    pytest.param([1, 64], [12, 1], [12 * 64], "bfloat16", marks=_FULL, id="input-broadcast"),
    pytest.param(
        [6, 5, 64], [5, 1], [6 * 5 * 64], "float16", marks=_FULL, id="mask-lead-broadcast"
    ),
    # A run of more than 65535 column tiles, the grid's y limit, takes several passes.
    pytest.param(
        [1, 65535 * 16384 + 24],
        [1, 1],
        [65535 * 16384 + 24],
        "float16",
        marks=_FULL,
        id="widest-run",
    ),
)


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


@pytest.mark.parametrize("A, M, R, dtype", _CASES)
def test_masked_scatter(A, M, R, dtype) -> None:
    call = manifest_call("MaskedScatterFwdOp", {"T": dtype}, A=A, M=M, R=R)
    op = MaskedScatterFwdOp(**call.arguments())
    workload = MaskedScatterWorkload(call)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "A, M, R, dtype",
    # Smoke: reading a config allocates and launches nothing.
    [
        pytest.param(*case.values, marks=_SMOKE, id=case.id)
        for case in _CASES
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


@pytest.mark.smoke
def test_masked_scatter_counts_nonzero_mask_bytes() -> None:
    """A bool stored as a byte other than 1 counts once, as torch reads a row mask."""
    # Two float32 rows a block: the blocks past the first read 16-byte chunks of mask bytes.
    pattern = torch.tensor([2, 1, 0, 3], dtype=torch.uint8, device=run_device())
    bytes_ = pattern.repeat(10)
    call = manifest_call(
        "MaskedScatterFwdOp", {"T": "float32"}, A=[40, 4096], M=[40, 1], R=[30, 4096]
    )
    workload = MaskedScatterWorkload(call)
    input, _, source = workload.gen_inputs()
    check(workload, MaskedScatterFwdOp(), input, bytes_.view(torch.bool).view(40, 1), source)
