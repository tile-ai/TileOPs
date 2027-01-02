"""The H200 kernels behind block_index_prepare calls: selection, tuning and internals."""

import pytest

from tests.ops.block_index_prepare_helpers import block_index_workload
from tests.workload_test_base import check
from tileops.attention import BlockIndexPrepareFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.workload_base import with_written_inputs


def _check(workload, op, inputs):
    check(workload, op, *inputs, runs=with_written_inputs(op))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("heads,dim,ratio", [(17, 128, 4), (4, 64, 4), (4, 128, 8)])
def test_block_index_prepare_refuses_unserved_geometry(heads, dim, ratio):
    inputs = block_index_workload(heads=heads, dim=dim, ratio=ratio).gen_inputs()
    with pytest.raises(OpNotAvailableError, match="dimension 128"):
        BlockIndexPrepareFwdOp()(*inputs)


@pytest.mark.parametrize(
    "shapes",
    [
        pytest.param(((1, 1032), (1, 1032)), marks=pytest.mark.smoke, id="repeat"),
        pytest.param(((1, 1032), (3, 129), (2, 7)), marks=pytest.mark.full, id="dynamic"),
    ],
)
@pytest.mark.in_tree_kernels
def test_block_index_prepare_dynamic_batch_capacity_and_table(shapes):
    op = BlockIndexPrepareFwdOp()
    generation = None
    for batch, keys in shapes:
        workload = block_index_workload(batch=batch, keys=keys, position=3)
        _check(workload, op, workload.gen_inputs())
        (kernel,) = op.iter_kernels()
        if generation is None:
            generation = kernel._generation
            programs = tuple(generation.programs.values())
        else:
            assert kernel._generation is generation
            assert tuple(generation.programs.values()) == programs
