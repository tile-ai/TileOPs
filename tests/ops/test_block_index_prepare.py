"""Device positions, ring updates and graph replay through the public preparation op."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.ops.block_index_prepare_helpers import block_index_workload
from tests.workload_test_base import check
from tileops.attention import BlockIndexPrepareFwdOp
from tileops.validation.workloads.workload_base import with_written_inputs


def _check(workload, op, inputs):
    check(workload, op, *inputs, runs=with_written_inputs(op))


@pytest.mark.parametrize(
    "heads,rotary,keys,positions",
    [
        *(
            pytest.param(4, 64, 1032, [p], marks=pytest.mark.smoke, id=f"position-{p}")
            for p in (0, 1, 2, 3, 510, 511, 512, 4095)
        ),
        pytest.param(1, 32, 0, [0, 1, 2, 0], marks=pytest.mark.full),
        pytest.param(3, 64, 7, [0, 1, 2, 3], marks=pytest.mark.full),
        pytest.param(16, 128, 129, [0, 1, 2, 3], marks=pytest.mark.full),
    ],
)
def test_block_index_prepare_phases(heads, rotary, keys, positions):
    workload = block_index_workload(
        batch=len(positions), heads=heads, rotary=rotary, keys=keys, position=positions[0]
    )
    inputs = workload.gen_inputs()
    inputs[4].copy_(inputs[4].new_tensor(positions))
    _check(workload, BlockIndexPrepareFwdOp(), inputs)


@pytest.mark.smoke
def test_block_index_prepare_tuned():
    workload = block_index_workload()
    op = BlockIndexPrepareFwdOp()
    op.request_tune()
    _check(workload, op, workload.gen_inputs())


@pytest.mark.parametrize(
    "batch,keys",
    [pytest.param(1, 1032, marks=pytest.mark.smoke), pytest.param(2, 129, marks=pytest.mark.full)],
)
@pytest.mark.sm90
@pytest.mark.cuda_graph(op="BlockIndexPrepareFwdOp")
def test_block_index_prepare_graph_updated_positions_and_inputs(batch, keys):
    workload = block_index_workload(batch=batch, keys=keys, position=13)
    inputs = workload.gen_inputs()
    original = tuple(x.clone() for x in inputs)
    op = BlockIndexPrepareFwdOp()
    graph = CapturedGraph((with_written_inputs(op), inputs))
    for position in (0, 1, 2, 3, 127, 128, 511, 512):
        fresh = tuple(x.clone() for x in original)
        fresh[0].neg_()
        fresh[1].mul_(0.5)
        for index in (2, 3, 5, 6, 7):
            fresh[index].neg_()
        fresh[4].copy_(fresh[4].new_tensor([max(0, position - b) for b in range(batch)]))
        graph.renew(fresh)
        graph.replay()
        check(workload, op, *fresh, runs=lambda *_: graph.outputs[0])


@pytest.mark.smoke
@pytest.mark.parametrize("argument", [0, 1, 2, 3, 6, 7])
def test_block_index_prepare_rejects_wrong_dtype(argument):
    inputs = list(block_index_workload().gen_inputs())
    inputs[argument] = inputs[argument].float()
    with pytest.raises(ValueError, match="bfloat16"):
        BlockIndexPrepareFwdOp()(*inputs)


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_index_prepare_rotary_table_dtype(dtype):
    workload = block_index_workload()
    inputs = list(workload.gen_inputs())
    inputs[5] = inputs[5].to(dtype)
    _check(workload, BlockIndexPrepareFwdOp(), inputs)
