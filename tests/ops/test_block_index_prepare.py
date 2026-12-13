"""Device positions, ring updates and graph replay through the public preparation op."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.workload_test_base import check
from tileops.attention import BlockIndexPrepareFwdOp
from tileops.backend import OpNotAvailableError
from workloads.attention.block_index_prepare import (
    BlockIndexPrepareCall,
    block_index_prepare_result,
)
from workloads.workload_base import manifest_call


def _workload(batch=1, heads=4, dim=128, ratio=4, keys=1032, rotary=64, position=511):
    return BlockIndexPrepareCall(
        manifest_call(
            "BlockIndexPrepareFwdOp",
            {"W": "float32"},
            B=batch,
            H=heads,
            D=dim,
            C=ratio,
            N=keys,
            P=max(4, ratio * keys),
            R=rotary,
            position=position,
        )
    )


def _check(workload, op, inputs):
    check(workload, op, *inputs, runs=lambda *args: block_index_prepare_result(op, *args))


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
    workload = _workload(
        batch=len(positions), heads=heads, rotary=rotary, keys=keys, position=positions[0]
    )
    inputs = workload.gen_inputs()
    inputs[4].copy_(inputs[4].new_tensor(positions))
    _check(workload, BlockIndexPrepareFwdOp(), inputs)


@pytest.mark.smoke
def test_block_index_prepare_tuned():
    workload = _workload()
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
    workload = _workload(batch=batch, keys=keys, position=13)
    inputs = workload.gen_inputs()
    original = tuple(x.clone() for x in inputs)
    op = BlockIndexPrepareFwdOp()
    graph = CapturedGraph((lambda *args: block_index_prepare_result(op, *args), inputs))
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
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("heads,dim,ratio", [(17, 128, 4), (4, 64, 4), (4, 128, 8)])
def test_block_index_prepare_refuses_unserved_geometry(heads, dim, ratio):
    inputs = _workload(heads=heads, dim=dim, ratio=ratio).gen_inputs()
    with pytest.raises(OpNotAvailableError, match="dimension 128"):
        BlockIndexPrepareFwdOp()(*inputs)


@pytest.mark.smoke
@pytest.mark.parametrize("argument", [0, 1, 2, 3, 6, 7])
def test_block_index_prepare_rejects_wrong_dtype(argument):
    inputs = list(_workload().gen_inputs())
    inputs[argument] = inputs[argument].float()
    with pytest.raises(ValueError, match="bfloat16"):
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
        workload = _workload(batch=batch, keys=keys, position=3)
        _check(workload, op, workload.gen_inputs())
        (kernel,) = op.iter_kernels()
        if generation is None:
            generation = kernel._generation
            programs = tuple(generation.programs.values())
        else:
            assert kernel._generation is generation
            assert tuple(generation.programs.values()) == programs


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_index_prepare_rotary_table_dtype(dtype):
    workload = _workload()
    inputs = list(workload.gen_inputs())
    inputs[5] = inputs[5].to(dtype)
    _check(workload, BlockIndexPrepareFwdOp(), inputs)
