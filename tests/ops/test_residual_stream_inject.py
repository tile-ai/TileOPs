"""Weighted branch injection into residual streams."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.elementwise import AddFwdOp, MulFwdOp
from tileops.sequence_modeling import ResidualStreamInjectFwdOp
from tileops.validation.workloads.sequence_modeling.residual_stream_inject import (
    ResidualStreamInjectWorkload,
)
from tileops.validation.workloads.workload_base import manifest_call

register_compile_contract(ResidualStreamInjectFwdOp)


def _case(tokens=17, streams=4, hidden=2560):
    return ResidualStreamInjectWorkload(
        manifest_call("ResidualStreamInjectFwdOp", T=tokens, S=streams, D=hidden)
    )


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_residual_stream_inject():
    workload = _case()
    op = ResidualStreamInjectFwdOp()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs, runs=torch.compile(op, fullgraph=True))
    assert_op_owns_graph_nodes(op, *inputs)
    check_replay(workload, op, fresh=tuple(x * 0.5 for x in inputs))


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "length,hidden",
    [
        pytest.param(513, 516, marks=pytest.mark.smoke, id="partial-tile"),
        # The last token straddles the signed 32-bit element boundary at Flash-Next width.
        pytest.param(2**31 // (4 * 2560) + 1, 2560, marks=pytest.mark.full, id="wide-offset"),
    ],
)
def test_residual_stream_inject_rounding(length, hidden):
    """A product near one cancels exactly only when rounded before the addition."""
    op = ResidualStreamInjectFwdOp()
    mul, add = MulFwdOp(), AddFwdOp()
    for tokens in (1, length):
        x, y, a = _case(tokens, hidden=hidden).gen_inputs()
        x[0, 0, 0] = -1
        y[0, 0] = 1 + 1 / 128
        a[0, 0, 0] = 1 - 1 / 128
        output = op(x, y, a)
        # Bound the reference temporaries while checking every element of the full output.
        for start in range(0, tokens, 8192):
            part = slice(start, start + 8192)
            expected = add(x[part], mul(a[part], y[part].unsqueeze(1)))
            assert torch.equal(output[part].view(torch.int16), expected.view(torch.int16))
    assert len(op._entries_built("inject")) == 1


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "streams,hidden",
    [pytest.param(2, 2560, marks=pytest.mark.smoke), pytest.param(4, 513, marks=pytest.mark.full)],
)
def test_residual_stream_inject_refusal(streams, hidden):
    with pytest.raises(OpNotAvailableError, match="four streams"):
        ResidualStreamInjectFwdOp()(*_case(streams=streams, hidden=hidden).gen_inputs())
