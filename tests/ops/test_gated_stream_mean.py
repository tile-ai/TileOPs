"""Sigmoid-gated mean across residual streams."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.elementwise import MulFwdOp, SigmoidFwdOp
from tileops.reduction import MeanFwdOp
from tileops.sequence_modeling import GatedStreamMeanFwdOp
from tileops.validation.workloads.sequence_modeling.gated_stream_mean import GatedStreamMeanWorkload
from tileops.validation.workloads.workload_base import manifest_call

register_compile_contract(GatedStreamMeanFwdOp)


def _case(tokens=17, streams=4, hidden=2560):
    return GatedStreamMeanWorkload(
        manifest_call("GatedStreamMeanFwdOp", T=tokens, S=streams, D=hidden)
    )


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_gated_stream_mean():
    workload = _case()
    op = GatedStreamMeanFwdOp()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs, runs=torch.compile(op, fullgraph=True))
    assert_op_owns_graph_nodes(op, *inputs)
    check_replay(workload, op, fresh=tuple(x * 0.5 for x in inputs))


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "tokens,hidden",
    [
        pytest.param(513, 516, marks=pytest.mark.smoke, id="partial-tile"),
        # The last token straddles the signed 32-bit element offset limit.
        pytest.param(209_716, 2560, marks=pytest.mark.full, id="large-offsets"),
    ],
)
def test_gated_stream_mean_rounding(tokens, hidden):
    """Cancellation in the last row distinguishes the FP32 addition orders."""
    op = GatedStreamMeanFwdOp()
    for count in (1, tokens):
        logits, values = _case(count, hidden=hidden).gen_inputs()
        logits[-1, :, 0] = 0
        values[-1, :, 0] = values.new_tensor([1e8, 1, -1e8, 1])
        actual = op(logits, values)
        # Bound the reference temporaries while checking the entire smoke input.
        logits, values = logits[-513:], values[-513:]
        expected = MeanFwdOp(dim=1)(MulFwdOp()(SigmoidFwdOp()(logits), values))
        assert torch.equal(actual[-513:].view(torch.int16), expected.view(torch.int16))
    assert len(op._entries_built("gated_mean")) == 1


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "streams,hidden",
    [pytest.param(2, 2560, marks=pytest.mark.smoke), pytest.param(4, 513, marks=pytest.mark.full)],
)
def test_gated_stream_mean_refusal(streams, hidden):
    with pytest.raises(OpNotAvailableError, match="four streams"):
        GatedStreamMeanFwdOp()(*_case(streams=streams, hidden=hidden).gen_inputs())
