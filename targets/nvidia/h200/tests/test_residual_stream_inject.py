"""The H200 kernels behind residual_stream_inject calls: selection, tuning and internals."""

import pytest

from tileops.backend import OpNotAvailableError
from tileops.sequence_modeling import ResidualStreamInjectFwdOp
from tileops.validation.workloads.sequence_modeling.residual_stream_inject import (
    ResidualStreamInjectWorkload,
)
from tileops.validation.workloads.workload_base import manifest_call


def _case(tokens=17, streams=4, hidden=2560):
    return ResidualStreamInjectWorkload(
        manifest_call("ResidualStreamInjectFwdOp", T=tokens, S=streams, D=hidden)
    )


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "streams,hidden",
    [pytest.param(2, 2560, marks=pytest.mark.smoke), pytest.param(4, 513, marks=pytest.mark.full)],
)
def test_residual_stream_inject_refusal(streams, hidden):
    with pytest.raises(OpNotAvailableError, match="four streams"):
        ResidualStreamInjectFwdOp()(*_case(streams=streams, hidden=hidden).gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_residual_stream_inject_serves_every_token_count_from_one_kernel():
    op = ResidualStreamInjectFwdOp()
    for tokens in (1, 513):
        op(*_case(tokens, hidden=516).gen_inputs())
    assert len(op._entries_built("inject")) == 1
