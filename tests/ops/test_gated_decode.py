"""Public decoder fusions, their storage boundaries and captured state updates."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import check
from tileops import sequence_modeling
from tileops.backend import OpNotAvailableError
from tileops.manifest import load_manifest
from workloads.calls.gated_decode import WORKLOADS
from workloads.sequence_modeling.gated_decode import gated_delta_net_result
from workloads.workload_base import manifest_call

pytestmark = pytest.mark.sm90

for name in WORKLOADS:
    register_compile_contract(getattr(sequence_modeling, name))


def _case(name, row_index=0):
    row = dict(load_manifest()[name]["workloads"][row_index])
    row.pop("label")
    call = manifest_call(name, **row)
    workload = WORKLOADS[name](call)
    op = getattr(sequence_modeling, name)(**workload.arguments())
    return workload, op


@pytest.mark.parametrize("row_index", range(3))
@pytest.mark.parametrize("name", sorted(WORKLOADS))
@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(0.02, marks=pytest.mark.smoke),
        pytest.param(1.0, marks=pytest.mark.full),
    ],
)
def test_gated_decode_reference(name, scale, row_index):
    workload, op = _case(name, row_index)
    if scale == 1.0:
        op.request_tune()
    inputs = list(workload.gen_inputs())
    inputs[0].mul_(scale)
    run = (lambda *args: gated_delta_net_result(op, *args)) if "DeltaNet" in name else op
    check(workload, op, *inputs, runs=run)


@pytest.mark.parametrize(
    "name,dimensions",
    [
        pytest.param(
            "GatedResidualMixFwdOp", {"D": 512, "R": 64}, id="mix-minimum", marks=pytest.mark.smoke
        ),
        pytest.param(
            "GatedResidualMixFwdOp", {"D": 4096, "R": 512}, id="mix-maximum", marks=pytest.mark.full
        ),
        pytest.param(
            "GatedResidualProjectionFwdOp",
            {"D": 4, "K": 513, "S": 3},
            id="projection-tail",
            marks=pytest.mark.full,
        ),
        pytest.param(
            "FusedGatedDeltaNetDecodeFwdOp",
            {"D": 264, "P": 772, "C": 512, "H": 2},
            id="gdn-input-tail",
            marks=pytest.mark.full,
        ),
    ],
)
def test_gated_decode_shape_boundaries(name, dimensions):
    row = dict(load_manifest()[name]["workloads"][0])
    row.pop("label")
    row.update(dimensions)
    workload = WORKLOADS[name](manifest_call(name, **row))
    op = getattr(sequence_modeling, name)(**workload.arguments())
    run = (lambda *args: gated_delta_net_result(op, *args)) if "DeltaNet" in name else op
    check(workload, op, *workload.gen_inputs(), runs=run)


@pytest.mark.parametrize("name", sorted(WORKLOADS))
@pytest.mark.smoke
def test_gated_decode_graph(name):
    workload, op = _case(name)
    fresh = tuple(x * 0.5 for x in workload.gen_inputs())
    check_replay(
        workload, op, fresh=fresh, result=gated_delta_net_result if "DeltaNet" in name else None
    )


@pytest.mark.parametrize("name", sorted(WORKLOADS))
@pytest.mark.smoke
def test_gated_decode_reject_dtype(name):
    workload, op = _case(name)
    inputs = list(workload.gen_inputs())
    inputs[0] = inputs[0].float()
    with pytest.raises((ValueError, TypeError), match="dtype|bfloat16"):
        op(*inputs)


@pytest.mark.parametrize(
    "name,dimensions,reason",
    [
        *[(name, {"B": 2}, "single-token") for name in sorted(WORKLOADS)],
        ("GatedResidualMixFwdOp", {"S": 2}, "four-stream"),
        ("GatedResidualMixFwdOp", {"D": 256}, "multiple of 512"),
        ("GatedResidualMixFwdOp", {"D": 4608}, "up to 4096"),
        ("GatedResidualMixFwdOp", {"R": 32}, "rank divisible by 64"),
        ("GatedResidualMixFwdOp", {"R": 576}, "between 64 and 512"),
        ("FusedGatedDeltaNetDecodeFwdOp", {"D": 260}, "D divisible by eight"),
        (
            "FusedGatedDeltaNetDecodeFwdOp",
            {"H": 3, "C": 640, "P": 1030},
            "even H",
        ),
        (
            "FusedGatedDeltaNetDecodeFwdOp",
            {"K": 64, "C": 5120, "P": 8288},
            "K=128",
        ),
        ("GatedResidualProjectionFwdOp", {"D": 2558}, "D divisible by four"),
        ("MoEResidualMergeFwdOp", {"D": 2432}, "D divisible by 256"),
    ],
)
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gated_decode_coverage_gap(name, dimensions, reason):
    row = dict(load_manifest()[name]["workloads"][0])
    row.pop("label")
    row.update(dimensions)
    workload = WORKLOADS[name](manifest_call(name, **row))
    op = getattr(sequence_modeling, name)(**workload.arguments())
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())


@pytest.mark.parametrize("name", sorted(WORKLOADS))
@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_gated_decode_compile(name):
    workload, op = _case(name)
    compiled = torch.compile(op, fullgraph=True)
    run = (
        (lambda *args: gated_delta_net_result(compiled, *args)) if "DeltaNet" in name else compiled
    )
    check(workload, op, *workload.gen_inputs(), runs=run)
    assert_op_owns_graph_nodes(op, *workload.gen_inputs())
