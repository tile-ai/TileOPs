"""Public decoder fusions, their storage boundaries and captured state updates."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tests.cuda_graph_contract import check_replay
from tests.ops.gated_decode_helpers import FUSIONS, case
from tests.workload_test_base import check
from tileops import sequence_modeling
from tileops.moe import SharedExpertMLPFwdOp
from tileops.reduction import MeanFwdOp
from tileops.validation.workloads.workload_base import with_written_inputs

pytestmark = pytest.mark.sm90

for name in FUSIONS:
    register_compile_contract(getattr(sequence_modeling, name))


@pytest.mark.smoke
def test_indexed_attention_decode_padding_and_gate():
    """A masked slot cannot read an unwritten row or hide a subnormal gate."""
    workload, op = case("IndexedAttentionDecodeFwdOp", row_index=2)
    q, k, v, gate, blocks, position, keys, values = workload.gen_inputs()
    q.zero_()
    k.zero_()
    v.fill_(1)
    keys.fill_(torch.nan)
    values.fill_(torch.nan)
    blocks.fill_(-1)
    position.fill_(4)
    gate.fill_(-88)
    inputs = q, k, v, gate, blocks, position, keys, values
    assert op(*inputs).count_nonzero() == 0
    blocks[0, -1] = 1
    actual = op(*inputs)
    expected = torch.sigmoid(gate.float()).bfloat16()
    assert expected.count_nonzero() == expected.numel()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(keys[0, 4], k[0])
    torch.testing.assert_close(values[0, 4], v[0])
    for cache in (keys, values):
        assert cache[:, :4].isnan().all()
        assert cache[:, 5:].isnan().all()


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gated_residual_mix_stream_rounding():
    """Match the unfused four-stream mean at a BF16 rounding midpoint."""
    workload, op = case("GatedResidualMixFwdOp")
    residual, norm_weight, joint, up = workload.gen_inputs()
    for tensor in (norm_weight, joint, up):
        tensor.zero_()
    # RMSNorm rounds back to the input in BF16 and zero logits give a gate of 1/2.
    residual.fill_(1)
    residual.view(4, -1)[:, 0] = residual.new_tensor([5 * 2**-26, 2**-8, -0.5, 1.5])
    expected = MeanFwdOp(dim=1)(residual.view(1, 4, -1) * 0.5)
    actual, _ = op(residual, norm_weight, joint, up)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_indexed_moe_references_route_each_token():
    workload, _ = case("IndexedMoEResidualFwdOp", row_index=2, B=2)
    x, gate_up, down, weights, ids, shared, logits, residual = workload.gen_inputs()
    # Give each token a different input and expert, with no shared or residual contribution.
    for tensor in (x, gate_up, down, shared, logits, residual):
        tensor.zero_()
    x[0, 0], x[1, 0] = 1, 2
    ids[0, 0], ids[1, 0] = 0, 1
    # SiLU(32) and SiLU(64) round to their inputs. The single route has weight one.
    gate_up[:2, 0, 0] = 32
    gate_up[:2, down.shape[-1], 0] = 1
    down[0, 0, 0], down[1, 0, 0] = 1, 3
    expected = torch.zeros_like(x)
    expected[0, 0], expected[1, 0] = 32, 384
    for program in (workload.ref_program, workload.torch_program):
        actual = program(x, gate_up, down, weights, ids, shared, logits, residual)
        torch.testing.assert_close(actual, expected.repeat(1, logits.shape[1]), rtol=0, atol=0)


@pytest.mark.smoke
def test_indexed_moe_shared_rounding():
    """Exercise a shared SwiGLU product on a BF16 rounding boundary."""
    workload, op = case("IndexedMoEResidualFwdOp", row_index=2)
    x, gate_up, down, weights, ids, shared, logits, residual = workload.gen_inputs()
    for tensor in (x, gate_up, down, shared, logits, residual):
        tensor.zero_()
    x[0, 0] = 1
    gate_up[-1, 0, 0] = 0.78515625
    gate_up[-1, down.shape[-1], 0] = 0.2177734375
    down[-1, 0, 0] = 1
    expected = SharedExpertMLPFwdOp()(x, gate_up[-1], down[-1])
    # Zero logits give the shared expert a factor of 1/2 and unit injection.
    actual = op(x, gate_up, down, weights, ids, shared, logits, residual)
    expected = (expected * 0.5).repeat(1, logits.shape[1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("row_index", range(3))
@pytest.mark.parametrize("name", sorted(FUSIONS))
@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(0.02, marks=pytest.mark.smoke),
        pytest.param(1.0, marks=pytest.mark.full),
    ],
)
def test_gated_decode_reference(name, scale, row_index):
    workload, op = case(name, row_index)
    if scale == 1.0:
        op.request_tune()
    inputs = list(workload.gen_inputs())
    inputs[0].mul_(scale)
    check(workload, op, *inputs, runs=with_written_inputs(op))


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
    workload, op = case(name, **dimensions)
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


@pytest.mark.parametrize("name", sorted(FUSIONS))
@pytest.mark.smoke
def test_gated_decode_graph(name):
    workload, op = case(name)
    fresh = tuple(x * 0.5 if x.is_floating_point() else x.flip(-1) for x in workload.gen_inputs())
    if name == "IndexedAttentionDecodeFwdOp":
        # Flipping a one-element position leaves it unchanged. Move the cache write
        # to a different partial block on replay.
        fresh[5].sub_(2)
    check_replay(workload, op, fresh=fresh)


@pytest.mark.parametrize("name", sorted(FUSIONS))
@pytest.mark.smoke
def test_gated_decode_reject_dtype(name):
    workload, op = case(name)
    inputs = list(workload.gen_inputs())
    inputs[0] = inputs[0].float()
    with pytest.raises((ValueError, TypeError), match="dtype|bfloat16"):
        op(*inputs)


@pytest.mark.parametrize("name", sorted(FUSIONS))
@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_gated_decode_compile(name):
    workload, op = case(name)
    compiled = torch.compile(op, fullgraph=True)
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op, compiled))
    assert_op_owns_graph_nodes(op, *workload.gen_inputs())
