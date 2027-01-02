"""Public decoder fusions, their storage boundaries and captured state updates."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import check
from tileops import sequence_modeling
from tileops.backend import OpNotAvailableError
from tileops.contracts.sequence_modeling import IndexedAttentionDecodeCall
from tileops.manifest import load_manifest
from tileops.moe import SharedExpertMLPFwdOp
from tileops.reduction import MeanFwdOp
from tileops.validation.workloads.calls import call_workload
from tileops.validation.workloads.workload_base import manifest_call, with_written_inputs

pytestmark = pytest.mark.sm90

# The gated decoder fusions among the sequence_modeling ops.
_FUSIONS = (
    "IndexedAttentionDecodeFwdOp",
    "IndexedMoEResidualFwdOp",
    "FusedGatedDeltaNetDecodeFwdOp",
    "GatedResidualMixFwdOp",
    "GatedResidualProjectionFwdOp",
    "MoEResidualMergeFwdOp",
)

for name in _FUSIONS:
    register_compile_contract(getattr(sequence_modeling, name))


def _case(name, row_index=0, **dimensions):
    row = dict(load_manifest()[name]["workloads"][row_index])
    row.pop("label")
    row.update(dimensions)
    workload = call_workload(name)(manifest_call(name, **row))
    return workload, getattr(sequence_modeling, name)(**workload.arguments())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_indexed_attention_decode_dynamic_capacity():
    """Changing only the cache capacity must reuse the compiled entry."""
    name = "IndexedAttentionDecodeFwdOp"
    op = sequence_modeling.IndexedAttentionDecodeFwdOp()
    for capacity in (513, 4097):
        workload, _ = _case(name, row_index=1, C=capacity)
        check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))
    assert len(op._entries_built("indexed")) == 1
    assert op.roof_key() == "tensor_core.bf16"


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_indexed_attention_decode_cache_offset_limit():
    """Exercise dispatch without allocating the two 4 GiB caches."""
    op = sequence_modeling.IndexedAttentionDecodeFwdOp()
    call = IndexedAttentionDecodeCall(
        batch=1, heads=24, kv_heads=2, dim=256, slots=513, capacity=2**22
    )
    with pytest.raises(OpNotAvailableError, match="32-bit KV element offsets"):
        op.key_for("indexed", call)


@pytest.mark.smoke
def test_indexed_attention_decode_padding_and_gate():
    """A masked slot cannot read an unwritten row or hide a subnormal gate."""
    workload, op = _case("IndexedAttentionDecodeFwdOp", row_index=2)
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
    workload, op = _case("GatedResidualMixFwdOp")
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
    workload, _ = _case("IndexedMoEResidualFwdOp", row_index=2, B=2)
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
    workload, op = _case("IndexedMoEResidualFwdOp", row_index=2)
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
@pytest.mark.parametrize("name", sorted(_FUSIONS))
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
    workload, op = _case(name, **dimensions)
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


@pytest.mark.parametrize("name", sorted(_FUSIONS))
@pytest.mark.smoke
def test_gated_decode_graph(name):
    workload, op = _case(name)
    fresh = tuple(x * 0.5 if x.is_floating_point() else x.flip(-1) for x in workload.gen_inputs())
    if name == "IndexedAttentionDecodeFwdOp":
        # Flipping a one-element position leaves it unchanged. Move the cache write
        # to a different partial block on replay.
        fresh[5].sub_(2)
    check_replay(workload, op, fresh=fresh)


@pytest.mark.parametrize("name", sorted(_FUSIONS))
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
        *[(name, {"B": 2}, "single-token") for name in sorted(_FUSIONS)],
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
        ("IndexedAttentionDecodeFwdOp", {"D": 128}, "head dimension 256"),
        ("IndexedAttentionDecodeFwdOp", {"K": 16}, "selected block slots"),
        ("IndexedAttentionDecodeFwdOp", {"K": 514}, "selected block slots"),
        ("IndexedMoEResidualFwdOp", {"D": 2432}, "D divisible by 256"),
        ("IndexedMoEResidualFwdOp", {"F": 192}, "F divisible by 128"),
        ("MoEResidualMergeFwdOp", {"D": 2432}, "D divisible by 256"),
    ],
)
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gated_decode_coverage_gap(name, dimensions, reason):
    workload, op = _case(name, **dimensions)
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())


@pytest.mark.parametrize("name", sorted(_FUSIONS))
@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_gated_decode_compile(name):
    workload, op = _case(name)
    compiled = torch.compile(op, fullgraph=True)
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op, compiled))
    assert_op_owns_graph_nodes(op, *workload.gen_inputs())
