"""The H200 kernels behind gated_decode calls: selection, tuning and internals."""

import pytest

from tests.ops.gated_decode_helpers import FUSIONS, case
from tests.workload_test_base import check
from tileops import sequence_modeling
from tileops.backend import OpNotAvailableError
from tileops.contracts.sequence_modeling import IndexedAttentionDecodeCall
from tileops.validation.workloads.workload_base import with_written_inputs

pytestmark = pytest.mark.sm90


@pytest.mark.parametrize(
    "name,dimensions,reason",
    [
        *[(name, {"B": 2}, "single-token") for name in sorted(FUSIONS)],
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
    workload, op = case(name, **dimensions)
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_indexed_attention_decode_dynamic_capacity():
    """Changing only the cache capacity must reuse the compiled entry."""
    name = "IndexedAttentionDecodeFwdOp"
    op = sequence_modeling.IndexedAttentionDecodeFwdOp()
    for capacity in (513, 4097):
        workload, _ = case(name, row_index=1, C=capacity)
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
