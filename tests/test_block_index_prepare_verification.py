"""CPU checks for writes outside the block indexer's active cache rows."""

import pytest

from tests.workload_test_base import accepts
from tileops.validation.workloads.attention.block_index_prepare import BlockIndexPrepareCall
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call


@pytest.mark.smoke
@pytest.mark.parametrize("cache", ["raw_ring", "block_keys"])
def test_block_index_prepare_rejects_stray_cache_writes(cache):
    # Position 5 writes ring slot 1 and leaves every completed block alone.
    call = manifest_call(
        "BlockIndexPrepareFwdOp", {"W": "float32"}, B=1, H=4, D=128, C=4, N=2, P=8, R=64, position=5
    )
    workload = BlockIndexPrepareCall(call, device="cpu")
    inputs = workload.gen_inputs()
    inputs[6].zero_()
    inputs[7].zero_()
    expected = workload.ref_program(*inputs)
    assert accepts(workload, inputs, expected)

    # Changing only the sign bit of zero passes even a zero-tolerance numerical check.
    got = tuple(t.clone() for t in expected)
    index = 4 if cache == "raw_ring" else 5
    got[index][0, 0, 0] = -0.0
    assert not accepts(workload, inputs, got)

    # In the real op the observed caches alias the inputs mutated after verification starts.
    evidence = workload.verification(*inputs)
    inputs[6].copy_(got[4])
    inputs[7].copy_(got[5])
    with pytest.raises(AssertionError):
        compare_outputs((*got[:4], inputs[6], inputs[7]), expected, evidence)
