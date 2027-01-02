"""The H200 kernels behind indexed_fp8_expert calls: selection, tuning and internals."""

import pytest

from tests.ops.indexed_fp8_expert_helpers import INDEXED_EXPERT_WORKLOADS
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.contracts.moe import IndexedExpertFP8Call
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.moe.indexed_expert_fp8 import (
    IndexedExpertDownFP8Kernel,
    IndexedExpertGateUpFP8Kernel,
)

_BOTH = pytest.mark.parametrize("op_cls", list(INDEXED_EXPERT_WORKLOADS))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
@_BOTH
def test_the_op_refuses_more_than_one_token(op_cls) -> None:
    """The manifest admits any token count; no in-tree implementation serves more than one."""
    workload = INDEXED_EXPERT_WORKLOADS[op_cls](
        manifest_call(op_cls.__name__, T=2, E=8, K=3, H=640, F=640)
    )
    with pytest.raises(OpNotAvailableError, match="one token"):
        check(workload, op_cls(**workload.arguments()), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize("kernel", [IndexedExpertGateUpFP8Kernel, IndexedExpertDownFP8Kernel])
def test_the_kernels_refuse_what_they_do_not_serve(kernel) -> None:
    def refusal(smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90], **change):
        fields = dict(num_tokens=1, top_k=8, num_experts=8, hidden_size=256, ffn_size=384)
        return kernel.refusal(
            IndexedExpertFP8Call(
                **{**fields, **change}, arch=90, sm_count=132, smem_budget=smem_budget
            )
        )

    assert refusal() is None
    assert "one token" in refusal(num_tokens=2)
    assert "multiples of 128" in refusal(hidden_size=320)
    assert "multiples of 128" in refusal(ffn_size=320)
    assert "shared memory" in refusal(smem_budget=16 * 1024)
    assert kernel.supported_archs == [90]
