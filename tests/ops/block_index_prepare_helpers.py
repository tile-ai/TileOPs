"""The call and the check the block-index tests of the op and of its H200 kernel share."""

from tests.workload_test_base import check
from tileops.validation.workloads.attention.block_index_prepare import (
    BlockIndexPrepareCall,
)
from tileops.validation.workloads.workload_base import manifest_call, with_written_inputs


def block_index_workload(batch=1, heads=4, dim=128, ratio=4, keys=1032, rotary=64, position=511):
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


def check_block_index(workload, op, inputs):
    check(workload, op, *inputs, runs=with_written_inputs(op))
