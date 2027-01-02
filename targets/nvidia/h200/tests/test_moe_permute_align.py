"""The H200 kernels behind moe_permute_align calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops._ops.moe import MoEPermuteAlignFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.moe import MoEPermuteAlignWorkload
from tileops.validation.workloads.workload_base import manifest_call


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "num_experts",
    [pytest.param(128, marks=pytest.mark.smoke), pytest.param(384, marks=pytest.mark.full)],
)
def test_sparse_routes_across_expert_blocks(num_experts) -> None:
    from tileops._kernels.build_target import building_on
    from tileops.backend import BUILTIN
    from tileops_nvidia_h200.moe.permute_align import _make_sparse_routes_kernel

    # The first expert spans two blocks. Other active experts belong to different CTAs.
    ids = torch.tensor(
        [1] * 65 + [num_experts // 2] * 33 + [num_experts - 1] * 31,
        dtype=torch.int32,
        device=run_device(),
    )
    workload = MoEPermuteAlignWorkload(
        manifest_call("MoEPermuteAlignFwdOp", T=129, K=1, num_experts=num_experts, block_size=64)
    )
    op = MoEPermuteAlignFwdOp(num_experts, 64, target=BUILTIN)
    check(workload, op, ids.view(-1, 1))
    (kernel,) = op.iter_kernels()
    with building_on(ids.device):
        assert kernel._fused_fn is _make_sparse_routes_kernel(129, num_experts)
