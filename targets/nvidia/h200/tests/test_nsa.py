"""The H200 kernels behind nsa calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.nsa_helpers import WIDE_HEADS, wide_heads_workload
from tests.workload_test_base import check
from tileops.attention import NSACompressedVarlenFwdOp, NSATopKVarlenFwdOp, NSAVarlenFwdOp
from tileops.backend import BUILTIN, OpNotAvailableError
from tileops.validation.workloads.attention.nsa import (
    NSACompressedFwdWorkload,
    NSAFwdWorkload,
    NSATopKWorkload,
)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_nsa_varlen_preserves_running_max_across_selected_blocks() -> None:
    """Earlier selected blocks with much larger logits than later blocks keep the running
    maximum monotone in ``NSAFwdVarlenKernel`` so ``make_online_softmax`` never overflows."""
    # Head dim 72 is off a multiple of 16, leaving the TMA and gather kernels so the general
    # NSAFwdVarlenKernel runs on every architecture.
    workload = NSAFwdWorkload(1, 16, 64, 72, False, 0.25, 32, 16, 2, torch.float16, [64])
    q, k, v, block_indices, block_counts, cu_seqlens, token_indices = workload.gen_inputs()
    block_counts.fill_(2)
    block_indices[..., 0] = 0
    block_indices[..., 1] = 1
    # Block 0 sits at +103.9 log2 and block 1 at -103.9 log2, so dropping the running
    # maximum overflows exp2(+207.8) to inf -> NaN.
    q.fill_(2.0)
    k.fill_(-2.0)
    k[:32].fill_(2.0)
    v.fill_(-1.0)
    v[:32].fill_(1.0)

    op = NSAVarlenFwdOp(is_causal=False, sm_scale=0.25, block_size=32, target=BUILTIN)
    check(workload, op, q, k, v, block_indices, block_counts, cu_seqlens, token_indices)
    assert [type(kernel).__name__ for kernel in op.iter_kernels()] == ["NSAFwdVarlenKernel"]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_nsa_varlen_heads_past_grid_y_limit_are_refused() -> None:
    """More heads than a grid's y axis holds reach no kernel: the call is refused."""
    heads = 65536
    workload = NSAFwdWorkload(1, heads, 4, 16, True, 0.25, 4, 1, 1, torch.bfloat16, [4])
    op = NSAVarlenFwdOp(sm_scale=0.25, block_size=4)
    with pytest.raises(OpNotAvailableError, match="65535 blocks"):
        op(*workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("heads", "selected_block_num", "reason"),
    [(12, None, "16-row MMA"), (12, 8, "16-row MMA"), (80, 48, "at most block_size=32")],
    ids=["compressed-group", "topk-group", "topk-pool"],
)
def test_nsa_unserved_call_is_refused(
    heads: int, selected_block_num: "int | None", reason: str
) -> None:
    """A query group or selection no kernel serves is refused before anything is built.

    Every head shares one KV head. Without ``selected_block_num`` the call is the compression
    forward, else the top-k selection.
    """
    if selected_block_num is None:
        workload = NSACompressedFwdWorkload(1, 64, heads, 128, 128, heads, 0.1, 32, torch.float16)
        op = NSACompressedVarlenFwdOp(sm_scale=0.1, block_size=32)
    else:
        workload = NSATopKWorkload(
            1, 64, heads, 64, heads, 0.125, selected_block_num, 32, torch.float16
        )
        op = NSATopKVarlenFwdOp(
            sm_scale=0.125, selected_block_num=selected_block_num, block_size=32
        )
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())
    for interface in type(op).interfaces:
        assert not op._entries_built(interface)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_nsa_varlen_scale_past_float32_is_refused() -> None:
    """A finite scale whose float32 root of 2 * scale * log2(e) does not exist reaches no
    kernel: the call is refused, not answered wrong."""
    workload = wide_heads_workload([16], None, 1e308, 4)
    op = NSAVarlenFwdOp(sm_scale=1e308, block_size=WIDE_HEADS["block_size"])
    with pytest.raises(OpNotAvailableError, match="no normal float32 root"):
        op(*workload.gen_inputs())
