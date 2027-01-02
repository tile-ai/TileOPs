"""The H200 kernels behind sampling calls: selection, tuning and internals."""

import pytest
import torch

from tileops.sampling import (
    TopKTopPMaskFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.sampling import (
    top_k_mask_verification,
    top_k_top_p_mask,
    top_p_mask_verification,
)


def _wide_row(vocab: int):
    device = run_device()
    logits = torch.randn(1, vocab, device=device, dtype=torch.bfloat16)
    return logits, torch.ones(1, dtype=torch.int32, device=device)


@pytest.mark.smoke
@pytest.mark.sm89
@pytest.mark.in_tree_kernels
def test_top_k_mask_refuses_a_row_one_cta_cannot_hold():
    """Thread block clusters start at SM90, so on SM89 a row wider than one CTA holds is
    refused before anything is built."""
    op = TopKTopPMaskFwdOp()
    with pytest.raises(ValueError, match="supports rows of at most"):
        op(*_wide_row(1 << 19))
    for interface in TopKTopPMaskFwdOp.interfaces:
        assert not op._entries_built(interface)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_top_k_top_p_mask_refuses_a_row_it_cannot_hold():
    """A row of 2**19 values is wider than the kernel holds on any architecture, so it is
    refused before anything is built."""
    op = TopKTopPMaskFwdOp()
    p = torch.full((1,), 0.9, device=run_device())
    with pytest.raises(ValueError, match="supports rows of at most"):
        op(*_wide_row(1 << 19), p)
    for interface in TopKTopPMaskFwdOp.interfaces:
        assert not op._entries_built(interface)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "top_k, top_p, built",
    [
        pytest.param(True, False, {"top_k_mask_fwd"}, id="k-only"),
        pytest.param(False, True, {"top_p_mask_fwd"}, id="p-only"),
        pytest.param(True, True, {"top_k_top_p_mask_fwd"}, id="both"),
        pytest.param(False, False, set(), id="neither"),
    ],
)
def test_top_k_top_p_mask_runs_the_kernel_of_the_filters_it_is_given(top_k, top_p, built):
    """Each filter alone runs its own kernel and both run the pair's; with neither, the logits
    come back as a copy and no kernel is built."""
    device = run_device()
    logits = torch.randn(4, 4096, device=device, dtype=torch.bfloat16)
    k = torch.tensor([1, 50, 4096, 4103], dtype=torch.int32, device=device) if top_k else None
    p = torch.tensor([0.95, 0.9, 0.7, 0.5], device=device) if top_p else None
    op = TopKTopPMaskFwdOp()
    out = op(logits, k, p)
    assert {i for i in op.interfaces if op._entries_built(i)} == built
    assert out.data_ptr() != logits.data_ptr()
    if p is None:
        verification = top_k_mask_verification(logits)
    else:
        verification = top_p_mask_verification(logits, p, k=k)
    compare_outputs(out, top_k_top_p_mask(logits, k, p), verification)
