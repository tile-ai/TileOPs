"""GatedPoolCompressFwdOp on the H200 kernel: what only its fast math does."""

import pytest
import torch

from tests.ops.gated_pool_compress_helpers import call, ring
from tileops.attention import GatedPoolCompressFwdOp
from tileops.validation.workloads.device import run_device


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(1, marks=pytest.mark.smoke, id="one-token"),
        pytest.param(3, marks=pytest.mark.full, id="request"),
    ],
)
def test_gated_pool_compress_flushes_subnormal_score_rows(tokens: int) -> None:
    """A float32 score below the normal range with zero ape leaves its ring rows' score + ape
    at zero, as the in-tree kernel's fast math flushes subnormals: a request's only token and
    a longer request's tokens alike. The reference keeps them, so another target need not."""
    dim, ratio, start = 128, 4, 11
    kv = torch.randn(tokens, 2 * dim, device=run_device())
    score = torch.full((tokens, 2 * dim), 1e-39, device=run_device())
    ape = torch.zeros(ratio, 2 * dim, device=run_device())
    op = GatedPoolCompressFwdOp(ratio, True)
    kv_state, score_state = ring(dim, ratio, True)
    call(op, kv, score, ape, kv_state, score_state, start)
    rows = [p % (2 * ratio) for p in range(start, start + tokens)]
    assert torch.equal(score_state[1, rows], torch.zeros(tokens, 2 * dim, device=run_device()))
