"""The H200 kernels behind relu_index_scores calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import ReLUIndexScoresFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.relu_index_scores import (
    ReLUIndexScoresWorkload,
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("shape", "piece", "weighted", "block_n"),
    [
        pytest.param((2, 5, 4, 128, 67), 1, False, None, marks=pytest.mark.smoke, id="narrow"),
        # On SM90 one call of 64 queries takes the wide tiles; calls of 8 take the narrow ones.
        # Head dimension 256 is the widest the op accepts.
        pytest.param((2, 64, 32, 256, 1031), 8, False, None, marks=pytest.mark.full, id="wide"),
        pytest.param(
            (2, 64, 32, 128, 1031), 8, True, None, marks=pytest.mark.full, id="wide-weighted"
        ),
        # A tuned 32-key block keeps the long call narrow too.
        pytest.param((2, 64, 32, 128, 1031), 8, False, 32, marks=pytest.mark.full, id="block-n-32"),
    ],
)
def test_relu_index_scores_rows_do_not_depend_on_query_count(shape, piece, weighted, block_n):
    """A query's scores are bitwise the same in one call as in calls of *piece* queries, so a
    long prefill and shorter calls over the same rows select the same keys."""
    workload = ReLUIndexScoresWorkload(*shape)
    q, k, starts, ends = workload.gen_inputs()
    queries, keys = shape[1], shape[4]
    positions = torch.arange(queries, device=q.device)
    ends.copy_(((positions + 1) * 16).clamp(max=keys))
    starts.copy_(positions * 3 % keys)
    weights = workload.randn(q.shape[:3], "weights", torch.float32) if weighted else None
    op = ReLUIndexScoresFwdOp()

    def scores(rows):
        extra = {"head_weights": weights[:, rows]} if weighted else {}
        return op(q[:, rows], k, starts[:, rows], ends[:, rows], **extra)

    whole = scores(slice(None))
    if block_n is not None:
        (kernel,) = op.iter_kernels()
        kernel.config = {**kernel.config, "block_n": block_n}
        whole = scores(slice(None))
    pieces = torch.cat([scores(slice(i, i + piece)) for i in range(0, queries, piece)], dim=1)
    assert torch.equal(whole, pieces)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("heads,dim", [(33, 128), (4, 257)])
def test_relu_index_scores_refuses_unserved_head_tiles(heads, dim):
    """No in-tree implementation serves heads above 32 or dimensions above 256."""
    inputs = ReLUIndexScoresWorkload(1, 1, heads, dim, 1).gen_inputs()
    with pytest.raises(OpNotAvailableError, match="at most 32 heads"):
        ReLUIndexScoresFwdOp()(*inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_relu_index_scores_reuses_program_across_extents():
    """Changing B/S/N reuses the entry and its compiled program, also after tuning."""
    op = ReLUIndexScoresFwdOp()
    for tuned in (False, True):
        if tuned:
            op.request_tune()
        generation = None
        programs = None
        for batch, queries, keys in ((1, 1, 1032), (2, 5, 67), (1, 0, 67), (1, 1, 1032)):
            workload = ReLUIndexScoresWorkload(batch, queries, 4, 128, keys)
            check(workload, op, *workload.gen_inputs())
            (kernel,) = op.iter_kernels()
            if generation is None:
                generation = kernel._generation
                programs = tuple(generation.programs.values())
                assert programs
            else:
                assert kernel._generation is generation
                assert tuple(generation.programs.values()) == programs
