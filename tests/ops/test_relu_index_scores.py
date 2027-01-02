"""Unquantized scores and device-window updates through the public indexer op."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.workload_test_base import check
from tileops.attention import ReLUIndexScoresFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.relu_index_scores import (
    ReLUIndexScoresWideOffsetsWorkload,
    ReLUIndexScoresWorkload,
)
from tileops.validation.workloads.device import run_device


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1, 4, 128, 1032), marks=pytest.mark.smoke, id="decode"),
        pytest.param((2, 5, 3, 65, 67), marks=pytest.mark.full, id="partial-tiles"),
        pytest.param((1, 2, 1, 1, 1), marks=pytest.mark.full, id="scalar-head"),
        pytest.param((1, 17, 32, 256, 129), marks=pytest.mark.full, id="wide-heads"),
        pytest.param((1, 0, 4, 128, 16), marks=pytest.mark.full, id="no-queries"),
        pytest.param((1, 1, 4, 128, 0), marks=pytest.mark.full, id="no-keys"),
        pytest.param((1, 130, 17, 65, 1031), marks=pytest.mark.full, id="wide-partial-tiles"),
    ],
)
def test_relu_index_scores_scores(shape):
    workload = ReLUIndexScoresWorkload(*shape)
    check(workload, ReLUIndexScoresFwdOp(), *workload.gen_inputs())


@pytest.mark.smoke
def test_relu_index_scores_distinct_windows_and_noncontiguous_inputs():
    """Independent batch/query windows include shifted, empty, inverted and last-key cases."""
    workload = ReLUIndexScoresWorkload(2, 5, 4, 128, 67)
    q, k, starts, ends = workload.gen_inputs()
    starts[0] = starts.new_tensor([0, 17, 30, 66, 67])
    ends[0] = ends.new_tensor([67, 17, 11, 67, 67])
    starts[1] = starts.new_tensor([1, 32, 64, 0, 4])
    ends[1] = ends.new_tensor([33, 65, 67, 1, 64])
    # A strided dimension and metadata test the op's promised input normalization.
    q = q.transpose(1, 2).contiguous().transpose(1, 2)
    k = k.transpose(1, 2).contiguous().transpose(1, 2)
    starts = starts.T.contiguous().T
    ends = ends.T.contiguous().T
    check(workload, ReLUIndexScoresFwdOp(), q, k, starts, ends)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 5, 4, 128, 67), marks=pytest.mark.smoke, id="query-tiles"),
        pytest.param((1, 2, 3, 65, 67), marks=pytest.mark.full, id="partial-tiles"),
        pytest.param((1, 2, 32, 128, 129), marks=pytest.mark.full, id="one-query-tiles"),
        pytest.param((2, 66, 16, 128, 1100), marks=pytest.mark.full, id="wide-query-tiles"),
    ],
)
def test_relu_index_scores_head_weights(shape):
    """Weights of both signs, distinct for every batch, query and head, over distinct windows."""
    workload = ReLUIndexScoresWorkload(*shape)
    q, k, starts, ends = workload.gen_inputs()
    starts[:, 0], ends[:, 0] = 3, 41
    ends[:, 1] = 0
    weights = workload.randn(shape[:3], "weights", torch.float32)
    check(workload, ReLUIndexScoresFwdOp(), q, k, starts, ends, weights)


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
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_relu_index_scores_tuned(weighted):
    """Tuning supplies inputs of each program's signature, head weights included."""
    workload = ReLUIndexScoresWorkload()
    op = ReLUIndexScoresFwdOp()
    op.request_tune()
    q, k, starts, ends = workload.gen_inputs()
    weights = workload.randn(q.shape[:3], "weights", torch.float32) if weighted else None
    check(workload, op, q, k, starts, ends, *([weights] if weighted else []))


@pytest.mark.smoke
def test_relu_index_scores_prices_only_visible_scores_and_distinct_keys():
    workload = ReLUIndexScoresWorkload(2, 3, 4, 8, 9)
    q, k, starts, ends = workload.gen_inputs()
    starts.copy_(starts.new_tensor([[0, 4, 7], [2, 5, 9]]))
    ends.copy_(ends.new_tensor([[3, 7, 7], [6, 3, 9]]))
    op = ReLUIndexScoresFwdOp()
    check(workload, op, q, k, starts, ends)
    # Ten pairs, three query rows, ten distinct keys, all bounds and output slots.
    moved = 3 * 4 * 8 * 2 + 10 * 8 * 2 + 2 * 6 * 4 + 2 * 3 * 9 * 4
    assert op.eval_roofline() == (710, moved)
    # One multiply a pair and head, and the weights of the three query rows.
    op(q, k, starts, ends, head_weights=torch.ones(2, 3, 4, device=q.device))
    assert op.eval_roofline() == (710 + 10 * 4, moved + 3 * 4 * 4)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.cuda_graph(op="ReLUIndexScoresFwdOp")
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_relu_index_scores_graph_reads_updated_windows_and_operands(weighted):
    """One graph grows, shrinks, shifts and empties windows, overwriting every output, and
    reads new head weights."""
    workload = ReLUIndexScoresWorkload(2, 5, 4, 128, 1032)
    inputs = workload.gen_inputs()
    inputs[2].fill_(1)
    if weighted:
        inputs = (*inputs, workload.randn((2, 5, 4), "weights", torch.float32))
    original = tuple(x.clone() for x in inputs)
    op = ReLUIndexScoresFwdOp()
    graph = CapturedGraph((op, inputs))
    for first, end in ((0, 128), (0, 1025), (65, 130), (70, 70), (90, 40), (1031, 1032)):
        q, k, starts, ends, *weights = (x.clone() for x in original)
        q.neg_()
        k.mul_(0.5)
        starts.fill_(first)
        ends.fill_(end)
        # The other batch keeps a distinct nonempty window on every replay.
        starts[1].zero_()
        ends[1].fill_(17)
        for w in weights:
            w.mul_(-2)
        fresh = (q, k, starts, ends, *weights)
        graph.renew(fresh)
        graph.replay()
        check(workload, op, *fresh, runs=lambda *_, **__: graph.outputs[0])


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_relu_index_scores_rejects_non_bf16_operands(dtype):
    q, k, starts, ends = ReLUIndexScoresWorkload().gen_inputs()
    with pytest.raises(ValueError, match="bfloat16"):
        ReLUIndexScoresFwdOp()(q.to(dtype), k.to(dtype), starts, ends)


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


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1, 4, 128, 1032), marks=pytest.mark.smoke, id="decode"),
        # Each large case crosses INT32_MAX in a different tensor's element offsets.
        pytest.param((2, 131073, 32, 256, 1), marks=pytest.mark.nightly, id="wide-q"),
        pytest.param((2, 1, 4, 128, 8388609), marks=pytest.mark.nightly, id="wide-k"),
        pytest.param((2, 16385, 4, 128, 65536), marks=pytest.mark.nightly, id="wide-scores"),
    ],
)
def test_relu_index_scores_wide_offsets(shape, request):
    """Address all batches past the signed 32-bit element boundary without wrapping."""
    if request.node.get_closest_marker("nightly") is not None:
        b, s, h, d, n = shape
        inputs = 2 * b * d * (s * h + n) + 8 * b * s
        output = 4 * b * s * n
        # The verifier holds two input copies and up to four outputs; one of each
        # provides headroom for row construction, masking and allocator rounding.
        need = 3 * inputs + 5 * output
        free, _total = torch.accelerator.get_memory_info(run_device())
        if free < need:
            pytest.skip(
                f"wide-offset shape {shape} needs about {need >> 20} MiB free, "
                f"device has {free >> 20} MiB"
            )
    workload = ReLUIndexScoresWideOffsetsWorkload(*shape)
    check(workload, ReLUIndexScoresFwdOp(), *workload.gen_inputs())
