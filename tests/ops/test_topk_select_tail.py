import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.workload_test_base import check
from tileops.attention import TopKSelectFwdOp
from tileops.validation.workloads.attention.topk_select import TopKSelectWorkload
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("keys", "groups", "tensor_offset", "tied"),
    [
        pytest.param(8192, 1, False, False, marks=pytest.mark.smoke),
        *(
            pytest.param(keys, 2, tensor_offset, tied, marks=pytest.mark.full)
            for keys in (128, 1033, 17001)
            for tensor_offset in (False, True)
            for tied in (False, True)
        ),
    ],
)
def test_topk_select_tail_windows_and_tuning(keys, groups, tensor_offset, tied):
    """Both selection paths append raw ids with an unaligned row pitch, at every block size.

    Empty, short and long windows share a batch; tails include the fill sentinel and an id
    outside the scored keys. Neither offsets nor selection may change these ids.
    """
    workload = TopKSelectWorkload(2, 3, keys, groups, 512, torch.float32, torch.int32, -1)
    scores, starts, ends = workload.gen_inputs()
    if tied:
        scores.zero_()
    starts[:, 1] = 7
    ends[:, 0] = 0
    ends[:, 1] = 9
    offset = torch.tensor([11, 29], dtype=torch.int32, device=run_device()) if tensor_offset else 11
    # A strided input is accepted and normalized by the public op.
    tail = torch.tensor(
        [[-1, 0, 29, 0, 2147483647, 0], [42, 0, 18, 0, -1, 0]],
        dtype=torch.int32,
        device=run_device(),
    )[:, ::2]
    inputs = scores, starts, ends, offset, tail
    copies = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
    op = TopKSelectFwdOp(512, fill_value=-1)
    check(workload, op, *inputs)
    expected = workload.ref_program(*inputs)
    policy = workload.verification(*inputs)
    (kernel,) = op.iter_kernels()
    for config in kernel.autotune_configs:
        kernel.config = {**kernel.config, **config}
        compare_outputs(op(scores, starts, ends, offset=offset, tail=tail), expected, policy)
    for actual, before in zip(inputs, copies, strict=True):
        if isinstance(actual, torch.Tensor):
            assert torch.equal(actual, before)
    # The same op also serves a call without a tail.
    check(workload, op, scores, starts, ends, offset)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="TopKSelectFwdOp")
@pytest.mark.parametrize(
    ("keys", "pool_size", "tail_shape", "int_offset", "tail_align"),
    [
        pytest.param(128, 1, (), False, None, marks=pytest.mark.smoke, id="128"),
        pytest.param(1033, 1, (), False, None, marks=pytest.mark.full, id="1033"),
        # GLM-5.3-Flash's decode call: an int offset, pools and an appended three-entry tail.
        pytest.param(
            1033, 4, (3,), True, None, marks=pytest.mark.full, id="pools-3-tail-int-offset"
        ),
        # Its prefill layout: the same tail aligned to 128, starting where each replay's
        # windows end.
        pytest.param(1033, 4, (3,), True, 128, marks=pytest.mark.full, id="pools-3-tail-aligned"),
    ],
)
def test_topk_select_tail_graph_reads_new_tail_and_windows(
    keys, pool_size, tail_shape, int_offset, tail_align
):
    """Replays read changed scores, bounds, batch offsets and mandatory tail ids."""
    shape = 2, 3, keys, 2, 512, torch.float32, torch.int32, -1, pool_size, tail_align
    workload = TopKSelectWorkload(*shape)
    scores, starts, ends = workload.gen_inputs()
    offset = torch.zeros(2, dtype=torch.int32, device=run_device())
    tail = torch.full((2, 3, *tail_shape), -1, dtype=torch.int32, device=run_device())
    inputs = scores, starts, ends, 0 if int_offset else offset, tail
    op = TopKSelectFwdOp(512, fill_value=-1, pool_size=pool_size, tail_align=tail_align)
    graph = CapturedGraph((op, inputs))
    for end in (8, keys - 1):
        fresh_scores, fresh_starts, fresh_ends = workload.gen_inputs()
        fresh_starts.fill_(2)
        fresh_ends.fill_(end)
        # An int offset is part of the captured program, so its replays keep it.
        fresh_offset = 0 if int_offset else offset + 17
        fresh = fresh_scores, fresh_starts, fresh_ends, fresh_offset, tail + end
        graph.renew(fresh)
        graph.replay()
        check(workload, op, *fresh, runs=lambda *args, **kwargs: graph.outputs[0])


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "keys", [pytest.param(128, marks=pytest.mark.smoke), pytest.param(1033, marks=pytest.mark.full)]
)
def test_topk_select_tail_autotune_supply(keys):
    """Tuning fills the window ends even when a tail follows them in the ABI."""
    workload = TopKSelectWorkload(2, 3, keys, 2, 512, torch.float32, torch.int32, -1)
    scores, starts, ends = workload.gen_inputs()
    offset = torch.tensor([3, 19], dtype=torch.int32, device=run_device())
    tail = torch.full_like(starts, keys)
    op = TopKSelectFwdOp(512, fill_value=-1)
    op(scores, starts, ends, offset=offset, tail=tail)
    (kernel,) = op.iter_kernels()
    params = kernel.program(kernel._compile).params
    _, _, supplied_starts, supplied_ends, _, supplied_tail = kernel.autotune_supply_prog(params)
    assert torch.all(supplied_starts == 0)
    assert torch.all(supplied_ends == keys)
    assert torch.all(supplied_tail == 0)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("keys", "queries", "fill_value", "tail_len", "tied", "tail_align"),
    [
        pytest.param(1033, 3, -1, 3, False, None, marks=pytest.mark.smoke, id="registers"),
        pytest.param(
            1024, 3, None, 0, False, None, marks=pytest.mark.full, id="registers-empty-tail"
        ),
        pytest.param(25, 3, -1, 3, False, None, marks=pytest.mark.full, id="fewer-keys-than-top-k"),
        # A tail longer than any thread block.
        pytest.param(
            1033, 320, -1, 1100, False, None, marks=pytest.mark.full, id="radix-long-tail"
        ),
        pytest.param(
            1033, 320, None, 0, True, None, marks=pytest.mark.full, id="radix-tied-empty-tail"
        ),
        # The radix path's aligned store, of one entry and of more than a thread block. 96
        # does not divide 512 * 4, so a full window's tail takes the top_k * pool_size cap.
        pytest.param(1033, 320, -1, 1, False, 96, marks=pytest.mark.full, id="radix-aligned"),
        pytest.param(
            1033, 320, -1, 1100, False, 128, marks=pytest.mark.full, id="radix-long-tail-aligned"
        ),
    ],
)
def test_topk_select_returns_every_position_of_a_pool(
    keys, queries, fill_value, tail_len, tied, tail_align
):
    """A selected key comes back as its pool's positions plus the offset, in order, on both
    selection paths; reversed and short windows fill whole slots; tail rows hold several ids,
    after every slot or aligned past a short window's positions."""
    shape = 2, queries, keys, 1, 512, torch.float32, torch.int32, fill_value, 4, tail_align
    workload = TopKSelectWorkload(*shape)
    scores, starts, ends = workload.gen_inputs()
    if tied:
        scores.zero_()
    # Row 0's window is reversed: it selects nothing, and an aligned tail starts at entry 0.
    starts[:, 0], ends[:, 0] = keys - 1, 0
    starts[:, 1], ends[:, 1] = 7, 19
    offset = 0
    if fill_value == -1:
        offset = torch.tensor([11, 29], dtype=torch.int32, device=run_device())
    tail = torch.arange(2 * queries * tail_len, dtype=torch.int32, device=run_device()) - 1
    tail = tail.view(2, queries, tail_len)
    op = TopKSelectFwdOp(512, fill_value=fill_value, pool_size=4, tail_align=tail_align)
    check(workload, op, scores, starts, ends, offset, tail)


@pytest.mark.sm90
@pytest.mark.smoke
def test_topk_select_keeps_duplicate_tail_with_default_fill():
    """A mandatory tail may repeat a selected key even with an odd top-k."""
    scores = torch.arange(16, device=run_device(), dtype=torch.float32).view(1, 2, 8, 1)
    starts = torch.zeros((1, 2), device=run_device(), dtype=torch.int32)
    ends = torch.tensor([[2, 0]], device=run_device(), dtype=torch.int32)
    tail = torch.tensor([[1, 7]], device=run_device(), dtype=torch.int32)
    result = TopKSelectFwdOp(3)(scores, starts, ends, tail=tail)
    assert result.shape == (1, 2, 1, 4)
    assert torch.equal(result[:, :, 0, -1], tail)
    expected = torch.tensor([[0, 1, 8], [8, 8, 8]], device=run_device(), dtype=torch.int32)
    assert torch.equal(result[0, :, 0, :3].sort().values, expected)


@pytest.mark.smoke
def test_topk_select_check_places_a_short_window_tail_on_a_128_boundary():
    """With tail_align 128 a window of n < top_k keys puts the tail at the first multiple of
    128 entries from its selected positions, the fills past it, and the layout with the tail
    last fails; without tail_align every row's tail comes last."""
    shape = 1, 3, 512, 1, 128, torch.float32, torch.int32, -1, 4
    workload = TopKSelectWorkload(*shape, 128)
    scores = torch.randn(1, 3, 512, 1)
    starts = torch.zeros(1, 3, dtype=torch.int32)
    ends = torch.tensor([[0, 40, 200]], dtype=torch.int32)
    tail = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=torch.int32)
    inputs = scores, starts, ends, 0, tail
    expected = workload.ref_program(*inputs)
    policy = workload.verification(*inputs)
    compare_outputs(expected, expected, policy)
    rows = expected[0, :, 0]
    # Empty window: tail first. 40 keys of 4 = 160 entries: tail from 256. Full: from 512.
    for row, start in ((0, 0), (1, 256), (2, 512)):
        assert torch.equal(rows[row, start : start + 3], tail[0, row])
    assert torch.equal(rows[1, :160].sort().values, torch.arange(160, dtype=torch.int32))
    assert (rows[1, 160:256] == -1).all() and (rows[1, 259:] == -1).all()
    last = expected.clone()
    last[0, 1, 0, 256:] = torch.roll(expected[0, 1, 0, 256:], -3)
    with pytest.raises(AssertionError):
        compare_outputs(last, expected, policy)
    appended = TopKSelectWorkload(*shape).ref_program(*inputs)
    assert torch.equal(appended[0, :, 0, 512:], tail[0])
    assert torch.equal(appended[0, 1, 0, :256], rows[1, :256])


@pytest.mark.smoke
def test_topk_select_check_rejects_a_wrong_tail():
    """Reject a fill in the mandatory tail slot even when every selected key is correct."""
    workload = TopKSelectWorkload(1, 4, 64, 1, 32, torch.float32, torch.int32, -1)
    scores = torch.randn(1, 4, 64, 1)
    ends = torch.tensor([[0, 5, 32, 64]], dtype=torch.int32)
    inputs = scores, torch.zeros_like(ends), ends, 0, ends.clone()
    expected = workload.ref_program(*inputs)
    policy = workload.verification(*inputs)
    compare_outputs(expected, expected, policy)
    wrong = expected.clone()
    wrong[0, 1, 0, -1] = -1
    with pytest.raises(AssertionError):
        compare_outputs(wrong, expected, policy)


@pytest.mark.smoke
def test_topk_select_check_rejects_a_misplaced_pool_position():
    """Two positions of one pool swapped, or a pool starting one position late, fail."""
    workload = TopKSelectWorkload(1, 1, 64, 1, 8, torch.float32, torch.int32, -1, 4)
    ends = torch.full((1, 1), 64, dtype=torch.int32)
    inputs = torch.randn(1, 1, 64, 1), torch.zeros_like(ends), ends
    expected = workload.ref_program(*inputs)
    policy = workload.verification(*inputs)
    compare_outputs(expected, expected, policy)
    for wrong in (expected[..., [1, 0, *range(2, 32)]], expected + 1):
        with pytest.raises(AssertionError):
            compare_outputs(wrong, expected, policy)
