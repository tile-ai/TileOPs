import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.workload_test_base import check
from tileops.attention import TopKSelectFwdOp
from workloads.attention.topk_select import TopKSelectWorkload
from workloads.device import run_device
from workloads.numerics import compare_outputs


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
    # The same op must also dispatch the original, top-k-only ABI.
    check(workload, op, scores, starts, ends, offset)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="TopKSelectFwdOp")
@pytest.mark.parametrize(
    "keys", [pytest.param(128, marks=pytest.mark.smoke), pytest.param(1033, marks=pytest.mark.full)]
)
def test_topk_select_tail_graph_reads_new_tail_and_windows(keys):
    """Replays read changed scores, bounds, batch offsets and mandatory tail ids."""
    workload = TopKSelectWorkload(2, 3, keys, 2, 512, torch.float32, torch.int32, -1)
    scores, starts, ends = workload.gen_inputs()
    offset = torch.zeros(2, dtype=torch.int32, device=run_device())
    tail = torch.full((2, 3), -1, dtype=torch.int32, device=run_device())
    inputs = scores, starts, ends, offset, tail
    op = TopKSelectFwdOp(512, fill_value=-1)
    graph = CapturedGraph((op, inputs))
    for end in (8, keys - 1):
        fresh_scores, fresh_starts, fresh_ends = workload.gen_inputs()
        fresh_starts.fill_(2)
        fresh_ends.fill_(end)
        fresh = fresh_scores, fresh_starts, fresh_ends, offset + 17, tail + end
        graph.renew(fresh)
        graph.replay()
        check(workload, op, *fresh, runs=lambda *args, **kwargs: graph.outputs[0])


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "keys", [pytest.param(128, marks=pytest.mark.smoke), pytest.param(1033, marks=pytest.mark.full)]
)
def test_topk_select_tail_autotune_supply(keys):
    """Tuning fills the window ends even when a rank-2 tail follows them in the ABI."""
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
