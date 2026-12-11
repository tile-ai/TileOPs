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
@pytest.mark.smoke
@pytest.mark.parametrize("keys", [128, 1033, 17001])
@pytest.mark.parametrize("tensor_offset", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_topk_select_tail_windows_and_tuning(keys, tensor_offset, tied):
    """Both selection paths append raw ids with an unaligned row pitch, at every block size.

    Empty, short and long windows share a batch; tails include the fill sentinel and an id
    outside the scored keys. Neither offsets nor selection may change these ids.
    """
    workload = TopKSelectWorkload(2, 3, keys, 2, 512, torch.float32, torch.int32, -1)
    scores, starts, ends = workload.gen_inputs()
    if tied:
        scores.zero_()
    starts[:, 1] = 7
    ends[:, 0] = 0
    ends[:, 1] = 9
    offset = torch.tensor([11, 29], dtype=torch.int32, device=run_device()) if tensor_offset else 11
    # A strided input is accepted and normalized by the public op.
    tail = torch.tensor([[-1, 0, 29, 0, 2147483647, 0]], dtype=torch.int32, device=run_device())
    tail = tail[:, ::2].expand(2, -1)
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
@pytest.mark.smoke
@pytest.mark.parametrize("keys", [128, 1033])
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
@pytest.mark.smoke
@pytest.mark.parametrize("keys", [128, 1033])
def test_topk_select_tail_autotune_supply(keys):
    """Tuning fills the window ends even when a rank-2 tail follows them in the ABI."""
    workload = TopKSelectWorkload(2, 3, keys, 2, 512, torch.float32, torch.int32, -1)
    scores, starts, ends = workload.gen_inputs()
    offset = torch.tensor([3, 19], dtype=torch.int32, device=run_device())
    tail = torch.full_like(starts, keys)
    op = TopKSelectFwdOp(512, fill_value=-1)
    op.request_tune()
    check(workload, op, scores, starts, ends, offset, tail)
