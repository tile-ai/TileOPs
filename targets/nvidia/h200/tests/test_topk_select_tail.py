"""The H200 kernels behind topk_select_tail calls: selection, tuning and internals."""

import pytest
import torch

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
