"""The H200 kernels behind topk_select calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import TopKSelectFwdOp
from tileops.validation.workloads.attention.topk_select import TopKSelectWorkload
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs


def _registers_case(case: str):
    """Scores and windows of a call of few rows, each of whose rows fits a block's registers."""
    gen = torch.Generator(device=run_device()).manual_seed(0)
    batch, seq_len, seq_len_kv, kv_group, topk = 2, 3, 8192, 1, 512
    if case == "groups":
        seq_len_kv, kv_group, topk = 1001, 2, 37
    elif case == "equal-keys":
        seq_len_kv = 4096
    elif case == "radix-ties":
        seq_len_kv, topk = 4096, 64
    shape = (batch, seq_len, seq_len_kv, kv_group)
    scores = torch.randn(shape, generator=gen, device=run_device())
    starts = torch.zeros(batch, seq_len, dtype=torch.int32, device=run_device())
    ends = torch.full_like(starts, seq_len_kv)
    if case == "ranked-ties":
        # About 128 keys a float16 bucket of [1, 2): the threshold bucket's keys rank each
        # other.
        scores = 1.0 + torch.rand(shape, generator=gen, device=run_device())
    elif case == "equal-keys":
        # More ties than the staging buffer holds, so the radix rounds rank them. One row has a
        # larger key in the same histogram bin.
        scores.fill_(1.0)
        scores[0, 1, -1] = 1.0 + 2**-20
        scores[0, 2, :320] = 2.0
        ends[0, 2] = 320 + 257
        starts[1, :] = 17
        scores[1, :, :17] = 3.0
    elif case == "exact-bucket":
        # The top_k keys share one score, far above the rest: their bucket fills top_k.
        scores = scores - 16.0
        scores[:, :, 1000 : 1000 + topk] = 4.0
    elif case == "radix-ties":
        # 300 distinct keys in one float16 bucket, the top: more than rank each other, so
        # radix rounds refine them, and their second key byte is 0xFF, the last bin. Keys at
        # -8188 fill the 4096-bin histogram's bin 256, past the rounds' 256 bins; the rest
        # stay below the bucket.
        scores = scores * 0.1
        scores[:, :, :300] = 1.9922 + torch.arange(300, device=run_device())[:, None] * 2e-5
        scores[:, :, 300:1324] = -8188.0
    elif case in ("windows", "groups"):
        # Windows off every vector boundary; one row's holds fewer than top_k keys.
        starts = torch.randint(
            0, seq_len_kv // 3, (batch, seq_len), generator=gen, device=run_device()
        ).to(torch.int32)
        ends = (
            starts
            + topk
            + 1
            + torch.randint(
                0, seq_len_kv // 2, (batch, seq_len), generator=gen, device=run_device()
            )
        ).to(torch.int32)
        ends = ends.clamp(max=seq_len_kv)
        ends[0, 0] = starts[0, 0] + topk // 2
    return scores, starts, ends, topk


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("ranked-ties", marks=pytest.mark.smoke),
        *(
            pytest.param(case, marks=pytest.mark.full)
            for case in ("exact-bucket", "equal-keys", "radix-ties", "windows", "groups")
        ),
    ],
)
@pytest.mark.in_tree_kernels
def test_topk_select_few_rows_in_registers(case: str) -> None:
    """A call of few short rows selects each row from its keys held in registers, at every
    block size tuning may pick."""
    scores, starts, ends, topk = _registers_case(case)
    batch, seq_len, seq_len_kv, kv_group = scores.shape
    op = TopKSelectFwdOp(top_k=topk)
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, kv_group, topk, torch.float32, torch.int32
    )
    reference = workload.ref_program(scores, starts, ends)
    compare_outputs(
        op(scores, starts, ends), reference, workload.verification(scores, starts, ends)
    )
    (kernel,) = op.iter_kernels()
    for config in kernel.autotune_configs:
        kernel.config = {**kernel.config, **config}
        out = op(scores, starts, ends)
        compare_outputs(out, reference, workload.verification(scores, starts, ends))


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
