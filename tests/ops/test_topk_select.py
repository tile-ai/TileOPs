import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_replay
from tests.workload_test_base import FixtureBase, check
from tileops.attention import TopKSelectFwdOp
from tileops.validation.workloads.attention.topk_select import TopKSelectCall, TopKSelectWorkload
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call


class TopKSelectFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len, seq_len_kv, kv_group, topk, in_dtype_str, out_dtype_str, tune",
            [
                pytest.param(
                    4, 256, 1024, 1, 32, "float32", "int32", False, marks=pytest.mark.smoke
                ),
                pytest.param(8, 512, 2048, 1, 64, "float32", "int32", True, marks=pytest.mark.full),
                # Enough rows to skip the register kernel, past 2048 keys: 512-thread blocks.
                pytest.param(
                    4, 128, 8192, 1, 512, "float32", "int32", False, marks=pytest.mark.full
                ),
                # 8 GiB and 16 GiB of scores.
                pytest.param(
                    1,
                    32 * 1024,
                    64 * 1024,
                    1,
                    1024,
                    "float32",
                    "int32",
                    False,
                    marks=pytest.mark.nightly,
                ),
                pytest.param(
                    1,
                    32 * 1024,
                    64 * 2048,
                    1,
                    2048,
                    "float32",
                    "int32",
                    False,
                    marks=pytest.mark.nightly,
                ),
            ],
        ),
    ]


@TopKSelectFixture
def test_topk_select_op(
    batch: int,
    seq_len: int,
    seq_len_kv: int,
    kv_group: int,
    topk: int,
    in_dtype_str: str,
    out_dtype_str: str,
    tune: bool,
) -> None:
    in_dtype = getattr(torch, in_dtype_str)
    out_dtype = getattr(torch, out_dtype_str)
    workload = TopKSelectWorkload(batch, seq_len, seq_len_kv, kv_group, topk, in_dtype, out_dtype)
    op = TopKSelectFwdOp(top_k=topk)
    if tune:
        op.request_tune()
    inputs = workload.gen_inputs()

    check(workload, op, *inputs)


@pytest.mark.parametrize(
    ("width", "fill_value"),
    [
        pytest.param(0, None, marks=pytest.mark.smoke, id="empty-fill-default"),
        pytest.param(0, -1, marks=pytest.mark.smoke, id="empty-fill-minus-one"),
        pytest.param(5, -1, marks=pytest.mark.full, id="short-fill-minus-one"),
        # A full window fills no slot, so fill_value does not reach the output.
        pytest.param(32, None, marks=pytest.mark.full, id="exactly-topk-fill-default"),
    ],
)
def test_topk_select_returns_a_short_window_whole(width: int, fill_value: int | None) -> None:
    """A window with at most ``topk`` keys selects all of them and pads with ``fill_value``."""
    batch, seq_len, seq_len_kv, topk = 2, 16, 256, 32
    scores = torch.randn(batch, seq_len, seq_len_kv, 1, device=run_device())
    starts = torch.full((batch, seq_len), 7, dtype=torch.int32, device=run_device())
    ends = starts + width
    out = TopKSelectFwdOp(top_k=topk, fill_value=fill_value)(scores, starts, ends)
    fill = seq_len_kv if fill_value is None else fill_value
    expected = sorted(list(range(7, 7 + width)) + [fill] * (topk - width))
    assert (out.sort(dim=-1).values == torch.tensor(expected, device=run_device())).all()
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, 1, topk, torch.float32, torch.int32, fill_value
    )
    reference = workload.ref_program(scores, starts, ends)
    compare_outputs(out, reference, workload.verification(scores, starts, ends))


@pytest.mark.parametrize(
    ("seq_len_kv", "fill_value"),
    [
        pytest.param(0, None, marks=pytest.mark.smoke, id="keys0-fill-default"),
        pytest.param(0, -1, marks=pytest.mark.smoke, id="keys0-fill-minus-one"),
        pytest.param(1, None, marks=pytest.mark.full, id="keys1-fill-default"),
        # Off a vector boundary, one key short of top_k.
        pytest.param(511, -1, marks=pytest.mark.full, id="keys511-fill-minus-one"),
    ],
)
def test_topk_select_top_k_above_the_keys(seq_len_kv: int, fill_value: int | None) -> None:
    """Fewer keys than ``top_k``: each row selects its whole window and fills the rest.

    DeepSeek-V4-Flash's indexer takes the top 512 of a short context's compressed keys, none
    for a context under four tokens; each query sees a prefix of them.
    """
    batch, seq_len, kv_group, topk = 2, 16, 2, 512
    scores = torch.randn(batch, seq_len, seq_len_kv, kv_group, device=run_device())
    ends = torch.linspace(0, seq_len_kv, seq_len, device=run_device()).to(torch.int32)
    ends = ends.expand(batch, seq_len).contiguous()
    starts = torch.zeros_like(ends)
    starts[1] = ends[1] // 3
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, kv_group, topk, torch.float32, torch.int32, fill_value
    )
    check(workload, TopKSelectFwdOp(top_k=topk, fill_value=fill_value), scores, starts, ends)


_KERNEL_ROWS = [
    pytest.param(8, marks=pytest.mark.smoke, id="few-rows-register-kernel"),
    pytest.param(640, marks=pytest.mark.full, id="rows-filling-every-sm-twice-radix-kernel"),
]


@pytest.mark.parametrize("per_batch", [False, True], ids=["int-offset", "offset-tensor"])
@pytest.mark.parametrize("seq_len", _KERNEL_ROWS)
def test_topk_select_offsets_the_selected_positions(seq_len: int, per_batch: bool) -> None:
    """Each selected position comes back plus its batch row's offset, one ``int`` or an
    ``int32`` tensor entry; a filled slot keeps ``fill_value``.

    Windows grow from empty to the whole row; the second holds half of ``topk`` keys, which
    it selects whole and pads. Odd rows round their scores to integers, so keys tie across
    the ``topk``-th score and the radix kernel's last pass, which settles ties, stores some of
    the positions.
    """
    batch, seq_len_kv, topk = 2, 1024, 64
    scores = torch.randn(batch, seq_len, seq_len_kv, 1, device=run_device())
    scores[:, 1::2] = scores[:, 1::2].round()
    ends = torch.linspace(0, seq_len_kv, seq_len, device=run_device()).to(torch.int32)
    ends[1] = topk // 2
    ends = ends.expand(batch, seq_len).contiguous()
    starts = torch.zeros_like(ends)
    offset = torch.tensor([128, 4096], dtype=torch.int32, device=run_device()) if per_batch else 128
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, 1, topk, torch.float32, torch.int32, -1
    )
    check(workload, TopKSelectFwdOp(top_k=topk, fill_value=-1), scores, starts, ends, offset)


@pytest.mark.smoke
def test_topk_select_check_rejects_an_offset_fill() -> None:
    """The workload's check fails a result whose filled slots hold ``fill_value + offset``,
    -1 + 128, as a kernel adding the offset to every slot would write, and passes the
    reference itself."""
    batch, seq_len, seq_len_kv, topk, offset = 1, 4, 64, 32, 128
    scores = torch.randn(batch, seq_len, seq_len_kv, 1)
    ends = torch.tensor([[0, 5, 32, 64]], dtype=torch.int32)
    starts = torch.zeros_like(ends)
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, 1, topk, torch.float32, torch.int32, -1
    )
    inputs = (scores, starts, ends, offset)
    expected = workload.ref_program(*inputs)
    evidence = workload.verification(*inputs)
    compare_outputs(expected, expected, evidence)
    shifted_fill = torch.where(expected == -1, -1 + offset, expected)
    with pytest.raises(AssertionError):
        compare_outputs(shifted_fill, expected, evidence)


@pytest.mark.smoke
def test_topk_select_threshold_bucket_past_staging() -> None:
    """More keys share the topk-th score's bucket than the kernel stages; none is dropped.

    A row past the register kernel's 16384 keys runs the staging kernel.
    """
    seq_len_kv, topk = 32768, 100
    # Every score in [1, 1.125), one float16 bucket, and all distinct in float32.
    perm = torch.randperm(seq_len_kv, device=run_device()).float()
    scores = (1.0 + perm / (1 << 18)).reshape(1, 1, seq_len_kv, 1)
    starts = torch.zeros(1, 1, dtype=torch.int32, device=run_device())
    ends = torch.full((1, 1), seq_len_kv, dtype=torch.int32, device=run_device())
    workload = TopKSelectWorkload(1, 1, seq_len_kv, 1, topk, torch.float32, torch.int32)
    check(workload, TopKSelectFwdOp(top_k=topk), scores, starts, ends)


@pytest.mark.smoke
def test_topk_select_window_past_the_bin_cache() -> None:
    """A window past the keys whose bins stay in shared memory selects keys on both sides.

    The window starts and ends off a chunk boundary, past the first stage-1 chunk, and keys
    past the cached 65536 are binned again from global memory.
    """
    seq_len_kv, topk = 65536 + 8192, 256
    scores = torch.randn(1, 1, seq_len_kv, 1, device=run_device())
    # Half the winners inside the cached range, half past it; a stronger key before the
    # window must not be selected.
    scores[0, 0, 100, 0] += 16.0
    scores[0, 0, 10000 : 10000 + topk // 2, 0] += 8.0
    scores[0, 0, 70000 : 70000 + topk // 2, 0] += 8.0
    starts = torch.full((1, 1), 9000, dtype=torch.int32, device=run_device())
    ends = torch.full((1, 1), seq_len_kv - 3000, dtype=torch.int32, device=run_device())
    workload = TopKSelectWorkload(1, 1, seq_len_kv, 1, topk, torch.float32, torch.int32)
    check(workload, TopKSelectFwdOp(top_k=topk), scores, starts, ends)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="TopKSelectFwdOp")
@pytest.mark.parametrize(
    "seq_len_kv",
    [
        pytest.param(4096 // 4, marks=pytest.mark.smoke, id="deepseek-v4-flash-indexer"),
    ],
)
def test_topk_select_graph_replay(seq_len_kv: int) -> None:
    """DeepSeek-V4-Flash's indexer top-k of a decode token's ratio-4 entries at max_seq_len 4096,
    replayed at a window end below top_k, which fills the rest with -1, and above
    it. The replays hold the window start, 0 in every decode step."""
    workload = TopKSelectWorkload(1, 1, seq_len_kv, 1, 512, torch.float32, torch.int32, -1)
    op = TopKSelectFwdOp(workload.topk, fill_value=workload.fill_value)
    inputs = workload.gen_inputs()
    graph = CapturedGraph((op, inputs))
    for end in (workload.topk // 2, seq_len_kv * 3 // 4):
        fresh = workload.gen_inputs()
        fresh[2].fill_(end)
        graph.renew(fresh)
        graph.replay(held=[inputs[1]])
        check(workload, op, *fresh, runs=lambda *args, **kwargs: graph.outputs[0])


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="TopKSelectFwdOp")
@pytest.mark.smoke
def test_topk_select_graph_replay_reads_the_offsets() -> None:
    """A batch of decode rows replayed with new scores and new per-row offsets, an ``int32``
    device tensor: each replay adds each row's offset of that replay. The replays hold the
    windows, which a decode step's rows keep."""
    call = manifest_call(
        "TopKSelectFwdOp", None, B=4, S=1, S_kv=1024, G=1, top_k=64, fill_value=-1, some=["offset"]
    )
    workload = TopKSelectCall(call)
    fresh = list(workload.gen_inputs())
    fresh[3] = fresh[3] + 1000
    check_replay(workload, TopKSelectFwdOp(**call.arguments()), fresh, held=(1, 2))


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
