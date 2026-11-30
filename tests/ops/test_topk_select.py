import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_replay
from tests.workload_test_base import FixtureBase, check
from tileops.attention import TopKSelectFwdOp
from workloads.attention.topk_select import TopKSelectCall, TopKSelectWorkload
from workloads.device import run_device
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call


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
                ),  # fmt: skip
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
                ),  # fmt: skip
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
    out = TopKSelectFwdOp(top_k=topk, fill_value=fill_value)(scores, starts, ends)
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, kv_group, topk, torch.float32, torch.int32, fill_value
    )
    compare_outputs(
        out, workload.ref_program(scores, starts, ends), workload.verification(scores, starts, ends)
    )


_KERNEL_ROWS = [
    pytest.param(8, marks=pytest.mark.smoke, id="few-rows-register-kernel"),
    pytest.param(640, marks=pytest.mark.full, id="rows-filling-every-sm-twice-radix-kernel"),
]


def _offset_windows(batch: int, seq_len: int, seq_len_kv: int, topk: int):
    """Scores and windows from empty to the whole row, the same in every batch row: the first
    window is empty, the second holds half of ``topk`` keys, which it selects whole and pads,
    and the rest grow to the whole row. Odd rows round their scores to integers, so keys tie
    across the ``topk``-th score and the radix kernel's last pass, which settles ties, stores
    some of the positions."""
    scores = torch.randn(batch, seq_len, seq_len_kv, 1, device=run_device())
    scores[:, 1::2] = scores[:, 1::2].round()
    ends = torch.linspace(0, seq_len_kv, seq_len, device=run_device()).to(torch.int32)
    ends[1] = topk // 2
    ends = ends.expand(batch, seq_len).contiguous()
    return scores, torch.zeros_like(ends), ends


@pytest.mark.parametrize("seq_len", _KERNEL_ROWS)
def test_topk_select_offsets_the_selected_positions(seq_len: int) -> None:
    """Each selected position comes back plus the call's ``offset``, as DeepSeek-V4-Flash places
    its compressed entries after the sliding window; a filled slot keeps ``fill_value``."""
    batch, seq_len_kv, topk, offset = 1, 1024, 64, 128
    scores, starts, ends = _offset_windows(batch, seq_len, seq_len_kv, topk)
    out = TopKSelectFwdOp(top_k=topk, fill_value=-1)(scores, starts, ends, offset=offset)
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, 1, topk, torch.float32, torch.int32, -1
    )
    inputs = (scores, starts, ends, offset)
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.parametrize("seq_len", _KERNEL_ROWS)
def test_topk_select_offsets_each_batch_row_by_its_own(seq_len: int) -> None:
    """An ``int32`` offset tensor shifts each batch row's selections by that row's offset."""
    batch, seq_len_kv, topk = 2, 1024, 64
    scores, starts, ends = _offset_windows(batch, seq_len, seq_len_kv, topk)
    offsets = torch.tensor([128, 4096], dtype=torch.int32, device=run_device())
    out = TopKSelectFwdOp(top_k=topk, fill_value=-1)(scores, starts, ends, offset=offsets)
    workload = TopKSelectWorkload(
        batch, seq_len, seq_len_kv, 1, topk, torch.float32, torch.int32, -1
    )
    inputs = (scores, starts, ends, offsets)
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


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
    out = TopKSelectFwdOp(top_k=topk)(scores, starts, ends)
    workload = TopKSelectWorkload(1, 1, seq_len_kv, 1, topk, torch.float32, torch.int32)
    compare_outputs(
        out, workload.ref_program(scores, starts, ends), workload.verification(scores, starts, ends)
    )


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
    out = TopKSelectFwdOp(top_k=topk)(scores, starts, ends)
    workload = TopKSelectWorkload(1, 1, seq_len_kv, 1, topk, torch.float32, torch.int32)
    compare_outputs(
        out, workload.ref_program(scores, starts, ends), workload.verification(scores, starts, ends)
    )


def _registers_case(case: str):
    """Scores and windows of a call of few rows, each of whose rows fits a block's registers."""
    gen = torch.Generator(device=run_device()).manual_seed(0)
    batch, seq_len, seq_len_kv, kv_group, topk = 2, 3, 8192, 1, 512
    if case == "groups":
        seq_len_kv, kv_group, topk = 1001, 2, 37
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
            for case in ("exact-bucket", "radix-ties", "windows", "groups")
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
