"""GQAPagedFwdOp tests against the workload's reference."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.ops.gqa_paged_helpers import paged_case, paged_decode_case, poisoned_inputs
from tests.workload_test_base import FixtureBase, check, check_overlapping_streams
from tileops.attention import GQAPagedFwdOp, PagedKVCacheWriteFwdOp
from tileops.validation.workloads.attention.gqa.paged import GQAPagedFwdWorkload
from tileops.validation.workloads.attention.paged_kv_cache import make_fragmented_block_table
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.workload_base import with_written_inputs

FP8 = torch.float8_e4m3fn


@pytest.mark.parametrize(
    ("left", "right", "windows"),
    [
        pytest.param(254, 254, (254, 254), marks=pytest.mark.smoke, id="inside-table"),
        pytest.param(255, -1, (-1, -1), marks=pytest.mark.smoke, id="left-at-last-key"),
        pytest.param(-1, 255, (-1, -1), marks=pytest.mark.smoke, id="right-at-last-key"),
        pytest.param(-1, 2**31 - 1, (-1, -1), marks=pytest.mark.full, id="right-int32-max"),
    ],
)
def test_gqa_paged_call_names_no_window_that_hides_no_key(
    left: int, right: int, windows: tuple[int, int]
) -> None:
    """A table of four 64-row pages holds 256 positions: a window reaching key 255 hides no
    key, and the call the op builds names no window there."""
    meta = torch.device("meta")
    q = torch.empty(16, 4, 128, dtype=torch.float16, device=meta)
    k_cache = torch.empty(4, 64, 4, 128, dtype=torch.float16, device=meta)
    table = torch.empty(1, 4, dtype=torch.int32, device=meta)
    op = GQAPagedFwdOp(is_causal=False, window_size_left=left, window_size_right=right)
    call = op._paged_call(q, k_cache, table)
    assert (call.window_size_left, call.window_size_right) == windows


@pytest.mark.smoke
def test_gqa_paged_single_token_cut_key_tile() -> None:
    """A single-token call keeps the keys past a cache end that cuts a key tile out."""
    workload = paged_decode_case(1, 16, 4, [1025], 128, 128)
    check(workload, GQAPagedFwdOp(is_causal=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    ("q_len", "cache_len", "pool_pages"),
    [
        pytest.param(3, 13, 1, marks=pytest.mark.smoke, id="chunk-one-page"),
        pytest.param(2100, 2100, 36, marks=pytest.mark.full, id="prefill-36-pages"),
    ],
)
def test_gqa_paged_one_request_over_the_whole_pool(
    q_len: int, cache_len: int, pool_pages: int
) -> None:
    """Qwen3.8-27B's attention calls: 24 query heads over 4 KV heads of 256, causal, bfloat16,
    one request whose table spans the whole pool of 64-row pages. Guards their compile: the
    pipelined wait's index reached codegen unfolded and failed with ``Downcast from tirx.Sub
    to ir.IntImm``."""
    workload = GQAPagedFwdWorkload(
        24,
        4,
        256,
        [q_len],
        [cache_len],
        64,
        max_pages_per_req=pool_pages,
        num_pages=pool_pages,
        dtype=torch.bfloat16,
    )
    check(workload, GQAPagedFwdOp(is_causal=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    "dtype,q_lens,cache_lens,page_size,dim,semantics",
    [
        pytest.param(
            torch.float16, [1, 3], [129, 63], 64, 128, {}, marks=pytest.mark.smoke, id="fp16-split"
        ),
        pytest.param(
            torch.bfloat16, [1, 3], [129, 63], 64, 128, {}, marks=pytest.mark.smoke, id="bf16-split"
        ),
        pytest.param(
            torch.float16,
            [160, 129],
            [256, 193],
            256,
            64,
            {"rope_layout": "interleaved"},
            marks=pytest.mark.full,
            id="interleaved-unsplit",
        ),
        pytest.param(
            torch.float16,
            [7, 0, 130],
            [99, 0, 145],
            48,
            128,
            {"rotary_dim": 48, "sm_scale": 0.25},
            marks=pytest.mark.full,
            id="partial-odd-pages",
        ),
        pytest.param(
            torch.float16,
            [2, 1],
            [65, 97],
            16,
            256,
            {"rotary_dim": 64, "rope_layout": "interleaved", "softcap": 2.0},
            marks=pytest.mark.full,
            id="partial-interleaved-softcap",
        ),
        pytest.param(
            torch.float16,
            [65, 3],
            [129, 33],
            64,
            128,
            {"is_causal": False, "window_size_left": 17, "window_size_right": 3},
            marks=pytest.mark.full,
            id="two-sided-window",
        ),
        pytest.param(
            torch.float16,
            [3, 1],
            [65, 33],
            64,
            128,
            {"is_causal": False},
            marks=pytest.mark.full,
            id="noncausal",
        ),
    ],
)
def test_gqa_paged_rope_reads_logical_positions(
    dtype: torch.dtype,
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dim: int,
    semantics: dict,
) -> None:
    """Rotate logical positions through fragmented pages without modifying the cache.

    Poisoned cache tails must not enter either the rotary table lookup or the value sum.
    """
    semantics = {"pos_encoding_mode": "rope", **semantics}
    workload = paged_case(
        q_lens, cache_lens, page_size, dtype, heads=16, heads_kv=4, dim=dim, **semantics
    )
    inputs = workload.gen_inputs()
    for request, length in enumerate(cache_lens):
        slots = torch.arange(length, inputs[3].shape[1] * page_size, device=inputs[0].device)
        stale = (inputs[3][request, slots // page_size], slots % page_size)
        inputs[1][stale] = float("nan")
        inputs[2][stale] = float("inf")
    check(workload, GQAPagedFwdOp(**{"is_causal": True, **semantics}), *inputs)


@pytest.mark.smoke
@pytest.mark.cuda_only("cuda-graph")
def test_gqa_paged_rope_replays_positions_from_device_lengths() -> None:
    """Replay must rotate at the current cache positions and current packed Q boundaries."""
    workload = GQAPagedFwdWorkload(
        16,
        4,
        128,
        [1, 3],
        [129, 65],
        64,
        3,
        6,
        torch.float16,
        pos_encoding_mode="rope",
        rotary_dim=64,
    )
    inputs = workload.gen_inputs()
    op = GQAPagedFwdOp(is_causal=True, pos_encoding_mode="rope", rotary_dim=64)
    graph = CapturedGraph((op, inputs))
    inputs[4].copy_(torch.tensor([33, 63], device=inputs[0].device, dtype=torch.int32))
    inputs[5][1] = 2
    workload.q_lens, workload.cache_lens = [2, 2], [33, 63]
    # Only the lengths and query boundaries move; the tokens and tables stay.
    graph.replay(held=[x for i, x in enumerate(inputs) if i not in (4, 5)])
    check(workload, op, *inputs, runs=lambda *args: graph.outputs[0])


class GQAPagedDecodeFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, heads_kv, cache_lens, dim, page_size, dtype",
            [
                pytest.param(
                    2, 16, 4, [513, 1000], 128, 128, torch.float16, marks=pytest.mark.smoke
                ),
                pytest.param(
                    2, 16, 4, [513, 1000], 128, 128, torch.bfloat16, marks=pytest.mark.smoke
                ),
                # The default tile at head dim 512 overflows every GPU's shared memory.
                pytest.param(
                    2, 16, 4, [513, 1000], 512, 128, torch.float16, marks=pytest.mark.smoke
                ),
                pytest.param(1, 16, 8, [512], 128, 128, torch.float16, marks=pytest.mark.full),
                pytest.param(2, 8, 4, [1024, 700], 64, 256, torch.float16, marks=pytest.mark.full),
                pytest.param(1, 32, 8, [200], 128, 64, torch.float16, marks=pytest.mark.full),
                pytest.param(1, 16, 4, [2048], 128, 512, torch.float16, marks=pytest.mark.full),
                pytest.param(1, 32, 16, [512], 64, 128, torch.float16, marks=pytest.mark.full),
                pytest.param(
                    4, 32, 8, [100, 16, 77, 300], 128, 16, torch.float16, marks=pytest.mark.full
                ),
            ],
        ),
    ]


@GQAPagedDecodeFixture
def test_gqa_paged_decode_op(
    batch: int,
    heads: int,
    heads_kv: int,
    cache_lens: list[int],
    dim: int,
    page_size: int,
    dtype: torch.dtype,
) -> None:
    workload = paged_decode_case(batch, heads, heads_kv, cache_lens, dim, page_size, dtype)
    check(workload, GQAPagedFwdOp(is_causal=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    "sm_scale, softcap, cache_lens, q_len",
    [
        pytest.param(0.25, None, [512, 300], 1, marks=pytest.mark.smoke, id="custom-sm-scale"),
        pytest.param(None, 2.0, [512, 300], 1, marks=pytest.mark.full, id="softcap"),
        # Unequal lengths on the split path leave the short request with empty splits.
        pytest.param(None, None, [4096, 128], 1, marks=pytest.mark.full, id="unequal-split"),
        pytest.param(None, None, [700, 300], 4, marks=pytest.mark.full, id="causal"),
    ],
)
def test_gqa_paged_decode_score_controls(
    sm_scale: float | None, softcap: float | None, cache_lens: list[int], q_len: int
) -> None:
    """Score controls preserve masking."""
    workload = paged_decode_case(
        len(cache_lens),
        16,
        8,
        cache_lens,
        128,
        128,
        q_len=q_len,
        sm_scale=sm_scale,
        softcap=softcap,
    )
    op = GQAPagedFwdOp(is_causal=True, sm_scale=sm_scale, softcap=softcap)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("batch", [pytest.param(2, id="generic"), pytest.param(1, id="bs1")])
def test_gqa_paged_decode_pool_is_independent_of_table_width(batch: int) -> None:
    """A pool holding more pages than the tables name reads only the named ones."""
    workload = paged_decode_case(batch, 32, 4, [2048] * batch, 128, 256, pool_pages=4 * batch * 8)
    check(workload, GQAPagedFwdOp(is_causal=True), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("page_size", [192, 96, 48])
def test_gqa_paged_reversed_page_table(page_size: int) -> None:
    """A page table that permutes the pool is read through, for pages of any length."""
    workload = paged_decode_case(1, 16, 4, [page_size * 16], 128, page_size)
    inputs = list(workload.gen_inputs())
    inputs[3] = inputs[3].flip(-1).contiguous()
    check(workload, GQAPagedFwdOp(is_causal=True), *inputs)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "cache_lens",
    [pytest.param([700, 130], id="no-split"), pytest.param([2048, 1500], id="split")],
)
def test_gqa_paged_multi_token_causal(cache_lens: list[int]) -> None:
    """Several query tokens per request, with a head group's rows spanning two row blocks."""
    workload = paged_decode_case(2, 32, 2, cache_lens, 64, 64, q_len=5)
    check(workload, GQAPagedFwdOp(is_causal=True), *workload.gen_inputs())


@pytest.mark.parametrize(
    ("cache_lens", "page_size", "q_len"),
    [
        # Pages of 64 hold copied key tiles of 64 rows, and pages of 256 tiles of 128. Five
        # query tokens a request leave the device short of row tiles, so the key range is
        # split; 160 fill it, so it is not, and on SM90 they fill warp-specialized query
        # tiles whose key tile is two 64-row pages or part of a 256-row one.
        pytest.param([63, 130], 64, 5, marks=pytest.mark.smoke, id="tile-64-split"),
        pytest.param([2047, 1501], 256, 5, marks=pytest.mark.full, id="tile-128-split"),
        pytest.param([700, 450], 64, 160, marks=pytest.mark.full, id="tile-64"),
        pytest.param([700, 450], 256, 160, marks=pytest.mark.full, id="tile-128"),
    ],
)
def test_gqa_paged_drops_stale_rows_past_the_cache(
    cache_lens: list[int], page_size: int, q_len: int
) -> None:
    """A page keeps stale rows past a request's cache; a NaN among them must not reach the
    output through the key tile the cache end cuts."""
    workload = paged_decode_case(2, 32, 8, cache_lens, 128, page_size, q_len=q_len)
    inputs = poisoned_inputs(workload)
    check(workload, GQAPagedFwdOp(is_causal=True), *inputs)


@pytest.mark.smoke
@pytest.mark.sm90
def test_gqa_paged_repeated_calls_claim_every_query_tile() -> None:
    """SM90 persistent CTAs claim query tiles from a counter one op keeps across calls on a
    stream; every call claims them all again."""
    workload = paged_decode_case(2, 32, 8, [700, 450], 128, 64, q_len=160)
    inputs = workload.gen_inputs()
    op = GQAPagedFwdOp(is_causal=True)
    for length in (700, 513):
        inputs[4][0] = length
        workload.cache_lens[0] = length
        check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.sm90
def test_gqa_paged_calls_overlapping_on_two_streams_each_claim_every_tile() -> None:
    """A warm op launched on two streams at once claims each stream's tiles from that
    stream's counter, so neither call takes the other's."""
    # Long enough that the two streams' launches run at the same time.
    workload = paged_decode_case(16, 32, 8, [8192] * 16, 128, 64, q_len=256)
    inputs = workload.gen_inputs()
    op = GQAPagedFwdOp(is_causal=True)
    check(workload, op, *inputs)
    check_overlapping_streams(op, inputs)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("cache_len", "reverse_pages"),
    [
        pytest.param(512, False, id="four-splits"),
        pytest.param(4096, True, id="ctx-reversed-pages"),
    ],
)
def test_gqa_paged_decode_bs1_tiers(cache_len: int, reverse_pages: bool) -> None:
    """A 4-split and a 32-split table, the second with reversed pages, a page translation
    that changes the output."""
    torch.manual_seed(0)
    workload = paged_decode_case(1, 32, 4, [cache_len], 128, 256)
    inputs = list(workload.gen_inputs())
    if reverse_pages:
        inputs[3] = inputs[3].flip(-1).contiguous()
    op = GQAPagedFwdOp(is_causal=True)
    check(workload, op, *inputs)


@pytest.mark.parametrize(
    ("q_lens", "cache_lens", "page_size", "dim", "dtype", "op_kwargs"),
    [
        pytest.param(
            [0, 1, 5, 1],
            [300, 512, 600, 7],
            64,
            128,
            torch.float16,
            {},
            marks=pytest.mark.smoke,
            id="ragged-with-empty",
        ),
        pytest.param(
            [3, 1], [129, 48], 48, 128, torch.bfloat16, {}, marks=pytest.mark.smoke, id="bf16"
        ),
        # Head dimension 64, where the key tile is gathered at a width the page does not hold.
        pytest.param(
            [1, 1],
            [1000, 513],
            64,
            64,
            torch.float16,
            {"window_size_left": 128},
            marks=pytest.mark.full,
            id="window",
        ),
        pytest.param(
            [7, 3],
            [300, 200],
            128,
            128,
            torch.float16,
            {"is_causal": False, "window_size_left": 64, "window_size_right": 32},
            marks=pytest.mark.full,
            id="both-windows-noncausal",
        ),
        # A page no key tile fits inside: the key tile is gathered row by row.
        pytest.param(
            [1, 1],
            [400, 131],
            65,
            128,
            torch.float16,
            {},
            marks=pytest.mark.full,
            id="page-no-tile-fits",
        ),
        pytest.param(
            [1],
            [300],
            32,
            256,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="batch-1-head-dim-256-on-32-row-pages",
        ),
        # The only shape where the causal bound and the window bound both bind: a request
        # with one query token sees its whole cache, so its causal bound masks nothing.
        pytest.param(
            [6, 1, 0],
            [300, 500, 128],
            64,
            128,
            torch.float16,
            {"window_size_left": 64},
            marks=pytest.mark.full,
            id="causal-window-multi",
        ),
        pytest.param(
            [2, 0, 9],
            [700, 64, 33],
            16,
            128,
            torch.float16,
            {"softcap": 30.0},
            marks=pytest.mark.full,
            id="softcap",
        ),
        # The three shapes that isolate one term of the key-tile classification each. A tile
        # is masked per element only where a bound cuts it, so a term that never fires on any
        # case is a term no test pays for.
        # Causal only: a cache length the key tile divides, so the cache end never cuts and
        # the causal bound is the only term that can.
        pytest.param(
            [5, 2],
            [512, 256],
            64,
            128,
            torch.float16,
            {},
            marks=pytest.mark.full,
            id="causal-aligned-cache",
        ),
        # Neither causal nor windowed: the cache end is then the only term that can cut.
        pytest.param(
            [3, 2],
            [250, 130],
            64,
            128,
            torch.float16,
            {"is_causal": False},
            marks=pytest.mark.full,
            id="cache-end-only",
        ),
        # A right window narrower than the request's own query span, over a cache the key
        # tile divides: the right bound is then the only term that cuts.
        pytest.param(
            [64, 8],
            [256, 128],
            64,
            128,
            torch.float16,
            {"is_causal": False, "window_size_right": 8},
            marks=pytest.mark.full,
            id="right-window-only",
        ),
    ],
)
def test_gqa_paged_packed_query_lengths(
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dim: int,
    dtype: torch.dtype,
    op_kwargs: dict,
) -> None:
    """Calls the decode region does not serve: ragged lengths, windows, and odd pages, among
    them a batch-1 head-dimension-256 decode on pages that hold no whole 64-row key tile."""
    workload = paged_case(q_lens, cache_lens, page_size, dtype, dim=dim, **op_kwargs)
    check(workload, GQAPagedFwdOp(**{"is_causal": True, **op_kwargs}), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="GQAPagedFwdOp")
@pytest.mark.parametrize(
    "batch, longest, call",
    [
        pytest.param(2, 4096, {"heads": 32, "dim": 128}, marks=pytest.mark.smoke, id="dynamic"),
        pytest.param(
            1, 4096, {"heads": 32, "dim": 128}, marks=pytest.mark.full, id="single-request"
        ),
        pytest.param(
            1,
            4096,
            {"heads": 24, "dim": 256, "dtype": torch.bfloat16},
            marks=pytest.mark.full,
            id="qwen3.8-27b",
        ),
        pytest.param(
            1,
            4128,
            {"heads": 24, "dim": 256, "dtype": torch.bfloat16},
            marks=pytest.mark.full,
            id="qwen3.8-27b-4128",
        ),
    ],
)
def test_gqa_paged_graph_replay(batch: int, longest: int, call: dict) -> None:
    """Dispatch is static; packed lengths and cache lengths remain replay inputs.

    A single request holds the one packing of its one query token, and skips the captured
    cache length, at which its cache lengths would hold their captured values.
    """
    call = {"page_size": 64, **call}
    workload = paged_decode_case(batch, heads_kv=4, cache_lens=[longest, 64][:batch], **call)
    inputs = workload.gen_inputs()
    inputs[4][0] = 128  # A mostly empty table must also be safe on the split path.
    workload.cache_lens[0] = 128
    op = GQAPagedFwdOp(is_causal=True)
    graph = CapturedGraph((op, inputs))
    graph.renew(workload.gen_inputs())
    pages = torch.randperm(inputs[1].shape[0], device=inputs[3].device)
    inputs[3].copy_(pages[inputs[3]])
    # Same tensor addresses and shapes, different sequence boundaries. The dynamic
    # path must not keep the uniform packing it saw during warmup or capture.
    if batch == 2:
        inputs[5][1] = 0
        workload.q_lens = [0, 2]
        inputs[4][-1] = 63
        workload.cache_lens[-1] = 63
    v_cache, block_table, page_size = inputs[2], inputs[3][0], inputs[2].shape[1]
    live_values = v_cache.clone()
    for length in (128, 2048, longest, 63, 0)[2 - batch :]:
        inputs[4][0] = length
        workload.cache_lens[0] = length
        # Slots past the cache keep stale contents; a non-finite one must not reach the output.
        v_cache.copy_(live_values)
        slots = torch.arange(length, block_table.numel() * page_size, device=v_cache.device)
        v_cache[block_table[slots // page_size], slots % page_size] = float("nan")
        graph.replay(held=[inputs[5]] if batch == 1 else [])
        check(workload, op, *inputs, runs=lambda *args: graph.outputs[0])


@pytest.mark.smoke
def test_gqa_paged_sink_normalization() -> None:
    """A small paged prefill includes one denominator-only logit per query head."""
    workload = GQAPagedFwdWorkload(8, 2, 64, [17], [65], 32, 3, 3, torch.bfloat16, has_sinks=True)
    inputs = workload.gen_inputs()
    check(workload, GQAPagedFwdOp(is_causal=True), *inputs)


@pytest.mark.smoke
@pytest.mark.skipif(
    torch.device(run_device()).type == "cpu",
    reason="mixes a run-device tensor with a cpu one, so the run device is not cpu",
)
def test_gqa_paged_rejects_invalid_tensor_contract() -> None:
    """Unsupported Q dtypes and malformed sinks fail at the public signature check."""
    from tileops._ops._signature_codegen import CheckError

    workload = GQAPagedFwdWorkload(8, 2, 64, [1], [1], 16, 1, 1, torch.float16, has_sinks=True)
    inputs = workload.gen_inputs()
    op = GQAPagedFwdOp(is_causal=True)
    with pytest.raises(CheckError, match="dtype"):
        op(inputs[0].float(), *inputs[1:])
    for bad_sink, message in (
        (inputs[-1].half(), "dtype"),
        (inputs[-1][:-1], "H|shape|size"),
        (inputs[-1].cpu(), "device"),
    ):
        with pytest.raises(CheckError, match=message):
            op(*inputs[:-1], bad_sink)
    # A cache scale is per tensor, [1], or per request and KV head, [B, H_kv].
    fp8 = paged_case([1], [1], 16, torch.float16, cache_dtype=FP8, heads=8, heads_kv=2, dim=64)
    inputs = list(fp8.gen_inputs())
    inputs[7] = inputs[8] = torch.ones(2, dtype=torch.float32, device=inputs[0].device)
    with pytest.raises(CheckError, match="SK|shape|rule"):
        op(*inputs)


@pytest.mark.parametrize(
    "cache_dtype",
    [
        pytest.param(torch.float16, id="fp16", marks=pytest.mark.smoke),
        pytest.param(torch.float8_e4m3fn, id="fp8-cache", marks=pytest.mark.full),
    ],
)
def test_gqa_paged_write_then_read(cache_dtype: torch.dtype) -> None:
    """Append across a fragmented page boundary, then attend the stored new tokens."""
    case = GQAPagedFwdWorkload(
        8, 2, 64, [3, 1], [66, 128], 64, 3, 6, torch.float16, cache_dtype=cache_dtype
    )
    inputs = case.gen_inputs()
    write_workload, write_inputs = case.append_workload(inputs)
    write_op = PagedKVCacheWriteFwdOp()
    check(
        write_workload,
        write_op,
        *write_inputs,
        runs=with_written_inputs(write_op),
    )
    write_op(*write_inputs)
    check(case, GQAPagedFwdOp(is_causal=True), *inputs)


@pytest.mark.smoke
def test_fragmented_block_table() -> None:
    batch, pages_per_req = 4, 8
    pool_pages = batch * pages_per_req

    disjoint = make_fragmented_block_table(batch, pages_per_req, pool_pages)
    assert disjoint.shape == (batch, pages_per_req)
    assert sorted(disjoint.flatten().tolist()) == list(range(pool_pages))
    assert not torch.equal(
        disjoint,
        torch.arange(pool_pages, dtype=torch.int32, device=run_device()).reshape(batch, -1),
    )

    shared = make_fragmented_block_table(batch, pages_per_req, pages_per_req).tolist()
    for row in shared:
        assert sorted(row) == list(range(pages_per_req))
    assert not all(row == sorted(row) for row in shared)

    assert torch.equal(disjoint, make_fragmented_block_table(batch, pages_per_req, pool_pages))

    case = GQAPagedFwdWorkload(16, 4, 128, [64, 64], [192, 192], 64, 3, 6, torch.float16)
    table = case.gen_inputs()[3]
    assert sorted(table.flatten().tolist()) == list(range(6))
