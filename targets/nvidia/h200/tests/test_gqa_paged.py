"""The H200 kernels behind gqa_paged calls: selection, tuning and internals."""

import dataclasses

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.ops.gqa_paged_helpers import paged_case, paged_decode_case, poisoned_inputs
from tests.workload_test_base import check
from tileops.attention import GQAPagedFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.gqa.paged import GQAPagedFwdWorkload
from tileops.validation.workloads.device import run_device
from tileops_nvidia_h200.attention.gqa.paged import GQAPagedFwdKernel
from tileops_nvidia_h200.attention.gqa.paged_ws import GQAPagedFwdWSKernel

FP8 = torch.float8_e4m3fn


def _causal_canary(workload: GQAPagedFwdWorkload, inputs: tuple) -> tuple:
    """*inputs* with the largest e4m3 value in the values of every key past each request's
    first query position, so a row that sees a later key stands out past the FP8 tolerance."""
    v_cache, block_table, page_size = inputs[2], inputs[3], workload.page_size
    for request, (q_len, kv_len) in enumerate(
        zip(workload.q_lens, workload.cache_lens, strict=True)
    ):
        if q_len < 2:
            continue
        keys = torch.arange(kv_len - q_len + 1, kv_len, device=v_cache.device)
        v_cache[block_table[request, keys // page_size], keys % page_size] = 448.0
    return inputs


# A chunk count a case does not bound.
ANY = (1, None)


def _fp8_op(workload: GQAPagedFwdWorkload, **semantics) -> GQAPagedFwdOp:
    return GQAPagedFwdOp(out_dtype=workload.out_dtype, **{"is_causal": True, **semantics})


def _kernel(op: GQAPagedFwdOp, inputs: tuple) -> object:
    """The in-tree kernel *op* selects for a call on *inputs*."""
    q, k_cache, _, block_table, _, _, _, k_scale, _, rope_cos, _, sinks = inputs
    call = op._paged_call(q, k_cache, block_table, k_scale, rope_cos, sinks)
    return op.kernel_for("gqa_paged", lambda: call)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("q_lens", "cache_lens", "pool_pages", "split", "pos_encoding_mode"),
    [
        pytest.param(
            [3] + [1] * 23,
            [257] + [33] * 23,
            120,
            False,
            "none",
            marks=pytest.mark.smoke,
            id="none-unsplit",
        ),
        pytest.param([3, 1], [257, 33], 10, True, "rope", marks=pytest.mark.smoke, id="rope-split"),
        # Fewer query tokens than requests: a tile estimate below the request count.
        pytest.param(
            [1] + [0] * 6,
            [257] + [33] * 6,
            16,
            True,
            "none",
            marks=pytest.mark.full,
            id="empty-request-split",
        ),
    ],
)
def test_gqa_paged_split(
    q_lens: list[int], cache_lens: list[int], pool_pages: int, split: bool, pos_encoding_mode: str
) -> None:
    """One split or several preserve masks and the split LSE merge.

    Enough request tiles fill the multiprocessors without a split; two requests take several.
    """

    semantics = dict(pos_encoding_mode=pos_encoding_mode)
    workload = GQAPagedFwdWorkload(
        16, 4, 128, q_lens, cache_lens, 64, 5, pool_pages, torch.float16, **semantics
    )
    op = GQAPagedFwdOp(**{"is_causal": True, **semantics})
    inputs = workload.gen_inputs()
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdKernel)
    config = kernel.config
    tiles = kernel._tile_estimate(inputs[0].shape[0], config["block_M"])
    assert (kernel._splits_for(tiles, config) > 1) == split
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("heads", "heads_kv", "dim", "q_len", "semantics"),
    [
        pytest.param(16, 2, 64, 4, {"has_sinks": True}, marks=pytest.mark.smoke, id="dim-64-sinks"),
        pytest.param(16, 4, 256, 2, {}, marks=pytest.mark.full, id="dim-256"),
        pytest.param(8, 2, 144, 4, {}, marks=pytest.mark.full, id="dim-144"),
    ],
)
def test_gqa_paged_split_combine_row_blocks(
    heads: int, heads_kv: int, dim: int, q_len: int, semantics: dict
) -> None:
    """The combine merges a query tile in blocks of rows (16 at dimension 64, 4 at 256, and 8
    at 144, where four rows of 16-byte vectors leave a thread a part of a row but eight rows
    split evenly over the threads): each request's rows span two blocks or more, a block past
    them stores nothing, and the weight table of sixteen chunks or more is stored split-major."""

    workload = paged_decode_case(2, heads, heads_kv, [4096] * 2, dim, 64, q_len=q_len, **semantics)
    op = GQAPagedFwdOp(is_causal=True)
    inputs = workload.gen_inputs()
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdKernel)
    config = kernel.config
    tiles = kernel._tile_estimate(inputs[0].shape[0], config["block_M"])
    assert kernel._splits_for(tiles, config) >= 16
    check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("semantics", "kernel_name"),
    [
        ({"is_causal": True, "window_size_left": 254}, "GQAPagedFwdKernel"),
        (
            {"is_causal": False, "window_size_left": 255, "window_size_right": 255},
            "GQAPagedFwdWSKernel",
        ),
        # INT32_MAX hides no key; added to a query position it overflows int32.
        ({"is_causal": True, "window_size_right": 2**31 - 1}, "GQAPagedFwdWSKernel"),
    ],
    ids=["left-inside-table", "both-at-last-key", "right-int32-max"],
)
def test_gqa_paged_window_reaching_the_last_key_is_no_window(
    semantics: dict, kernel_name: str
) -> None:
    """Without RoPE, the WS kernel serves a window reaching key 255, the last of four 64-row
    pages, and refuses one a key narrower. A window of INT32_MAX keys is no window."""
    workload = GQAPagedFwdWorkload(16, 4, 128, [256], [256], 64, 4, 4, torch.float16, **semantics)
    op = GQAPagedFwdOp(**semantics)
    inputs = workload.gen_inputs()
    assert type(_kernel(op, inputs)).__name__ == kernel_name
    check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gqa_paged_decode_keeps_the_narrow_query_tile() -> None:
    """A decode over pages that hold only a key tile narrower than one WGMMA keeps the 64-row
    query tile: its four rows a request would pad the wide one."""

    semantics = {"window_size_left": 512}
    workload = paged_decode_case(4, 32, 8, [700] * 4, 128, 48, torch.bfloat16, **semantics)
    op = GQAPagedFwdOp(is_causal=True, **semantics)
    inputs = workload.gen_inputs()
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdKernel)
    assert (kernel.config["block_M"], kernel.config["block_N"]) == (64, 48)
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("batch", "page_size", "pages", "semantics", "expected"),
    [
        pytest.param(2, 64, 256, {}, 8, marks=pytest.mark.smoke, id="copied"),
        pytest.param(2, 16, 8192, {"dim": 64}, 41, marks=pytest.mark.smoke, id="gathered"),
        pytest.param(40, 16, 1024, {}, 1, marks=pytest.mark.smoke, id="unsplit"),
        pytest.param(2, 16, 4096, {"dim": 64}, 32, marks=pytest.mark.full, id="combine-bound"),
        pytest.param(2, 64, 256, {"fuse_rope": True}, 16, marks=pytest.mark.full, id="rotated"),
        pytest.param(8, 16, 160, {"dim": 64}, 5, marks=pytest.mark.full, id="chunk-limit"),
        pytest.param(2, 16, 128, {"dim": 64}, 9, marks=pytest.mark.full, id="short-range"),
        pytest.param(8, 16, 64, {}, 4, marks=pytest.mark.full, id="stacked-start"),
        pytest.param(1, 16, 1024, {}, 17, marks=pytest.mark.full, id="stacked-combine-bound"),
        pytest.param(
            1, 16, 1024, {"fuse_rope": True}, 33, marks=pytest.mark.full, id="stacked-rotated"
        ),
        pytest.param(
            2,
            16,
            1024,
            {"dim": 64, "window_size_left": 1024},
            9,
            marks=pytest.mark.full,
            id="left-window",
        ),
        pytest.param(
            2, 64, 256, {"window_size_left": 64}, 2, marks=pytest.mark.full, id="window-key-tiles"
        ),
    ],
)
def test_gqa_paged_split_count(
    batch: int, page_size: int, pages: int, semantics: dict, expected: int
) -> None:
    """Fixed H200 geometry makes each split-policy branch testable on any device."""

    kernel = object.__new__(GQAPagedFwdKernel)
    kernel.batch, kernel.dim, kernel.heads_kv = batch, 128, 8
    kernel.page_size, kernel.max_pages_per_req, kernel.dtype = page_size, pages, torch.float16
    kernel.is_causal, kernel.window_size_left, kernel.window_size_right = True, -1, -1
    kernel.fuse_rope = False
    kernel._processors, kernel._sm_shared_bytes = 132, 228 * 1024
    kernel._cta_reserved_bytes, kernel._sm_threads = 1024, 2048
    for name, value in semantics.items():
        setattr(kernel, name, value)
    config = {"block_M": 64, "block_N": 64, "num_stages": 2, "threads": 128}
    assert kernel._splits_for(batch, config) == expected
    # The combine holds a kernel for every count above one that a tile count on its side of
    # the request count takes.
    for few, tiles in ((True, range(1, kernel.batch)), (False, range(kernel.batch, 4096))):
        counts = {kernel._splits_for(t, config) for t in tiles} - {1}
        assert kernel._split_counts(config, few) == tuple(sorted(counts))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gqa_paged_split_program_serves_every_chunk_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One config generation builds one split scan, one unsplit scan and one combine program
    for all chunk counts; a new generation builds them again."""
    built, merged = [], []
    compile_scan = GQAPagedFwdKernel._compile
    compile_combine = GQAPagedFwdKernel._compile_combine
    counts = {64: 4, 16: 7, 96: 2, 600: 1}
    tiles_to_count = {}

    def counted(self, cfg, split, *layout):
        built.append(split)
        return compile_scan(self, cfg, split, *layout)

    def counted_combine(self, cfg, few):
        merged.append(self._split_counts(cfg, few))
        return compile_combine(self, cfg, few)

    monkeypatch.setattr(GQAPagedFwdKernel, "_compile", counted)
    monkeypatch.setattr(GQAPagedFwdKernel, "_compile_combine", counted_combine)
    monkeypatch.setattr(
        GQAPagedFwdKernel, "_splits_for", lambda self, tiles, config: tiles_to_count[tiles]
    )
    split_counts = GQAPagedFwdKernel._split_counts
    monkeypatch.setattr(
        GQAPagedFwdKernel,
        "_split_counts",
        lambda self, config, few: (
            split_counts(self, config, few) if config.get("num_split") else (2, 4, 7)
        ),
    )
    op = GQAPagedFwdOp(is_causal=True)
    kernels = set()
    for step, first in enumerate((64, 16, 96, 600, 64, 64)):
        workload = paged_case([first, first + 1], [1024] * 2, 1, torch.float16, heads=8, heads_kv=2)
        inputs = workload.gen_inputs()
        kernel = _kernel(op, inputs)
        assert isinstance(kernel, GQAPagedFwdKernel)
        kernels.add(id(kernel))
        tiles = kernel._tile_estimate(inputs[0].shape[0], kernel.config["block_M"])
        tiles_to_count[tiles] = counts[first]
        if step == 5:
            kernel.config = {**kernel.config, "num_split": counts[64]}
        check(workload, op, *inputs)
    assert len(kernels) == 1
    assert built == [True, False, True]
    assert merged == [(2, 4, 7), (4,)]


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_paged_refuses_a_head_dim_off_mma_k_slices() -> None:
    """A head dim of 72 is refused before anything is built.

    Every paged kernel contracts the head dim in 16-wide matrix-multiply-accumulate (MMA)
    k-slices.
    """
    workload = paged_decode_case(1, 8, 2, [300], 72, 64)
    op = GQAPagedFwdOp(is_causal=True)
    with pytest.raises(OpNotAvailableError, match="multiple of 16"):
        op(*workload.gen_inputs())
    for interface in GQAPagedFwdOp.interfaces:
        assert not op._entries_built(interface)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "cache_dtype",
    [
        pytest.param(torch.float16, marks=pytest.mark.smoke, id="rotated-channels"),
        pytest.param(torch.float8_e4m3fn, marks=pytest.mark.full, id="whole-pages"),
    ],
)
def test_gqa_paged_rope_window_prepares_from_the_first_window(cache_dtype: torch.dtype) -> None:
    """Under a left window the RoPE preparation writes keys from the key tile holding the
    request's first query's window start, which lies tiles before its last query's."""

    semantics = {"pos_encoding_mode": "rope", "window_size_left": 100}
    workload = paged_case(
        [300, 200], [1500, 1300], 64, torch.float16, cache_dtype=cache_dtype, **semantics
    )
    op = GQAPagedFwdOp(is_causal=True, **semantics)
    inputs = workload.gen_inputs()
    assert isinstance(_kernel(op, inputs), GQAPagedFwdWSKernel)
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "rotary_dim, rope_layout, cache_dtype, dim",
    [
        pytest.param(40, "neox", torch.float16, 128, marks=pytest.mark.smoke, id="rotary-40-neox"),
        pytest.param(
            36,
            "interleaved",
            torch.float16,
            128,
            marks=pytest.mark.full,
            id="rotary-36-interleaved",
        ),
        pytest.param(
            36, "neox", torch.float8_e4m3fn, 128, marks=pytest.mark.full, id="rotary-36-fp8"
        ),
        pytest.param(
            34, "interleaved", torch.float16, 256, marks=pytest.mark.full, id="rotary-34-dim256"
        ),
    ],
)
def test_gqa_paged_rope_prepares_whole_vectors(
    rotary_dim: int, rope_layout: str, cache_dtype: torch.dtype, dim: int
) -> None:
    """On SM90, where dispatch selects the warp-specialized kernel for packings of whole
    query tiles, RoPE serves rotated widths whose half and whose unrotated tails are not a
    multiple of the widest vector access, in both layouts, over a 16-bit and an FP8 cache, and
    at head dimension 256."""

    semantics = {"pos_encoding_mode": "rope", "rotary_dim": rotary_dim, "rope_layout": rope_layout}
    workload = paged_case(
        [300, 200], [1500, 1300], 64, torch.float16, dim=dim, cache_dtype=cache_dtype, **semantics
    )
    op = GQAPagedFwdOp(is_causal=True, **semantics)
    inputs = workload.gen_inputs()
    assert isinstance(_kernel(op, inputs), GQAPagedFwdWSKernel)
    check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "cache_dtype, width, served",
    [(torch.float16, 528, True), (torch.float8_e4m3fn, 528, False), (torch.float16, 768, False)],
    ids=["16-bit-cache", "fp8-cache", "16-bit-at-budget"],
)
def test_gqa_paged_rope_scratch_counts_written_channels(
    cache_dtype: torch.dtype, width: int, served: bool
) -> None:
    """RoPE preparation over a 16-bit cache writes only the rotated key channels, so eight
    33792-key requests at dimension 256 with 64 rotated channels fit the warp-specialized
    scratch budget; an FP8 cache, whose keys and values are written whole, does not. At 768
    pages a request, the query and key channels fill the budget exactly and the values'
    one-row placeholder exceeds it."""

    meta = torch.device("meta")
    q = torch.empty(8192, 32, 256, dtype=torch.float16, device=meta)
    k_pages = torch.empty(8 * width, 64, 8, 256, dtype=cache_dtype, device=meta)
    table = torch.empty(8, width, dtype=torch.int32, device=meta)
    rope_cos = torch.empty(width * 64, 32, dtype=torch.float16, device=meta)
    k_scale = torch.empty(1, device=meta) if cache_dtype == torch.float8_e4m3fn else None
    op = GQAPagedFwdOp(is_causal=True, pos_encoding_mode="rope", rotary_dim=64)
    refusal = GQAPagedFwdWSKernel.refusal(op._paged_call(q, k_pages, table, k_scale, rope_cos))
    assert (refusal is None) == served, refusal


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_gqa_paged_rope_prefill_replays_rotated_key_channels() -> None:
    """A replayed warp-specialized RoPE prefill rotates its 64 leading key channels at the
    current device lengths and query offsets, reads the rest of each key and the values from
    the poisoned cache, and drops the stale rows past each cache end."""

    semantics = {"pos_encoding_mode": "rope", "rotary_dim": 64}
    workload = paged_case(
        [64, 40], [300, 200], 64, torch.float16, heads=16, heads_kv=4, **semantics
    )
    inputs = poisoned_inputs(workload)
    op = GQAPagedFwdOp(**{"is_causal": True, **semantics})
    assert isinstance(_kernel(op, inputs), GQAPagedFwdWSKernel)
    graph = CapturedGraph((op, inputs))
    inputs[4].copy_(torch.tensor([250, 180], device=inputs[0].device, dtype=torch.int32))
    inputs[5][1] = 50
    workload.q_lens, workload.cache_lens = [50, 54], [250, 180]
    # The rows past the shorter caches turn stale: poison them too.
    for request, length in enumerate(workload.cache_lens):
        slots = torch.arange(length, 300, device=inputs[0].device)
        stale = (inputs[3][request, slots // 64], slots % 64)
        inputs[1][stale] = float("nan")
        inputs[2][stale] = float("nan")
    # The lengths, query boundaries and stale cache rows move; the queries and tables stay.
    graph.replay(held=[x for i, x in enumerate(inputs) if i not in (1, 2, 4, 5)])
    check(workload, op, *inputs, runs=lambda *args: graph.outputs[0])


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gqa_paged_pool_views_align_each_operand() -> None:
    """Exercise the kernel boundary before the Op executor can repair a misaligned view."""
    from tileops._kernels.constants import VECTOR_ACCESS_BYTES
    from tileops_nvidia_h200.attention.gqa.paged_layout import kv_pool_views

    buf = torch.randn(3, 64, 2, 136, dtype=torch.bfloat16, device=run_device())
    aligned, shifted = buf[..., :128], buf[..., 1:129]
    dense = buf.flatten()[1 : 1 + shifted.numel()].view_as(shifted)
    for k, v in ((shifted, aligned), (aligned, shifted), (dense, dense)):
        keys, values, layout = kv_pool_views(k, v)
        assert layout == (64, 0, 0)
        for rows, source in ((keys, k), (values, v)):
            assert rows.is_contiguous() and rows.data_ptr() % VECTOR_ACCESS_BYTES == 0
            assert torch.equal(rows.view_as(source), source)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("q_lens", "cache_dtype", "rope"),
    [
        pytest.param([1, 1], torch.bfloat16, False, marks=pytest.mark.smoke, id="decode"),
        pytest.param([1], torch.bfloat16, False, marks=pytest.mark.full, id="bs1"),
        pytest.param([64, 1], torch.bfloat16, False, marks=pytest.mark.full, id="prefill"),
        pytest.param([3, 1], torch.bfloat16, True, marks=pytest.mark.full, id="rope-split"),
        pytest.param([64, 1], torch.bfloat16, True, marks=pytest.mark.full, id="rope-prefill"),
        pytest.param(
            [1, 1], FP8, False, marks=(pytest.mark.full, pytest.mark.sm90), id="fp8-decode"
        ),
        pytest.param(
            [64, 1], FP8, False, marks=(pytest.mark.full, pytest.mark.sm90), id="fp8-prefill"
        ),
        pytest.param(
            [64, 1], FP8, True, marks=(pytest.mark.full, pytest.mark.sm90), id="fp8-rope-prefill"
        ),
    ],
)
def test_gqa_paged_reads_strided_cache(monkeypatch, q_lens, cache_dtype, rope) -> None:
    """Read fragmented pages directly as the pool switches layout at fixed shape.

    K and V alternate within each head or between pages. The compiled reader must receive
    both original pointers, including V's offset. On Hopper, FP8 prefill uses the dedicated
    FP8 reader without RoPE and the 16-bit reader's preparation pass with RoPE.
    """
    from tileops._kernels.kernel_base import CompiledProgram

    launched = []
    launch = CompiledProgram.__call__

    def record(program, q, k, v, *rest):
        launched.append((k.data_ptr(), v.data_ptr()))
        return launch(program, q, k, v, *rest)

    monkeypatch.setattr(CompiledProgram, "__call__", record)
    semantics = {"pos_encoding_mode": "rope", "rotary_dim": 64} if rope else {}
    workload = paged_case(
        q_lens,
        [159, 83][: len(q_lens)],
        64,
        torch.bfloat16,
        pool_pages=9,
        cache_dtype=cache_dtype,
        **semantics,
    )
    op = GQAPagedFwdOp(is_causal=True, **semantics)
    q, k, v, *rest = workload.gen_inputs()
    interleaved = torch.cat((k, v), dim=-1).chunk(2, dim=-1)
    paired = torch.stack((k, v), dim=1).unbind(1)
    for keys, values in (interleaved, interleaved, paired, (k, v), interleaved):
        launched.clear()
        check(workload, op, q, keys, values, *rest)
        assert (keys.data_ptr(), values.data_ptr()) in launched
    # The paired row map cannot serve K and V with different strides.
    check(workload, op, q, interleaved[0], v, *rest)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    (
        "heads",
        "heads_kv",
        "dim",
        "q_lens",
        "cache_lens",
        "page_size",
        "dtype",
        "op_kwargs",
        "split_small",
    ),
    [
        # One query head a KV head: a head's queries span both consumer warpgroups.
        pytest.param(
            8,
            8,
            128,
            [300, 0, 130],
            [900, 64, 130],
            128,
            torch.bfloat16,
            {},
            True,
            marks=pytest.mark.smoke,
            id="group-1",
        ),
        # Sixteen query heads a KV head, eight query positions each, over 16-row pages.
        pytest.param(
            32,
            2,
            64,
            [70, 1, 9],
            [301, 40, 9],
            16,
            torch.float16,
            {},
            False,
            marks=pytest.mark.smoke,
            id="group-16",
        ),
        # A key tile of two 48-row pages, narrower than the 128 rows a page of 64 gives.
        pytest.param(
            32,
            8,
            128,
            [200, 1],
            [700, 333],
            48,
            torch.bfloat16,
            {},
            False,
            marks=pytest.mark.full,
            id="pages-48",
        ),
        pytest.param(
            32,
            8,
            128,
            [200, 1],
            [700, 333],
            64,
            torch.float16,
            {"is_causal": False},
            False,
            marks=pytest.mark.full,
            id="bidirectional",
        ),
        pytest.param(
            32,
            8,
            128,
            [200, 1],
            [700, 333],
            64,
            torch.float16,
            {"softcap": 30.0},
            False,
            marks=pytest.mark.full,
            id="softcap",
        ),
        # Requests of one and three tokens over 17 and 12 key tiles: their rows fit one
        # warpgroup, so the two warpgroups split the tiles and merge.
        pytest.param(
            32,
            8,
            128,
            [200, 1, 3],
            [700, 2049, 1500],
            64,
            torch.float16,
            {},
            True,
            marks=pytest.mark.full,
            id="split-small-requests",
        ),
        # Dimension 256: one query slot beside the key and value rings.
        pytest.param(
            32,
            8,
            256,
            [300, 1],
            [700, 333],
            64,
            torch.float16,
            {},
            True,
            marks=pytest.mark.full,
            id="dim-256",
        ),
        # 48 query heads over one KV head: flat rows, 128 of the (T * H, D) query a tile.
        pytest.param(
            48,
            1,
            128,
            [200, 70],
            [700, 333],
            64,
            torch.bfloat16,
            {},
            False,
            marks=pytest.mark.full,
            id="flat-group-48",
        ),
        # 24 query heads over one KV head at dimension 64: three consumer warpgroups, 192
        # flat rows a tile.
        pytest.param(
            24,
            1,
            64,
            [200, 70],
            [700, 333],
            64,
            torch.bfloat16,
            {},
            False,
            marks=pytest.mark.full,
            id="flat-dim-64",
        ),
        # A serving step: one long request and thirty single-token requests, ranked, whose
        # tiles split between the warpgroups.
        pytest.param(
            32,
            8,
            128,
            [1024] + [1] * 30 + [0],
            [4096] * 32,
            64,
            torch.float16,
            {},
            True,
            marks=pytest.mark.full,
            id="ranked-serving-step",
        ),
        # Over a table of split width, 128 requests are ranked by cache length before they are
        # claimed and 129 are claimed in packing order; both with tied lengths and empty
        # requests over empty caches.
        pytest.param(
            32,
            8,
            128,
            [64, 0, 66] * 42 + [64, 64],
            [64, 0, 70] * 42 + [64, 1100],
            64,
            torch.float16,
            {},
            True,
            marks=pytest.mark.full,
            id="ranked-128",
        ),
        pytest.param(
            32,
            8,
            128,
            [64, 0, 66] * 43,
            [64, 0, 70] * 42 + [64, 0, 1100],
            64,
            torch.float16,
            {},
            True,
            marks=pytest.mark.full,
            id="claimed-in-order-129",
        ),
        # More query tiles than multiprocessors: each persistent CTA claims several.
        pytest.param(
            32,
            8,
            128,
            [700, 1, 333],
            [1500, 777, 333],
            64,
            torch.bfloat16,
            {},
            True,
            marks=pytest.mark.full,
            id="tiles-past-multiprocessors",
        ),
    ],
)
def test_gqa_paged_warp_specialized_query_tiles(
    heads: int,
    heads_kv: int,
    dim: int,
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dtype: torch.dtype,
    op_kwargs: dict,
    split_small: bool,
) -> None:
    """SM90 copies pages by TMA into tiles that warp-specialized WGMMA reads; requests that
    fill query tiles are cut by their own query and cache lengths. A table of at least eight
    key tiles builds the split of a small request's tiles between the warpgroups."""

    workload = paged_case(
        q_lens, cache_lens, page_size, dtype, heads=heads, heads_kv=heads_kv, dim=dim, **op_kwargs
    )
    op, inputs = GQAPagedFwdOp(**{"is_causal": True, **op_kwargs}), poisoned_inputs(workload)
    check(workload, op, *inputs)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdWSKernel), type(kernel).__name__
    assert kernel.split_small == split_small


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("heads", "heads_kv", "dim", "q_lens", "cache_lens", "page_size", "dtype", "semantics"),
    [
        pytest.param(
            24,
            4,
            256,
            [300, 3, 0, 130],
            [900, 1500, 64, 131],
            64,
            torch.bfloat16,
            {},
            marks=pytest.mark.smoke,
            id="group-6",
        ),
        pytest.param(
            24,
            4,
            128,
            [200, 9, 450],
            [700, 333, 900],
            48,
            torch.bfloat16,
            {"pos_encoding_mode": "rope", "rotary_dim": 64, "window_size_left": 256},
            marks=pytest.mark.full,
            id="group-6-rope-window",
        ),
        pytest.param(
            24,
            4,
            128,
            [200, 1, 450],
            [700, 333, 900],
            64,
            torch.bfloat16,
            {"pos_encoding_mode": "rope", "rotary_dim": 64, "cache_dtype": torch.float8_e4m3fn},
            marks=pytest.mark.full,
            id="group-6-fp8-cache-rope",
        ),
        pytest.param(
            24,
            4,
            128,
            [250, 309],
            [250, 309],
            64,
            torch.bfloat16,
            {"has_sinks": True},
            marks=pytest.mark.full,
            id="group-6-sinks",
        ),
        pytest.param(
            12,
            4,
            128,
            [800, 1, 300],
            [901, 40, 301],
            16,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="group-3",
        ),
        pytest.param(
            24,
            2,
            128,
            [600, 2, 33],
            [1100, 1200, 40],
            64,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="group-12",
        ),
        pytest.param(
            48,
            2,
            128,
            [280, 70],
            [700, 333],
            64,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="group-24-over-two-kv-heads",
        ),
        pytest.param(
            24,
            4,
            128,
            [44] * 129 + [1],
            [1100] * 129 + [1500],
            64,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="group-6-claimed-in-order-130",
        ),
    ],
)
def test_gqa_paged_warp_specialized_head_groups(
    heads: int,
    heads_kv: int,
    dim: int,
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dtype: torch.dtype,
    semantics: dict,
) -> None:
    """A query group whose heads cannot each take whole swizzle atoms of a query tile is cut
    into head groups, each its own work item over its KV head's key tiles. Ragged requests end
    inside a page whose later rows are NaN; a request of a few tokens over a long cache splits
    its key tiles between the warpgroups; keys past each request's first query position carry
    large values, so a row that sees a later key, or takes another head's sink, stands out.
    The op selects this kernel for each call on the 132 multiprocessors of an H200, and the
    kernel runs on the test's device whatever that device would select."""

    workload = paged_case(
        q_lens, cache_lens, page_size, dtype, heads=heads, heads_kv=heads_kv, dim=dim, **semantics
    )
    op_kwargs = {k: v for k, v in semantics.items() if k not in ("has_sinks", "cache_dtype")}
    op = GQAPagedFwdOp(is_causal=True, **op_kwargs)
    inputs = _causal_canary(workload, poisoned_inputs(workload))
    q, k_cache, v_cache, block_table, cache_seqlens, cu_seqlens_q, *scales, cos, sin, sinks = inputs
    call = op._paged_call(q, k_cache, block_table, scales[1], cos, sinks)
    assert op.key_for("gqa_paged", dataclasses.replace(call, sm_count=132)) == "gqa_paged_ws_kernel"
    _, build = GQAPagedFwdWSKernel.entry_for(call)
    output = build()(
        q, k_cache, v_cache, cache_seqlens, block_table, cu_seqlens_q, *scales, cos, sin, sinks
    )
    check(workload, op, *inputs, runs=lambda *args: output)


def _laid_out_queries(q: torch.Tensor, layout: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    """*q*, ``(tokens, heads, dim)``, in *layout*, and the storage the view lies in:
    ``("columns", row)``, the leading columns of rows *row* elements wide;
    ``("padded-heads", pad)``, each head followed by *pad* elements of another tensor;
    ``("expanded",)``, its first token repeated over every token."""
    tokens, heads, dim = q.shape
    if layout[0] == "expanded":
        storage = q[:1].clone()
        return storage.expand(q.shape), storage
    if layout[0] == "columns":
        storage = torch.randn(tokens, layout[1], dtype=q.dtype, device=q.device)
        view = storage[:, : heads * dim].view(q.shape)
    else:
        storage = torch.randn(tokens, heads, dim + layout[1], dtype=q.dtype, device=q.device)
        view = storage[:, :, :dim]
    view.copy_(q)
    return view, storage


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("heads", "heads_kv", "dim", "dtype", "q_lens", "cache_lens", "semantics", "layout", "key"),
    [
        pytest.param(
            24,
            4,
            256,
            torch.bfloat16,
            [300, 3, 0, 130],
            [900, 1500, 64, 131],
            {},
            ("columns", 8192),
            "gqa_paged_ws_kernel",
            marks=pytest.mark.smoke,
            id="qwen3.8-27b",
        ),
        pytest.param(
            32,
            4,
            128,
            torch.float16,
            [1],
            [4096],
            {},
            ("padded-heads", 8),
            "gqa_decode_paged_bs1_kernel",
            marks=pytest.mark.smoke,
            id="batch-1-decode",
        ),
        pytest.param(
            24,
            4,
            256,
            torch.bfloat16,
            [600, 5],
            [700, 40],
            {},
            ("columns", 6148),
            "gqa_paged_ws_kernel",
            marks=pytest.mark.full,
            id="unaligned-tokens",
        ),
        pytest.param(
            24,
            4,
            256,
            torch.bfloat16,
            [600, 5],
            [700, 40],
            {},
            ("padded-heads", 8),
            "gqa_paged_ws_kernel",
            marks=pytest.mark.full,
            id="padded-heads",
        ),
        pytest.param(
            24,
            4,
            256,
            torch.bfloat16,
            [600, 5],
            [700, 40],
            {},
            ("expanded",),
            "gqa_paged_ws_kernel",
            marks=pytest.mark.full,
            id="expanded",
        ),
        pytest.param(
            24,
            4,
            256,
            torch.bfloat16,
            [600, 5],
            [700, 40],
            {"pos_encoding_mode": "rope", "rotary_dim": 64},
            ("columns", 8192),
            "gqa_paged_ws_kernel",
            marks=pytest.mark.full,
            id="rope",
        ),
        pytest.param(
            32,
            1,
            256,
            torch.bfloat16,
            [400, 3],
            [500, 30],
            {},
            ("columns", 8448),
            "gqa_paged_ws_kernel",
            marks=pytest.mark.full,
            id="flat-rows",
        ),
        pytest.param(
            24,
            4,
            256,
            torch.bfloat16,
            [1] * 8,
            [300] * 8,
            {},
            ("columns", 8192),
            "gqa_paged_varlen_kernel",
            marks=pytest.mark.full,
            id="split-scan",
        ),
        pytest.param(
            32,
            8,
            128,
            torch.bfloat16,
            [1] * 4,
            [300] * 4,
            {"cache_dtype": torch.float8_e4m3fn},
            ("columns", 8192),
            "gqa_paged_fp8_decode_kernel",
            marks=pytest.mark.full,
            id="fp8-decode",
        ),
        pytest.param(
            32,
            8,
            128,
            torch.bfloat16,
            [600, 5],
            [700, 40],
            {"cache_dtype": torch.float8_e4m3fn},
            ("columns", 8192),
            "gqa_paged_fp8_ws_kernel",
            marks=pytest.mark.full,
            id="fp8-prefill",
        ),
    ],
)
def test_gqa_paged_reads_projection_columns(
    heads, heads_kv, dim, dtype, q_lens, cache_lens, semantics, layout, key
) -> None:
    """q whose tokens' heads are packed and lie a whole number of 16-byte vectors apart is
    read in place by the warp-specialized kernel; every other layout, the RoPE preparation,
    flat rows and the other kernels read a packed copy: the output matches the reference,
    and q's storage stays as it was.

    The cells: four ragged requests whose q is the first 6144 columns of Qwen3.8-27B's fused
    8192-wide q/k/v projection, among them short requests over long caches, whose key tiles
    split between the warpgroups, which load their queries directly rather than by TMA;
    tokens 6148 elements apart, off 16-byte alignment; heads 264
    elements apart, so a token's heads are not packed; an expanded q, its tokens zero
    elements apart; RoPE preparation, which rotates a packed copy; flat rows over one KV
    head; decode tokens of many requests, through the split scan; one request's decode
    token with its heads 136 elements apart, through the batch-1 decode kernel; and an FP8
    cache's decode and prefill, through the FP8 kernels.
    """
    workload = paged_case(
        q_lens, cache_lens, 64, dtype, heads=heads, heads_kv=heads_kv, dim=dim, **semantics
    )
    op = GQAPagedFwdOp(is_causal=True, **{k: v for k, v in semantics.items() if k != "cache_dtype"})
    q, *rest = poisoned_inputs(workload)
    q, storage = _laid_out_queries(q, layout)
    before = storage.clone()
    k_cache, block_table, cos, sinks = rest[0], rest[2], rest[8], rest[10]
    call = op._paged_call(q, k_cache, block_table, rest[6], cos, sinks)
    assert op.key_for("gqa_paged", dataclasses.replace(call, sm_count=132)) == key

    def run(*args):
        out = op(*args)
        assert torch.equal(storage, before)
        return out

    check(workload, op, q, *rest, runs=run)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("heads", "heads_kv", "dim", "batch", "q_len", "rope", "served"),
    [
        pytest.param(
            24, 4, 128, 9, 22, False, True, marks=pytest.mark.smoke, id="one-wave-a-third-full"
        ),
        pytest.param(
            28, 4, 128, 4, 40, False, False, marks=pytest.mark.smoke, id="under-a-third-full"
        ),
        pytest.param(24, 4, 64, 11, 22, False, False, marks=pytest.mark.smoke, id="dimension-64"),
        pytest.param(
            24, 4, 128, 8, 22, False, False, marks=pytest.mark.full, id="partly-idle-wave"
        ),
        pytest.param(
            24, 4, 128, 22, 22, False, False, marks=pytest.mark.full, id="thin-tiles-two-waves"
        ),
        pytest.param(
            24, 4, 128, 22, 44, False, True, marks=pytest.mark.full, id="fuller-tiles-two-waves"
        ),
        pytest.param(24, 4, 256, 8, 22, False, True, marks=pytest.mark.full, id="dim-256-one-wave"),
        pytest.param(
            24, 4, 256, 7, 24, False, False, marks=pytest.mark.full, id="dim-256-partial-wave"
        ),
        pytest.param(24, 4, 128, 6, 22, True, True, marks=pytest.mark.full, id="rope-half-a-wave"),
        pytest.param(
            24, 4, 128, 5, 22, True, False, marks=pytest.mark.full, id="rope-under-half-a-wave"
        ),
    ],
)
def test_gqa_paged_split_group_dispatch(
    heads: int, heads_kv: int, dim: int, batch: int, q_len: int, rope: bool, served: bool
) -> None:
    """The warp-specialized kernel serves a split query group only where its head-group tiles
    are full enough and fill the waves of multiprocessors they take, and not at dimension 64,
    leaving the rest to the key splits of ``GQAPagedFwdKernel``. The packings sit on either
    side of those bounds for the 132 multiprocessors of an H200, which the call states."""

    semantics = {"pos_encoding_mode": "rope", "rotary_dim": 64} if rope else {}
    meta = torch.device("meta")
    q = torch.empty(batch * q_len, heads, dim, dtype=torch.bfloat16, device=meta)
    k_pages = torch.empty(batch * 8, 64, heads_kv, dim, dtype=torch.bfloat16, device=meta)
    table = torch.empty(batch, 8, dtype=torch.int32, device=meta)
    rope_cos = torch.empty(512, 32, device=meta) if rope else None
    call = GQAPagedFwdOp(is_causal=True, **semantics)._paged_call(q, k_pages, table, None, rope_cos)
    call = dataclasses.replace(call, sm_count=132)
    refusal = GQAPagedFwdWSKernel.refusal(call)
    assert (refusal is None) == served, refusal


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(64, marks=pytest.mark.smoke, id="batch-64"),
        # A 508-byte tile prefix: the planner rounds it to the handover's 512 bytes.
        pytest.param(42, marks=pytest.mark.full, id="batch-42"),
    ],
)
def test_gqa_paged_warp_specialized_split_handover_beside_tile_prefix(batch: int) -> None:
    """Split decodes beside a long request, the requests ranked: a CTA claims several items
    after its consumers have written a split handover, so the producer still reads the tile
    prefix while they write it, and each keeps its own shared bytes."""

    q_lens = [32 * batch - (batch - 1)] + [1] * (batch - 1)
    workload = paged_case(q_lens, [4096] * batch, 64, torch.float16)
    op, inputs = GQAPagedFwdOp(is_causal=True), poisoned_inputs(workload)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdWSKernel) and kernel.split_small
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(300, marks=pytest.mark.smoke, id="batch-300"),
        # A 1004-byte tile prefix, which the planner merges with free space to fit the anchor.
        pytest.param(250, marks=pytest.mark.full, id="batch-250"),
    ],
)
def test_gqa_paged_warp_specialized_value_anchor_beside_tile_prefix(batch: int) -> None:
    """At dimension 256 the consumers store to a value-wait anchor on every key tile while the
    producer reads the tile prefix of decodes beside one long request: each keeps its own
    shared bytes. Sinks build the shared scan, so the anchor is the only consumer-written
    buffer."""

    q_lens = [32 * batch - (batch - 1)] + [1] * (batch - 1)
    cache_lens = [q_lens[0] + 64] + [1024] * (batch - 1)
    width = -(-max(cache_lens) // 64)
    # Tables are permutations of one small pool, so every request stays a few pages.
    workload = GQAPagedFwdWorkload(
        8, 2, 256, q_lens, cache_lens, 64, width, width + 16, torch.float16, has_sinks=True
    )
    op, inputs = GQAPagedFwdOp(is_causal=True), workload.gen_inputs()
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdWSKernel) and not kernel.split_small
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("heads", "heads_kv", "dim", "page_size", "pages", "cache_len", "dtype"),
    [
        pytest.param(
            24, 4, 256, 64, 65, 4097, torch.bfloat16, marks=pytest.mark.smoke, id="bf16-full-table"
        ),
        pytest.param(
            24, 4, 256, 64, 65, 4097, torch.float16, marks=pytest.mark.smoke, id="fp16-full-table"
        ),
        pytest.param(
            24,
            4,
            256,
            64,
            65,
            513,
            torch.bfloat16,
            marks=pytest.mark.full,
            id="bf16-short-of-table",
        ),
        pytest.param(
            32, 8, 128, 64, 64, 1000, torch.bfloat16, marks=pytest.mark.full, id="bf16-head-dim-128"
        ),
        pytest.param(
            24, 4, 256, 128, 16, 1000, torch.bfloat16, marks=pytest.mark.full, id="128-row-pages"
        ),
        pytest.param(
            24, 4, 256, 64, 15, 900, torch.bfloat16, marks=pytest.mark.full, id="short-table"
        ),
        pytest.param(
            32, 8, 128, 64, 2, 127, torch.bfloat16, marks=pytest.mark.full, id="two-page-table"
        ),
        pytest.param(
            32, 8, 128, 64, 8, 300, torch.float16, marks=pytest.mark.full, id="fp16-short-table"
        ),
        pytest.param(
            32, 8, 128, 64, 1, 1, torch.float16, marks=pytest.mark.full, id="one-page-table"
        ),
    ],
)
def test_gqa_paged_decode_bs1_wider_region(
    heads: int,
    heads_kv: int,
    dim: int,
    page_size: int,
    pages: int,
    cache_len: int,
    dtype: torch.dtype,
) -> None:
    """The batch-1 kernel, whose warp-specialized producer feeds SM90 WGMMA through TMA,
    serves bfloat16 and head dimension 256: Qwen3.8-27B's decode attention over a full and
    an eighth-full table, bfloat16 at head dimension 128, 128-row pages at head dimension
    256, and short tables, down to one page. NaN in every row past the cache keeps a split
    that reads one key too many from passing."""
    torch.manual_seed(0)
    workload = GQAPagedFwdWorkload(
        heads, heads_kv, dim, [1], [cache_len], page_size, pages, pages, dtype
    )
    inputs = poisoned_inputs(workload)
    op = GQAPagedFwdOp(is_causal=True)
    q, k_cache, _, block_table, _, _, _, k_scale, _, rope_cos, _, sinks = inputs
    call = op._paged_call(q, k_cache, block_table, k_scale, rope_cos, sinks)
    assert op.key_for("gqa_paged", call) == "gqa_decode_paged_bs1_kernel"
    check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.sm89
@pytest.mark.in_tree_kernels
def test_gqa_paged_autotune_supplies_packed_inputs(monkeypatch) -> None:
    """Guard the supplier's three missing scale inputs through real Op autotuning.

    SM89 selects the ordinary paged kernel here; SM90 can select another implementation.
    """

    production_configs = GQAPagedFwdKernel.autotune_configs.fget

    def one_config(entry):
        candidates = production_configs(entry)
        return [
            next(
                config
                for config in candidates
                if config["block_M"] == 64
                and config["block_N"] == 64
                and config["num_stages"] == 1
                and config["threads"] == 128
            )
        ]

    # Keep the initial seed in the same single-stage compilation path as the sweep.
    monkeypatch.setattr(GQAPagedFwdKernel, "default_config", property(lambda e: one_config(e)[0]))
    monkeypatch.setattr(GQAPagedFwdKernel, "autotune_configs", property(one_config))
    workload = GQAPagedFwdWorkload(32, 8, 128, [160, 160], [700, 450], 64, 11, 22, torch.float16)
    op = GQAPagedFwdOp(is_causal=True)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())
    entries = [
        entry for interface in op.interfaces for entry in op._entries_built(interface).values()
    ]
    assert entries and all(isinstance(entry, GQAPagedFwdKernel) for entry in entries)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("q_lens", "cache_lens", "page_size", "dtype", "semantics", "tile_rows", "splits"),
    [
        # One copy a key tile; the cache end cuts the last tile of the first request.
        pytest.param(
            [1, 1],
            [513, 1000],
            64,
            torch.float16,
            {},
            8,
            ANY,
            marks=pytest.mark.smoke,
            id="f16-tensor-scale-cut",
        ),
        # Four 16-row copies a key tile; causal rows of three query tokens a request.
        pytest.param(
            [3, 3],
            [700, 333],
            16,
            torch.bfloat16,
            {"per_request_scales": True},
            16,
            ANY,
            marks=pytest.mark.smoke,
            id="bf16-request-scales-pages-16",
        ),
        # An FP8 query, its score descale under a softcap and a left window.
        pytest.param(
            [2, 2],
            [1000, 300],
            128,
            FP8,
            {"per_request_scales": True, "softcap": 30.0, "window_size_left": 200},
            8,
            ANY,
            marks=pytest.mark.smoke,
            id="fp8-softcap-window",
        ),
        # Bidirectional rows: each query sees every key of its request.
        pytest.param(
            [2, 2],
            [700, 300],
            64,
            torch.float16,
            {"is_causal": False},
            8,
            ANY,
            marks=pytest.mark.full,
            id="f16-bidirectional",
        ),
        # Rows on M with an FP8 query, request scales, a softcap and a left window, bidirectional.
        pytest.param(
            [16, 16],
            [900, 400],
            128,
            FP8,
            {
                "per_request_scales": True,
                "softcap": 30.0,
                "window_size_left": 200,
                "is_causal": False,
            },
            64,
            ANY,
            marks=pytest.mark.full,
            id="fp8-rows-on-m-softcap-window-bidirectional",
        ),
        # Head dimension 64 with the keys on M, a one-key cache among them.
        pytest.param(
            [1, 1, 1],
            [700, 1, 1500],
            64,
            torch.float16,
            {"heads": 64, "dim": 64},
            8,
            ANY,
            marks=pytest.mark.full,
            id="f16-d64-keys-on-m",
        ),
        # Head dimension 64 with the rows on M, two 32-row pages a key tile.
        pytest.param(
            [8, 8],
            [900, 300],
            32,
            torch.bfloat16,
            {"heads": 64, "dim": 64},
            64,
            ANY,
            marks=pytest.mark.full,
            id="bf16-d64-rows-on-m",
        ),
        # One-row pages at head dimension 128 and two-row pages at 64: each page is a TMA
        # box of fewer rows than the 8-row swizzle atom of the tile it lands in.
        pytest.param(
            [1, 1],
            [300, 517],
            1,
            torch.float16,
            {},
            8,
            ANY,
            marks=pytest.mark.full,
            id="f16-pages-1",
        ),
        pytest.param(
            [8, 8],
            [301, 500],
            2,
            torch.bfloat16,
            {"heads": 64, "dim": 64},
            64,
            ANY,
            marks=pytest.mark.full,
            id="bf16-d64-pages-2",
        ),
        # A right window and a bidirectional mask, with a request of no query token.
        pytest.param(
            [3, 0, 2],
            [600, 64, 300],
            64,
            torch.float16,
            {"window_size_left": 100, "window_size_right": 0, "is_causal": False},
            8,
            ANY,
            marks=pytest.mark.full,
            id="f16-right-window-empty-request",
        ),
        # 16-row tiles: the first request's 36 rows span three of them.
        pytest.param(
            [9, 1, 1, 1],
            [600, 100, 1000, 70],
            64,
            torch.float16,
            {},
            16,
            ANY,
            marks=pytest.mark.full,
            id="f16-request-spans-tiles",
        ),
        # The left window hides the first key tile of a chunk from the later rows, whose maximum
        # stays at its -1e38 floor; a score scale of 8 overflows float32 if it scales that floor.
        pytest.param(
            [4, 4],
            [1000, 1000],
            64,
            torch.float16,
            {"sm_scale": 8.0, "window_size_left": 102},
            16,
            ANY,
            marks=pytest.mark.full,
            id="f16-keys-on-m-large-scale-hidden-tile",
        ),
        pytest.param(
            [16, 16],
            [1000, 1000],
            64,
            torch.float16,
            {"sm_scale": 8.0, "window_size_left": 92},
            64,
            ANY,
            marks=pytest.mark.full,
            id="f16-rows-on-m-large-scale-hidden-tile",
        ),
        # A KV head stored as zeros quantizes by amax / 448 to a zero scale: every score of
        # request 0's first head is zero, so its rows average the values they see.
        pytest.param(
            [1, 1],
            [1000, 1000],
            64,
            torch.float16,
            {"per_request_scales": True, "zero_key_scale": True},
            8,
            ANY,
            marks=pytest.mark.full,
            id="f16-keys-on-m-zero-key-scale",
        ),
        # A table of 64 key tiles takes several chunks: a 70-key request beside a 4096-key one
        # leaves most of its chunks without a key tile, and they must weigh nothing in the
        # combine.
        pytest.param(
            [16, 16],
            [70, 4096],
            64,
            torch.float16,
            {},
            64,
            (2, None),
            marks=pytest.mark.full,
            id="f16-rows-on-m-empty-chunks",
        ),
        # A table too short for a chunk to outlast filling its ring stays whole, so the tile
        # writes its rows without the combine.
        pytest.param(
            [1, 1],
            [200, 256],
            64,
            torch.float16,
            {},
            8,
            (1, 1),
            marks=pytest.mark.full,
            id="f16-keys-on-m-unsplit",
        ),
        pytest.param(
            [16, 16],
            [200, 256],
            64,
            torch.float16,
            {},
            64,
            (1, 1),
            marks=pytest.mark.full,
            id="f16-rows-on-m-unsplit",
        ),
    ],
)
def test_gqa_paged_fp8_decode(
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dtype: torch.dtype,
    semantics: dict,
    tile_rows: int,
    splits: tuple[int, int | None],
) -> None:
    """SM90 FP8 decode widens each stored tile and dequantizes by the scales, holding the rows
    on M at a full 64-row tile and the keys on M below it, its chunk count within *splits*; a
    NaN row past a cache, or a value a causal row must not see, must not reach the output."""
    from tileops_nvidia_h200.attention.gqa.paged_fp8_decode import GQAPagedFP8DecodeKernel

    out_dtype = torch.bfloat16 if dtype == FP8 else None
    workload_semantics = {k: v for k, v in semantics.items() if k != "zero_key_scale"}
    workload = paged_case(
        q_lens,
        cache_lens,
        page_size,
        dtype,
        cache_dtype=FP8,
        out_dtype=out_dtype,
        **workload_semantics,
    )
    op_semantics = {
        k: v
        for k, v in workload_semantics.items()
        if k not in ("per_request_scales", "heads", "dim")
    }
    op = _fp8_op(workload, **op_semantics)
    inputs = _causal_canary(workload, poisoned_inputs(workload))
    if semantics.get("zero_key_scale"):
        inputs[7][0, 0] = 0.0
    check(workload, op, *inputs)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFP8DecodeKernel)
    assert kernel.block_m == tile_rows
    least, most = splits
    chunks = kernel.chunks(inputs[0].shape[0])
    assert least <= chunks <= (most or chunks)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(("batch", "served"), [(44287, True), (44288, False)])
def test_gqa_paged_fp8_decode_refuses_a_tile_prefix_past_shared_memory(
    batch: int, served: bool
) -> None:
    """The FP8 decode kernel holds a per-request tile prefix in shared memory beside its tiles.
    An 8-row tile at head dimension 128 takes 54 KB beside the prefix, so SM90's 227 KB block
    serves at most 44287 requests and leaves larger batches to another kernel."""
    from tileops_nvidia_h200.attention.gqa.paged_fp8_decode import GQAPagedFP8DecodeKernel
    from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN

    meta = torch.device("meta")
    q = torch.empty(batch, 8, 128, dtype=torch.float16, device=meta)
    k_pages = torch.empty(batch, 64, 1, 128, dtype=FP8, device=meta)
    table = torch.empty(batch, 1, dtype=torch.int32, device=meta)
    k_scale = torch.empty(1, device=meta)
    call = GQAPagedFwdOp(is_causal=True)._paged_call(q, k_pages, table, k_scale)
    call = dataclasses.replace(call, smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90])
    refusal = GQAPagedFP8DecodeKernel.refusal(call)
    assert (refusal is None) == served, refusal


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("page_size", "served"),
    [
        pytest.param(1, False, marks=pytest.mark.smoke, id="one-row-refused"),
        pytest.param(2, True, marks=pytest.mark.full, id="two-row-served"),
    ],
)
def test_gqa_paged_fp8_decode_refuses_pages_under_128_bytes(page_size: int, served: bool) -> None:
    """Each page's TMA copy lands at a multiple of its bytes in shared memory, which TMA needs
    128-byte aligned, so at head dimension 64 the FP8 decode kernel serves two-row pages and
    leaves one-row pages to another kernel."""
    from tileops_nvidia_h200.attention.gqa.paged_fp8_decode import GQAPagedFP8DecodeKernel
    from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN

    meta = torch.device("meta")
    q = torch.empty(2, 8, 64, dtype=torch.float16, device=meta)
    k_pages = torch.empty(2, page_size, 1, 64, dtype=FP8, device=meta)
    table = torch.empty(2, 1, dtype=torch.int32, device=meta)
    k_scale = torch.empty(1, device=meta)
    call = GQAPagedFwdOp(is_causal=True)._paged_call(q, k_pages, table, k_scale)
    call = dataclasses.replace(call, smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90])
    refusal = GQAPagedFP8DecodeKernel.refusal(call)
    assert (refusal is None) == served, refusal


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("q_lens", "cache_lens", "page_size", "dtype", "out_dtype", "semantics", "split_small"),
    [
        # A 16-bit query: the producer warpgroup converts both tiles, 64-row key tiles; the
        # one-token request over 16 of them splits its tiles between the warpgroups.
        pytest.param(
            [200, 1],
            [700, 1000],
            64,
            torch.float16,
            None,
            {},
            True,
            marks=pytest.mark.smoke,
            id="f16-convert-k-v",
        ),
        # An FP8 query with one- and three-token requests over 17 and 12 key tiles: split,
        # causal within the three-token request.
        pytest.param(
            [200, 1, 3],
            [700, 2049, 1500],
            64,
            FP8,
            torch.bfloat16,
            {"per_request_scales": True},
            True,
            marks=pytest.mark.smoke,
            id="fp8-split-small-requests",
        ),
        # 360 requests at 64-row key tiles and three stages: the largest shared-memory
        # footprint the tiling picks, at the opt-in limit.
        pytest.param(
            [32] * 360,
            [64] * 360,
            64,
            torch.bfloat16,
            None,
            {},
            False,
            marks=pytest.mark.smoke,
            id="bf16-shared-memory-limit",
        ),
        # An FP8 query reads the stored keys; float16 output, no causal mask.
        pytest.param(
            [200, 1],
            [700, 333],
            64,
            FP8,
            torch.float16,
            {"per_request_scales": True, "is_causal": False},
            False,
            marks=pytest.mark.full,
            id="fp8-out-f16-bidirectional",
        ),
        # Two 48-row pages a 96-row key tile, scales per request.
        pytest.param(
            [200, 1],
            [700, 333],
            48,
            torch.bfloat16,
            None,
            {"per_request_scales": True},
            False,
            marks=pytest.mark.full,
            id="bf16-pages-48",
        ),
        # Part of one 256-row page a key tile; the softcap reads the dequantized score.
        pytest.param(
            [300, 0, 130],
            [900, 64, 130],
            256,
            FP8,
            torch.bfloat16,
            {"softcap": 30.0},
            True,
            marks=pytest.mark.full,
            id="fp8-softcap-pages-256",
        ),
    ],
)
def test_gqa_paged_fp8_warp_specialized(
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dtype: torch.dtype,
    out_dtype: torch.dtype | None,
    semantics: dict,
    split_small: bool,
) -> None:
    """SM90 FP8 prefill: the producer warpgroup converts stored tiles, zeroing value rows past
    a cache, while the consumers dequantize the scores and the output. A table of at least
    eight key tiles builds the split of a small request's tiles between the warpgroups."""
    from tileops_nvidia_h200.attention.gqa.paged_fp8_ws import GQAPagedFP8WSKernel

    workload = paged_case(
        q_lens, cache_lens, page_size, dtype, cache_dtype=FP8, out_dtype=out_dtype, **semantics
    )
    op_semantics = {k: v for k, v in semantics.items() if k != "per_request_scales"}
    op = _fp8_op(workload, **op_semantics)
    inputs = _causal_canary(workload, poisoned_inputs(workload))
    check(workload, op, *inputs)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFP8WSKernel), type(kernel).__name__
    assert kernel.split_small == split_small


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("mode", "semantics"),
    [
        pytest.param("capped", {}, marks=pytest.mark.smoke, id="one-run-over-capped-workspace"),
        pytest.param("runs", {"softcap": 30.0}, marks=pytest.mark.full, id="softcap-runs"),
        pytest.param("graph", {}, marks=pytest.mark.full, id="graph"),
    ],
)
def test_gqa_paged_fp8_split_runs(
    mode: str, semantics: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One-token requests over 43 key tiles split them into runs that the last one combines,
    ahead of a 300-token request whose stored value ring the split handover must not share.

    With the partials' workspace capped below one run each request keeps a single run. The
    softcap applies inside each run before the combine. Under graph replay, the arrival
    counts return to zero after each call, so a second replay over new values combines again.
    """
    from tileops_nvidia_h200.attention.gqa.paged_fp8_ws import GQAPagedFP8WSKernel

    if mode == "capped":
        monkeypatch.setattr(GQAPagedFP8WSKernel, "_SPLIT_WORKSPACE", 0)
    workload = paged_case(
        [1, 1, 1, 1, 1, 1, 1, 300, 0],
        [4099] * 9,
        48,
        FP8,
        cache_dtype=FP8,
        out_dtype=torch.bfloat16,
        **semantics,
    )
    op = _fp8_op(workload, **semantics)
    inputs = poisoned_inputs(workload)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFP8WSKernel), type(kernel).__name__
    assert kernel.split_chunks == (1 if mode == "capped" else 2)
    assert kernel.row_sums
    if mode != "graph":
        check(workload, op, *inputs)
        return
    graph = CapturedGraph((op, inputs))
    v_cache = inputs[2]
    for scale in (1.0, -1.0):
        v_cache.copy_((v_cache.float() * scale).to(FP8))
        # Only the values move, and the first replay repeats the captured ones.
        graph.replay(held=[x for x in inputs if scale == 1.0 or x is not v_cache])
        check(workload, op, *inputs, runs=lambda *args: graph.outputs[0])


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("q_lens", "cache_lens", "page_size", "dtype", "semantics"),
    [
        # RoPE over a decode packing, which the warp-specialized kernels do not serve.
        pytest.param(
            [1, 1],
            [129, 65],
            64,
            torch.bfloat16,
            {
                "per_request_scales": True,
                "pos_encoding_mode": "rope",
                "rotary_dim": 64,
                "rope_layout": "interleaved",
            },
            marks=pytest.mark.smoke,
            id="rope-decode",
        ),
        # Sinks with an FP8 query; one request and one KV head make the per-request scales
        # [1, 1], one element each.
        pytest.param(
            [3],
            [65],
            32,
            FP8,
            {"has_sinks": True, "per_request_scales": True},
            marks=pytest.mark.smoke,
            id="fp8-sinks-request-scales-1x1",
        ),
        # Both window bounds, over enough row tiles that the key range is not split.
        pytest.param(
            [300, 260],
            [700, 333],
            64,
            torch.float16,
            {"is_causal": False, "window_size_left": 17, "window_size_right": 3},
            marks=pytest.mark.smoke,
            id="two-sided-window-unsplit",
        ),
        # Dimension 256 over rows averaging a 128-row tile a request: two warpgroups share
        # each converted key tile.
        pytest.param(
            [300, 1],
            [700, 333],
            64,
            torch.float16,
            {"dim": 256},
            marks=pytest.mark.full,
            id="dim-256-filled",
        ),
    ],
)
def test_gqa_paged_fp8_tile_scan(
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dtype: torch.dtype,
    semantics: dict,
) -> None:
    """Calls the FP8 kernels refuse gather each FP8 tile into the tile scan's 16-bit buffers."""

    out_dtype = torch.bfloat16 if dtype == FP8 else None
    extra = {"heads": 8, "heads_kv": 1, "dim": 64} if semantics.get("has_sinks") else {}
    semantics = dict(semantics)
    if "dim" in semantics:
        extra["dim"] = semantics.pop("dim")
    workload = paged_case(
        q_lens,
        cache_lens,
        page_size,
        dtype,
        cache_dtype=FP8,
        out_dtype=out_dtype,
        **extra,
        **semantics,
    )
    op_semantics = {
        k: v for k, v in semantics.items() if k not in ("per_request_scales", "has_sinks")
    }
    op, inputs = _fp8_op(workload, **op_semantics), poisoned_inputs(workload)
    check(workload, op, *inputs)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdKernel)
    assert (kernel.config["threads"] == 256) == (workload.dim > 128), kernel.config


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("q_len", "cache_len", "split"),
    [
        pytest.param(22, 22, False, marks=pytest.mark.smoke, id="unsplit"),
        pytest.param(200, 1200, True, marks=pytest.mark.full, id="split"),
    ],
)
def test_gqa_paged_wide_tile_takes_two_warpgroups_where_one_spills(
    q_len: int, cache_len: int, split: bool
) -> None:
    """Dimension 256 over the 128-row query tile overflows one warpgroup's registers on
    SM90, so the default tile takes two, in the unsplit and the split scan."""

    workload = paged_case([q_len], [cache_len], 64, torch.bfloat16, heads=24, heads_kv=4, dim=256)
    op = GQAPagedFwdOp(is_causal=True)
    inputs = poisoned_inputs(workload)
    check(workload, op, *inputs)
    kernel = _kernel(op, inputs)
    assert isinstance(kernel, GQAPagedFwdKernel)
    config = kernel.config
    assert (config["block_M"], config["threads"]) == (128, 256), config
    tiles = kernel._tile_estimate(q_len, config["block_M"])
    assert (kernel._splits_for(tiles, config) > 1) == split


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("dtype", "per_request_scales"),
    [pytest.param(FP8, False, id="fp8-query"), pytest.param(torch.bfloat16, True, id="bf16")],
)
def test_gqa_paged_fp8_rope_prefill(dtype: torch.dtype, per_request_scales: bool) -> None:
    """RoPE preparation dequantizes an FP8 query and cache into the 16-bit pages the
    warp-specialized kernel reads."""

    out_dtype = torch.bfloat16 if dtype == FP8 else None
    semantics = {"pos_encoding_mode": "rope", "rotary_dim": 64}
    workload = paged_case(
        [200, 1],
        [700, 333],
        64,
        dtype,
        cache_dtype=FP8,
        out_dtype=out_dtype,
        per_request_scales=per_request_scales,
        **semantics,
    )
    op, inputs = _fp8_op(workload, **semantics), poisoned_inputs(workload)
    check(workload, op, *inputs)
    assert isinstance(_kernel(op, inputs), GQAPagedFwdWSKernel)
