"""Tests for multi-head attention paged decode."""

import pytest
import torch

from tests.workload_test_base import FixtureBase, check
from tileops.attention import MHAPagedFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.mha import MHADecodePagedWorkload


class MHADecodePagedFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, dtype, tune",
            [
                pytest.param(
                    1,
                    16,
                    1,
                    512,
                    128,
                    128,
                    False,
                    torch.float16,
                    False,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="attention")],
                ),
                # bfloat16 dispatch: the same signature admits it and the paged
                # decode kernels are selected on dtype.
                pytest.param(
                    1,
                    16,
                    1,
                    1024,
                    128,
                    128,
                    False,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.smoke,
                ),
                pytest.param(
                    4,
                    8,
                    1,
                    2048,
                    64,
                    128,
                    False,
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="4-8-1-2048-64-128-False-dtype3-True",
                ),
                # Enough outputs that the default config runs two splits, then one.
                pytest.param(
                    5,
                    32,
                    1,
                    1024,
                    64,
                    128,
                    False,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="5-32-1-1024-64-128-False-dtype4-False",
                ),
                pytest.param(
                    9,
                    32,
                    1,
                    1024,
                    64,
                    128,
                    False,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="9-32-1-1024-64-128-False-dtype5-False",
                ),
            ],
        ),
    ]


@MHADecodePagedFixture
def test_mha_decode_paged_op(
    batch: int,
    heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    dim: int,
    page_size: int,
    is_causal: bool,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    workload = MHADecodePagedWorkload(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, dtype
    )
    op = MHAPagedFwdOp(page_size=page_size, is_causal=is_causal)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "seqlen_q, is_causal, real_lengths",
    [
        pytest.param(1, False, [1], marks=pytest.mark.smoke),
        # Several queries; a cache shorter than the query block leaves the first ones no key.
        pytest.param(2, True, [65], marks=pytest.mark.full),
        pytest.param(4, True, [700, 3], marks=pytest.mark.full),
        pytest.param(4, False, [700, 3], marks=pytest.mark.full),
        pytest.param(1, False, [700, 1024, 1], marks=pytest.mark.full),
    ],
)
def test_mha_decode_paged_cache_shorter_than_bound(
    seqlen_q: int, is_causal: bool, real_lengths: list
) -> None:
    """Splits, warps and query rows that see no key keep the output finite and exact.

    A cache far shorter than the static bound, or shorter than the causal queries,
    leaves them with no live score. Pool rows no request reads hold NaN.
    """
    _check_partly_filled_cache(seqlen_q, is_causal, real_lengths)


@pytest.mark.sm89
@pytest.mark.smoke
def test_mha_decode_paged_without_wgmma_drops_unread_rows() -> None:
    """SM89 has no TMA or WGMMA, so its paged decode stages the key tile the cache end cuts
    without them; the NaN rows past the cache end must not reach the output."""
    _check_partly_filled_cache(1, False, [700])


def _check_partly_filled_cache(seqlen_q: int, is_causal: bool, real_lengths: list) -> None:
    batch, heads, seqlen_kv, dim, page_size = len(real_lengths), 8, 1024, 64, 256
    workload = MHADecodePagedWorkload(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, torch.float16
    )
    q, k, v, block_table, _full = workload.gen_inputs()
    cache_seqlens = torch.tensor(real_lengths, dtype=torch.int32, device=q.device)
    pos = torch.arange(block_table.shape[1] * page_size, device=q.device)
    rows = block_table[:, pos // page_size] * page_size + pos % page_size
    read = torch.zeros(seqlen_kv, dtype=torch.bool, device=q.device)
    read[rows[pos < cache_seqlens[:, None]]] = True
    k[~read] = float("nan")
    v[~read] = float("nan")

    op = MHAPagedFwdOp(page_size=page_size, is_causal=is_causal)
    inputs = (q, k, v, block_table, cache_seqlens)
    check(workload, op, *inputs)
    # check() accepts NaN where the reference holds NaN.
    assert torch.isfinite(op(*inputs)).all(), "output is not finite for a partly filled cache"


@pytest.mark.smoke
def test_mha_decode_paged_preserves_running_max_across_kv_tiles() -> None:
    """Earlier KV tiles with much larger logits than later tiles keep the running maximum
    monotone so ``make_online_softmax`` stays finite and matches the reference."""
    # Head dim 80 is off a multiple of 32, so the general paged kernel runs on SM90 too;
    # 32 tiles (2048 / 64) keep at least two tiles per split even at the max 16 splits.
    batch, heads, seqlen_q, seqlen_kv, dim, page_size = 1, 8, 1, 2048, 80, 64
    workload = MHADecodePagedWorkload(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, False, torch.float16
    )
    q, k, v, block_table, cache_seqlens = workload.gen_inputs()
    block_table.copy_(
        torch.arange(seqlen_kv // page_size, dtype=torch.int32, device=q.device).view(1, -1)
    )
    cache_seqlens.fill_(seqlen_kv)
    # Tile 0 sits at +116.1 log2 and later tiles at -116.1 log2, so dropping the running
    # maximum overflows exp2(+232.3) to inf -> NaN.
    q.fill_(3.0)
    k.fill_(-3.0)
    k[:64].fill_(3.0)
    v.fill_(-1.0)
    v[:64].fill_(1.0)

    op = MHAPagedFwdOp(page_size=page_size, is_causal=False)
    check(workload, op, q, k, v, block_table, cache_seqlens)


@pytest.mark.sm90
@pytest.mark.smoke
def test_mha_decode_paged_wide_head_on_long_pages() -> None:
    """An SM90 block's shared memory holds no ring of the tallest key tile a 256-row page
    allows at head dim 256, so the warp-specialized kernel stages shorter tiles."""
    workload = MHADecodePagedWorkload(2, 4, 4, 1024, 256, 256, True, torch.float16)
    check(workload, MHAPagedFwdOp(page_size=256, is_causal=True), *workload.gen_inputs())


@pytest.mark.smoke
def test_mha_decode_paged_table_width_is_independent_of_pool() -> None:
    workload = MHADecodePagedWorkload(2, 8, 1, 1024, 64, 256, False, torch.float16)
    q, k, v, table, lengths = workload.gen_inputs()
    lengths.fill_(512)
    op = MHAPagedFwdOp(page_size=256)
    for width in (2, 4):
        check(workload, op, q, k, v, table[:, :width].contiguous(), lengths)


@pytest.mark.parametrize(
    "batch, heads, seqlen_q, seqlen_kv, dim, page_size, dtype, real_lengths",
    [
        # Off a multiple of 32, so only the general kernel serves it; the split outputs are
        # combined over a head dim wider than the combine's threads.
        pytest.param(2, 4, 1, 1024, 144, 64, torch.float16, None, marks=pytest.mark.smoke),
        # Causal queries over short caches end in a tail tile.
        pytest.param(2, 4, 4, 256, 176, 16, torch.bfloat16, [200, 5], marks=pytest.mark.smoke),
        # Eight warps split the head dim and share the softmax weights through shared
        # memory: unsplit over one page, and split over four, both through the tail tile.
        pytest.param(2, 4, 4, 256, 384, 256, torch.bfloat16, [250, 3], marks=pytest.mark.full),
        pytest.param(2, 4, 4, 1024, 384, 256, torch.bfloat16, [1000, 3], marks=pytest.mark.full),
        # A grid that fills the device without splitting the keys runs unsplit.
        pytest.param(8, 16, 1, 256, 144, 64, torch.float16, None, marks=pytest.mark.full),
    ],
)
def test_mha_decode_paged_wide_head(
    batch: int,
    heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    dim: int,
    page_size: int,
    dtype: torch.dtype,
    real_lengths: "list | None",
) -> None:
    """The general kernel serves head dims past 128 that its shared memory holds."""
    is_causal = seqlen_q > 1
    workload = MHADecodePagedWorkload(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, dtype
    )
    q, k, v, block_table, lengths = workload.gen_inputs()
    if real_lengths is not None:
        lengths = torch.tensor(real_lengths, dtype=torch.int32, device=q.device)
    check(
        workload,
        MHAPagedFwdOp(page_size=page_size, is_causal=is_causal),
        q,
        k,
        v,
        block_table,
        lengths,
    )


@pytest.mark.sm90
@pytest.mark.parametrize(
    "batch, heads, seqlen_q, seqlen_kv, dim, page_size",
    [
        # The tail key and value tiles take shared memory of their own, so the widest
        # pipelined tiles of a 256-row page do not fit beside them and narrower ones serve.
        pytest.param(2, 8, 4, 16384, 192, 256, marks=pytest.mark.smoke),
        # At the widest head dim served, only four warps leave room for the narrowest tiles.
        pytest.param(1, 2, 1, 256, 896, 16, marks=pytest.mark.full),
    ],
)
def test_mha_decode_paged_sm90_shared_memory(
    batch: int, heads: int, seqlen_q: int, seqlen_kv: int, dim: int, page_size: int
) -> None:
    """SM90 copies key and value tiles through the tensor memory accelerator, which gives
    the tail tiles buffers of their own and aligns every buffer to its swizzled layout."""
    is_causal = seqlen_q > 1
    workload = MHADecodePagedWorkload(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, torch.float16
    )
    check(workload, MHAPagedFwdOp(page_size=page_size, is_causal=is_causal), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "dim", [pytest.param(528, marks=pytest.mark.sm89), pytest.param(864, marks=pytest.mark.sm80)]
)
def test_mha_decode_paged_widest_head_dim(dim: int) -> None:
    """SM80 and SM89 blocks hold less shared memory than SM90's but copy without the tensor
    memory accelerator's separate tail buffers, so the widest head dim each serves builds."""
    workload = MHADecodePagedWorkload(1, 2, 1, 256, dim, 16, False, torch.float16)
    check(workload, MHAPagedFwdOp(page_size=16), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("dim", "page_size", "reason"),
    [(72, 256, "multiple of 16"), (912, 256, "shared memory"), (64, 8, "16-key MMA k-step")],
    ids=["off-16", "past-shared-memory", "page-off-16"],
)
def test_mha_decode_paged_refuses_an_unserved_shape(dim: int, page_size: int, reason: str) -> None:
    """A head dim or page size outside every kernel's range is refused before anything is built.

    The warp-specialized kernel spans the head dim with whole 32-lane warps up to 256. The
    general kernel contracts it in 16-wide matrix-multiply-accumulate (MMA) k-slices, up to
    the head dim whose narrowest tiles still fit a block's shared memory, and reduces a page's
    keys in 16-key MMA k-steps.
    """
    workload = MHADecodePagedWorkload(1, 8, 1, 1024, dim, page_size, False, torch.float16)
    op = MHAPagedFwdOp(page_size=page_size)
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())
    for interface in MHAPagedFwdOp.interfaces:
        assert not op._entries_built(interface)
