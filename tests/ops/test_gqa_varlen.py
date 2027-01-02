"""Varlen GQA tests against a pure-PyTorch reference."""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.workload_test_base import FixtureBase, check
from tileops._perf.formulas import visible_scores
from tileops.attention import GQAVarlenFwdOp
from tileops.validation.workloads.attention.gqa.varlen import GQAVarlenFwdWorkload


class GQAVarlenFwdFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seqlens_q, seqlens_k, heads, heads_kv, dim, is_causal, wl, wr, dtype",
            [
                # Prefill: seqlen_q == seqlen_k (offset=0)
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    8,
                    2,
                    64,
                    True,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.smoke,
                ),  # causal
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    8,
                    2,
                    64,
                    True,
                    -1,
                    -1,
                    torch.bfloat16,
                    marks=pytest.mark.smoke,
                ),  # causal bf16
                pytest.param(
                    1,
                    [128],
                    [128],
                    8,
                    2,
                    128,
                    True,
                    64,
                    -1,
                    torch.float16,
                    marks=pytest.mark.smoke,
                ),  # D=128 uses the two-stage sliding pipeline on SM90
                pytest.param(
                    1,
                    [6],
                    [2],
                    8,
                    2,
                    64,
                    True,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.smoke,
                ),  # leading queries have no visible key
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    8,
                    2,
                    64,
                    False,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q5-seqlens_k5-8-2-64-False--1--1-dtype5",
                ),  # bidirectional
                # KV-cache: seqlen_k > seqlen_q (offset > 0)
                pytest.param(
                    2,
                    [64, 128],
                    [256, 512],
                    8,
                    2,
                    64,
                    True,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q7-seqlens_k7-8-2-64-True--1--1-dtype7",
                ),  # causal kvcache
                pytest.param(
                    2,
                    [64, 128],
                    [256, 512],
                    8,
                    2,
                    64,
                    True,
                    128,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q8-seqlens_k8-8-2-64-True-128--1-dtype8",
                ),  # causal+wl kvcache
                pytest.param(
                    2,
                    [64, 128],
                    [256, 512],
                    8,
                    2,
                    64,
                    False,
                    64,
                    64,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q9-seqlens_k9-8-2-64-False-64-64-dtype9",
                ),  # window kvcache
                # bfloat16
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    8,
                    2,
                    64,
                    False,
                    64,
                    64,
                    torch.bfloat16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q10-seqlens_k10-8-2-64-False-64-64-dtype10",
                ),  # window bf16
                # GQA ratios
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    8,
                    8,
                    64,
                    True,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q11-seqlens_k11-8-8-64-True--1--1-dtype11",
                ),  # MHA 1:1
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    16,
                    1,
                    64,
                    True,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q12-seqlens_k12-16-1-64-True--1--1-dtype12",
                ),  # ratio 16:1
                # Right window only
                pytest.param(
                    2,
                    [256, 512],
                    [256, 512],
                    8,
                    2,
                    64,
                    False,
                    -1,
                    64,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q13-seqlens_k13-8-2-64-False--1-64-dtype13",
                ),  # right window
                # wl=0 boundary
                pytest.param(
                    2,
                    [128, 256],
                    [128, 256],
                    8,
                    2,
                    64,
                    True,
                    0,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q14-seqlens_k14-8-2-64-True-0--1-dtype14",
                ),  # wl=0
                # A window at D=256: the sliding-window kernel's tiles pass a block's
                # shared memory, so the general kernel serves it
                pytest.param(
                    2,
                    [300, 129],
                    [300, 129],
                    8,
                    2,
                    256,
                    True,
                    64,
                    -1,
                    torch.bfloat16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q15-seqlens_k15-8-2-256-True-64--1-dtype15",
                ),  # D=256 causal+wl
                # D=512 stages the score tile through shared memory: two warpgroups where
                # shared memory allows it, a 32-row tile on one warpgroup where it does not
                pytest.param(
                    2,
                    [300, 700],
                    [300, 700],
                    8,
                    2,
                    512,
                    True,
                    -1,
                    -1,
                    torch.bfloat16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q16-seqlens_k16-8-2-512-True--1--1-dtype16",
                ),  # D=512 causal, partial tiles
                pytest.param(
                    2,
                    [100, 200],
                    [300, 700],
                    8,
                    2,
                    512,
                    True,
                    -1,
                    -1,
                    torch.float16,
                    marks=pytest.mark.full,
                    id="2-seqlens_q17-seqlens_k17-8-2-512-True--1--1-dtype17",
                ),  # D=512 causal kvcache
            ],
        ),
    ]


@GQAVarlenFwdFixture
def test_gqa_varlen_fwd_op(
    batch: int,
    seqlens_q: list[int],
    seqlens_k: list[int],
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    wl: int,
    wr: int,
    dtype: torch.dtype,
) -> None:
    workload = GQAVarlenFwdWorkload(
        batch, seqlens_q, seqlens_k, heads, heads_kv, dim, is_causal, wl, wr, dtype
    )
    op = GQAVarlenFwdOp(
        is_causal=is_causal,
        window_size_left=wl,
        window_size_right=wr,
    )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_varlen_int32_max_right_window_is_no_window() -> None:
    """A right window of INT32_MAX keys hides none; added to a query position it overflows
    int32, so the output must equal the unwindowed reference."""
    workload = GQAVarlenFwdWorkload(
        2, [1024, 512], [1024, 600], 8, 2, 128, False, -1, -1, torch.float16
    )
    check(workload, GQAVarlenFwdOp(window_size_right=2**31 - 1), *workload.gen_inputs())


@pytest.mark.smoke
def test_varlen_reuses_one_op_across_dynamic_packed_totals() -> None:
    op = GQAVarlenFwdOp(is_causal=True)
    for q_lens, kv_lens in (([31, 65], [63, 129]), ([127, 3], [255, 7])):
        workload = GQAVarlenFwdWorkload(2, q_lens, kv_lens, 8, 2, 64, True, -1, -1, torch.float16)
        check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "scale,cap",
    [
        pytest.param(0.125, 5.0, marks=pytest.mark.smoke, id="positive-softcap"),
    ],
)
def test_varlen_regular_forwards_scale_and_softcap(scale, cap) -> None:
    """A scale and a softcap preserve causal masking."""
    workload = GQAVarlenFwdWorkload(
        2,
        [65, 127],
        [129, 255],
        8,
        2,
        64,
        True,
        -1,
        -1,
        torch.float16,
        sm_scale=scale,
        softcap=cap,
    )
    op = GQAVarlenFwdOp(
        is_causal=True,
        sm_scale=scale,
        softcap=cap,
    )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "q_lens, kv_lens",
    [([0, 65], [0, 129]), ([4, 4], [0, 8])],
)
def test_varlen_handles_empty_requests_and_per_request_kv(
    q_lens: list[int], kv_lens: list[int]
) -> None:
    workload = GQAVarlenFwdWorkload(2, q_lens, kv_lens, 8, 2, 64, True, -1, -1, torch.float16)
    op = GQAVarlenFwdOp(is_causal=True)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.sm90
def test_varlen_ws_kernel_claims_work_across_calls() -> None:
    """More work items than SMs; a later call must see the counter the first one reset."""
    workload = GQAVarlenFwdWorkload(1, [1152], [1152], 16, 8, 128, True, -1, -1, torch.bfloat16)
    op = GQAVarlenFwdOp(is_causal=True)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    first = op(*inputs)
    assert torch.equal(op(*inputs), first)


@pytest.mark.parametrize(
    "q_lens, kv_lens, dim, rotary_dim, rope_layout, window_size_left",
    [
        pytest.param(
            [256, 130],
            [300, 130],
            128,
            10,
            "neox",
            -1,
            marks=pytest.mark.smoke,
            id="odd-half-packed",
        ),
        # Head dim 256 reaches the general kernel on SM90 too.
        pytest.param(
            [256, 130],
            [300, 130],
            256,
            14,
            "neox",
            -1,
            marks=pytest.mark.full,
            id="odd-half-general",
        ),
        pytest.param(
            [256, 130],
            [300, 130],
            256,
            10,
            "neox",
            -1,
            marks=pytest.mark.full,
            id="odd-half-general-split",
        ),
        pytest.param(
            [256, 128], [256, 128], 128, None, "neox", -1, marks=pytest.mark.full, id="neox-full"
        ),
        pytest.param(
            [256, 128],
            [256, 128],
            64,
            None,
            "interleaved",
            -1,
            marks=pytest.mark.full,
            id="interleaved-full",
        ),
        # The channels past a partial rotary width pass through unrotated.
        pytest.param(
            [1, 0, 130],
            [200, 0, 130],
            128,
            64,
            "neox",
            -1,
            marks=pytest.mark.full,
            id="ragged-partial",
        ),
        pytest.param(
            [130, 70],
            [130, 70],
            128,
            None,
            "interleaved",
            64,
            marks=pytest.mark.full,
            id="windowed",
        ),
        pytest.param(
            [70, 40], [200, 40], 512, None, "neox", -1, marks=pytest.mark.full, id="dim-512"
        ),
        pytest.param(
            [1, 0, 130],
            [200, 0, 130],
            128,
            12,
            "neox",
            -1,
            marks=pytest.mark.full,
            id="narrow-neox",
        ),
        pytest.param(
            [130, 70],
            [130, 70],
            64,
            14,
            "interleaved",
            -1,
            marks=pytest.mark.full,
            id="narrow-interleaved",
        ),
    ],
)
def test_varlen_rope_rotates_at_per_request_positions(
    q_lens: list[int],
    kv_lens: list[int],
    dim: int,
    rotary_dim: int | None,
    rope_layout: str,
    window_size_left: int,
) -> None:
    """Query token i of a request sits at kv_len - q_len + i, key token j at j."""
    workload = GQAVarlenFwdWorkload(
        len(q_lens),
        q_lens,
        kv_lens,
        8,
        2,
        dim,
        True,
        window_size_left,
        -1,
        torch.float16,
        pos_encoding_mode="rope",
        rotary_dim=rotary_dim,
        rope_layout=rope_layout,
    )
    op = GQAVarlenFwdOp(
        is_causal=True,
        window_size_left=window_size_left,
        pos_encoding_mode="rope",
        rotary_dim=rotary_dim,
        rope_layout=rope_layout,
    )
    check(workload, op, *workload.gen_inputs())


# ----------------------------------------------------------------------
# Visible-score accounting for the packed-varlen and sliding-window GQA rooflines.
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q_len", "kv_len", "is_causal", "left", "visible"),
    [
        # A square causal request sees the lower triangle.
        pytest.param(8, 8, True, -1, 36, marks=pytest.mark.smoke),
        # Without a causal mask every query sees every key.
        pytest.param(8, 8, False, -1, 64, marks=pytest.mark.smoke),
        # The first four of 6 queries against 2 keys see nothing, never a negative count.
        pytest.param(6, 2, True, -1, 3, marks=pytest.mark.smoke),
        # Bottom-right aligned: query i of 2 against 6 keys sees keys 0..i+4.
        pytest.param(2, 6, True, -1, 11, marks=pytest.mark.full),
        # A left window of 3 caps the rows past the third at 4 keys.
        pytest.param(8, 8, True, 3, 26, marks=pytest.mark.full),
    ],
)
def test_visible_scores_follow_alignment_mask_and_window(
    q_len: int, kv_len: int, is_causal: bool, left: int, visible: int
) -> None:
    assert visible_scores(q_len, kv_len, is_causal, left, -1) == visible


@pytest.mark.parametrize(
    "q_lens, kv_lens, is_causal, wl, wr",
    [
        pytest.param(
            [300, 700],
            [300, 700],
            True,
            100,
            -1,
            marks=pytest.mark.smoke,
            id="causal-left-partial-tiles",
        ),
        pytest.param([256, 512], [256, 512], False, 64, 64, marks=pytest.mark.full, id="both"),
        pytest.param(
            [64, 128], [256, 512], False, -1, 64, marks=pytest.mark.full, id="right-kvcache"
        ),
    ],
)
def test_varlen_sliding_window_with_fused_rope(
    q_lens: list[int], kv_lens: list[int], is_causal: bool, wl: int, wr: int
) -> None:
    """Window bounds hold when the call also rotates Q and K."""
    workload = GQAVarlenFwdWorkload(
        len(q_lens),
        q_lens,
        kv_lens,
        8,
        2,
        64,
        is_causal,
        wl,
        wr,
        torch.float16,
        pos_encoding_mode="rope",
    )
    op = GQAVarlenFwdOp(is_causal, wl, wr, pos_encoding_mode="rope")
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "q_lens, kv_lens, heads, heads_kv, dim, dtype, options",
    [
        # Narrow, wide packed (17 positions of 8 heads) and one-head tiles side by side, with
        # rows that see no key.
        pytest.param(
            [17, 1, 4, 300, 6],
            [600, 900, 130, 300, 2],
            16,
            2,
            128,
            torch.float16,
            {},
            marks=pytest.mark.smoke,
            id="mixed-group-8",
        ),
        # Fewer items than SMs: each request's keys split into parts that the last one merges,
        # on one warpgroup's rows or, at 24 positions of 4 heads, on both.
        pytest.param(
            [1, 3, 24],
            [5000, 9000, 9000],
            32,
            8,
            128,
            torch.bfloat16,
            {},
            marks=pytest.mark.smoke,
            id="split-keys",
        ),
        # Empty requests pad the batch; the one decode still splits its keys.
        pytest.param(
            [0] * 16 + [1],
            [0] * 16 + [9000],
            32,
            8,
            128,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="padded-split-keys",
        ),
        # Few requests, but their unsplit items fill the SMs: no request splits.
        pytest.param(
            [300] + [1] * 7,
            [300] + [2000] * 7,
            32,
            8,
            128,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="saturated-no-split",
        ),
        # More requests than the ranking serves: claims in request order.
        pytest.param(
            ([1, 3, 0, 40] * 33)[:130],
            ([500, 40, 7, 90] * 33)[:130],
            8,
            2,
            64,
            torch.float16,
            {},
            marks=pytest.mark.full,
            id="unranked-dim-64",
        ),
        # A head under one 64-channel box packs in one box of its own width.
        pytest.param(
            [1, 3, 24, 5],
            [900, 300, 24, 5],
            32,
            8,
            48,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="dim-48",
        ),
        pytest.param(
            [1, 2, 5],
            [300, 70, 5],
            16,
            1,
            128,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="group-16",
        ),
        pytest.param(
            [1, 2, 40, 5],
            [300, 70, 90, 5],
            4,
            2,
            64,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="group-2",
        ),
        pytest.param(
            [1, 4, 30],
            [700, 300, 30],
            16,
            2,
            128,
            torch.float16,
            {"window_size_left": 100},
            marks=pytest.mark.full,
            id="window",
        ),
        pytest.param(
            [1, 4, 30],
            [700, 300, 30],
            16,
            2,
            64,
            torch.float16,
            {"is_causal": False, "sm_scale": 0.125, "softcap": 5.0},
            marks=pytest.mark.full,
            id="bidirectional-softcap",
        ),
        # Bidirectional at 128 channels: the scan of warpgroup 1, idle on the decode, stops at
        # its one tile though the keys fill several.
        pytest.param(
            [1, 4],
            [512, 300],
            16,
            2,
            128,
            torch.bfloat16,
            {"is_causal": False},
            marks=pytest.mark.full,
            id="bidirectional-dim-128",
        ),
        pytest.param(
            [17, 1, 3],
            [300, 500, 40],
            16,
            2,
            128,
            torch.bfloat16,
            {"pos_encoding_mode": "rope", "rope_layout": "interleaved"},
            marks=pytest.mark.full,
            id="rope-wide",
        ),
        pytest.param(
            [1, 2, 4],
            [3000, 7000, 1500],
            16,
            2,
            64,
            torch.float16,
            {"pos_encoding_mode": "rope", "has_sinks": True},
            marks=pytest.mark.full,
            id="split-keys-rope-sinks",
        ),
        # A large score scale: rows that see no key stay at zero weight.
        pytest.param(
            [6, 1, 20],
            [2, 300, 20],
            16,
            4,
            128,
            torch.bfloat16,
            {"sm_scale": 4.0},
            marks=pytest.mark.full,
            id="empty-rows-large-scale",
        ),
        # A rotated width off the 16-byte runs takes the general rotation; the decode's
        # positions sit below the table's last row.
        pytest.param(
            [1, 2, 40],
            [100, 300, 50],
            8,
            2,
            128,
            torch.float16,
            {"pos_encoding_mode": "rope", "rotary_dim": 12},
            marks=pytest.mark.full,
            id="rope-narrow-odd-width",
        ),
        # More queries than keys: the rows before the first key rotate at a clamped position.
        pytest.param(
            [6, 1],
            [2, 300],
            16,
            4,
            128,
            torch.float16,
            {"pos_encoding_mode": "rope", "rotary_dim": 12},
            marks=pytest.mark.full,
            id="rope-odd-width-empty-rows",
        ),
    ],
)
def test_varlen_packs_short_requests_on_sm90(
    q_lens: list[int],
    kv_lens: list[int],
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: torch.dtype,
    options: dict,
) -> None:
    """Calls of short requests: decodes, verifications and a prefill chunk among them."""
    options = options.copy()
    is_causal = options.pop("is_causal", True)
    wl = options.pop("window_size_left", -1)
    has_sinks = options.pop("has_sinks", False)
    workload = GQAVarlenFwdWorkload(
        len(q_lens),
        q_lens,
        kv_lens,
        heads,
        heads_kv,
        dim,
        is_causal,
        wl,
        -1,
        dtype,
        has_sinks=has_sinks,
        **options,
    )
    op = GQAVarlenFwdOp(is_causal=is_causal, window_size_left=wl, **options)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="GQAVarlenFwdOp")
@pytest.mark.parametrize(
    "q_lens, kv_lens",
    [
        pytest.param([1, 24, 3], [5000, 9000, 700], marks=pytest.mark.smoke, id="split-keys"),
        # Items fill the SMs beside fewer narrow items than SMs: the last wide claims scan
        # their keys in two parts; tail items under eight key tiles run whole.
        pytest.param(
            [1500, 130, 1, 1, 3],
            [2200, 130, 3000, 900, 40],
            marks=pytest.mark.full,
            id="tail-split",
        ),
    ],
)
def test_varlen_split_keys_merge_across_calls_streams_and_graphs(
    q_lens: list[int], kv_lens: list[int]
) -> None:
    """The last part of a split item leaves its merge counter at zero: a later call, a
    concurrent call on another stream and a replayed graph each merge their parts afresh. The
    replays hold the offsets, which set the case's split."""
    workload = GQAVarlenFwdWorkload(
        len(q_lens), q_lens, kv_lens, 32, 8, 128, True, -1, -1, torch.bfloat16
    )
    op = GQAVarlenFwdOp(is_causal=True)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    check(workload, op, *inputs)
    side = torch.cuda.Stream()

    def two_streams(*args):
        side.wait_stream(torch.cuda.current_stream())
        first = op(*args)
        with torch.cuda.stream(side):
            second = op(*args)
        torch.cuda.current_stream().wait_stream(side)
        torch.testing.assert_close(first, second, atol=1e-2, rtol=1e-2)
        return second

    check(workload, op, *inputs, runs=two_streams)
    captured = workload.gen_inputs()
    graph = CapturedGraph((op, captured))
    for _ in range(2):
        graph.renew(workload.gen_inputs())
        graph.replay(held=captured[3:5])
        check(workload, op, *captured, runs=lambda *args: graph.outputs[0])
