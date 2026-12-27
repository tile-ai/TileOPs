"""The persistent GEMM template's selector and the configs it resolves, checked host-side.

Every numerical condition an op reaches runs through dispatch in ``tests/ops``.
"""

import dataclasses

import pytest
import torch

from tileops._kernels.gemm.persistent.heuristics import (
    CONFIG_KEYS,
    GEMMDesc,
    GEMMType,
    GroupedGEMMSpec,
    Major,
    config_from_spec,
    get_best_config,
    layout_candidates,
    legal_configs,
    spec_from_config,
)
from tileops._kernels.gemm.persistent.template import GEMMTemplate
from tileops._utils import calibration_key


def _desc(m, n, k, **kw):
    fields = dict(
        gemm_type=GEMMType.BATCHED,
        m=m,
        n=n,
        k=k,
        num_groups=1,
        major_a=Major.K,
        major_b=Major.K,
        cd_dtype="bfloat16",
        num_sms=132,
    )
    fields.update(kw)
    return GEMMDesc(**fields)


@pytest.mark.full
def test_selector_prunes_invalid_layouts():
    """Every candidate satisfies the register, block_n step and stage-count rules."""
    for layout in layout_candidates(_desc(4096, 4096, 4096)):
        assert not (layout.block_m > 128 and layout.block_n > 128)
        assert layout.block_n % 64 == 0
    fp32 = layout_candidates(_desc(4096, 4096, 4096, cd_dtype="float32"))
    assert all(layout.block_m <= 128 for layout in fp32)
    grouped = dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=128)
    decode = layout_candidates(_desc(4096, 4096, 7168, **grouped))
    assert {layout.block_k for layout in decode} == {64}


@pytest.mark.smoke
def test_selector_short_group_h200_band():
    grouped = dict(
        gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM,
        num_groups=160,
        activation="silu_and_mul",
    )
    short = get_best_config(_desc(4096, 3072, 5120, calibration="h200", **grouped))
    assert (short.block_m, short.block_n, short.block_k, short.a_box_rows) == (64, 128, 128, 16)
    assert short.pingpong and short.num_math_warpgroups == 2
    swiglu = get_best_config(
        _desc(
            256,
            5760,
            2880,
            calibration="h200",
            **{**grouped, "num_groups": 128, "activation": "swigluoai"},
        )
    )
    assert (swiglu.block_m, swiglu.block_n, swiglu.block_k, swiglu.a_box_rows) == (64, 128, 128, 16)
    wide = get_best_config(_desc(16384, 3072, 5120, calibration="h200", **grouped))
    assert (wide.block_k, wide.a_box_rows) == (64, 0)
    assert get_best_config(_desc(4096, 3072, 5120, calibration=None, **grouped)).block_k == 64
    plain = {**grouped, "activation": "none"}
    assert get_best_config(_desc(4096, 5120, 1536, calibration="h200", **plain)).block_k == 128
    assert get_best_config(_desc(4096, 7168, 2048, calibration="h200", **plain)).block_k == 64


@pytest.mark.smoke
def test_selector_pingpong_group_h200_band():
    """A tight GEMM whose groups average about one 128-row tile takes the ping-pong 64x256
    tile: a fused gated one over (96, 128] rows a group, an unfused one over (96, 192].
    Outside its band, with a stated group size, or off the calibrated board it keeps the
    cost model's tile."""
    grouped = dict(
        gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM,
        num_groups=256,
        activation="silu_and_mul",
        calibration="h200",
    )
    fused = get_best_config(_desc(32768, 4096, 7168, **grouped))
    assert (fused.block_m, fused.block_n, fused.block_k) == (64, 256, 64)
    assert fused.pingpong and fused.num_math_warpgroups == 2
    # A fused epilogue writes its whole tile: over 1300 groups, whose row ends take the
    # shared memory of a fifth stage, it stays whole although a staged box would free one.
    many = get_best_config(_desc(1300 * 112, 4096, 7168, **{**grouped, "num_groups": 1300}))
    assert (many.pingpong, many.epilogue_stage_n, many.num_stages) == (True, 0, 4)
    swiglu = get_best_config(
        _desc(16384, 5760, 2880, **{**grouped, "num_groups": 128, "activation": "swigluoai"})
    )
    assert (swiglu.block_m, swiglu.block_n, swiglu.pingpong) == (64, 256, True)
    below = get_best_config(_desc(24576, 4096, 7168, **grouped))
    assert not below.pingpong
    fused_above = get_best_config(_desc(36864, 4096, 7168, **grouped))
    assert not fused_above.pingpong
    wide = get_best_config(_desc(32768, 3072, 4096, **{**grouped, "num_groups": 128}))
    assert (wide.block_m, wide.block_n, wide.pingpong) == (128, 256, False)
    plain = {**grouped, "activation": "none"}
    for m in (24832, 49152):  # 97 and 192 rows a group
        unfused = get_best_config(_desc(m, 7168, 2048, **plain))
        assert (unfused.block_m, unfused.block_n, unfused.pingpong) == (64, 256, True)
    for m in (24576, 49408):  # 96 and 193 rows a group
        outside = get_best_config(_desc(m, 7168, 2048, **plain))
        assert (outside.block_m, outside.block_n, outside.pingpong) == (128, 256, False)
    mn_major = get_best_config(_desc(33024, 7168, 2048, major_b=Major.MN, **plain))
    assert not mn_major.pingpong
    stated = get_best_config(_desc(32768, 4096, 7168, expected_m=512, **grouped))
    assert not stated.pingpong
    h100 = get_best_config(_desc(32768, 4096, 7168, **{**grouped, "calibration": None}))
    assert (h100.block_m, h100.block_n, h100.pingpong) == (128, 256, False)


@pytest.mark.smoke
def test_selector_runs_its_own_pingpong_tile_on_two_math_warp_groups():
    """Below the bands, a tight GEMM whose own tile has the ping-pong tile's 64 rows runs it
    ping-pong; the same tile given a two-buffer staged epilogue or a stated group size, or the
    short-group tile's half width, keeps one math warp-group."""
    tight = dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=256, calibration="h200")
    # 16 rows a group at N 7168 K 2048: the cost model's tile is 64x256x64.
    down = get_best_config(_desc(4096, 7168, 2048, **tight))
    assert (down.block_m, down.block_n, down.block_k) == (64, 256, 64)
    assert down.pingpong and down.num_math_warpgroups == 2
    # 16 rows a group at N 1536 K 2048: the short-group tile's half width, for waves the wide
    # tiles underfill, keeps one warp-group.
    half = get_best_config(_desc(257, 1536, 2048, **{**tight, "num_groups": 16}))
    assert (half.block_m, half.block_n, half.pingpong) == (64, 64, False)
    # 64 rows a group at K 512: the same tile, staged in two 64-wide buffers for a fifth stage.
    staged = get_best_config(_desc(512, 7168, 512, **{**tight, "num_groups": 8}))
    assert (staged.block_m, staged.block_n, staged.epilogue_buffers) == (64, 256, 2)
    assert not staged.pingpong
    stated = get_best_config(_desc(4096, 7168, 2048, expected_m=16, **tight))
    assert not stated.pingpong
    # 2 rows a group, gated, at K 512: the cost model's tile is 64x256; a fused call runs it
    # ping-pong too.
    fused = get_best_config(
        _desc(16, 4096, 512, activation="silu_and_mul", **{**tight, "num_groups": 8})
    )
    assert (fused.block_m, fused.block_n, fused.pingpong) == (64, 256, True)


@pytest.mark.smoke
def test_selector_pingpong_past_the_unfused_band_where_its_slots_hold_more_rows():
    """Past 192 rows a group, an unfused tight GEMM takes the ping-pong tile only where its
    slot share beats the 128x256 tile's by ``pingpong_slot_share_ratio``; the tile is 192 wide
    where that width's slot share is larger than 256's."""
    tight = dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=16, calibration="h200")
    # 428 rows a group at N 2048: slot shares 0.926 (64x256), 0.864 (64x192), 0.810 (128x256).
    skew_down = get_best_config(_desc(6843, 2048, 768, **tight))
    assert (skew_down.block_m, skew_down.block_n, skew_down.pingpong) == (64, 256, True)
    # Staging one 64-column TMA store box rather than the 32 KiB tile frees a fifth 40 KiB stage.
    assert (skew_down.epilogue_stage_n, skew_down.num_stages) == (64, 5)
    # At N 1536: 0.926 (64x192) against 0.810 for both 256-wide tiles.
    skew_up = get_best_config(_desc(6843, 1536, 2048, **tight))
    assert (skew_up.block_m, skew_up.block_n, skew_up.pingpong) == (64, 192, True)
    # Six 32 KiB stages fit beside the whole 24 KiB tile as beside one box: it stays whole.
    assert (skew_up.epilogue_stage_n, skew_up.num_stages) == (0, 6)
    # At N 1040 the last column tile of either width is partly empty: 0.731 (64x192) against
    # 0.658 (64x256); counted by rows and waves alone the two widths tie at 0.810.
    tail = get_best_config(_desc(6843, 1040, 768, **tight))
    assert (tail.block_m, tail.block_n, tail.pingpong) == (64, 192, True)
    # 256 rows a group at N 1536: 0.970 for both widths, so the wider tile stands.
    even = get_best_config(_desc(4096, 1536, 2048, **tight))
    assert (even.block_m, even.block_n, even.pingpong) == (64, 256, True)
    # 640 rows a group at N 1536: 0.970 (64x192) against 0.909 (128x256), short of the ratio.
    tall = get_best_config(_desc(10240, 1536, 2048, **tight))
    assert (tall.block_m, tall.block_n, tall.pingpong) == (128, 256, False)


@pytest.mark.smoke
def test_selector_fills_the_sms_on_tight_unfused_groups():
    """A tight unfused grid that leaves SMs idle takes the half-width tile; a short group
    takes it only where its busy tiles fill their waves better."""
    tight = dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=16, calibration="h200")
    # 64 rows a group at K 512, below the short-group band: 64x256 runs 96 CTAs on 132 SMs,
    # 64x128 runs 192.
    routed = get_best_config(_desc(1024, 1536, 512, **tight))
    assert (routed.block_m, routed.block_n) == (64, 128)
    # 16 rows a group: 192 busy tiles fill 73% of two waves, 384 fill 97% of three.
    ragged = get_best_config(_desc(257, 1536, 2048, **tight))
    assert (ragged.block_m, ragged.block_n, ragged.block_k) == (64, 64, 128)
    # Eight groups with a row: 96 and 192 busy tiles fill their waves alike.
    empty = get_best_config(_desc(8, 1536, 2048, **tight))
    assert (empty.block_m, empty.block_n, empty.block_k) == (64, 128, 128)
    # 320 busy tiles run over two waves, where a partial last wave is a small share,
    # although 640 would fill their waves better.
    wide = get_best_config(_desc(257, 2560, 2048, **tight))
    assert (wide.block_m, wide.block_n, wide.block_k) == (64, 128, 128)
    # No rows: no busy tile to fill, the pinned tile stands.
    none = get_best_config(_desc(0, 1536, 2048, **tight))
    assert (none.block_m, none.block_n, none.block_k) == (64, 128, 128)
    # A fused tile's width is its activation's pair; neither rule moves it.
    fused = get_best_config(_desc(257, 1536, 2048, activation="silu_and_mul", **tight))
    assert (fused.block_m, fused.block_n, fused.block_k) == (64, 128, 128)


@pytest.mark.smoke
def test_selector_keeps_the_tile_where_half_width_does_not_apply():
    """A grid that leaves SMs idle keeps its tile where half its width is not a legal tile,
    the layout is not tight, or a gated activation is fused. ``k`` sits below the short
    group band, so the cost model's tile is the one each rule receives."""
    kw = dict(num_groups=16, calibration="h200")
    tight = dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, **kw)
    # 64 CTAs of 64x64; a 32-wide tile is off the 64-column step.
    narrow = get_best_config(_desc(257, 256, 512, **tight))
    assert (narrow.block_m, narrow.block_n) == (64, 64)
    # 96 CTAs of 128x256 in the aligned layout.
    aligned = get_best_config(
        _desc(257, 1536, 512, gemm_type=GEMMType.M_GROUPED_ALIGNED_PSUM, **kw)
    )
    assert (aligned.block_m, aligned.block_n) == (128, 256)
    # 96 CTAs of 64x256 under a fused activation.
    fused = get_best_config(_desc(257, 1536, 512, activation="silu_and_mul", **tight))
    assert (fused.block_m, fused.block_n) == (64, 256)


@pytest.mark.smoke
def test_selector_stages_h200_batched_epilogue():
    """H200 batched 128x256 tiles trade half-width stores for a fourth K stage."""
    h200 = get_best_config(_desc(1024, 1024, 1024, num_groups=8, calibration="h200"))
    assert (h200.block_m, h200.block_n, h200.num_stages, h200.epilogue_stage_n) == (
        128,
        256,
        4,
        128,
    )
    h100 = get_best_config(_desc(1024, 1024, 1024, num_groups=8, calibration=None))
    assert h100.epilogue_stage_n == 0
    # The band is fitted on the board, not on the exact name CUDA reports for it.
    assert calibration_key("NVIDIA H200 NVL") == "h200"


@pytest.mark.smoke
def test_grouped_selector_calibration_stays_on_physical_psum_layouts():
    tight = _desc(
        16 * 128,
        1536,
        2048,
        gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM,
        num_groups=16,
        calibration="h200",
    )
    assert all(layout.block_n != 192 for layout in layout_candidates(tight))

    padded = _desc(
        16 * 3328,
        1536,
        2048,
        gemm_type=GEMMType.M_GROUPED_ALIGNED_PSUM,
        num_groups=16,
        m_alignment=128,
        calibration="h200",
    )
    assert all(layout.block_n != 192 for layout in layout_candidates(padded))
    assert get_best_config(padded).epilogue_stage_n == 64
    beyond = dataclasses.replace(padded, m=16 * (3328 + 128))
    assert get_best_config(beyond).epilogue_stage_n == 0


def _mg(gemm_type, rows_per_group, n, k, groups=16, **kw):
    """One m-grouped or K-grouped descriptor, given the rows each group carries."""
    return dict(gemm_type=gemm_type, m=rows_per_group * groups, n=n, k=k, num_groups=groups, **kw)


_MN_MAJOR = dict(major_a=Major.MN, major_b=Major.MN)

# The spec the selector returns today for one descriptor per gemm type, per
# device branch and per layout family, as (block_m, block_n, block_k,
# num_stages, epilogue_stage_n). Purpose: regression. The selection is a fitted
# model, so a change that moves any row here changes what ships for that whole
# family and has to be re-measured rather than re-recorded.
_GOLDEN_SPECS = {
    "dense": (dict(gemm_type=GEMMType.DENSE, m=4096, n=4096, k=4096), (128, 256, 64, 4, 128)),
    "dense-gated": (
        dict(gemm_type=GEMMType.DENSE, m=512, n=36864, k=7168, activation="silu_and_mul"),
        (128, 192, 64, 4, 0),
    ),
    "dense-h100": (
        dict(gemm_type=GEMMType.DENSE, m=4096, n=4096, k=4096, calibration=None),
        (128, 256, 64, 3, 0),
    ),
    "batched": (dict(m=1024, n=1024, k=1024, num_groups=8), (128, 256, 64, 4, 128)),
    "batched-fp32": (
        dict(m=1024, n=1024, k=1024, num_groups=8, cd_dtype="float32"),
        (128, 192, 64, 4, 96),
    ),
    "batched-mn-major": (
        dict(m=2048, n=2048, k=512, num_groups=4, **_MN_MAJOR),
        (128, 256, 64, 4, 128),
    ),
    "tight-psum-decode": (
        _mg(GEMMType.M_GROUPED_TIGHT_PSUM, 8, 4096, 7168),
        (64, 128, 128, 4, 0),
    ),
    "tight-psum-prefill": (
        _mg(GEMMType.M_GROUPED_TIGHT_PSUM, 2048, 4096, 7168),
        (128, 256, 64, 3, 0),
    ),
    "tight-per-row": (
        _mg(GEMMType.M_GROUPED_TIGHT_PER_ROW, 512, 7168, 2048),
        (128, 256, 64, 3, 0),
    ),
    "aligned-psum-staged": (
        _mg(GEMMType.M_GROUPED_ALIGNED_PSUM, 512, 1536, 2048),
        (128, 256, 64, 4, 64),
    ),
    "aligned-psum-many-waves": (
        _mg(GEMMType.M_GROUPED_ALIGNED_PSUM, 4096, 4096, 7168),
        (128, 256, 64, 3, 0),
    ),
    "aligned-per-row-64": (
        _mg(GEMMType.M_GROUPED_ALIGNED_PER_ROW, 512, 3072, 5120, m_alignment=64),
        (64, 256, 64, 5, 128),
    ),
    "aligned-per-row-256": (
        _mg(GEMMType.M_GROUPED_ALIGNED_PER_ROW, 512, 3072, 5120, m_alignment=256),
        (256, 128, 64, 4, 32),
    ),
    "masked": (
        dict(
            gemm_type=GEMMType.M_GROUPED_MASKED,
            m=1024,
            n=4096,
            k=7168,
            num_groups=8,
            expected_m=256,
        ),
        (128, 256, 64, 4, 64),
    ),
    "k-grouped": (
        _mg(GEMMType.K_GROUPED_CONTIGUOUS, 256, 4096, 4096, **_MN_MAJOR),
        (128, 256, 64, 4, 64),
    ),
    "k-grouped-short": (
        _mg(GEMMType.K_GROUPED_CONTIGUOUS, 256, 2048, 512, groups=8, **_MN_MAJOR),
        (128, 256, 64, 4, 64),
    ),
}


@pytest.mark.full
@pytest.mark.parametrize("fields,expected", _GOLDEN_SPECS.values(), ids=_GOLDEN_SPECS)
def test_selector_golden_specs(fields, expected):
    desc = _desc(**{"calibration": "h200", **fields})
    spec = get_best_config(desc)
    got = (spec.block_m, spec.block_n, spec.block_k, spec.num_stages, spec.epilogue_stage_n)
    assert got == expected
    # A tuned or published config holding the selected spec's values resolves to it again.
    assert spec_from_config(desc, config_from_spec(spec)) == spec


@pytest.mark.smoke
def test_a_config_leaves_each_none_key_to_the_selector():
    """A config stating nothing runs the selector's spec. One keeping the selected tile
    replaces only the values it states, so stating that tile keeps the selected ring and staged
    epilogue; one stating another tile takes ``spec_from_config``'s defaults. A legal config
    states every template parameter and runs its own spec."""
    desc = _desc(1024, 1024, 1024, num_groups=8, calibration="h200")
    selected = get_best_config(desc)
    assert (selected.num_stages, selected.epilogue_stage_n) == (4, 128)
    assert GEMMTemplate._spec_of(dict.fromkeys(CONFIG_KEYS), desc) == selected
    tile = {"block_m": selected.block_m, "block_n": selected.block_n}
    assert GEMMTemplate._spec_of(tile, desc) == selected
    shallower = GEMMTemplate._spec_of({"num_stages": selected.num_stages - 1}, desc)
    assert shallower == dataclasses.replace(selected, num_stages=selected.num_stages - 1)
    # Another tile takes none of the selected tile's ring or staging.
    other = {"block_m": 128, "block_n": 64}
    assert GEMMTemplate._spec_of(other, desc) == spec_from_config(desc, other)
    # One stated dimension keeps the selector's others.
    narrower = GEMMTemplate._spec_of({"block_n": 128}, desc)
    assert narrower == spec_from_config(desc, {"block_m": selected.block_m, "block_n": 128})
    tight = _desc(3072, 4096, 1024, gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=6)
    tight = dataclasses.replace(tight, calibration="h200")
    staged = get_best_config(tight)
    assert (staged.block_n, staged.epilogue_stage_n, staged.epilogue_buffers) == (256, 64, 2)
    assert GEMMTemplate._spec_of(other, tight) == spec_from_config(tight, other)
    configs = legal_configs(desc)
    assert len(configs) > 1
    for config in configs:
        assert tuple(config) == CONFIG_KEYS
        assert GEMMTemplate._spec_of(config, desc) == spec_from_config(desc, config)
    assert legal_configs(desc, [{"block_m": 256, "block_n": 256}]) == []


@pytest.mark.full
@pytest.mark.parametrize(
    "rows_per_group,expected",
    [
        # Rows per group either side of the short-group tile's 64 rows, where one row past
        # it is a whole extra tile per group, and the first row of the ping-pong band.
        (64, (64, 128, 128, 4, 0)),
        (65, (128, 256, 64, 3, 0)),
        (97, (64, 256, 64, 5, 64)),
    ],
)
def test_selector_golden_rows_per_group_boundaries(rows_per_group, expected):
    spec = get_best_config(
        _desc(
            16 * rows_per_group,
            4096,
            7168,
            gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM,
            num_groups=16,
            calibration="h200",
        )
    )
    got = (spec.block_m, spec.block_n, spec.block_k, spec.num_stages, spec.epilogue_stage_n)
    assert got == expected


@pytest.mark.full
def test_spec_rejects_inconsistent_template_parameters():
    fields = dict(
        gemm_type=GEMMType.BATCHED,
        major_a=Major.K,
        major_b=Major.K,
        ab_dtype="bfloat16",
        cd_dtype="bfloat16",
        num_groups=2,
        shape_m=0,
        shape_n=4096,
        shape_k=4096,
        block_m=128,
        block_n=128,
        block_k=64,
        num_stages=4,
        num_math_threads=256,
        num_sms=132,
    )
    GroupedGEMMSpec(**fields)
    with pytest.raises(ValueError, match="num_math_threads"):
        GroupedGEMMSpec(**{**fields, "block_m": 64})
    with pytest.raises(ValueError, match="group starts"):
        GroupedGEMMSpec(**{**fields, "group_starts": True})
    with pytest.raises(ValueError, match="both exceed 128"):
        GroupedGEMMSpec(**{**fields, "block_m": 256, "block_n": 256})
    with pytest.raises(ValueError, match="two epilogue buffers"):
        GroupedGEMMSpec(**{**fields, "epilogue_stage_n": 64, "epilogue_buffers": 2})
    k_grouped = {**fields, "gemm_type": GEMMType.K_GROUPED_CONTIGUOUS, "epilogue_buffers": 2}
    with pytest.raises(ValueError, match="even number of epilogue chunks"):
        GroupedGEMMSpec(**{**k_grouped, "epilogue_stage_n": 128})
    with pytest.raises(ValueError, match="block_k must be 64 or 128"):
        GroupedGEMMSpec(**{**fields, "block_k": 96})
    with pytest.raises(ValueError, match="block_m must be 64, 128 or 256"):
        GroupedGEMMSpec(**{**fields, "block_m": 96})
    with pytest.raises(ValueError, match=r"multiple of 8 in \[8, 256\]"):
        GroupedGEMMSpec(**{**fields, "block_n": 264})
    with pytest.raises(ValueError, match="num_math_threads must be 128 or 256"):
        GroupedGEMMSpec(**{**fields, "num_math_threads": 384})
    # A pinned pipeline past the shared-memory budget, or the single stage the
    # 128x256x128 tile has room for, is refused, not launched.
    with pytest.raises(ValueError, match="at most"):
        spec_from_config(_desc(4096, 4096, 4096), dict(block_m=128, block_n=256, num_stages=8))
    with pytest.raises(ValueError, match="at least 2"):
        spec_from_config(_desc(4096, 4096, 4096), dict(block_m=128, block_n=256, block_k=128))
    with pytest.raises(ValueError, match="K-major A"):
        GroupedGEMMSpec(
            **{
                **fields,
                "gemm_type": GEMMType.M_GROUPED_ALIGNED_PER_ROW,
                "num_groups": 4,
                "major_a": Major.MN,
            }
        )
    m_grouped = {**fields, "gemm_type": GEMMType.M_GROUPED_TIGHT_PSUM, "num_groups": 4}
    # A boxes split the 64 rows a short-group tile's one warp-group, or each ping-pong one,
    # owns into positive multiples of 8 dividing them; two warp-groups splitting a tile's rows
    # take none.
    pingpong = {**m_grouped, "pingpong": True, "block_m": 64}
    one_wg = {**m_grouped, "block_m": 64, "num_math_threads": 128}
    GroupedGEMMSpec(**{**one_wg, "a_box_rows": 16})
    GroupedGEMMSpec(**{**pingpong, "a_box_rows": 64})
    for mode, box in ((one_wg, -16), (one_wg, 24), (pingpong, 24), (m_grouped, 16)):
        with pytest.raises(ValueError, match="a_box_rows"):
            GroupedGEMMSpec(**{**mode, "a_box_rows": box})
    for mode in (fields, {**m_grouped, "gemm_type": GEMMType.M_GROUPED_TIGHT_PER_ROW}):
        with pytest.raises(ValueError, match="a_box_rows"):
            GroupedGEMMSpec(**{**mode, "a_box_rows": 16})
    # A fused tile takes block_n a multiple of 16, and refuses an odd multiple of 8.
    GroupedGEMMSpec(**{**m_grouped, "activation": "swigluoai", "block_n": 16})
    with pytest.raises(ValueError, match="multiple of 16"):
        GroupedGEMMSpec(**{**m_grouped, "activation": "swigluoai", "block_n": 24})
    # A bias and an interleaved B are taken by the M-grouped GEMMs and refused by every other.
    GroupedGEMMSpec(**{**m_grouped, "activation": "swigluoai"}, has_bias=True)
    for gemm_type in (GEMMType.DENSE, GEMMType.BATCHED, GEMMType.K_GROUPED_CONTIGUOUS):
        flat = {**fields, "gemm_type": gemm_type}
        with pytest.raises(ValueError, match="only the M-grouped GEMMs take one"):
            GroupedGEMMSpec(**flat, has_bias=True)
        with pytest.raises(ValueError, match="interleaved B"):
            GroupedGEMMSpec(**{**flat, "activation": "swigluoai"})
    # A bias takes shared memory from the ring: a depth the tile fits without one is refused
    # with one.
    tight = dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=8)
    tile = dict(block_m=128, block_n=208, block_k=64, num_stages=4)
    spec_from_config(_desc(4096, 2880, 2880, **tight), tile)
    with pytest.raises(ValueError, match="at most 3"):
        spec_from_config(_desc(4096, 2880, 2880, has_bias=True, **tight), tile)
    pingpong = {**m_grouped, "block_m": 64, "block_n": 256, "pingpong": True}
    GroupedGEMMSpec(**pingpong)
    with pytest.raises(ValueError, match="multiple of 8 columns"):
        GroupedGEMMSpec(**{**pingpong, "epilogue_stage_n": 4})
    for bad in (
        dict(num_math_threads=128),
        dict(block_m=128),
        dict(gemm_type=GEMMType.M_GROUPED_TIGHT_PER_ROW),
        dict(epilogue_stage_n=64, epilogue_buffers=2),
    ):
        with pytest.raises(ValueError, match="ping-pong"):
            GroupedGEMMSpec(**{**pingpong, **bad})
    # A batched tile is whole: ping-pong takes 128-row batched tiles and their store in chunks,
    # through one staging buffer or two in turn.
    batched_pingpong = {**fields, "pingpong": True, "epilogue_stage_n": 64}
    GroupedGEMMSpec(**batched_pingpong)
    GroupedGEMMSpec(**{**batched_pingpong, "epilogue_stage_n": 16, "epilogue_buffers": 2})
    with pytest.raises(ValueError, match="ping-pong"):
        GroupedGEMMSpec(**{**batched_pingpong, "block_m": 64})
    ping = dict(block_m=64, block_n=256, pingpong=True)
    assert spec_from_config(_desc(4096, 2880, 2880, **tight), ping).num_math_warpgroups == 2
    with pytest.raises(ValueError, match="num_math_wgs=1"):
        spec_from_config(_desc(4096, 2880, 2880, **tight), {**ping, "num_math_wgs": 1})


class _HostGEMMTemplate(GEMMTemplate):
    """Host-side ``GEMMTemplate`` that records each resolved spec and launch arguments."""

    devices = frozenset({"cpu"})
    supported_archs = None

    def __init__(self, *args, **kwargs):
        self.launched = []
        super().__init__(*args, sm_count=132, **kwargs)
        self._build_device = torch.device("cpu")

    def _compile(self, cfg, desc, a_strides, c_strides):
        spec = self._spec_of(cfg, desc)

        def run(*args):
            self.launched.append((desc, spec, args))

        return run


@pytest.mark.smoke
def test_forward_validates_bias_against_logical_n_for_k_and_mn_major_b():
    """An M-grouped bias is ``[G, N]`` in ``b``'s logical width, whether ``b`` is K- or MN-major."""
    groups, m, n, k = 2, 16, 64, 128
    kernel = _HostGEMMTemplate(GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=groups)
    a = torch.empty((m, k), dtype=torch.bfloat16)
    b_k = torch.empty((groups, n, k), dtype=torch.bfloat16)
    b_mn = torch.empty((groups, k, n), dtype=torch.bfloat16).transpose(-2, -1)
    ends = torch.tensor([8, m], dtype=torch.int32)
    bias_n = torch.empty((groups, n), dtype=torch.bfloat16)
    bias_k = torch.empty((groups, k), dtype=torch.bfloat16)
    bias_strided = torch.empty((groups, n * 2), dtype=torch.bfloat16)[:, ::2]

    for b, expected_major, expected_b_phys_shape in (
        (b_k, Major.K, (groups, n, k)),
        (b_mn, Major.MN, (groups, k, n)),
    ):
        out = kernel(a, b, grouped_layout=ends, bias=bias_n)
        assert out.shape == (m, n)
        assert out.dtype == torch.bfloat16
        desc, spec, launched_args = kernel.launched[-1]
        assert desc.major_b is expected_major
        assert desc.n == n and desc.has_bias
        assert spec.major_b is expected_major and spec.has_bias
        assert launched_args[1].shape == expected_b_phys_shape
        assert launched_args[1].is_contiguous()
        assert launched_args[4] is bias_n

        for bad_bias in (bias_k, bias_n.to(torch.float16), bias_strided):
            with pytest.raises(
                ValueError, match=r"bias must be a contiguous \[2, 64\] torch\.bfloat16"
            ):
                kernel(a, b, grouped_layout=ends, bias=bad_bias)


@pytest.mark.smoke
def test_forward_rejects_bias_on_non_m_grouped_gemm_types():
    """Non-M-grouped GEMMs refuse a bias before any empty-output or zero-K early return."""
    n, k = 64, 128
    cases = (
        (GEMMType.DENSE, 1, (16, k), (n, k), None),
        (GEMMType.DENSE, 1, (0, k), (n, k), None),
        (GEMMType.DENSE, 1, (16, 0), (n, 0), None),
        (GEMMType.BATCHED, 2, (2, 16, k), (2, n, k), None),
        (GEMMType.BATCHED, 2, (2, 0, k), (2, n, k), None),
        (
            GEMMType.K_GROUPED_CONTIGUOUS,
            2,
            (16, k),
            (n, k),
            torch.tensor([64, 64], dtype=torch.int32),
        ),
        (
            GEMMType.K_GROUPED_CONTIGUOUS,
            2,
            (0, k),
            (n, k),
            torch.tensor([64, 64], dtype=torch.int32),
        ),
        (GEMMType.K_GROUPED_CONTIGUOUS, 2, (16, 0), (n, 0), torch.zeros(2, dtype=torch.int32)),
    )
    for gemm_type, groups, a_shape, b_shape, layout in cases:
        kernel = _HostGEMMTemplate(gemm_type, num_groups=groups)
        a = torch.empty(a_shape, dtype=torch.bfloat16)
        b = torch.empty(b_shape, dtype=torch.bfloat16)
        bias = torch.empty((groups, n), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="only the M-grouped GEMMs take one"):
            kernel(a, b, grouped_layout=layout, bias=bias)
        assert kernel.launched == []


@pytest.mark.sm90
@pytest.mark.smoke
def test_forward_adds_bias_on_mn_major_b_on_sm90(monkeypatch):
    """On SM90, an M-grouped GEMM with MN-major ``b`` (``N != K``) adds its ``[G, N]`` bias and
    matches the float32 reference."""
    import tileops._kernels.gemm.persistent.template as gemm_template
    from workloads.device import run_device

    device = run_device()
    sizes = [64, 0, 129, 33]
    groups, m, n, k = len(sizes), sum(sizes), 256, 512
    # Scale operands so A @ B^T has unit std beside the standard-normal bias.
    scale = k**-0.25
    a = torch.randn((m, k), dtype=torch.bfloat16, device=device).mul_(scale)
    b = (
        torch.randn((groups, k, n), dtype=torch.bfloat16, device=device)
        .mul_(scale)
        .transpose(-2, -1)
    )
    bias = torch.randn((groups, n), dtype=torch.bfloat16, device=device)
    ends = torch.tensor(sizes, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    out = torch.full((m, n), 1e4, dtype=torch.bfloat16, device=device)

    specs = []
    build = gemm_template._grouped_gemm_kernel

    def recording(spec):
        specs.append(spec)
        return build(spec)

    monkeypatch.setattr(gemm_template, "_grouped_gemm_kernel", recording)
    kernel = GEMMTemplate(
        GEMMType.M_GROUPED_TIGHT_PSUM, num_groups=groups, device_index=a.device.index
    )
    assert kernel(a, b, grouped_layout=ends, out=out, bias=bias) is out

    (spec,) = specs
    assert spec.major_b is Major.MN and spec.has_bias

    ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    start = 0
    for g, count in enumerate(sizes):
        end = start + count
        if count:
            ref[start:end] = (a[start:end].float() @ b[g].float().T + bias[g].float()).to(
                torch.bfloat16
            )
        start = end

    torch.testing.assert_close(out, ref, rtol=2e-2, atol=1e-1)
