"""The H200 kernels behind moe_staged calls: selection, tuning and internals."""

import pytest
import torch
from gemm_template_helpers import (
    assert_swept,
    count_tuning_readings,
    record_specs,
    skip_off_a_132_sm_h200,
)

from tests.ops.moe_staged_helpers import (
    TIGHT_MOE_GROUPED_GEMM,
    aligned_layout,
    check_every_defined_row_written,
    gemm_call,
)
from tests.run_device import requires_run_device
from tests.tuning_stubs import FAIL_ON_SKIPPED_CANDIDATE
from tests.workload_test_base import check
from tileops._ops.moe import (
    ContiguousLayoutSpec,
    MoEGroupedGEMMFwdOp,
    MoEPrePermuteWithScalesFwdOp,
)
from tileops.backend import BUILTIN
from tileops.contracts.moe import (
    MGroupedGEMMCall,
)
from tileops.validation.workloads.moe import (
    MoEGroupedGEMMWorkload,
    MoEPrePermuteWithScalesWorkload,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.gemm.persistent.heuristics import GEMMType
from tileops_nvidia_h200.moe.pre_permute_with_scales import MoEPrePermuteContiguousKernel


def _specs_of_checked_rows(*args, **kwargs) -> list:
    """The template specs the launch of `check_every_defined_row_written` compiles."""
    with pytest.MonkeyPatch.context() as patch:
        specs = record_specs(patch)
        check_every_defined_row_written(*args, **kwargs)
    return specs


def _spec_reached(specs: list):
    """The one template spec a launch compiled."""
    (spec,) = specs
    return spec


def _assert_spec(spec, expected: dict) -> None:
    for field, value in expected.items():
        assert getattr(spec, field) == value, (field, spec)


# 94 rows an expert on average: below the ping-pong band, on the 128-row tile.
_RAGGED = [100, 0, 300, 128, 7, 24]
_RAGGED_WIDE = [700, 0, 1300, 128, 7, 937]
_TWO_WGS = {"block_m": 128, "num_math_warpgroups": 2, "pingpong": False}
_ONE_WG = {"block_m": 64, "num_math_warpgroups": 1, "pingpong": False}


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_grouped_gemm_aligned_per_row_reads_no_padding_row():
    """Aligned per-row ids: rows follow their expert's B, and the padding rows and the tail of
    unassigned rows are never read back. The tile is as tall as the alignment on every board."""
    specs = _specs_of_checked_rows(
        aligned_layout("per_row"), [100, 0, 300, 128, 7], None, (), n=512, k=512
    )
    _assert_spec(
        _spec_reached(specs),
        {"gemm_type": GEMMType.M_GROUPED_ALIGNED_PER_ROW, "block_m": 128},
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, n, k, expected",
    [
        # Two math warp-groups split each 128-row tile.
        pytest.param(
            _RAGGED,
            2048,
            1024,
            {**_TWO_WGS, "epilogue_stage_n": 0},
            marks=pytest.mark.smoke,
            id="two-wgs",
        ),
        # 512 rows an expert at one K block: the selector's 64-row tile, past the ping-pong
        # band, keeps one math warp-group.
        pytest.param(
            _RAGGED_WIDE,
            1024,
            64,
            {**_ONE_WG, "a_box_rows": 0},
            marks=pytest.mark.full,
            id="one-wg",
        ),
        # A mean of 512 rows an expert: the 128x256 tile stages its output in 64-column
        # chunks through two buffers in turn.
        pytest.param(
            _RAGGED_WIDE,
            4096,
            1024,
            {**_TWO_WGS, "block_n": 256, "epilogue_stage_n": 64, "epilogue_buffers": 2},
            marks=pytest.mark.full,
            id="two-buffer-epilogue",
        ),
    ],
)
def test_grouped_gemm_masks_each_experts_last_tight_tile(sizes, n, k, expected):
    """Tight rows: an expert's ragged last tile is stored under a row mask, not over the next
    expert's rows, on each tile the H200 selector routes these inputs to."""
    skip_off_a_132_sm_h200()
    specs = _specs_of_checked_rows(TIGHT_MOE_GROUPED_GEMM, sizes, None, (), n=n, k=k)
    _assert_spec(_spec_reached(specs), expected)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "tune",
    [
        pytest.param(False, marks=pytest.mark.smoke, id="untuned"),
        pytest.param(True, marks=pytest.mark.full, id="tuned"),
    ],
)
@FAIL_ON_SKIPPED_CANDIDATE
def test_masked_grouped_gemm_tuned(monkeypatch, tune):
    """Untuned, the masked grouped GEMM times no candidate; in tuned mode it times every legal
    tile of the call, publishes one, and still writes every defined row."""
    readings = count_tuning_readings(monkeypatch)
    op = check_every_defined_row_written(
        {"masked": {"max_m": 256}}, [100, 0, 256, 33], None, (), n=1024, k=512, tune=tune
    )
    (kernel,) = op.iter_kernels()
    assert_swept(kernel, readings, tune)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_a_tuned_contiguous_grouped_gemm_keeps_the_per_launch_selector(monkeypatch):
    """A contiguous layout's entry serves every row count, so tuned mode times nothing there
    and each launch keeps the selector's tile."""
    readings = count_tuning_readings(monkeypatch)
    op = check_every_defined_row_written(
        TIGHT_MOE_GROUPED_GEMM, _RAGGED, None, (), n=2048, k=1024, tune=True
    )
    (kernel,) = op.iter_kernels()
    assert readings == []
    assert all(value is None for value in kernel.config.values())


# 384 rows an expert unfused, past the H200 band where the ping-pong tile's slots hold more
# rows, and 128 rows an expert fused, inside its band.
_PINGPONG_UNFUSED = [500, 0, 700, 384, 7, 713]
_PINGPONG_FUSED = [200, 0, 300, 64, 7, 1, 150, 90, 200, 129, 170, 111, 160, 140, 128, 198]


def _check_pingpong_tiles(sizes, activation, n, k, dtype=torch.bfloat16):
    """Run *sizes* rows an expert on H200's ping-pong tiles; returns the spec reached."""
    skip_off_a_132_sm_h200()
    specs = _specs_of_checked_rows(
        TIGHT_MOE_GROUPED_GEMM, sizes, activation, (), n=n, k=k, dtype=dtype
    )
    spec = _spec_reached(specs)
    _assert_spec(spec, {"block_m": 64, "pingpong": True, "a_box_rows": 0})
    # More tiles than two a CTA: each warp-group runs several.
    tile_n = spec.block_n // 2 if activation else spec.block_n
    row_tiles = sum(-(-size // spec.block_m) for size in sizes)
    assert row_tiles * -(-n // tile_n) > 2 * spec.num_sms
    return spec


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, activation, n, dtype",
    [
        pytest.param(
            _PINGPONG_UNFUSED, None, 4096, torch.bfloat16, marks=pytest.mark.smoke, id="none"
        ),
        pytest.param(
            _PINGPONG_FUSED,
            "silu_and_mul",
            2048,
            torch.float16,
            marks=pytest.mark.smoke,
            id="silu-fp16",
        ),
    ],
)
def test_grouped_gemm_runs_tight_pingpong_tiles_in_turn(sizes, activation, n, dtype):
    """Ping-pong: the two math warp-groups take a CTA's 64-row tiles in turn, each skipping the
    other's ring stages and sharing one staging buffer, over more K blocks than the ring holds.
    Each CTA runs several tiles through empty experts and ragged last tiles."""
    spec = _check_pingpong_tiles(sizes, activation, n, 1024, dtype)
    assert -(-1024 // spec.block_k) > spec.num_stages


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, activation, n",
    [
        pytest.param(_PINGPONG_UNFUSED, None, 4096, marks=pytest.mark.smoke, id="none"),
        pytest.param(_PINGPONG_FUSED, "silu_and_mul", 2048, marks=pytest.mark.full, id="silu"),
    ],
)
def test_grouped_gemm_runs_tight_pingpong_tiles_of_one_k_block(sizes, activation, n):
    """Ping-pong over one K block: each warp-group's mainloop is one step, so the two groups'
    epilogues follow each other at once."""
    spec = _check_pingpong_tiles(sizes, activation, n, 64)
    assert -(-64 // spec.block_k) == 1


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "activation, n",
    [
        pytest.param(None, 4096, marks=pytest.mark.smoke, id="none"),
        pytest.param("silu_and_mul", 2048, marks=pytest.mark.full, id="silu"),
    ],
)
def test_grouped_gemm_loads_a_in_boxes_of_the_live_rows(activation, n):
    """Short tight experts on H200: a tile loads A in row boxes and skips those past its
    live rows, the stale rows of skipped boxes reaching no stored row while each CTA runs
    several tiles of different experts."""
    skip_off_a_132_sm_h200()
    # Experts ending inside the first 16-row box, on a box edge, one row past it and past three
    # boxes, so tiles issue one to four boxes; one expert spans two 64-row tiles.
    boxed = [2, 0, 7, 16, 17, 33, 64, 70, 1] * 4
    specs = _specs_of_checked_rows(TIGHT_MOE_GROUPED_GEMM, boxed, activation, (), n=n, k=1024)
    _assert_spec(_spec_reached(specs), {"a_box_rows": 16, "block_m": 64})


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_grouped_gemm_aligned_psum_starts_each_expert_on_the_alignment():
    """Aligned psum rows: each expert starts at the previous end rounded up to the alignment,
    which the tile height follows on every board."""
    specs = _specs_of_checked_rows(
        aligned_layout("physical_psum"), _RAGGED, None, (), n=2048, k=1024
    )
    _assert_spec(
        _spec_reached(specs),
        {"gemm_type": GEMMType.M_GROUPED_ALIGNED_PSUM, "block_m": 128},
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "counts, max_m, expected",
    [
        pytest.param([100, 0, 256, 33], 256, _ONE_WG, marks=pytest.mark.smoke, id="one-wg"),
        pytest.param([100, 200, 300, 400], 512, _TWO_WGS, marks=pytest.mark.full, id="two-wgs"),
    ],
)
def test_grouped_gemm_masked_slabs_on_each_tile_height(counts, max_m, expected):
    """Masked slabs: only the first ``counts[e]`` rows of each slab are written and checked,
    on one math warp-group's 64-row tiles and on two groups' 128-row tiles."""
    skip_off_a_132_sm_h200()
    specs = _specs_of_checked_rows({"masked": {"max_m": max_m}}, counts, None, (), n=1024, k=512)
    _assert_spec(_spec_reached(specs), expected)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, activation, n, expected",
    [
        pytest.param(
            [400, 0, 600, 128, 7, 401],
            "silu_and_mul",
            512,
            _TWO_WGS,
            marks=pytest.mark.smoke,
            id="silu-two-wgs",
        ),
        pytest.param(
            _RAGGED, "gelu_and_mul", 1024, _TWO_WGS, marks=pytest.mark.full, id="gelu-two-wgs"
        ),
        # gelu_and_mul has no H200 ping-pong band, so a 64-row tile keeps one math warp-group.
        pytest.param(
            [40, 0, 60, 64, 7, 21],
            "gelu_and_mul",
            256,
            _ONE_WG,
            marks=pytest.mark.full,
            id="gelu-one-wg",
        ),
    ],
)
def test_grouped_gemm_fuses_the_gated_activation_on_each_tile_height(
    sizes, activation, n, expected
):
    """The fused epilogue half-loads gate and up into one B tile and stores N / 2 columns;
    ragged tight experts take the row-masked store at the halved tile width."""
    skip_off_a_132_sm_h200()
    specs = _specs_of_checked_rows(TIGHT_MOE_GROUPED_GEMM, sizes, activation, (), n=n, k=512)
    _assert_spec(_spec_reached(specs), expected)


_BIAS_SKEWED = [100, 0, 300, 7]
_BIAS_SHORT = [30, 0, 60, 7]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "layout, sizes, activation, n, k, expected",
    [
        # The interleaved B and its bias on the ping-pong 64x256 tile, an output tail of 8
        # columns and a K tail.
        pytest.param(
            TIGHT_MOE_GROUPED_GEMM,
            _BIAS_SKEWED,
            "swigluoai",
            136,
            72,
            {"block_m": 64, "block_n": 256, "pingpong": True},
            marks=pytest.mark.smoke,
            id="swigluoai-pingpong",
        ),
        # Short experts: A in 16-row boxes over tiles that load one to four boxes.
        pytest.param(
            TIGHT_MOE_GROUPED_GEMM,
            _BIAS_SHORT,
            "swigluoai",
            136,
            1024,
            {"a_box_rows": 16, "block_k": 128},
            marks=pytest.mark.full,
            id="swigluoai-a-boxes",
        ),
        # The tallest tile, two math warp-groups, under a 256-row alignment.
        pytest.param(
            {"contiguous": {"packing": "aligned", "metadata_kind": "per_row", "alignment": 256}},
            _BIAS_SKEWED,
            "swigluoai",
            136,
            64,
            {"block_m": 256, "num_math_warpgroups": 2},
            marks=pytest.mark.full,
            id="swigluoai-block-m-256",
        ),
        # A stacked gate/up B over 128-wide K steps with an output tail.
        pytest.param(
            TIGHT_MOE_GROUPED_GEMM,
            _BIAS_SHORT,
            "silu_and_mul",
            72,
            1024,
            {"block_k": 128},
            marks=pytest.mark.full,
            id="silu-tail",
        ),
        # The two-buffer staged epilogue over full and ragged tiles, with an output tail.
        pytest.param(
            TIGHT_MOE_GROUPED_GEMM,
            _RAGGED_WIDE,
            None,
            1040,
            64,
            {"block_m": 128, "epilogue_stage_n": 64, "epilogue_buffers": 2},
            marks=pytest.mark.full,
            id="none-two-buffer-epilogue",
        ),
    ],
)
def test_grouped_gemm_adds_the_bias_at_the_tile_bounds(layout, sizes, activation, n, k, expected):
    """At the tile shapes the H200 selector routes these inputs to, with an output tail, every
    defined row of uneven experts, one of them empty, meets the grouped GEMM's contract with a
    bias."""
    skip_off_a_132_sm_h200()
    specs = _specs_of_checked_rows(layout, sizes, activation, ("bias",), n=n, k=k)
    _assert_spec(_spec_reached(specs), expected)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_a_published_config_pins_the_spec_of_the_next_launch(monkeypatch):
    """Assigning ``config`` on the grouped GEMM kernel compiles the next launch at the spec it
    pins; a later change to the assigned dict publishes nothing."""
    import tileops_nvidia_h200.gemm.persistent.template as template

    compiled = []
    build = template._grouped_gemm_kernel

    def recording(spec):
        compiled.append((spec.block_m, spec.block_n))
        return build(spec)

    monkeypatch.setattr(template, "_grouped_gemm_kernel", recording)
    call = gemm_call(torch.bfloat16, aligned_layout("per_row"), P=128 * 9, K=512, E=6, N=256)
    workload = MoEGroupedGEMMWorkload(call)
    inputs = workload.gen_inputs()
    args, keywords = call.signature.forward_arguments(inputs)
    op = MoEGroupedGEMMFwdOp(**call.arguments())
    op(*args, **keywords)
    (selected,) = compiled
    pinned = (128, 64) if selected != (128, 64) else (128, 128)
    # The tile at a two-stage ring and a whole-tile epilogue, which every such tile fits.
    config = {
        "block_m": pinned[0],
        "block_n": pinned[1],
        "num_stages": 2,
        "epilogue_stage_n": 0,
        "epilogue_buffers": 1,
    }
    (kernel,) = op.iter_kernels()
    kernel.config = config
    config["block_n"] = 256
    out = op(*args, **keywords)
    assert compiled == [selected, pinned]
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


def _grouped_call(**facts) -> MGroupedGEMMCall:
    return MGroupedGEMMCall(
        **{
            "arch": 90,
            "sm_count": 132,
            "kind": "contiguous",
            "packing": "tight",
            "metadata_kind": "physical_psum",
            "ab_dtype": torch.bfloat16,
            "cd_dtype": torch.bfloat16,
            "num_groups": 2,
            "m": 8,
            "n": 16,
            "k": 64,
            **facts,
        }
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("layout", "activation", "facts", "reason"),
    [
        pytest.param("tight", None, {"k": 60}, "steps K by 8", id="k-off-8"),
        pytest.param("tight", None, {"n": 12}, "N a multiple of 8", id="n-off-8"),
        pytest.param(
            "tight",
            "silu_and_mul",
            {"n": 24, "activation": "silu_and_mul"},
            "N a multiple of 16",
            id="fused-n-off-16",
        ),
        pytest.param(
            "aligned8",
            None,
            {"packing": "aligned", "metadata_kind": "per_row", "alignment": 8},
            "tile height",
            id="alignment-off-a-tile",
        ),
    ],
)
def test_grouped_gemm_refuses_what_the_template_cannot_run(layout, activation, facts, reason):
    spec = (
        ContiguousLayoutSpec.aligned_per_row(8)
        if layout == "aligned8"
        else ContiguousLayoutSpec.tight_physical_psum()
    )
    op = MoEGroupedGEMMFwdOp(spec, **({"activation": activation} if activation else {}))
    with pytest.raises(ValueError, match=reason):
        op.key_for("grouped_gemm", _grouped_call(**facts))


@pytest.mark.in_tree_kernels
@requires_run_device
@pytest.mark.parametrize(
    "experts",
    [pytest.param(256, marks=pytest.mark.smoke), pytest.param(1500, marks=pytest.mark.full)],
)
def test_pre_permute_compiles_once_per_schedule(
    experts: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Token counts of several schedules, in an order that grows and shrinks, compile once a
    schedule, one token's among them, and each call's result is its own, with fewer and with
    more experts than a block has threads."""
    compiled = []
    compile_programs = MoEPrePermuteContiguousKernel._compile

    def counted(self, config):
        compiled.append(self)
        return compile_programs(self, config)

    monkeypatch.setattr(MoEPrePermuteContiguousKernel, "_compile", counted)
    op = MoEPrePermuteWithScalesFwdOp(
        ContiguousLayoutSpec.tight_physical_psum(), num_local_experts=experts, target=BUILTIN
    )
    for tokens in (4096, 1, 50, 257, 16400, 33, 600, 32, 512, 2047, 12289, 2048, 5, 4097):
        call = manifest_call(
            "MoEPrePermuteWithScalesFwdOp",
            {"D": "float8_e4m3fn", "S": "float8_e8m0fnu"},
            T=tokens,
            H=64,
            K=2,
            G=2,
            num_local_experts=experts,
            some=["hidden_scales", "topk_weights"],
            layout=TIGHT_MOE_GROUPED_GEMM,
        )
        workload = MoEPrePermuteWithScalesWorkload(call)
        check(workload, op, *workload.gen_inputs())
    assert len(compiled) == 9
