"""Tests for the block-scaled FP8 M-grouped GEMM op."""

import functools
import itertools

import pytest
import torch

from tests.ops.moe_grouped_gemm_helpers import (
    SENTINEL,
    SIZES,
    check_manifest_row,
    contiguous_call,
    contiguous_layout,
    masked_call,
    run_into_guarded_out,
    with_counts,
)
from tests.workload_test_base import check, misaligned, op_preferring
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._ops.moe import ContiguousLayoutSpec, MaskedLayoutSpec, MoEGroupedGEMMFP8FwdOp
from tileops._ops.moe.contracts import layout_call_fields
from tileops.backend import BUILTIN
from tileops.contracts.moe import MGroupedGEMMFP8Call
from tileops.manifest import load_workloads
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.moe import MoEGroupedGEMMFP8Workload
from tileops_nvidia_h200.moe.moe_grouped_gemm_fp8 import MoEGroupedGEMMFP8Kernel, _smem_bytes
from tileops_nvidia_h200.moe.moe_grouped_gemm_fp8_decode import MoEGroupedGEMMFP8DecodeKernel
from tileops_nvidia_h200.moe.moe_grouped_gemm_fp8_mma import MoEGroupedGEMMFP8MMAKernel

_OP = "MoEGroupedGEMMFP8FwdOp"
_KEY = "grouped_gemm_fp8"


def _workload(max_m: int, **dims) -> MoEGroupedGEMMFP8Workload:
    return MoEGroupedGEMMFP8Workload(masked_call(_OP, max_m, **dims))


_ROWS = {row["label"]: row for row in load_workloads(_OP)}


@pytest.mark.parametrize(
    "label,arch",
    [
        pytest.param(label, arch, marks=[tier, getattr(pytest.mark, f"sm{arch}"), *extra])
        for label, tier, extra, archs in [
            # Aligned per-row rows: the SM90 kernel and the SM89 MMA kernel serve them in-tree.
            # SM89's MMA kernel runs one tile on every row: one masked and one aligned row.
            ("qwen3-30b-ep8-skew-down", pytest.mark.smoke, [pytest.mark.in_tree_kernels], (89, 90)),
            ("ds-v3-e8-up-masked", pytest.mark.smoke, [], (89, 90)),
            ("qwen3-235b-dec-b64-down", pytest.mark.full, [], (90,)),
            ("kimi-k2-dec-b256-up", pytest.mark.full, [], (90,)),
            ("kimi-k2-dec-b64-down", pytest.mark.full, [], (90,)),
            ("ds-v3-ep8-prefill-down", pytest.mark.full, [pytest.mark.in_tree_kernels], (90,)),
            # Tight runs of few rows: the SM90 decode kernel.
            (
                "glm5-b1-dec-e288-up",
                pytest.mark.full,
                [pytest.mark.in_tree_kernels, pytest.mark.large_memory],
                (90,),
            ),
            (
                "glm5-b1-dec-e288-down",
                pytest.mark.full,
                [pytest.mark.in_tree_kernels, pytest.mark.large_memory],
                (90,),
            ),
        ]
        for arch in archs
    ],
)
def test_fp8_grouped_gemm_runs_the_manifest_rows(label: str, arch: int) -> None:
    check_manifest_row(MoEGroupedGEMMFP8FwdOp, MoEGroupedGEMMFP8Workload, _ROWS[label])


@pytest.mark.parametrize(
    ("max_m", "dims", "counts", "arch"),
    [
        pytest.param(
            max_m,
            dims,
            counts,
            arch,
            marks=[tier, getattr(pytest.mark, f"sm{arch}")],
            id=f"max_m-{name}-{arch}",
        )
        for name, max_m, dims, counts, tier, archs in [
            ("64-n128-k128", 64, {"N": 128, "K": 128}, [64, 0, 1, 99], pytest.mark.smoke, (89, 90)),
            ("65", 65, {"K": 256}, [65, 0, 64, 1], pytest.mark.full, (89, 90)),
            ("0", 0, {"N": 128, "K": 128}, [0, 0], pytest.mark.full, (89, 90)),
            # SM89's one-tile MMA kernel meets no other boundary in these.
            ("128", 128, {}, [128, -1000, 1, 0], pytest.mark.full, (90,)),
            ("129", 129, {}, [0, 1, 64, 65, 129, 200], pytest.mark.full, (90,)),
            ("1152-e1", 1152, {"K": 128}, [1100], pytest.mark.full, (90,)),
        ]
        for arch in archs
    ],
)
def test_fp8_grouped_gemm_valid_rows_at_tile_and_slab_boundaries(
    max_m: int, dims: dict, counts: list, arch: int
) -> None:
    dims = {"N": 256, "K": 512, **dims}
    workload = _workload(max_m, E=len(counts), **dims)
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=max_m))
    run_into_guarded_out(op, workload, *with_counts(workload, counts))


def _forced_op(layout, config: dict, kernel=MoEGroupedGEMMFP8Kernel) -> MoEGroupedGEMMFP8FwdOp:
    """Use the in-tree *kernel* with an explicit launch configuration."""

    class Forced(kernel):
        preferred_over = frozenset(MoEGroupedGEMMFP8FwdOp.kernel_types)

        @property
        def default_config(self) -> dict:
            return dict(config)

    return op_preferring(MoEGroupedGEMMFP8FwdOp, f"{_KEY}_forced", Forced, layout)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("block_n", "num_stages", "n", "stage_scales"),
    [
        pytest.param(160, 4, 512, 0, marks=pytest.mark.smoke, id="bn160-static-ring"),
        pytest.param(192, 3, 512, 0, marks=pytest.mark.full, id="bn192-index-ring"),
        pytest.param(160, 4, 512, 1, marks=pytest.mark.full, id="bn160-static-ring-staged-scales"),
        pytest.param(192, 3, 512, 1, marks=pytest.mark.full, id="bn192-index-ring-staged-scales"),
        pytest.param(192, 4, 256, 0, marks=pytest.mark.full, id="bn192-two-tiles-n256"),
    ],
)
def test_fp8_grouped_gemm_wide_tiles_clip_at_n(
    block_n: int, num_stages: int, n: int, stage_scales: int
) -> None:
    """N/M tails and empty experts preserve guarded output across persistent waves."""
    counts = [192, 0, 70]
    workload = _workload(192, E=len(counts), N=n, K=512)
    config = {
        "block_m": 128,
        "block_n": block_n,
        "num_stages": num_stages,
        "num_sms": 3,
        "stage_scales": stage_scales,
    }
    op = _forced_op(MaskedLayoutSpec(max_m=192), config)
    out = run_into_guarded_out(op, workload, *with_counts(workload, counts))
    assert bool((out[1] == SENTINEL).all()) and bool((out[2, 128:] == SENTINEL).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_staged_scales_on_one_warp_group() -> None:
    """Staged scales remain correct across ring reuse and partial tiles."""
    counts = [128, 0, 70]
    workload = _workload(128, E=len(counts), N=256, K=1792)
    config = {"block_m": 64, "block_n": 128, "num_stages": 7, "num_sms": 3, "stage_scales": 1}
    op = _forced_op(MaskedLayoutSpec(max_m=128), config)
    out = run_into_guarded_out(op, workload, *with_counts(workload, counts))
    assert bool((out[1] == SENTINEL).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("max_m", "n", "counts"),
    [
        # An odd count of one-tile tasks in two waves, so one CTA takes one task and the others
        # two; a negative count and one past max_m.
        pytest.param(
            64,
            128,
            lambda sms: [1] * (sms + 4 + sms % 2) + [-5, 200],
            marks=pytest.mark.smoke,
            id="odd-running",
        ),
        # Slabs of 65 rows in one 128-row tile, ragged at max_m, by two column tiles, nearly
        # all running: a count short of the tasks would leave the grid too small for them.
        pytest.param(
            65,
            256,
            lambda sms: [65, 1] * (sms // 2 + 1) + [0, -1],
            marks=pytest.mark.full,
            id="ragged-two-columns",
        ),
        # No running slab: every CTA idles.
        pytest.param(64, 128, lambda sms: [0] * sms, marks=pytest.mark.full, id="none-running"),
    ],
)
def test_fp8_grouped_gemm_balances_a_full_grid_over_the_running_ctas(max_m, n, counts) -> None:
    """Slabs whose tiles no smaller grid runs in exact waves as few as every SM's launch every
    SM; the counts' tasks, fewer than the slabs' tiles, give the right output, and empty slabs
    keep their rows."""
    sms = torch.cuda.get_device_properties(run_device()).multi_processor_count
    counts = counts(sms)
    # Pad with empty slabs up to the fewest whose tiles no smaller grid runs in exact waves.
    while len(counts) * (n // 128) % -(-len(counts) * (n // 128) // sms) == 0:
        counts.append(0)
    slabs = len(counts)
    workload = _workload(max_m, E=slabs, N=n, K=512)
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=max_m))
    out = run_into_guarded_out(op, workload, *with_counts(workload, counts))
    (kernel,) = op.iter_kernels()
    assert kernel.config["num_sms"] == sms
    assert all(bool((out[g] == SENTINEL).all()) for g, count in enumerate(counts) if count <= 0)


def _contiguous_workload(layout: dict, sizes: list, **dims) -> MoEGroupedGEMMFP8Workload:
    return MoEGroupedGEMMFP8Workload(
        contiguous_call(_OP, layout, sizes, **{"N": 256, "K": 512, **dims})
    )


def _scaled_inputs(workload: MoEGroupedGEMMFP8Workload) -> tuple:
    """Different K and N scale blocks expose swapped or missing scale indices."""
    a, sa, b, sb, ids = workload.gen_inputs()
    sa.copy_(torch.arange(sa.numel(), device=sa.device).reshape(sa.shape).remainder(7) / 8 + 0.5)
    sb.copy_(torch.arange(sb.numel(), device=sb.device).reshape(sb.shape).remainder(11) / 8 + 0.5)
    return a, sa, b, sb, ids


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("layout", "sizes", "config", "dims"),
    [
        pytest.param(
            contiguous_layout("tight", "physical_psum"),
            SIZES,
            None,
            {},
            marks=pytest.mark.smoke,
            id="tight-psum",
        ),
        pytest.param(
            contiguous_layout("tight", "per_row"),
            SIZES,
            {"block_m": 64, "block_n": 160, "num_stages": 4, "num_sms": 5, "stage_scales": 1},
            {},
            marks=pytest.mark.full,
            id="tight-per-row-bm64-bn160-staged",
        ),
        pytest.param(
            contiguous_layout("aligned", "physical_psum", 128),
            SIZES,
            None,
            {},
            marks=pytest.mark.full,
            id="aligned-psum-128",
        ),
        # A-scale boxes rotating through more than one buffer within a task, and CTAs running
        # several tasks, each starting with the box after the previous task's last.
        pytest.param(
            contiguous_layout("aligned", "per_row", 128),
            SIZES,
            None,
            {"N": 4096, "K": 2560},
            marks=pytest.mark.full,
            id="aligned-per-row-128-k2560",
        ),
        pytest.param(
            contiguous_layout("aligned", "physical_psum", 64),
            SIZES,
            {"block_m": 64, "block_n": 128, "num_stages": 4, "num_sms": 7, "stage_scales": 0},
            {},
            marks=pytest.mark.full,
            id="aligned-psum-64-bm64",
        ),
        pytest.param(
            contiguous_layout("tight", "per_row"),
            [2200, 3],
            {"block_m": 128, "block_n": 192, "num_stages": 4, "num_sms": 9, "stage_scales": 0},
            {},
            marks=pytest.mark.full,
            id="tight-per-row-18-tiles",
        ),
    ],
)
def test_fp8_grouped_gemm_contiguous_rows_of_every_expert(
    layout: dict, sizes: list, config: "dict | None", dims: dict
) -> None:
    workload = _contiguous_workload(layout, sizes, **dims)
    spec = workload.call.arguments()["layout"]
    op = MoEGroupedGEMMFP8FwdOp(spec) if config is None else _forced_op(spec, config)
    run_into_guarded_out(op, workload, *workload.gen_inputs())


@pytest.mark.sm89
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "alignment,block_m,tune",
    [
        pytest.param(32, 32, False, marks=pytest.mark.smoke, id="align32-bm32"),
        pytest.param(64, 64, False, marks=pytest.mark.full, id="align64-bm64"),
        pytest.param(128, 32, False, marks=pytest.mark.full, id="align128-bm32"),
        pytest.param(32, 32, True, marks=pytest.mark.full, id="align32-tuned"),
    ],
)
def test_fp8_grouped_gemm_mma_aligned_configs(alignment: int, block_m: int, tune: bool) -> None:
    """Default, explicit and tuned tile heights respect the segment alignment."""
    workload = _contiguous_workload(
        contiguous_layout("aligned", "per_row", alignment), SIZES, N=256, K=256
    )
    op = MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    if tune:
        op.request_tune()
    inputs = _scaled_inputs(workload)
    run_into_guarded_out(op, workload, *inputs)
    kernel = next(op.iter_kernels())
    assert type(kernel) is MoEGroupedGEMMFP8MMAKernel
    assert all(alignment % cfg["block_m"] == 0 for cfg in kernel.autotune_configs)
    if tune:
        assert kernel.config["block_m"] == block_m
    else:
        kernel.init_config({"block_m": block_m, "block_n": 128})
        run_into_guarded_out(op, workload, *inputs)


@pytest.mark.sm89
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_mma_dynamic_rows() -> None:
    """One compiled kernel serves changed row counts, including an empty call."""
    op = None
    identity = None
    for sizes in ([5, 0, 77], [257, 1, 64], [0, 0, 0], [1, 0, 33]):
        workload = _contiguous_workload(
            contiguous_layout("aligned", "per_row", 128), sizes, N=256, K=256
        )
        if op is None:
            op = MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
        run_into_guarded_out(op, workload, *_scaled_inputs(workload))
        kernel = next(op.iter_kernels())
        if identity is None:
            identity = kernel
        assert kernel is identity


@pytest.mark.sm89
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_mma_rejects_unaligned_tiles() -> None:
    """An explicit tile cannot straddle two aligned expert segments."""
    workload = _contiguous_workload(
        contiguous_layout("aligned", "per_row", 32), SIZES, N=256, K=256
    )
    op = MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    run_into_guarded_out(op, workload, *_scaled_inputs(workload))
    with pytest.raises(ValueError, match="must divide"):
        next(op.iter_kernels()).init_config({"block_m": 64, "block_n": 64})


@pytest.mark.sm89
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "block_m,block_n",
    [
        pytest.param(32, 64, marks=pytest.mark.smoke),
        pytest.param(64, 128, marks=pytest.mark.full),
    ],
)
def test_fp8_grouped_gemm_mma_explicit_configs(block_m: int, block_n: int) -> None:
    workload = _workload(65, E=3, N=256, K=256)
    config = {"block_m": block_m, "block_n": block_n}
    op = _forced_op(MaskedLayoutSpec(max_m=65), config, MoEGroupedGEMMFP8MMAKernel)
    run_into_guarded_out(op, workload, *with_counts(workload, [0, 33, 65]))
    entries = op._entries_built(_KEY).values()
    assert entries
    for entry in entries:
        assert isinstance(entry, MoEGroupedGEMMFP8MMAKernel)
        assert entry.config == config


@pytest.mark.sm89
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    "change",
    [
        {"threads": 128},
        {"block_m": 16},
        {"block_n": 32},
        {"block_n": 64.0},
    ],
)
def test_fp8_grouped_gemm_mma_rejects_invalid_config(change: dict) -> None:
    workload = _workload(65, E=3, N=256, K=256)
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=65))
    op(*with_counts(workload, [0, 33, 65]))
    entries = op._entries_built(_KEY).values()
    assert entries
    for entry in entries:
        assert isinstance(entry, MoEGroupedGEMMFP8MMAKernel)
        with pytest.raises(ValueError, match="FP8 MMA"):
            entry.init_config(change)


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_skips_aligned_padding_past_every_run(arch: int) -> None:
    """Rows past every run carry the id ``E``: their tiles are skipped and stay unwritten."""
    workload = _contiguous_workload(contiguous_layout("aligned", "per_row", 128), [128, 3])
    a, a_scale, b, b_scale, ids = _scaled_inputs(workload)
    pad = 128

    def padded(t: torch.Tensor, fill) -> torch.Tensor:
        return torch.cat([t, torch.full((pad, *t.shape[1:]), fill, dtype=t.dtype, device=t.device)])

    inputs = (
        padded(a.view(torch.uint8), 0).view(a.dtype),
        padded(a_scale, 1.0),
        b,
        b_scale,
        padded(ids, b.shape[0]),
    )
    out = run_into_guarded_out(
        MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"]), workload, *inputs
    )
    assert bool((out[-pad:] == SENTINEL).all())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_tiles_divide_the_alignment() -> None:
    """A tile taller than an aligned layout's alignment is refused before tracing."""
    workload = _contiguous_workload(contiguous_layout("aligned", "physical_psum", 64), [64, 3])
    config = {"block_m": 128, "block_n": 128, "num_stages": 4, "num_sms": 2, "stage_scales": 0}
    op = _forced_op(workload.call.arguments()["layout"], config)
    with pytest.raises(ValueError, match="block_m must divide"):
        op(*workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param({"block_m": 96}, "block_m must be one of", id="block_m"),
        pytest.param({"block_n": 96}, "block_n must be one of", id="block_n"),
        pytest.param({"num_stages": 2}, "num_stages must lie in", id="stages"),
        pytest.param({"block_m": 128, "block_n": 192, "num_stages": 8}, "shared memory", id="smem"),
        pytest.param({"num_sms": 0}, "num_sms must lie in", id="no-sms"),
        pytest.param({"num_sms": 1 << 16}, "num_sms must lie in", id="past-the-device"),
        pytest.param({"stage_scales": 2}, "stage_scales must be 0 or 1", id="stage-scales"),
        pytest.param({"threads": 256}, "needs exactly the keys", id="unknown-key"),
    ],
)
def test_fp8_grouped_gemm_refuses_a_config_it_cannot_build(change: dict, reason: str) -> None:
    workload = _workload(64, E=2, N=128, K=128)
    config = {
        "block_m": 64,
        "block_n": 128,
        "num_stages": 4,
        "num_sms": 2,
        "stage_scales": 0,
        **change,
    }
    op = _forced_op(MaskedLayoutSpec(max_m=64), config)
    with pytest.raises(ValueError, match=reason):
        op(*workload.gen_inputs())


@pytest.mark.smoke
def test_fp8_grouped_gemm_config_refusal_covers_the_builder_domain() -> None:
    """Config acceptance matches shared-memory limits, including H200 calibrations."""
    kernel = MoEGroupedGEMMFP8Kernel
    sm_count, smem_limit = 132, BLOCK_SHARED_BYTES_OPT_IN[90] - 1024
    verdicts = []
    # K steps that take A-scale boxes and K steps that do not.
    for block_m, block_n, stages, staged, scale_k in itertools.product(
        kernel._BLOCK_M, kernel._BLOCK_N, kernel._NUM_STAGES, (0, 1), (16, 6)
    ):
        config = {
            "block_m": block_m,
            "block_n": block_n,
            "num_stages": stages,
            "num_sms": sm_count,
            "stage_scales": staged,
        }
        accepted = (
            kernel.config_refusal(config, sm_count=sm_count, smem_limit=smem_limit, scale_k=scale_k)
            is None
        )
        smem = _smem_bytes(block_m, block_n, stages, staged, scale_k)
        assert accepted == (smem <= smem_limit), config
        verdicts.append(accepted)
    assert any(verdicts) and not all(verdicts)
    calibrations = [*kernel._CONFIGS["h200"].items(), *kernel._FEW_ROWS_CONFIGS["h200"].items()]
    for (_, _, k, *_), values in calibrations:
        config = dict(zip(kernel._CALIBRATED_KEYS, values, strict=True))
        refusal = kernel.config_refusal(
            {**config, "num_sms": sm_count},
            sm_count=sm_count,
            smem_limit=smem_limit,
            scale_k=k // 128,
        )
        assert refusal is None


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_grouped_gemm_tune_picks_a_correct_config(arch: int) -> None:
    """The tuned kernel handles different expert counts correctly."""
    workload = _workload(128, E=4, N=256, K=512)
    inputs = with_counts(workload, [128, 0, 33, 100])
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=128))
    op.request_tune()
    check(workload, op, *inputs)
    check(workload, op, *with_counts(workload, [7, 128, 0, 64]))


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_grouped_gemm_rejects_another_fp8_format(arch: int) -> None:
    """Reject e5m2 operands before launch."""
    workload = _workload(64, E=2, N=128, K=128)
    a, *rest = workload.gen_inputs()
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=64))
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        op(a.to(torch.float8_e5m2), *rest)


def _fp8_call(**facts) -> MGroupedGEMMFP8Call:
    return MGroupedGEMMFP8Call(
        **{
            "arch": 90,
            "sm_count": 132,
            "kind": "masked",
            "max_m": 64,
            "ab_dtype": torch.float8_e4m3fn,
            "num_groups": 2,
            "n": 256,
            "k": 256,
            "a_scale_shape": (2, 64, 2),
            "b_scale_shape": (2, 2, 2),
            **facts,
        }
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        pytest.param(
            {
                "kind": "contiguous",
                "packing": "aligned",
                "metadata_kind": "per_row",
                "alignment": 32,
                "max_m": None,
                "m": 64,
                "a_scale_shape": (64, 2),
            },
            "aligned runs",
            id="aligned-32",
        ),
        pytest.param({"ab_dtype": torch.bfloat16}, "float8_e4m3fn operands", id="bf16"),
        pytest.param({"k": 192, "a_scale_shape": (2, 64, 1)}, "multiples of 128", id="k-off-128"),
        pytest.param({"n": 192, "b_scale_shape": (2, 1, 2)}, "multiples of 128", id="n-off-128"),
        pytest.param({"a_scale_shape": (2, 2)}, "reads a_scale", id="per-tensor-a-scale"),
        pytest.param({"b_scale_shape": (2, 256, 2)}, "reads a_scale", id="per-row-b-scale"),
    ],
)
def test_fp8_grouped_gemm_kernel_refuses_what_it_cannot_run(facts: dict, reason: str) -> None:
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=64))
    with pytest.raises(ValueError, match=reason):
        op.key_for(_KEY, _fp8_call(**facts))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_grid_runs_slab_tiles_in_exact_waves() -> None:
    """S - 4 one-tile slabs of 64 rows, two column tiles each, give 2 (S - 4) tasks: two exact
    waves of S - 4 CTAs, which the masked call launches instead of every SM."""
    sms = torch.cuda.get_device_properties(run_device()).multi_processor_count
    e = sms - 4
    layout = MaskedLayoutSpec(max_m=64)
    call = MGroupedGEMMFP8Call(
        device=torch.device(run_device()),
        **layout_call_fields(layout),
        ab_dtype=torch.float8_e4m3fn,
        num_groups=e,
        m=e * 64,
        n=256,
        k=256,
        a_scale_shape=(e, 64, 2),
        b_scale_shape=(e, 2, 2),
    )
    kernel = MoEGroupedGEMMFP8FwdOp(layout).kernel_for(_KEY, lambda: call)
    assert kernel.config["num_sms"] == sms - 4


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_few_rows_an_expert_build_their_own_entry() -> None:
    """Tight runs of at most 64 rows an expert on average and of more build one entry each,
    every row count on one side sharing it; on H200 each takes its own calibration."""
    layout = ContiguousLayoutSpec.tight_physical_psum()
    op = MoEGroupedGEMMFP8FwdOp(layout)
    e, n, k = 288, 4096, 2048

    def call(m: int) -> MGroupedGEMMFP8Call:
        return MGroupedGEMMFP8Call(
            device=torch.device(run_device()),
            **layout_call_fields(layout),
            ab_dtype=torch.float8_e4m3fn,
            num_groups=e,
            m=m,
            n=n,
            k=k,
            a_scale_shape=(m, k // 128),
            b_scale_shape=(e, n // 128, k // 128),
        )

    few, many = (op.kernel_for(_KEY, lambda m=m: call(m)) for m in (64 * e, 64 * e + 1))
    assert few is not many
    assert op.kernel_for(_KEY, lambda: call(4096)) is few
    assert op.kernel_for(_KEY, lambda: call(32768)) is many
    if few.build_target.calibration == "h200":
        tiles = [(kernel.config["block_m"], kernel.config["block_n"]) for kernel in (few, many)]
        assert tiles == [
            type(few)._FEW_ROWS_CONFIGS["h200"][e, n, k][:2],
            type(many)._CONFIGS["h200"][e, n, k, None][:2],
        ]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_calibration_yields_to_the_alignment() -> None:
    """An incompatible calibration falls back to an alignment-compatible tile."""
    workload = _contiguous_workload(
        contiguous_layout("aligned", "physical_psum", 64), [64, 3] * 8, N=1536, K=2048
    )
    op = MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"])
    run_into_guarded_out(op, workload, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert kernel.config["block_m"] == 64


@pytest.mark.smoke
def test_fp8_grouped_gemm_mma_kernel_rejects_tight_layouts() -> None:
    """The MMA implementation does not serve tight expert runs."""
    call = _fp8_call(
        arch=89,
        kind="contiguous",
        packing="tight",
        metadata_kind="physical_psum",
        max_m=None,
        m=64,
        a_scale_shape=(64, 2),
    )
    assert "masked slabs or aligned per-row" in MoEGroupedGEMMFP8MMAKernel.refusal(call)


# The op's inputs, in the order it takes them.
_FP8_INPUTS = ("a", "a_scale", "b", "b_scale", "layout_metadata")


def _fp8_in_workspace(name, overlap):
    max_m, experts, n, k = 64, 2, 128, 128
    workload = _workload(max_m, E=experts, N=n, K=k)
    inputs = dict(zip(_FP8_INPUTS, with_counts(workload, [max_m] * experts), strict=True))
    source = inputs[name]
    out_like = torch.empty(experts, max_m, n, dtype=torch.bfloat16)
    workspace = torch.zeros(
        out_like.nbytes + source.nbytes, dtype=torch.uint8, device=source.device
    )
    start = out_like.nbytes - (source.element_size() if overlap else 0)
    inputs[name] = torch.from_dlpack(
        workspace[start : start + source.nbytes].view(source.dtype).view(source.shape).copy_(source)
    )
    out = torch.from_dlpack(workspace[: out_like.nbytes].view(out_like.dtype).view(out_like.shape))
    return MoEGroupedGEMMFP8FwdOp(**workload.call.arguments()), inputs, out, workload, workspace


@pytest.mark.sm90
@pytest.mark.smoke
def test_fp8_refuses_out_overlapping_any_input():
    """The manifest lets ``out`` overlap no input: an output sharing an element with any input
    is refused without writing."""
    for name in _FP8_INPUTS:
        op, inputs, out, _, workspace = _fp8_in_workspace(name, True)
        before = workspace.clone()
        with pytest.raises(ValueError, match=f"out must not overlap {name}"):
            op(**inputs, out=out)
        assert torch.equal(workspace, before)


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_accepts_adjacent_dlpack_output(arch: int):
    """An output ending where an input starts is written by each architecture's kernel without
    modifying that input."""
    op, inputs, out, workload, workspace = _fp8_in_workspace("a", False)
    before = workspace.clone()
    assert op(**inputs, out=out) is out
    assert torch.equal(workspace[out.nbytes :], before[out.nbytes :])
    # check() restores the inputs after the call, so the input bytes are asserted above.
    check(workload, op, *inputs.values(), runs=functools.partial(op, out=out))


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.smoke
def test_fp8_grouped_gemm_accepts_offset_storage(arch: int):
    """Offset views preserve input storage, output guards and idle expert rows."""
    workload = _workload(65, E=3, N=256, K=256)
    inputs = list(with_counts(workload, [0, 33, 65]))
    for index in (0, 2):
        inputs[index] = misaligned(inputs[index])
        assert inputs[index].data_ptr() % 16
    before = [x.clone() for x in inputs]
    storage = torch.full(
        (3 * 65 * 256 + 2,), SENTINEL, dtype=torch.bfloat16, device=inputs[0].device
    )
    out = storage[1:-1].view(3, 65, 256)
    assert out.data_ptr() % 16
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=65))
    assert op(*inputs, out=out) is out
    assert bool((out[0] == SENTINEL).all())
    assert storage[0].item() == SENTINEL and storage[-1].item() == SENTINEL
    for old, new in zip(before, inputs, strict=True):
        assert torch.equal(old.view(torch.uint8), new.view(torch.uint8))
    # check() restores the inputs after the call, so their bytes are asserted above.
    check(workload, op, *inputs, runs=functools.partial(op, out=out))


_TIGHT_PSUM = contiguous_layout("tight", "physical_psum")
# GLM-5.3-Flash's batch-1 decode: one row in each of eight experts spread over 288.
_GLM5_DECODE = [int(e in (3, 40, 77, 114, 151, 188, 225, 287)) for e in range(288)]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("sizes", "n", "k", "config"),
    [
        pytest.param(_GLM5_DECODE, 256, 1024, None, marks=pytest.mark.smoke, id="glm5-decode"),
        pytest.param([9, 0, 1, 3, 2, 1], 384, 512, None, marks=pytest.mark.full, id="runs"),
        pytest.param([8] * 8, 256, 1024, None, marks=pytest.mark.full, id="64-rows"),
        pytest.param(
            [9, 0, 1, 3, 2, 1],
            256,
            512,
            {"block_n": 128, "num_stages": 3},
            marks=pytest.mark.full,
            id="runs-bn128-3-stages",
        ),
    ],
)
def test_fp8_grouped_gemm_decode_matches_the_general_kernel_bitwise(
    sizes: list, n: int, k: int, config: "dict | None"
) -> None:
    """Few rows in all take the decode kernel, whose output equals the general kernel's bit for
    bit: each K step contracted on an fp8 WGMMA and promoted by the same fused multiply-add of
    the two scales' product. The general kernel serves the same call with 65 rows that no expert
    owns appended, which take it past the decode kernel's 64 rows. The rows: GLM-5.3-Flash's
    decode, one in each of eight experts spread over 288; runs of one to nine, the nine in two
    groups; and eight runs of eight, 64 rows in all."""
    workload = _contiguous_workload(_TIGHT_PSUM, sizes, N=n, K=k)
    a, a_scale, b, b_scale, ends = _scaled_inputs(workload)
    spec = workload.call.arguments()["layout"]
    if config is None:
        op = MoEGroupedGEMMFP8FwdOp(spec, target=BUILTIN)
    else:
        op = _forced_op(spec, config, MoEGroupedGEMMFP8DecodeKernel)
    out = run_into_guarded_out(op, workload, a, a_scale, b, b_scale, ends)
    assert all(isinstance(kernel, MoEGroupedGEMMFP8DecodeKernel) for kernel in op.iter_kernels())
    unowned = MoEGroupedGEMMFP8DecodeKernel._MAX_ROWS + 1
    general = MoEGroupedGEMMFP8FwdOp(spec, target=BUILTIN)
    wide = general(
        torch.cat([a.view(torch.uint8), a[:1].view(torch.uint8).repeat(unowned, 1)]).view(a.dtype),
        torch.cat([a_scale, a_scale[:1].repeat(unowned, 1)]),
        b,
        b_scale,
        ends,
    )
    assert {type(kernel) for kernel in general.iter_kernels()} == {MoEGroupedGEMMFP8Kernel}
    assert torch.equal(out.view(torch.int16), wide[: a.shape[0]].view(torch.int16))


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_decode_stores_each_run_and_no_other_row() -> None:
    """Few tight runs: one of nine rows, which one CTA takes as a group of eight and another as
    a group of one; one of three; single rows; empty experts; and two rows past the last run
    that no expert owns. Each run's rows match the reference; the unowned rows keep what the
    output held."""
    sizes = [9, 0, 1, 3] + [0] * 251 + [1]
    workload = _contiguous_workload(_TIGHT_PSUM, sizes, N=256, K=1024)
    a, a_scale, b, b_scale, ends = workload.gen_inputs()
    extra = 2
    a = torch.cat([a.view(torch.uint8), a[:extra].view(torch.uint8)]).view(a.dtype)
    a_scale = torch.cat([a_scale, a_scale[:extra]])
    op = MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    out = torch.full((a.shape[0], b.shape[1]), SENTINEL, dtype=torch.bfloat16, device=a.device)
    # The reference leaves the rows past the last run out of the comparison.
    check(workload, op, a, a_scale, b, b_scale, ends, runs=functools.partial(op, out=out))
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMFP8DecodeKernel)
    assert bool((out[-extra:] == SENTINEL).all()), "a row no expert owns was stored"


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_fp8_grouped_gemm_decode_tune_picks_a_correct_config() -> None:
    """Tuning the decode kernel picks a config that serves calls of other row counts."""
    workload = _contiguous_workload(_TIGHT_PSUM, [1, 0, 3, 1, 0, 2], N=256, K=1024)
    op = MoEGroupedGEMMFP8FwdOp(workload.call.arguments()["layout"], target=BUILTIN)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())
    assert isinstance(next(op.iter_kernels()), MoEGroupedGEMMFP8DecodeKernel)
    other = _contiguous_workload(_TIGHT_PSUM, [5, 1, 0, 0, 9, 0], N=256, K=1024)
    check(other, op, *other.gen_inputs())


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        pytest.param({"m": 65, "a_scale_shape": (65, 2)}, "at most 64 rows", id="65-rows"),
        pytest.param({"packing": "aligned", "alignment": 64}, "tight contiguous", id="aligned"),
        pytest.param({"metadata_kind": "per_row"}, "physical_psum", id="per-row"),
        pytest.param({"kind": "masked", "max_m": 64}, "tight contiguous", id="masked"),
    ],
)
def test_fp8_grouped_gemm_decode_refuses_what_it_does_not_serve(facts: dict, reason: str) -> None:
    """The decode kernel serves tight physical_psum rows, 64 at most; the general kernel takes
    every other call."""
    call = _fp8_call(
        **{
            "kind": "contiguous",
            "packing": "tight",
            "metadata_kind": "physical_psum",
            "alignment": 1,
            "max_m": None,
            "m": 8,
            "a_scale_shape": (8, 2),
            **facts,
        }
    )
    assert reason in MoEGroupedGEMMFP8DecodeKernel.refusal(call)
