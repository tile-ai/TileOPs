"""The H200 kernels behind bmm calls: selection, tuning and internals."""

import pytest
import torch
from gemm_template_helpers import (
    assert_swept,
    count_tuning_readings,
    record_specs,
    skip_off_a_132_sm_h200,
)

from tests.tuning_stubs import FAIL_ON_SKIPPED_CANDIDATE
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.contracts.gemm import BMMCall, BMMW8A16Call
from tileops.gemm import BMMFP8FwdOp, BMMFwdOp, BMMW8A16FwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.gemm import (
    BMMBatchStridedWorkload,
    BMMWorkload,
)
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.gemm.bmm import BMMKernel, BMMPingPongKernel
from tileops_nvidia_h200.gemm.w8a16 import _ring_config, _tile_config

# Covering the [B,K,N] path is the point of these tests, so the perf hint
# BMMFP8FwdOp emits for it is expected output, not a signal.
pytestmark = pytest.mark.filterwarnings("ignore:BMMFP8FwdOp")


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_bmm_k_not_multiple_of_16_raises() -> None:
    """The default kernels refuse a K that is not a multiple of 16, which torch.bmm admits."""
    op = BMMFwdOp()
    a = torch.randn(4, 16, 24, device=run_device(), dtype=torch.float16)
    b = torch.randn(4, 24, 16, device=run_device(), dtype=torch.float16)
    with pytest.raises(ValueError, match="requires k a multiple of 16"):
        op(a, b)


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
def test_bmm_wave_filling_shapes_match_the_reference_tuned(monkeypatch, tune: bool) -> None:
    """Untuned, the persistent BMM times no candidate; in tuned mode it times every legal tile
    of the call and publishes one, whose product still meets the reference."""
    skip_off_a_132_sm_h200()
    readings = count_tuning_readings(monkeypatch)
    workload = BMMWorkload(16, 512, 512, 1280, torch.bfloat16)
    op = BMMFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert_swept(kernel, readings, tune)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "batch, m, n, k, key",
    [
        pytest.param(8, 1024, 1024, 1024, "bmm_pingpong", id="two-waves"),
        pytest.param(8, 1024, 1024, 384, "bmm_pingpong", id="k-lower-endpoint"),
        pytest.param(8, 1024, 1024, 376, "bmm_persistent", id="k-lower-neighbor"),
        pytest.param(8, 1024, 1024, 1032, "bmm_persistent", id="k-upper-neighbor"),
        pytest.param(9, 1024, 1024, 1024, "bmm_persistent", id="waves-upper-neighbor"),
        # 132 tiles of 128x128 give no CTA a second; 133 give one CTA two.
        pytest.param(132, 128, 128, 512, "bmm_persistent", id="one-tile-a-cta"),
        pytest.param(133, 128, 128, 512, "bmm_pingpong", id="one-cta-two-tiles"),
        pytest.param(4, 1024, 1088, 1024, "bmm_persistent", id="n-partial-tile"),
    ],
)
def test_bmm_pingpong_calibrated_band(batch: int, m: int, n: int, k: int, key: str) -> None:
    """The H200 calibration selects ping-pong in its band and the persistent tile outside it."""
    device = torch.device("cuda", 0)  # lint: device-literal allow: facts are stated
    call = BMMCall(
        batch=batch,
        m=m,
        n=n,
        k=k,
        dtype=torch.bfloat16,
        arch=90,
        sm_count=132,
        calibration="h200",
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=device,
    )
    assert BMMFwdOp().key_for("bmm", call) == key


@pytest.mark.smoke
@pytest.mark.parametrize(
    "m, k, key",
    [
        pytest.param(16, 256, "bmm", id="sixteen-rows"),
        pytest.param(17, 256, "bmm_persistent", id="seventeen-rows"),
        # BMMKernel refuses a K that is not a multiple of 16, so the persistent tile keeps it.
        pytest.param(1, 264, "bmm_persistent", id="one-row-k-of-8"),
    ],
)
def test_bmm_leaves_at_most_16_rows_to_the_general_kernel(m: int, k: int, key: str) -> None:
    """The persistent tile refuses a batch of at most 16 rows that BMMKernel can take, which
    the H200 calibration otherwise sends it at GLM-5.3-Flash's w_uk decode shape; at 17 rows
    it takes the shape again."""
    call = BMMCall(
        batch=64,
        m=m,
        n=512,
        k=k,
        dtype=torch.bfloat16,
        arch=90,
        sm_count=132,
        calibration="h200",
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=torch.device("cuda", 0),  # lint: device-literal allow: facts are stated
    )
    assert BMMFwdOp().key_for("bmm", call) == key


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "m, k, config",
    [
        pytest.param(17, 512, (64, 64, 2, 128), marks=pytest.mark.smoke, id="seventeen-rows"),
        pytest.param(16, 512, (16, 64, 4, 64), marks=pytest.mark.full, id="sixteen-rows"),
        pytest.param(16, 528, (16, 16, 4, 64), marks=pytest.mark.full, id="sixteen-rows-k-of-16"),
        # At 16 rows and K 128 this config builds the two-panel program.
        pytest.param(
            16, 128, (16, 64, 4, 64), marks=pytest.mark.full, id="sixteen-rows-two-panels"
        ),
    ],
)
def test_bmm_general_kernel_defaults_to_16_rows_at_most_16_rows(
    m: int, k: int, config: tuple[int, int, int, int]
) -> None:
    """On SM90 the general kernel's untuned config for a batch of at most 16 rows is a 16-row
    tile on two warps with a ring of four K steps, whose product meets the reference; from 17
    rows it is the 64-row tile."""
    workload = BMMWorkload(64, m, 256, k, torch.bfloat16)
    op = BMMFwdOp()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert isinstance(kernel, BMMKernel)
    cfg = kernel.config
    assert (cfg["block_m"], cfg["block_k"], cfg["num_stages"], cfg["threads"]) == config
    assert cfg["block_n"] == 64


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_bmm_template_runs_the_config_its_kernel_publishes(monkeypatch):
    """The template launch follows the published config: the description of the first
    launch compiles the same instantiation again, and another config compiles its own."""
    skip_off_a_132_sm_h200()
    built = record_specs(monkeypatch)
    workload = BMMWorkload(16, 512, 512, 1280, torch.bfloat16)
    inputs = workload.gen_inputs()
    op = BMMFwdOp()
    check(workload, op, *inputs)
    check(workload, op, *inputs)
    first, again = built[0], built[-1]
    assert again == first
    (kernel,) = op.iter_kernels()
    kernel.config = {**kernel.config, "num_stages": first.num_stages - 1}
    check(workload, op, *inputs)
    assert built[-1].num_stages == first.num_stages - 1


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch, m, n, k, dtype",
    [
        # 512 tiles over 128 CTAs: each runs four.
        pytest.param(
            8, 1024, 1024, 1024, torch.bfloat16, marks=pytest.mark.smoke, id="two-waves-bf16"
        ),
        pytest.param(
            8, 1024, 1024, 1024, torch.float16, marks=pytest.mark.smoke, id="two-waves-fp16"
        ),
        # 320 tiles over every SM: CTAs run two or three, so a CTA's groups end apart.
        pytest.param(
            5, 1024, 1024, 1024, torch.bfloat16, marks=pytest.mark.full, id="uneven-tiles"
        ),
        # K is not a whole number of 64-wide blocks.
        pytest.param(4, 1024, 1024, 528, torch.bfloat16, marks=pytest.mark.full, id="k-tail"),
    ],
)
def test_bmm_pingpong_matches_the_reference(
    monkeypatch, batch: int, m: int, n: int, k: int, dtype: torch.dtype
) -> None:
    """Calls in the ping-pong band, each group of a CTA running whole 128x128 tiles in turn."""
    op = BMMFwdOp()
    call = BMMCall(batch=batch, m=m, n=n, k=k, dtype=dtype, device=run_device())
    skip_off_a_132_sm_h200()
    assert op.key_for("bmm", call) == "bmm_pingpong"
    workload = BMMWorkload(batch, m, n, k, dtype)
    specs = record_specs(monkeypatch)
    check(workload, op, *workload.gen_inputs())
    # Whole 128x128 tiles in turn, each stored in chunks through two staging buffers.
    (spec,) = specs
    assert (spec.block_m, spec.block_n, spec.pingpong, spec.epilogue_buffers) == (128, 128, True, 2)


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
def test_bmm_pingpong_matches_the_reference_tuned(monkeypatch, tune: bool) -> None:
    """Untuned, the ping-pong BMM times no candidate; in tuned mode it times each staging of its
    128x128 tile and publishes one, whose product still meets the reference."""
    skip_off_a_132_sm_h200()
    readings = count_tuning_readings(monkeypatch)
    workload = BMMWorkload(8, 1024, 1024, 1024, torch.bfloat16)
    op = BMMFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert_swept(kernel, readings, tune)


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
def test_bmm_pingpong_tunes_to_one_staging_buffer(monkeypatch, tune: bool) -> None:
    """A tuning whose fastest ping-pong candidate stages the output through one buffer, rather
    than two in turn, publishes it, and the product of that staging meets the reference."""
    skip_off_a_132_sm_h200()
    import tileops_nvidia_h200.gemm.persistent.wrapper as wrapper

    trying = []
    try_config = BMMPingPongKernel._trying

    def recording(self, config):
        trying.append(config)
        return try_config(self, config)

    # Tuning reads each one-buffer staging as faster than every other.
    monkeypatch.setattr(BMMPingPongKernel, "_trying", recording)
    monkeypatch.setattr(
        wrapper,
        "candidate_busy_ms",
        lambda fn, warmup, rep: 1.0 if trying[-1]["epilogue_buffers"] == 1 else 2.0,
    )
    workload = BMMWorkload(8, 1024, 1024, 1024, torch.bfloat16)
    op = BMMFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert not tune or kernel.config["epilogue_buffers"] == 1


@pytest.mark.parametrize(
    "tune, batch, m, n, k, key",
    [
        pytest.param(False, 4, 128, 128, 128, "bmm", marks=pytest.mark.smoke, id="two-panels"),
        pytest.param(
            False, 16, 512, 512, 1280, "bmm_persistent", marks=pytest.mark.smoke, id="persistent"
        ),
        # GLM-5.3-Flash's DSA decode product q by w_uk, one row a head.
        pytest.param(False, 64, 1, 512, 256, "bmm", marks=pytest.mark.smoke, id="glm-w-uk-decode"),
        pytest.param(True, 4, 128, 128, 128, "bmm", marks=pytest.mark.full, id="two-panels-tuned"),
        pytest.param(False, 8, 64, 1024, 4096, "bmm", marks=pytest.mark.full, id="one-m-tile"),
        pytest.param(
            False, 8, 1024, 1024, 1024, "bmm_pingpong", marks=pytest.mark.full, id="pingpong"
        ),
        pytest.param(
            False, 3, 1000, 1000, 1024, "bmm_persistent", marks=pytest.mark.full, id="ragged-tiles"
        ),
    ],
)
@pytest.mark.in_tree_kernels
def test_bmm_reads_and_writes_batch_strided_views(
    tune: bool, batch: int, m: int, n: int, k: int, key: str
) -> None:
    """DeepSeek-V4-Flash's grouped output projection: ``a`` and ``out`` are the batch-major
    views of ``[M, B, K]`` and ``[M, B, N]`` tensors, read and written where they lie, the
    product equal bit for bit to the contiguous call's; with ``tune``, on an op in tuned mode,
    where TileLang's tuner first times the general kernel's candidate configurations."""
    op = BMMFwdOp()
    call = BMMCall(batch=batch, m=m, n=n, k=k, dtype=torch.bfloat16, device=run_device())
    if key != "bmm":
        skip_off_a_132_sm_h200()
    assert op.key_for("bmm", call) == key
    if tune:
        op.request_tune()
    workload = BMMBatchStridedWorkload(batch, m, n, k, torch.bfloat16)
    check(workload, op, *workload.gen_inputs())
    a, b = workload.gen_inputs()
    rows = torch.full((m, batch, n), float("nan"), dtype=a.dtype, device=a.device)
    out = rows.transpose(0, 1)
    assert op(a, b, out=out) is out
    assert torch.equal(out, op(a.contiguous(), b))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_bmm_fp8_k_not_multiple_of_32_raises() -> None:
    op = BMMFP8FwdOp(trans_b=False)
    a = torch.randn(4, 128, 48, device=run_device()).to(torch.float8_e4m3fn)
    b = torch.randn(4, 48, 128, device=run_device()).to(torch.float8_e4m3fn)
    a_scale = torch.tensor(1.0, device=run_device(), dtype=torch.float32)
    b_scale = torch.tensor(1.0, device=run_device(), dtype=torch.float32)
    with pytest.raises(ValueError, match="multiple of 32"):
        op(a, b, a_scale, b_scale)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch, m, n, k, match",
    [
        # K whose staged scales leave shared memory no ring stage, even with K unsplit.
        pytest.param(
            1, 64, 1024, 128 * 60000, "ring stages", marks=pytest.mark.smoke, id="k-past-ring"
        ),
        # The signature admits K = 0, which the reference answers with zeros.
        pytest.param(1, 4, 128, 0, "positive multiple", marks=pytest.mark.smoke, id="k-zero"),
        pytest.param(1, 4, 132, 256, "not a multiple of 8", marks=pytest.mark.smoke, id="n-off-8"),
    ],
)
def test_bmm_w8a16_refuses(batch: int, m: int, n: int, k: int, match: str) -> None:
    """The default kernel refuses calls the signature admits but its program cannot run."""
    call = BMMW8A16Call(batch=batch, m=m, n=n, k=k, device=run_device())
    with pytest.raises(OpNotAvailableError, match=match):
        BMMW8A16FwdOp().key_for("bmm_w8a16", call)


@pytest.mark.smoke
def test_bmm_w8a16_ring_gives_each_slot_one_k_part() -> None:
    """A ring that wraps within a unit holds a whole number of K parts' steps, so a part never
    waits on a slot whose previous fill another part owns: its parity wait would return while
    that fill's copy is in flight. Checked at DeepSeek-V4-Flash's ``wo_a`` calls on 132 SMs."""
    for m in (1, 40, 64):
        tile = _tile_config(m, 1024, 8, 132)
        cfg = _ring_config(m, 1024, 4096, 8, 132, tile)
        assert cfg["num_stages"] >= 4096 // 128 or cfg["num_stages"] % cfg["ksplit"] == 0, m
