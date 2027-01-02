"""The H200 kernels behind embedding calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.embedding_helpers import EMBEDDING_CASES, embedding_workload
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.contracts.indexing import EmbeddingCall
from tileops.indexing import EmbeddingFwdOp
from tileops.validation.workloads.device import run_device
from tileops_nvidia_h200.constants import SM_RESIDENT_BLOCKS
from tileops_nvidia_h200.indexing.embedding import _residency_timed

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full


def _column_tiles(cfg: dict, S: list, D: int) -> bool:
    """Two column tiles, the second one vector, and more tiles than grid x's 2**20."""
    vectors = D // cfg["vec"]
    col_tiles = -(-vectors // cfg["block_vectors"])
    tiles = -(-S[0] // cfg["block_rows"]) * col_tiles
    return col_tiles == 2 and vectors % cfg["block_vectors"] == 1 and tiles > 2**20


# The kernel config each path-named case relies on, so a retune fails the case instead of
# moving it off its path.
_ON_PATH = {
    "guarded-pass": lambda cfg, S, D: cfg["block_rows"] * cfg["block_vectors"] % cfg["threads"]
    != 0,
    "column-tiles": _column_tiles,
}


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "S, V, D, index_dtype, dtype, params",
    # Smoke: reading a config allocates and launches nothing.
    [
        pytest.param(*case.values, marks=_SMOKE, id=case.id)
        for case in EMBEDDING_CASES
        if case.id in _ON_PATH
    ],
)
def test_embedding_cases_take_their_kernel_path(
    S, V, D, index_dtype, dtype, params, request
) -> None:
    """Each named case selects its kernel path."""
    op = EmbeddingFwdOp(**embedding_workload(S, V, D, index_dtype, dtype, **params).arguments())
    call = EmbeddingCall(
        dim=D,
        dtype=getattr(torch, dtype),
        index_dtype=getattr(torch, index_dtype),
        device=torch.device(run_device()),
    )
    cfg = op.kernel_for("embedding", lambda: call).config
    assert _ON_PATH[request.node.callspec.id](cfg, S, D), cfg


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_embedding_wave_limit_counts_whole_warps() -> None:
    """A 1152-wide float32 row takes 144 threads, five warps, of which an SM holds 12 CTAs by
    its warp limit, not the 14 its thread limit alone would give."""
    call = EmbeddingCall(
        dim=1152, dtype=torch.float32, index_dtype=torch.int64, device=torch.device(run_device())
    )
    kernel = EmbeddingFwdOp().kernel_for("embedding", lambda: call)
    cfg = kernel.config
    assert cfg["threads"] == 144, cfg
    assert kernel._resident(cfg, cfg["threads"]) == call.sm_count * (call.threads_per_sm // 32 // 5)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "D",
    [
        # 256 vectors: the spread program takes two warps; no one-wave program.
        pytest.param(2048, marks=_SMOKE, id="spread-row"),
        # 320 vectors: a one-wave program of two warps, five passes a thread against the
        # spread program's two.
        pytest.param(2560, marks=_FULL, id="five-pass-row"),
    ],
)
def test_embedding_launches_by_id_count(D, monkeypatch) -> None:
    """A one-row tile's call launches the default program within one wave of its CTAs and the
    spread program past it; where the row has a one-wave program, the call launches that,
    asking for the CTAs an SM holds of it, while those fit the call in one wave and the spread
    program's waves outnumber the ratio of passes a thread (five for two)."""
    call = EmbeddingCall(
        dim=D, dtype=torch.bfloat16, index_dtype=torch.int64, device=torch.device(run_device())
    )
    op = EmbeddingFwdOp()
    kernel = op.kernel_for("embedding", lambda: call)
    cfg = kernel.config
    threads, spread, wave = cfg["threads"], cfg["spread_threads"], cfg["wave_threads"]
    one_wave = kernel._resident(cfg, threads)
    launches = [(one_wave, (threads, 0)), (one_wave + 1, (spread, 0))]
    if wave != threads:
        assert (cfg["block_rows"], spread, wave) == (1, 160, 64), cfg
        passes_over = kernel._resident(cfg, spread) * 5 // 2
        two_warp_wave = kernel._resident(cfg, wave, staged=True)
        held = two_warp_wave // call.sm_count
        if passes_over < two_warp_wave:
            launches += [
                (passes_over, (spread, 0)),
                (passes_over + 1, (wave, held)),
                (two_warp_wave, (wave, held)),
                (two_warp_wave + 1, (spread, 0)),
            ]
        else:
            launches.append((passes_over + 1, (spread, 0)))
    launched = _record_launches(kernel, monkeypatch)
    for tokens, facts in launches:
        launched.clear()
        workload = embedding_workload([tokens], 50, D, "int64", "bfloat16")
        check(workload, op, *workload.gen_inputs())
        assert launched[-1] == facts, (tokens, launched)
    for launch_threads, min_blocks in {facts for _, facts in launches}:
        source = kernel.program(kernel._compile, launch_threads, min_blocks).get_kernel_source()
        if min_blocks:
            assert f"__launch_bounds__({launch_threads}, {min_blocks})" in source, source[:2000]
        # Only the program that asks for its CTA limit lands its vectors in shared memory.
        assert ("cp_async_evict_last" in source) == bool(min_blocks), source[:2000]
        assert ("load_vector_evict_last" in source) != bool(min_blocks), source[:2000]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_embedding_one_wave_program_counts_shared_memory() -> None:
    """Where an SM holds its CTA limit at two-warp CTAs, a 320-vector row has a two-warp
    one-wave program, of which an SM holds as many CTAs as its CTA limit and its shared
    memory, the stage and the per-block reservation each, allow."""
    call = EmbeddingCall(
        dim=2560, dtype=torch.bfloat16, index_dtype=torch.int64, device=torch.device(run_device())
    )
    if not _two_warps_reach_cta_limit(call):
        pytest.skip("an SM of this device does not hold its CTA limit at two-warp CTAs")
    kernel = EmbeddingFwdOp().kernel_for("embedding", lambda: call)
    cfg = kernel.config
    assert (cfg["block_rows"], cfg["threads"], cfg["spread_threads"], cfg["wave_threads"]) == (
        1,
        160,
        160,
        64,
    ), cfg
    stage = 320 * 16
    by_smem = call.smem_per_sm // (stage + call.smem_per_sm - call.smem_budget)
    held = min(SM_RESIDENT_BLOCKS[call.arch], by_smem)
    assert kernel._resident(cfg, 64, staged=True) == call.sm_count * held


def _record_launches(kernel, monkeypatch) -> list:
    """The facts of every program *kernel* launches from now on, newest last."""
    launched = []
    program = kernel.program

    def recording(build, *facts):
        launched.append(facts)
        return program(build, *facts)

    monkeypatch.setattr(kernel, "program", recording)
    return launched


def _two_warps_reach_cta_limit(call: EmbeddingCall) -> bool:
    """Whether an SM of *call*'s device holds its CTA limit at two-warp CTAs."""
    if not _residency_timed(call.arch):
        return False
    return call.threads_per_sm // SM_RESIDENT_BLOCKS[call.arch] == 2 * 32


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "D",
    [
        # 512 vectors: eight a thread on two warps, more than a thread's registers hold at the
        # CTA limit.
        pytest.param(4096, id="past-register-bound"),
        # 288 vectors: two warps do not divide them.
        pytest.param(2304, id="undivided-row"),
    ],
)
def test_embedding_has_no_one_wave_program(D) -> None:
    """Where an SM holds its CTA limit at two-warp CTAs, a row that two warps cannot hold
    within a thread's registers at that limit, or do not divide, has no one-wave program."""
    call = EmbeddingCall(
        dim=D, dtype=torch.bfloat16, index_dtype=torch.int64, device=torch.device(run_device())
    )
    if not _two_warps_reach_cta_limit(call):
        pytest.skip("an SM of this device does not hold its CTA limit at two-warp CTAs")
    cfg = EmbeddingFwdOp().kernel_for("embedding", lambda: call).config
    assert cfg["block_rows"] == 1 and cfg["wave_threads"] == cfg["threads"], cfg


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_embedding_refuses_max_norm() -> None:
    """No default kernel renormalizes the table in place; the op refuses before building."""
    input, weight = embedding_workload([129], 300, 1152, "int64", "float32").gen_inputs()
    before = weight.clone()
    op = EmbeddingFwdOp(max_norm=1.0)
    with pytest.raises(OpNotAvailableError, match="max_norm"):
        op(input, weight)
    assert not op._entries_built("embedding")
    assert torch.equal(weight, before)
