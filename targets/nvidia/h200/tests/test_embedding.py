"""The H200 kernels behind embedding calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.embedding_helpers import EMBEDDING_CASES, embedding_workload
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.contracts.indexing import EmbeddingCall
from tileops.indexing import EmbeddingFwdOp
from tileops.validation.workloads.device import run_device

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


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "D",
    [
        # 256 vectors: the spread program takes two warps; no one-wave program.
        pytest.param(2048, marks=_SMOKE, id="spread-row"),
        # 320 vectors: a one-wave program of two warps, five passes a thread against the
        # spread program's two.
        pytest.param(2560, marks=_FULL, id="five-pass-row"),
        # 512 vectors, more than two warps hold in registers at the CTA limit, and 288, which two
        # warps do not divide: no one-wave program.
        pytest.param(4096, marks=_FULL, id="past-register-bound"),
        pytest.param(2304, marks=_FULL, id="undivided-row"),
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


def _record_launches(kernel, monkeypatch) -> list:
    """The facts of every program *kernel* launches from now on, newest last."""
    launched = []
    program = kernel.program

    def recording(build, *facts):
        launched.append(facts)
        return program(build, *facts)

    monkeypatch.setattr(kernel, "program", recording)
    return launched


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
