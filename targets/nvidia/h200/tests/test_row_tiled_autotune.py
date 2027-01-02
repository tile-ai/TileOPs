"""The row-tiled reduction kernels' tuning: the tile_n space, the reading and the rebuild."""

from types import SimpleNamespace

import pytest
import torch

from tileops._kernels.kernel_base import Kernel
from tileops._utils import cupti
from tileops.validation.workloads.device import run_device
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.reduction._primitives import (
    BlockConfigPlanner,
    RowTiledAutotuneMixin,
    tune_by_forward,
)

pytestmark = pytest.mark.smoke

# Above any candidate's real kernel time; a candidate's inverted reading is this less it.
_CEILING_NS = 10_000_000


class _RowTiled(RowTiledAutotuneMixin):
    """The mixin's declared inputs, without building a kernel to get them."""

    _MAX_TILE_N_CANDIDATES = 3

    def __init__(self, n_padded: int, elem_bytes: int, smem_budget: int) -> None:
        self.N_padded = n_padded
        self._elem_bytes = elem_bytes
        self._smem_budget = smem_budget
        self._planner = BlockConfigPlanner(n_padded, elem_bytes, smem_budget)


def test_row_that_fits_untiled_at_every_thread_count_offers_no_tile():
    """A row one tile holds tunes block_m and threads only: a tiled width is another kernel."""
    assert _RowTiled(4096, 2, BLOCK_SHARED_BYTES_OPT_IN[90])._tile_n_candidates() == [0]


def test_tiled_sweep_offers_only_buildable_tiles():
    """Every config a tiled sweep times carries a tile the tiled kernel can build.

    fp32 Welford rows of 16640 need tiling at 256 threads yet fit untiled at 512, and
    the full-row tile does not divide across 512 threads.
    """
    planner = BlockConfigPlanner(16640, 4, BLOCK_SHARED_BYTES_OPT_IN[90], num_buffers=2)
    assert planner.needs_tiling
    for c in planner.autotune_configs():
        assert not planner.reject_tile_n(c["block_m"], c["tile_n"], c["threads"]), c


class _LoopingKernel(Kernel):
    """A kernel ``tune_by_forward`` sweeps, whose call takes longer the more ``loops``."""

    autotune_configs = [{"loops": 1}, {"loops": 64}]

    def __init__(self) -> None:
        super().__init__()
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"loops": 1}

    def forward(self, x: torch.Tensor) -> None:
        for _ in range(self.config["loops"]):
            x.mul_(1.0)


@pytest.mark.in_tree_kernels
def test_a_sweep_through_calls_keeps_the_lowest_busy_reading(monkeypatch):
    """``tune_by_forward`` ranks by the tuner's reading: inverted, the longest call wins."""
    real_collect = cupti.collect_repeats

    def inverted_collect(run_one, n_repeat, prepare_one, buffer_bytes=0, finish_one=None):
        trace = real_collect(run_one, n_repeat, prepare_one, buffer_bytes, finish_one)
        claimed = {}
        for kernel in trace.kernels:
            iteration = trace.iteration_of.get(kernel["correlation_id"])
            if iteration != cupti._PREPARE_ID:
                claimed.setdefault(iteration, []).append(kernel)
        # Each call becomes one kernel lasting the ceiling less its real busy time.
        kernels = [k for k in trace.kernels if k not in sum(claimed.values(), [])]
        for group in claimed.values():
            busy = sum(k["end_ns"] - k["start_ns"] for k in group)
            start = group[0]["start_ns"]
            kernels.append({**group[0], "end_ns": start + _CEILING_NS - busy})
        return trace._replace(kernels=kernels)

    monkeypatch.setattr(cupti, "collect_repeats", inverted_collect)
    kernel = _LoopingKernel()

    tune_by_forward(kernel, torch.ones(1 << 16, device=run_device()), warmup=2, rep=5)

    assert kernel.config == {"loops": 64}


def test_a_row_tiled_rebuild_that_raises_publishes_nothing(monkeypatch):
    """The published generation keeps serving when the winner's rebuild raises."""
    import tileops._kernels.autotune as autotune

    class Rows(RowTiledAutotuneMixin, Kernel):
        devices = frozenset({"cpu"})
        autotune_configs = [{"block_m": 1, "threads": 128, "tile_n": n} for n in (64, 32)]
        default_config = property(lambda self: {**self.autotune_configs[0], "tile_n": 64})

        def forward(self, x):
            return x

        def __init__(self) -> None:
            super().__init__()
            self._tile_n, self.built = 64, []
            self.kernel = self._build_row_kernel(64)
            self.init_config()

        def _build_row_kernel(self, tile_n: int):
            # The sweep builds each candidate once; the winner's rebuild raises.
            if tile_n in self.built and tile_n != 64:
                raise RuntimeError("the rebuild failed")
            self.built.append(tile_n)
            return object()

        def _call_autotuned_kernel(self, tuned, kernel, config):
            return tuned

    # The sweep times tile 64, then tile 32 faster, and picks tile 32.
    latencies = iter([2.0, 1.0])

    def tuner(configs, **kwargs):
        return lambda kernel: SimpleNamespace(latency=next(latencies), config=configs[0])

    monkeypatch.setattr(autotune, "autotune", tuner)
    rows = Rows()
    published = rows._generation
    with pytest.raises(RuntimeError, match="rebuild failed"):
        rows.autotune()
    assert rows._generation is published and rows._tile_n == 64
