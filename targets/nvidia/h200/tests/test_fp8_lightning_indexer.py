"""The H200 kernels behind fp8_lightning_indexer calls: selection, tuning and internals."""

import re

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import FP8LightningIndexerFwdOp
from tileops.validation.workloads.attention.fp8_lightning_indexer import FP8LightningIndexerWorkload
from tileops.validation.workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_indexer_loads_windows_and_weights_unguarded() -> None:
    """The warp-specialized program builds without TileLang's bounds check, whose clamped
    window and weight indices need none: no window bound or head weight is loaded into a
    variable of its own under a bounds test, the form the check lowers such a load to. One
    query, whose block's keys split over many CTAs."""
    workload = FP8LightningIndexerWorkload(1, 1, 64, 128, 16384, 1)
    op = FP8LightningIndexerFwdOp()
    check(workload, op, *workload.gen_weight_boundary_inputs())
    (kernel,) = op._entries_built("fp8_lightning_indexer").values()
    source = kernel.program(kernel._compile).get_kernel_source()
    assert "CuSeqLenKS[" in source and "Weights[" in source
    assert not re.search(r"=\s*(CuSeqLenKS|CuSeqLenKE|Weights)\[", source)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_indexer_builds_one_program_for_every_query_and_key_count() -> None:
    """Calls whose query blocks all split, run whole, or split in a partial last wave alone
    launch one program. The first call's key count leaves CTAs without a tile."""
    op = FP8LightningIndexerFwdOp()
    device = run_device()
    for queries, keys in ((18, 4100), (1, 64), (1100, 32772)):
        workload = FP8LightningIndexerWorkload(1, queries, 64, 128, keys, 1)
        q, k, weights, _, _, scales = workload.gen_weight_boundary_inputs()
        q = torch.randn(q.shape, device=device).to(q.dtype)
        k = torch.randn(k.shape, device=device).to(k.dtype)
        weights = torch.randn(weights.shape, device=device)
        scales = torch.randn(scales.shape, device=device) / 448.0
        starts = torch.randint(0, keys // 2, (queries,), dtype=torch.int32, device=device)
        ends = torch.randint(keys // 2, keys + 1, (queries,), dtype=torch.int32, device=device)
        check(workload, op, q, k, weights, starts, ends, scales)
    kernels = op._entries_built("fp8_lightning_indexer").values()
    assert len({id(kernel.program(kernel._compile).jit) for kernel in kernels}) == 1
