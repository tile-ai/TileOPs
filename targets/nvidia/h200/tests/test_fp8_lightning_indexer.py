"""The H200 kernels behind fp8_lightning_indexer calls: selection, tuning and internals."""

import re

import pytest

from tests.workload_test_base import check
from tileops.attention import FP8LightningIndexerFwdOp
from tileops.validation.workloads.attention.fp8_lightning_indexer import FP8LightningIndexerWorkload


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
