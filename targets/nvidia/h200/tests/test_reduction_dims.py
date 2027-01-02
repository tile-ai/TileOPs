"""The H200 kernels behind reduction_dims calls: selection, tuning and internals."""

from __future__ import annotations

import pytest
import torch

from tileops._ops.reduction import (
    AmaxFwdOp,
    AminFwdOp,
    MeanFwdOp,
    ProdFwdOp,
    SumFwdOp,
    VectorNormFwdOp,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.reduction import (
    reduction_reference,
    reduction_verification,
    vector_norm_verification,
)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_cluster_split_follows_the_sm_count() -> None:
    """The cluster is the largest power of two keeping one CTA of one L2 line per SM, and
    the one launch stands down where the portable cap leaves half the SMs idle, where rows
    are not whole 16-byte vectors, and before thread-block clusters."""
    from tileops_nvidia_h200.reduction._primitives import down_rows_cluster

    # 4096 bf16 columns are 64 lines: 2 CTAs each fill 128 of 132 SMs.
    assert down_rows_cluster(2048, 4096, "bfloat16", 90, 132) == 2
    # 128 fp32 lines already hold a CTA per SM.
    assert down_rows_cluster(2048, 4096, "float32", 90, 132) == 1
    # 12 lines take the portable cap of 8: 96 CTAs.
    assert down_rows_cluster(2048, 768, "bfloat16", 90, 132) == 8
    # 8 lines at the cap reach 64 of 132 SMs.
    assert down_rows_cluster(2048, 512, "bfloat16", 90, 132) == 0
    assert down_rows_cluster(2048, 4100, "bfloat16", 90, 132) == 0
    assert down_rows_cluster(2048, 4096, "bfloat16", 80, 108) == 0


def _vector_tiles_kept(dtype: torch.dtype) -> int:
    """The fewest kept columns the one-launch vector down-rows pass takes."""
    from tileops._kernels.constants import VECTOR_ACCESS_BYTES
    from tileops_nvidia_h200.reduction._primitives import _LEADING_POLICY

    vec = VECTOR_ACCESS_BYTES // dtype.itemsize
    return _LEADING_POLICY.min_vector_blocks * _LEADING_POLICY.vector_threads * vec


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_leading_axis_vector_tiles_reduce_every_column(dtype: torch.dtype) -> None:
    """At the fewest vector tiles every column of every row reaches the result."""

    kept = _vector_tiles_kept(dtype)
    x = torch.rand(4, 2, kept // 2, dtype=dtype, device=run_device()) * 0.5 + 0.75
    for op_cls in (ProdFwdOp, MeanFwdOp, AmaxFwdOp):
        ref = reduction_reference(op_cls.__name__, x, {"dim": 0})
        compare_outputs(op_cls(dim=0)(x), ref, reduction_verification(dtype))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_vector_tiles_take_whole_tiles_from_the_minimum() -> None:
    """The vector pass takes the minimum of whole tiles, not one tile fewer or a ragged width;
    the logical and vector-norm callers' dtypes and epilogue reduce exactly on it, and the
    logical callers' dtypes on split rows, which an SM90 board folds across a cluster."""
    from tileops._utils import device_facts
    from tileops_nvidia_h200.reduction._primitives import (
        _LEADING_POLICY,
        _vector_tiles,
        down_rows_launcher,
    )

    kept = _vector_tiles_kept(torch.float16)
    tile = kept // _LEADING_POLICY.min_vector_blocks
    assert _vector_tiles(kept, "float16")
    assert not _vector_tiles(kept - tile, "float16")
    assert not _vector_tiles(kept + tile // 2, "float16")

    device = run_device()
    flags = torch.randint(
        0, 2, (3, _vector_tiles_kept(torch.int8)), dtype=torch.int8, device=device
    )
    counts = torch.randint(0, 9, (3, _vector_tiles_kept(torch.float32)), device=device).float()
    # Split rows of the logical callers' dtypes: an SM90 board folds them across a cluster.
    rare = (torch.rand(300, 4096, device=device) > 0.995).to(torch.int8)
    tallies = torch.randint(0, 9, (300, 4096), device=device).float()
    facts = device_facts(device.index)
    for op, dtypes, epilogue, x, splits, ref in (
        ("amin", ("int8", "int8"), "", flags, 1, flags.amin(0)),
        ("sum", ("float32", "int64"), "", counts, 1, counts.sum(0).long()),
        ("sum", ("float32", "float16"), "sqrt", counts, 1, counts.sum(0).sqrt().half()),
        ("amax", ("int8", "int8"), "", rare, 2, rare.amax(0)),
        ("amin", ("int8", "int8"), "", 1 - rare, 2, (1 - rare).amin(0)),
        ("sum", ("float32", "int64"), "", tallies, 2, tallies.sum(0).long()),
    ):
        torch.testing.assert_close(
            down_rows_launcher(
                *x.shape,
                op,
                *dtypes,
                0.0,
                splits,
                epilogue,
                arch=facts.arch,
                sm_count=facts.sm_count,
            )(x),
            ref,
        )


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "lead, folds", [(16, True), (17, False)], ids=["row-in-flight", "row-past-in-flight"]
)
def test_edge_axes_route_by_the_row_a_block_holds_in_flight(lead: int, folds: bool) -> None:
    """A row a 512-thread block holds in flight, 16 loads a thread, folds in one launch.

    Each row is ``lead`` segments of 1000 fp16 (125 vectors), so every segment ends in a
    partial step. One segment more takes the edge kernels' two passes.
    """

    dtype = torch.float16
    x = torch.randn(lead, 8, 1000, dtype=dtype, device=run_device())
    for op in (
        SumFwdOp(dim=[0, 2]),
        MeanFwdOp(dim=[0, 2]),
        AmaxFwdOp(dim=[0, 2]),
        AminFwdOp(dim=[0, 2]),
        VectorNormFwdOp(ord=2, dim=[0, 2]),
    ):
        out = op(x)
        (entry,) = op._entries_built("reduce").values()
        name = type(entry).__name__
        assert (name == "ReduceFoldKernel") == folds, f"{type(op).__name__} took {name}"
        ref = reduction_reference(type(op).__name__, x, {"dim": [0, 2], "ord": 2})
        verification = vector_norm_verification if isinstance(op, VectorNormFwdOp) else None
        compare_outputs(out, ref, (verification or reduction_verification)(dtype))
