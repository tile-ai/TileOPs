"""Case builders shared by the embedding tests of the op and of its H200 kernels."""

import pytest

from tileops.validation.workloads.indexing import EmbeddingWorkload
from tileops.validation.workloads.workload_base import manifest_call


def embedding_workload(S, V, D, index_dtype, dtype, **params) -> EmbeddingWorkload:
    return EmbeddingWorkload(
        manifest_call("EmbeddingFwdOp", {"I": index_dtype, "T": dtype}, S=S, V=V, D=D, **params)
    )


_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
# One case per dtype and per tiling path. Every case reads the table's last row.
EMBEDDING_CASES = (
    # An odd row of 2-byte elements: 2-byte vectors, which cp.async does not move.
    pytest.param([7], 50, 1001, "int64", "bfloat16", {}, marks=_SMOKE, id="two-byte-vectors"),
    pytest.param([129], 300, 1152, "int64", "float32", {}, marks=_SMOKE, id="fp32"),
    # Fewer ids than a tile of narrow rows holds: a partial row tile. The gradient-only
    # params ride on it.
    pytest.param(
        [3, 5],
        700,
        64,
        "int32",
        "float16",
        {"padding_idx": -1, "sparse": True},
        marks=_SMOKE,
        id="fp16-row-tail",
    ),
    pytest.param([500], 129, 6, "int64", "int64", {}, marks=_SMOKE, id="int64-table"),
    # 12-byte rows: 4-byte vectors.
    pytest.param([2, 9], 40, 3, "int32", "int32", {}, marks=_SMOKE, id="int32-table"),
    # 24-byte rows: 8-byte vectors.
    pytest.param([5, 7], 90, 3, "int32", "int64", {}, marks=_FULL, id="eight-byte-vectors"),
    # 1021 vectors, a prime: no thread count divides them, so the last pass is guarded.
    pytest.param([2], 1, 8168, "int64", "bfloat16", {}, marks=_FULL, id="guarded-pass"),
    # 1025-vector rows: two column tiles, the second holding one vector; more than 2**20
    # tiles, so the grid's y axis holds the rest.
    pytest.param([2**19 + 1], 4, 1025, "int64", "float16", {}, marks=_FULL, id="column-tiles"),
    pytest.param([], 10, 128, "int64", "bfloat16", {}, marks=_FULL, id="rank-0"),
    pytest.param([0, 4], 10, 128, "int64", "bfloat16", {}, marks=_FULL, id="empty"),
    pytest.param([3], 10, 0, "int64", "bfloat16", {}, marks=_FULL, id="zero-width"),
    # A table of more rows than an int32 extent holds.
    pytest.param([3], 2**31 + 1, 1, "int64", "bfloat16", {}, marks=_FULL, id="rows-past-int32"),
    # int32 ids whose last row starts at element 2**31: the id stays int32 until the table
    # offset is formed, which must widen it before multiplying by the row width.
    pytest.param(
        [3], 2**20 + 1, 2048, "int32", "bfloat16", {}, marks=_FULL, id="int32-ids-past-int32-offset"
    ),
    # Column offsets past 2**31 elements in one row, on 16-byte vectors; the last column
    # tile holds one vector.
    pytest.param(
        [2],
        1,
        2**31 + 8,
        "int64",
        "float16",
        {},
        marks=[_FULL, pytest.mark.large_memory],
        id="widest-row",
    ),
)
