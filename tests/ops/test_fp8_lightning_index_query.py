from collections.abc import Callable

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import FixtureBase, check
from tileops._ops._signature_codegen import CheckError
from tileops._utils import device_facts
from tileops.attention import FP8LightningIndexQueryFwdOp
from tileops.backend import OpNotAvailableError
from tileops.contracts.attention import FP8LightningIndexQueryCall
from tileops.validation.workloads.attention.fp8_lightning_index_query import (
    FP8LightningIndexQueryWorkload,
)
from tileops.validation.workloads.device import run_device

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full


def _per_sm(tokens: int) -> Callable[[], int]:
    """A token count of *tokens* for each SM of the device, read when the test runs."""
    return lambda: tokens * device_facts().sm_count


class FP8LightningIndexQueryFixture(FixtureBase):
    PARAMS = [
        (
            "seqlen, heads, head_dim, rotary_half, table, offset, offset_tensor, weights_dtype,"
            " magnitude",
            [
                pytest.param(
                    1,
                    64,
                    128,
                    32,
                    4096,
                    4095,
                    True,
                    torch.bfloat16,
                    1.0,
                    marks=_SMOKE,
                    id="deepseek-v4-flash-decode",
                ),
                pytest.param(
                    7,
                    5,
                    128,
                    32,
                    64,
                    20,
                    False,
                    torch.float32,
                    1.0,
                    marks=_SMOKE,
                    id="float32-weights-row-tail",
                ),
                pytest.param(
                    0,
                    64,
                    128,
                    32,
                    8,
                    0,
                    False,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="empty-call",
                ),
                pytest.param(
                    _per_sm(9),
                    64,
                    128,
                    32,
                    None,
                    0,
                    False,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="rows-past-one-grid-pass",
                ),
                pytest.param(
                    9,
                    3,
                    32,
                    8,
                    16,
                    2,
                    True,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="one-slot-row",
                ),
                pytest.param(
                    9,
                    3,
                    128,
                    32,
                    16,
                    12,
                    True,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="offset-past-table",
                ),
                pytest.param(
                    9,
                    3,
                    128,
                    32,
                    16,
                    -3,
                    True,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="offset-before-table",
                ),
                pytest.param(
                    9,
                    3,
                    128,
                    32,
                    16,
                    0,
                    False,
                    torch.bfloat16,
                    1e-9,
                    marks=_FULL,
                    id="rows-below-the-e4m3-floor",
                ),
                pytest.param(
                    5,
                    3,
                    512,
                    64,
                    8,
                    1,
                    False,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="widest-row",
                ),
                pytest.param(
                    6,
                    4,
                    64,
                    3,
                    8,
                    0,
                    False,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="rotation-mid-vector",
                ),
                pytest.param(
                    6,
                    4,
                    128,
                    64,
                    8,
                    0,
                    False,
                    torch.bfloat16,
                    1.0,
                    marks=_FULL,
                    id="whole-row-rotated",
                ),
            ],
        ),
    ]


@FP8LightningIndexQueryFixture
def test_fp8_lightning_index_query(
    seqlen: int | Callable[[], int],
    heads: int,
    head_dim: int,
    rotary_half: int,
    table: int | None,
    offset: int,
    offset_tensor: bool,
    weights_dtype: torch.dtype,
    magnitude: float,
) -> None:
    """``rows-past-one-grid-pass`` takes 9 tokens of 64 heads for each SM of the device, its
    tables as long: 72 eight-row blocks a SM, past the 64 CTAs a SM of the default grid, so
    the grid loops over them more than once. ``empty-call`` takes no token: its two outputs
    are empty, shaped and typed as the reference's. ``offset-past-table`` starts nine tokens
    at row 12 of 16, so its last five read the last row, and ``offset-before-table`` at row
    -3, so its first three read row 0.
    ``rows-below-the-e4m3-floor`` scales the queries to about 1e-9: every row's maximum is below
    the scale floor of 1e-4, so its codes take the floor's scale and round in e4m3."""
    if callable(seqlen):
        seqlen = seqlen()
    table = seqlen if table is None else table
    workload = FP8LightningIndexQueryWorkload(
        seqlen, heads, head_dim, rotary_half, table, offset, offset_tensor, weights_dtype, magnitude
    )
    check(workload, FP8LightningIndexQueryFwdOp(), *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="FP8LightningIndexQueryFwdOp")
@pytest.mark.smoke
def test_fp8_lightning_index_query_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode-step indexer queries, the position read from the offset
    tensor at replay. Every draw repeats, so the replay changes each input itself."""
    workload = FP8LightningIndexQueryWorkload(1, 64, 128, 32, 4096, 100, True)
    *values, offsets = FP8LightningIndexQueryWorkload(1, 64, 128, 32, 4096, 3000, True).gen_inputs()
    fresh = (*(-t for t in values), offsets)
    check_replay(workload, FP8LightningIndexQueryFwdOp(), fresh)


@pytest.mark.smoke
def test_fp8_lightning_index_query_rejects_an_int_offset_past_the_tables() -> None:
    """An int offset is held to the tables, where a tensor one is the caller's obligation."""
    q, weights, cos, sin, _ = FP8LightningIndexQueryWorkload(9, 3, 128, 32, 16).gen_inputs()
    with pytest.raises(CheckError, match="seqlen_offsets"):
        FP8LightningIndexQueryFwdOp()(q, weights, cos, sin, 8)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_lightning_index_query_refuses_rows_past_512() -> None:
    """A head row past 512 columns is past what a lane quad's registers hold."""
    call = FP8LightningIndexQueryCall(heads=1, head_dim=1024, rotary_half=32, device=run_device())
    with pytest.raises(OpNotAvailableError, match="32 to 512"):
        FP8LightningIndexQueryFwdOp().key_for("fp8_lightning_index_query", call)
