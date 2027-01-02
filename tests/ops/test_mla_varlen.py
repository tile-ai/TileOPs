"""Packed MLA prefill consumes the shared output and log-sum-exp contract."""

import pytest
import torch

from tests.workload_test_base import FixtureBase, check
from tileops.attention import MLAVarlenFwdOp
from tileops.validation.workloads.attention.mla import MLAVarlenWorkload, mla_varlen_inputs

BF16, FP16 = torch.bfloat16, torch.float16
_DIMS = (4, 128, 64, 128)  # heads, dim_nope, dim_pe, dim_v


class MLAVarlenFwdFixture(FixtureBase):
    PARAMS = [
        (
            "seq_lens, heads, dim_nope, dim_pe, dim_v, is_causal, sm_scale, dtype",
            [
                pytest.param([256, 384], *_DIMS, True, None, BF16, marks=pytest.mark.smoke),
                pytest.param(
                    [256, 384], 8, 128, 64, 128, True, None, FP16, marks=pytest.mark.smoke
                ),
                # Request lengths that are not multiples of the 128-row query tile.
                pytest.param([200, 333, 91], *_DIMS, True, None, BF16, marks=pytest.mark.full),
                # Empty requests repeat a tile prefix sum the work-item search skips; 17 is
                # shorter than one query tile.
                pytest.param(
                    [0, 256, 0, 17, 0],
                    *_DIMS,
                    True,
                    None,
                    BF16,
                    marks=pytest.mark.full,
                    id="seq_lens4-4-128-64-128-True-None-dtype4",
                ),
                pytest.param(
                    [256, 256],
                    *_DIMS,
                    False,
                    None,
                    BF16,
                    marks=pytest.mark.full,
                    id="seq_lens5-4-128-64-128-False-None-dtype5",
                ),
                pytest.param(
                    [256, 256],
                    *_DIMS,
                    True,
                    0.05,
                    BF16,
                    marks=pytest.mark.full,
                    id="seq_lens6-4-128-64-128-True-0.05-dtype6",
                ),
            ],
        ),
    ]


@MLAVarlenFwdFixture
def test_mla_varlen_fwd_op(
    seq_lens, heads, dim_nope, dim_pe, dim_v, is_causal, sm_scale, dtype
) -> None:
    workload = MLAVarlenWorkload(
        seq_lens, heads, dim_nope, dim_pe, dim_v, dtype, is_causal, sm_scale
    )
    op = MLAVarlenFwdOp(is_causal=is_causal, sm_scale=sm_scale)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([256, 384], id="ragged", marks=pytest.mark.smoke),
        pytest.param([17, 200], id="below-one-tile", marks=pytest.mark.full),
    ],
)
def test_mla_varlen_dims_off_64(seq_lens) -> None:
    """Head dims off a multiple of 64 leave the warp-specialized schedule."""
    dims = (96, 32, 96)
    inputs = mla_varlen_inputs(seq_lens, 4, *dims, torch.bfloat16)
    workload = MLAVarlenWorkload(seq_lens, 4, *dims, torch.bfloat16)
    check(workload, MLAVarlenFwdOp(is_causal=True), *inputs)
