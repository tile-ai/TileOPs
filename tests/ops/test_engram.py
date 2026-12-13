import pytest
import torch

from tests.workload_test_base import FixtureBase, check
from tileops._ops.sequence_modeling.engram import EngramGateConvFwdOp
from workloads.sequence_modeling.engram import (
    EngramGateConvFwdWorkload,
)


class EngramGateConvFwdFixture(FixtureBase):
    PARAMS = [
        (
            "M, seq_len, d, dtype",
            [
                pytest.param(
                    1,
                    32,
                    256,
                    torch.float16,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="sequence_modeling")],
                ),
                pytest.param(1, 32, 256, torch.bfloat16, marks=pytest.mark.smoke),
                # Two sequences: the batch offset.
                pytest.param(
                    2, 16, 256, torch.bfloat16, marks=pytest.mark.full, id="2-16-256-dtype3"
                ),
            ],
        ),
    ]


@EngramGateConvFwdFixture
def test_engram_gate_conv_fwd(M, seq_len, d, dtype):
    workload = EngramGateConvFwdWorkload(M, seq_len, d, dtype)
    check(workload, EngramGateConvFwdOp(), *workload.gen_inputs())
