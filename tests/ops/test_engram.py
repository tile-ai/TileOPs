import pytest
import torch

from tests.workload_test_base import FixtureBase, check
from tileops._ops.sequence_modeling.engram import EngramGateConvBwdOp, EngramGateConvFwdOp
from workloads.sequence_modeling.engram import (
    EngramGateConvBwdWorkload,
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


class EngramGateConvBwdFixture(FixtureBase):
    PARAMS = [
        (
            "M, seq_len, d, dtype",
            [
                pytest.param(1, 32, 256, torch.float16, marks=pytest.mark.smoke),
                pytest.param(1, 32, 256, torch.bfloat16, marks=pytest.mark.smoke),
                # Two sequences: the batch offset.
                pytest.param(
                    2, 16, 256, torch.bfloat16, marks=pytest.mark.full, id="2-16-256-dtype3"
                ),
                # 1203 tokens: the capped run count lengthens dconv_w runs to 10 tokens,
                # the last run is short, and some runs cross a batch boundary.
                pytest.param(
                    3, 401, 256, torch.bfloat16, marks=pytest.mark.full, id="3-401-256-dtype5"
                ),
                # 8 tokens: one dconv_w run, stored without the atomic add.
                pytest.param(1, 8, 256, torch.float16, marks=pytest.mark.full, id="1-8-256-dtype6"),
                # One-token sequences: every dconv_w source row but one is conv padding.
                pytest.param(2, 1, 256, torch.float16, marks=pytest.mark.full, id="2-1-256-dtype7"),
            ],
        ),
    ]


@EngramGateConvBwdFixture
def test_engram_gate_conv_bwd(M, seq_len, d, dtype):
    workload = EngramGateConvBwdWorkload(M, seq_len, d, dtype)
    op = EngramGateConvBwdOp()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    run1 = [o.clone() for o in op(*inputs)]
    run2 = [o.clone() for o in op(*inputs)]
    for i, name in ((0, "dH"), (1, "dk"), (2, "dv")):
        max_err = (run1[i].float() - run2[i].float()).abs().max()
        assert torch.equal(run1[i], run2[i]), (
            f"{name} non-deterministic across runs (data race): max_err={max_err:.4e}"
        )


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(float("inf"), marks=pytest.mark.smoke),
        pytest.param(-float("inf"), marks=pytest.mark.full),
    ],
)
def test_engram_gate_conv_bwd_dconv_w_keeps_nonfinite_like_torch(value) -> None:
    # 9 tokens split into two dconv_w runs of 5: the last step of the second run lies
    # past the last token and must add nothing, not zero times an infinite gradient.
    workload = EngramGateConvBwdWorkload(1, 9, 256, torch.float16)
    op = EngramGateConvBwdOp()
    inputs = list(workload.gen_inputs())
    inputs[0][0, -1, :] = value
    actual = op(*inputs)[-1]
    expected = workload.ref_program(*inputs)[-1]
    for kind in (torch.isposinf, torch.isneginf, torch.isnan):
        assert torch.equal(kind(actual), kind(expected)), kind.__name__
