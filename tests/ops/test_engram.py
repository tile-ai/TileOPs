import pytest
import torch
from torch.nn import functional as F

from tests.workload_test_base import FixtureBase, check
from tileops._kernels.sequence_modeling.engram.decode import EngramDecodeSplitKernel
from tileops._ops.sequence_modeling.engram import EngramGateConvBwdOp, EngramGateConvFwdOp
from tileops._ops.sequence_modeling.engram_decode import EngramDecodeFwdOp
from tileops.backend import BUILTIN
from workloads.numerics import compare_outputs
from workloads.sequence_modeling.engram import (
    EngramDecodeWorkload,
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


class EngramDecodeFixture(FixtureBase):
    PARAMS = [
        (
            "batch, d_mem, d, max_conv_len, conv_kernel_size, dilation, dtype, tune",
            [
                pytest.param(1, 512, 256, 12, 4, 3, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(1, 512, 256, 12, 4, 3, torch.bfloat16, False, marks=pytest.mark.smoke),
                pytest.param(17, 519, 256, 12, 4, 3, torch.float16, False, marks=pytest.mark.full),
                pytest.param(1, 512, 256, 1, 1, 1, torch.float16, False, marks=pytest.mark.full),
                pytest.param(4, 1024, 512, 20, 4, 5, torch.float16, True, marks=pytest.mark.full),
            ],
        ),
    ]


@EngramDecodeFixture
def test_engram_decode(batch, d_mem, d, max_conv_len, conv_kernel_size, dilation, dtype, tune):
    workload = EngramDecodeWorkload(
        batch, d_mem, d, max_conv_len, conv_kernel_size, dilation, dtype
    )
    op = EngramDecodeFwdOp(max_conv_len, conv_kernel_size, dilation)
    if tune:
        op.request_tune()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_engram_split_decode_left_pads_short_history():
    workload = EngramDecodeWorkload(1, 512, 256, 12, 4, 3, torch.float16, conv_len=5)
    e_t, h_t, state, *weights = workload.gen_inputs()
    op = EngramDecodeFwdOp(12, 4, 3, target=BUILTIN)
    inputs = (e_t, h_t, state, *weights)
    expected = workload.ref_program(
        e_t, h_t, F.pad(state, (0, 0, 12 - state.shape[1], 0)), *weights
    )
    compare_outputs(op(*inputs), expected, workload.verification(*inputs))
    assert [type(k) for k in op.iter_kernels()] == [EngramDecodeSplitKernel]


@pytest.mark.smoke
def test_engram_decode_multi_step():
    """Each step reads the state the previous step returned, from an empty history until every
    slot holds a returned value, through a dilated convolution."""
    max_conv_len, conv_kernel_size, dilation = 9, 4, 3
    # Large enough to move the norms of the small K and V projections.
    eps = 1e-2
    workload = EngramDecodeWorkload(
        2, 256, 256, max_conv_len, conv_kernel_size, dilation, torch.float16, eps, conv_len=0
    )
    _, _, state, *weights = workload.gen_inputs()
    op = EngramDecodeFwdOp(max_conv_len, conv_kernel_size, dilation, eps)
    for _ in range(max_conv_len + 1):
        e_t, h_t, *_ = workload.gen_inputs()
        inputs = (e_t, h_t, state, *weights)
        history = F.pad(state, (0, 0, max_conv_len - state.shape[1], 0))
        expected = workload.ref_program(e_t, h_t, history, *weights)
        y, state = op(*inputs)
        compare_outputs((y, state), expected, workload.verification(*inputs))
