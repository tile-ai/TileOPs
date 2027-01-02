"""Tests for FusedMoESharedExpertFwdOp, FusedMoE with a shared expert."""

import pytest
import torch

from tests.ops.fused_moe_shared_expert_helpers import shared_expert_workload
from tests.workload_test_base import check
from tileops._ops.moe import FusedMoESharedExpertFwdOp, SharedExpertMLPFwdOp
from tileops._ops.moe.fused_moe import FusedMoEFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.moe import FusedMoESharedExpertWorkload, SharedExpertMLPWorkload
from tileops.validation.workloads.workload_base import manifest_call


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_the_shared_expert_matches_its_reference(dtype):
    workload = SharedExpertMLPWorkload(
        manifest_call("SharedExpertMLPFwdOp", {"D": dtype}, T=32, H=256, S=128)
    )
    inputs = workload.gen_inputs()
    check(workload, SharedExpertMLPFwdOp(), *inputs)


@pytest.mark.sm90
@pytest.mark.parametrize(
    "tokens, hidden, ffn, dtype",
    [
        # Fused gate/up on 192-wide tiles; the down GEMM on 224-wide tiles staged in halves.
        pytest.param(1024, 256, 512, "bfloat16", marks=pytest.mark.smoke, id="fused-gate-up"),
        # Fused gate/up on 192-wide tiles over three waves, the last row and column tiles
        # ragged.
        pytest.param(600, 256, 7384, "float16", marks=pytest.mark.smoke, id="fused-waves-ragged"),
        # Separate gate/up on 256-wide tiles.
        pytest.param(4096, 256, 512, "bfloat16", marks=pytest.mark.full, id="separate"),
        # Separate gate/up over more than one wave.
        pytest.param(4096, 256, 2048, "bfloat16", marks=pytest.mark.full, id="separate-two-waves"),
        # An expert narrower than the model: only the gate/up GEMM, fused on 224-wide tiles,
        # on the template.
        pytest.param(512, 512, 256, "float16", marks=pytest.mark.full, id="narrow-expert"),
        # An expert width the fused epilogue cannot store keeps the separate activation.
        pytest.param(
            512, 1024, 1020, "bfloat16", marks=pytest.mark.full, id="narrow-expert-unfusable"
        ),
    ],
)
def test_shared_expert_matches_the_reference_at_many_tokens(tokens, hidden, ffn, dtype):
    """Many tokens through experts wider and narrower than the model match the reference,
    with token counts and widths that are not powers of two among them."""
    workload = SharedExpertMLPWorkload(
        manifest_call("SharedExpertMLPFwdOp", {"D": dtype}, T=tokens, H=hidden, S=ffn)
    )
    op = SharedExpertMLPFwdOp()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "hidden, ffn",
    [
        pytest.param(2048, 1408, marks=pytest.mark.smoke, id="fused-gate-up"),
        pytest.param(1024, 6144, marks=pytest.mark.full, id="down"),
    ],
)
def test_the_shared_expert_splits_k_at_32_tokens(hidden, ffn):
    """At 32 tokens a long contraction runs split over K: the gate/up product fused with
    its activation, or the down product on the calibrated small-M band."""
    workload = SharedExpertMLPWorkload(
        manifest_call("SharedExpertMLPFwdOp", {"D": "bfloat16"}, T=32, H=hidden, S=ffn)
    )
    check(workload, SharedExpertMLPFwdOp(), *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "num_tokens",
    [pytest.param(32, marks=pytest.mark.smoke), pytest.param(512, marks=pytest.mark.full)],
)
def test_fused_moe_shared_expert_basic(num_tokens):
    """Both halves meet the reference, and the routed half is FusedMoE's output."""
    K = 2
    workload = shared_expert_workload(num_tokens, 8, K, 64, 32, S=16)
    inputs = workload.gen_inputs()
    op = FusedMoESharedExpertFwdOp(**workload.arguments())
    check(workload, op, *inputs)

    _, routed_out = op(*inputs)
    assert torch.equal(routed_out, FusedMoEFwdOp(top_k=K)(*inputs[:4]))


@pytest.mark.smoke
def test_fused_moe_shared_expert_none():
    """Without the shared weights, shared_out is None."""
    T, E, K, H, F = 16, 4, 2, 32, 16
    workload = shared_expert_workload(T, E, K, H, F)
    shared_out, routed_out = FusedMoESharedExpertFwdOp(top_k=K)(*workload.gen_inputs())

    assert shared_out is None
    assert routed_out.shape == (T, H)


@pytest.mark.smoke
def test_fused_moe_shared_expert_refuses_swigluoai():
    """The shared expert computes silu_and_mul and takes no expert bias, so the routed
    experts' gpt-oss activation is refused at construction."""
    with pytest.raises(ValueError, match="swigluoai"):
        FusedMoESharedExpertFwdOp(top_k=2, activation="swigluoai")


@pytest.mark.smoke
def test_the_shared_expert_refuses_a_non_silu_activation():
    """The shared-expert kernel applies silu_and_mul; with gelu routed experts the two halves
    would disagree, so a call passing the shared weights is refused."""
    T, E, H, F, S = 4, 4, 128, 128, 128
    op = FusedMoESharedExpertFwdOp(2, activation="gelu_and_mul")
    hidden, gating, w_gate_up, w_down, *_ = shared_expert_workload(T, E, 2, H, F).gen_inputs()
    args = (
        hidden,
        gating,
        w_gate_up,
        w_down,
        None,
        torch.randn(2 * S, H, dtype=torch.bfloat16, device=run_device()),
        torch.randn(H, S, dtype=torch.bfloat16, device=run_device()),
    )
    with pytest.raises(ValueError, match="silu_and_mul"):
        op(*args)


@pytest.mark.smoke
def test_fused_moe_shared_expert_tp():
    """Each rank's shared output is its shard's partial sum, and the routed output does not
    depend on the rank."""
    K = 2
    for tp_rank in range(2):
        workload = shared_expert_workload(32, 8, K, 64, 32, S=16, tp_size=2, tp_rank=tp_rank)
        inputs = workload.gen_inputs()
        op = FusedMoESharedExpertFwdOp(**workload.arguments())
        check(workload, op, *inputs)

        _, routed_out = op(*inputs)
        assert torch.equal(routed_out, FusedMoEFwdOp(top_k=K)(*inputs[:4]))


@pytest.mark.smoke
def test_fused_moe_shared_expert_tp_rejects_local_shards():
    """TP contract: the op shards complete weights itself, so a TP-local shard paired with a
    complete weight disagrees on the shared width and is refused."""
    T, E, K, H, F, F_s, tp_size = 32, 8, 2, 64, 32, 16, 2
    op = FusedMoESharedExpertFwdOp(top_k=K, tp_size=tp_size, tp_rank=0)
    hidden, gating, w_gate_up, w_down, *_ = shared_expert_workload(T, E, K, H, F).gen_inputs()

    def weight(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=run_device())

    shard = F_s // tp_size
    for gate_up, down in (
        (weight(2 * shard, H), weight(H, F_s)),
        (weight(2 * F_s, H), weight(H, shard)),
    ):
        with pytest.raises(ValueError, match="shared_w"):
            op(hidden, gating, w_gate_up, w_down, shared_w_gate_up=gate_up, shared_w_down=down)


@pytest.mark.smoke
def test_grouped_routing_with_the_shared_expert() -> None:
    """DeepSeek-V3 grouped routing with the shared expert scales only the routed output, once."""
    call = manifest_call(
        "FusedMoESharedExpertFwdOp",
        {"D": "bfloat16"},
        T=32,
        E=256,
        H=64,
        F=32,
        S=32,
        top_k=8,
        num_expert_group=8,
        topk_group=4,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        some=["correction_bias", "shared_w_gate_up", "shared_w_down"],
    )
    workload = FusedMoESharedExpertWorkload(call)
    op = FusedMoESharedExpertFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs())
