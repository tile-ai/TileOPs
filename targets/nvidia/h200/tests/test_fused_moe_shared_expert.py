"""The H200 kernels behind fused_moe_shared_expert calls: selection, tuning and internals."""

import pytest
import torch
from gemm_template_helpers import (
    assert_swept,
    count_tuning_readings,
)

from tests.ops.fused_moe_shared_expert_helpers import shared_expert_workload
from tests.tuning_stubs import FAIL_ON_SKIPPED_CANDIDATE
from tests.workload_test_base import add_kernel, check
from tileops._ops.moe import FusedMoESharedExpertFwdOp, SharedExpertMLPFwdOp
from tileops.contracts.gemm import GEMMCall
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.moe import SharedExpertMLPWorkload
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.gemm.dense import GEMMTMAKernel
from tileops_nvidia_h200.moe.shared_expert_mlp import SharedExpertMLPKernel


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "tokens, tune",
    [
        pytest.param(1024, False, marks=pytest.mark.smoke, id="untuned"),
        pytest.param(1024, True, marks=pytest.mark.full, id="tuned"),
        # Gate/up runs unfused, so every candidate also launches SiLU-and-multiply on its tile.
        pytest.param(4096, True, marks=pytest.mark.nightly, id="separate-tuned"),
    ],
)
@FAIL_ON_SKIPPED_CANDIDATE
def test_the_shared_expert_runs_the_dense_template_past_its_threshold_tuned(
    monkeypatch, tokens, tune
):
    """Untuned, a shared expert whose GEMMs both run on the dense template times no candidate;
    in tuned mode it times every tile both take and publishes one, whose output still meets the
    reference."""
    readings = count_tuning_readings(monkeypatch)
    workload = SharedExpertMLPWorkload(
        manifest_call("SharedExpertMLPFwdOp", {"D": "bfloat16"}, T=tokens, H=256, S=512)
    )
    op = SharedExpertMLPFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert_swept(kernel, readings, tune)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_a_published_threshold_decomposes_the_next_call_again():
    """``template_min_m`` decides which GEMMs the expert runs, so publishing it decomposes the
    next call from the new value."""
    workload = SharedExpertMLPWorkload(
        manifest_call("SharedExpertMLPFwdOp", {"D": "bfloat16"}, T=1024, H=256, S=512)
    )
    op = SharedExpertMLPFwdOp()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = op.iter_kernels()
    (templated,) = kernel._generation.programs.values()
    kernel.config = {**kernel.config, "template_min_m": 2048}
    check(workload, op, *inputs)
    decomposed = [p for p in kernel._generation.programs.values() if isinstance(p, tuple)]
    assert [type(k) for k in decomposed[0][:2]] != [type(k) for k in templated[:2]]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "tokens, hidden, ffn",
    [
        # The selector serves the down GEMM with the stream tile.
        pytest.param(70, 8456, 1048, marks=pytest.mark.smoke, id="stream"),
        # The selector serves the down GEMM with a two-tile fill cluster, which a 128-row
        # tile cannot launch.
        pytest.param(100, 2048, 1024, marks=pytest.mark.full, id="fill-cluster"),
    ],
)
def test_a_published_tile_runs_as_the_basic_gemm_it_states(tokens, hidden, ffn):
    """A published GEMM tile naming no structure runs each dense GEMM as that basic tile, also
    one the selector serves with a config outside the basic schema on a 132-SM H200."""
    workload = SharedExpertMLPWorkload(
        manifest_call("SharedExpertMLPFwdOp", {"D": "bfloat16"}, T=tokens, H=hidden, S=ffn)
    )
    op = SharedExpertMLPFwdOp()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    (kernel,) = op.iter_kernels()
    (selected,) = [p for p in kernel._generation.programs.values() if isinstance(p, tuple)]
    call = GEMMCall(
        m=tokens, n=hidden, k=ffn, dtype=torch.bfloat16, trans_b=True, device=run_device()
    )
    basic_keys = GEMMTMAKernel._MODAL_CONFIG.keys()
    if call.calibration == "h200" and call.sm_count == 132:
        assert selected[1].config.keys() != basic_keys
    tile = {"block_m": 128, "block_n": 64, "block_k": 64, "num_stages": 4}
    kernel.config = {**kernel.config, **tile}
    check(workload, op, *inputs)
    (published,) = [p for p in kernel._generation.programs.values() if isinstance(p, tuple)]
    for gemm in published[:2]:
        assert gemm.config.keys() == basic_keys
        assert {key: gemm.config[key] for key in tile} == tile


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_a_replaced_shared_expert_kernel_is_the_one_built(monkeypatch):
    """An implementation registered for the shared half's sub-op is the one built."""
    built = []

    class Replacement(SharedExpertMLPKernel):
        preferred_over = frozenset({"shared_expert_mlp"})

        def __init__(self, **kwargs):
            built.append(kwargs)
            super().__init__(**kwargs)

    T, E, K, H, F, F_s = 32, 8, 2, 64, 32, 16
    add_kernel(monkeypatch, SharedExpertMLPFwdOp, "shared_expert_mlp_replacement", Replacement)
    op = FusedMoESharedExpertFwdOp(top_k=K)

    op(*shared_expert_workload(T, E, K, H, F, S=F_s).gen_inputs())
    assert built, "the replacement was never constructed"
