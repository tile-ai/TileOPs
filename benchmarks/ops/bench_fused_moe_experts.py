"""Expert MLPs against vLLM Triton, FlashInfer CUTLASS and the staged pipeline."""

import pytest
import torch

from benchmarks.moe_baselines import (
    flashinfer_experts,
    flashinfer_experts_skip_reason,
    vllm_experts,
)
from tileops.moe import (
    ContiguousLayoutSpec,
    FusedMoEExpertsFwdOp,
    IndexedExpertMLPFwdOp,
    MoEGroupedGEMMFwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
    RoutingEpilogueSpec,
)
from tileops.validation import api as bench


def _routed(inputs: tuple, callables: dict) -> dict:
    """Each callable bound to the routed inputs.

    Absent trailing biases (``b_gate_up``, ``b_down``) are dropped, so a bias-free row calls
    the library entry points with its five routed arguments.
    """
    args = inputs
    while args and args[-1] is None:
        args = args[:-1]
    return {name: bench.Implementation(run=fn, args=args) for name, fn in callables.items()}


@pytest.mark.parametrize("case", bench.cases(FusedMoEExpertsFwdOp))
def test_moe_experts_bench(case) -> None:
    hidden, w1, w2, _, topk_ids, b_gate_up, b_down = case.inputs
    experts = FusedMoEExpertsFwdOp(**case.arguments)
    scale = experts.routed_scaling_factor

    def scaled(fn):
        # Neither library takes the routing scale; it is applied to their result.
        return fn if scale == 1.0 else lambda *args: fn(*args) * scale

    implementations = {"vllm-triton": scaled(vllm_experts(experts.activation))}
    reason = flashinfer_experts_skip_reason(hidden, w2, b_gate_up, b_down)
    if reason is None:
        implementations["flashinfer-cutlass"] = scaled(
            flashinfer_experts(hidden, w1, w2, topk_ids.shape[-1], experts.activation, b_gate_up)
        )
    else:
        print(f"  [skip] flashinfer-cutlass: {reason}")
    bench.Runner(experts, case).compare(_routed(case.inputs, implementations))


@pytest.mark.parametrize("case", bench.cases(IndexedExpertMLPFwdOp))
def test_indexed_expert_mlp_bench(case) -> None:
    hidden, w1, w2, _, topk_ids = case.inputs
    indexed = IndexedExpertMLPFwdOp(**case.arguments)

    # The staged pipeline is what the composite runs on every other shape, so it is the
    # comparator the indexed path has to beat.
    layout = ContiguousLayoutSpec.tight_physical_psum()
    pre = MoEPrePermuteWithScalesFwdOp(layout, num_local_experts=w1.shape[0])
    gate_up = MoEGroupedGEMMFwdOp(layout, activation="silu_and_mul")
    down = MoEGroupedGEMMFwdOp(layout)
    epilogue = RoutingEpilogueSpec(routed_scaling_factor=indexed.routed_scaling_factor)
    post = MoEPostPermuteFwdOp(layout, epilogue)
    staged_output = torch.empty_like(hidden)

    def _staged_fn(hidden, w1, w2, topk_weights, topk_ids):
        expert_input, physical_ends, inverse = pre(hidden, topk_ids)[:3]
        expert_output = down(gate_up(expert_input, w1, physical_ends), w2, physical_ends)
        post(expert_output, topk_weights, inverse, out=staged_output)
        return staged_output

    vllm = vllm_experts()

    def vllm_fn(hidden, w1, w2, topk_weights, topk_ids):
        return vllm(hidden, w1, w2, topk_weights, topk_ids) * indexed.routed_scaling_factor

    implementations = {"staged": _staged_fn, "vllm-triton": vllm_fn}
    reason = flashinfer_experts_skip_reason(hidden, w2)
    if reason is None:
        cutlass = flashinfer_experts(hidden, w1, w2, topk_ids.shape[-1], "silu_and_mul")

        def cutlass_fn(hidden, w1, w2, topk_weights, topk_ids):
            return cutlass(hidden, w1, w2, topk_weights, topk_ids) * indexed.routed_scaling_factor

        implementations["flashinfer-cutlass"] = cutlass_fn
    else:
        print(f"  [skip] flashinfer-cutlass: {reason}")
    bench.Runner(indexed, case).compare(_routed(case.inputs, implementations))
