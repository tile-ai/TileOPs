"""Benchmark for the per-row top-k and top-p logit mask op."""

import pytest
import torch

from benchmarks.baselines import (
    FLASHINFER_TAG,
    TORCH_COMPILE_TAG,
    VLLM_TAG,
    compiled_reference,
    flashinfer_op,
    private_float32_logits,
    vllm_op,
)
from tileops.sampling import TopKTopPMaskFwdOp
from tileops.validation import api as bench
from tileops.validation.api import private_inputs


@pytest.mark.parametrize("case", bench.cases(TopKTopPMaskFwdOp))
def test_top_k_top_p_mask_bench(case) -> None:
    logits, k, p = case.inputs
    op = TopKTopPMaskFwdOp(**case.arguments)
    implementations = {
        "torch-ref": case.reference,
        TORCH_COMPILE_TAG: compiled_reference(case.reference),
    }
    if p is None:
        implementations[FLASHINFER_TAG] = bench.Implementation(
            run=flashinfer_op("sampling.top_k_mask_logits"), args=(logits, k)
        )
        apply_top_k_only = vllm_op("apply_top_k_only", "v1.sample.ops.topk_topp_sampler")
        # vllm masks the logits in place.
        implementations[VLLM_TAG] = private_inputs(
            apply_top_k_only, (logits, k.clamp(max=logits.shape[-1])), 0
        )
        bench.Runner(op, case).compare(implementations)
        return
    apply_top_k_top_p = vllm_op("apply_top_k_top_p", "v1.sample.ops.topk_topp_sampler")

    def vllm_mask(
        vllm_logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor
    ) -> torch.Tensor:
        k = None if k is None else k.clamp(max=logits.shape[-1])
        return apply_top_k_top_p(vllm_logits, k, p).to(logits.dtype)

    implementations[VLLM_TAG] = private_float32_logits(
        vllm_mask,
        logits,
        k,
        p,
        noncomparable_reason="vendor approximates the mask boundary beyond the workload contract",
    )
    bench.Runner(op, case).compare(implementations)
