"""Benchmark the block-scaled FP8 M-grouped GEMM against DeepGEMM's masked and contiguous
kernels, and on tight contiguous rows against vLLM's Triton fused-MoE GEMM.

DeepGEMM's contiguous kernel reads runs aligned to its tile height, so tight rows take
``vllm``: the Triton GEMM vLLM's ``fused_experts`` runs for FP8 weights under 128 x 128 block
scales, on the same e4m3 rows, scales and weights. Its config is the one vLLM picks for a
token count and top-k whose routes make the case's rows; the rows do not say which, so of
the configs every such count picks, the fastest, found once outside the timed call. Its
routing table is built once, outside the timed call, as vLLM's fused-MoE path builds it once
for both projections.

Every comparator is checked against the workload's reference on each expert's valid rows only,
which is all the op defines; the rows past a count, and an aligned run's padding, are undefined
for any of them.
"""

import pytest
import torch

from benchmarks.baselines import (
    DEEPGEMM_TAG,
    VLLM_TAG,
    deepgemm_module,
    deepgemm_op,
    vllm_op,
)
from tileops.moe import MoEGroupedGEMMFP8FwdOp
from tileops.validation import api as bench
from tileops.validation.workloads.moe import valid_rows


def _deepgemm_masked(case) -> bench.Implementation:
    """``deep_gemm.m_grouped_fp8_gemm_nt_masked`` on the case's tensors.

    Its SM90 kernel reads ``a_scale`` M-major with TMA-aligned rows, and converts any other
    layout on every call; the conversion is done once here, outside the timer, as a caller
    holding scales in that layout would. ``expected_m`` is the rounded mean valid count, the
    hint its tile heuristic takes, read once off the metadata. The output is a private
    buffer the call overwrites.
    """
    deep_gemm = deepgemm_module()

    gemm = deepgemm_op("m_grouped_fp8_gemm_nt_masked")
    a, a_scale, b, b_scale, masked_m = case.inputs
    a_scale_mn_major = deep_gemm.get_mn_major_tma_aligned_tensor(a_scale)
    expected_m = round(masked_m.float().mean().item())
    out = torch.empty(*a.shape[:-1], b.shape[1], dtype=torch.bfloat16, device=a.device)

    def run(a_, a_scale_, b_, b_scale_, masked_m_):
        gemm((a_, a_scale_), (b_, b_scale_), out, masked_m_, expected_m)
        return out

    return bench.Implementation(run=run, args=(a, a_scale_mn_major, b, b_scale, masked_m))


def _deepgemm_contiguous(case) -> bench.Implementation:
    """Convert scales and trailing padding ids for DeepGEMM outside the timed call."""
    deep_gemm = deepgemm_module()

    gemm = deepgemm_op("m_grouped_fp8_gemm_nt_contiguous")
    a, a_scale, b, b_scale, expert_ids = case.inputs
    a_scale_mn_major = deep_gemm.get_mn_major_tma_aligned_tensor(a_scale)
    m_indices = torch.where(expert_ids < b.shape[0], expert_ids, -1)
    out = torch.empty(a.shape[0], b.shape[1], dtype=torch.bfloat16, device=a.device)

    def run(a_, a_scale_, b_, b_scale_, m_indices_):
        gemm((a_, a_scale_), (b_, b_scale_), out, m_indices_)
        return out

    return bench.Implementation(run=run, args=(a, a_scale_mn_major, b, b_scale, m_indices))


def _vllm_triton(case) -> bench.Implementation:
    """vLLM's Triton fused-MoE GEMM on tight contiguous rows, one route a row."""
    fused_moe = "model_executor.layers.fused_moe.fused_moe"
    gemm = vllm_op("invoke_fused_moe_triton_kernel", fused_moe)
    optimal_config = vllm_op("try_get_optimal_moe_config", fused_moe)
    moe_align_block_size = vllm_op(
        "moe_align_block_size", "model_executor.layers.fused_moe.moe_align_block_size"
    )
    import triton.language as tl

    a, a_scale, b, b_scale, metadata = case.inputs
    num_experts, n, k = b.shape
    rows = a.shape[0]
    # physical_psum metadata holds each expert's end row; a row past every run is no expert's.
    row = torch.arange(rows, device=a.device, dtype=metadata.dtype)
    owners = torch.searchsorted(metadata.contiguous(), row, right=True)
    owned = valid_rows(case.arguments["layout"], metadata, rows, num_experts)
    ids = torch.where(owned, owners, num_experts).to(torch.int32).view(rows, 1)
    block = [128, 128]
    # vLLM picks by its call's token count, its top-k and its two projections' shapes, gate-up
    # [E, 2I, H] and down [E, H, I]: this GEMM is either one.
    pairs = (((num_experts, n, k), (num_experts, k, n // 2)), ((num_experts, 2 * k, n), b.shape))
    picks = {
        tuple(sorted(c.items())): c
        for w1, w2 in pairs
        for top_k in range(1, rows + 1)
        if rows % top_k == 0
        for c in [optimal_config(w1, tuple(w2), top_k, "fp8_w8a8", rows // top_k, block)]
    }
    out = torch.empty(rows, 1, n, dtype=torch.bfloat16, device=a.device)

    def program(config):
        sorted_ids, expert_ids, padded = moe_align_block_size(
            ids, config["BLOCK_SIZE_M"], num_experts, ignore_invalid_experts=True
        )
        return lambda a_, a_scale_, b_, b_scale_: launch(
            a_, a_scale_, b_, b_scale_, config, sorted_ids, expert_ids, padded
        )

    def launch(a_, a_scale_, b_, b_scale_, config, sorted_ids, expert_ids, padded):
        gemm(
            a_,
            b_,
            out,
            a_scale_,
            b_scale_,
            None,
            sorted_ids,
            expert_ids,
            padded,
            mul_routed_weight=False,
            top_k=1,
            config=config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            block_shape=block,
        )
        return out.view(rows, n)

    def seconds(run) -> float:
        run(a, a_scale, b, b_scale)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            run(a, a_scale, b, b_scale)
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    run = min((program(c) for c in picks.values()), key=seconds)
    return bench.Implementation(run=run, args=(a, a_scale, b, b_scale))


@pytest.mark.parametrize("case", bench.cases(MoEGroupedGEMMFP8FwdOp))
def test_moe_grouped_gemm_fp8_bench(case) -> None:
    op = MoEGroupedGEMMFP8FwdOp(**case.arguments)
    if op.layout.kind == "masked":
        baselines = {DEEPGEMM_TAG: _deepgemm_masked(case)}
    elif op.layout.packing.value == "tight":
        baselines = {VLLM_TAG: _vllm_triton(case)}
    else:
        baselines = {DEEPGEMM_TAG: _deepgemm_contiguous(case)}
    bench.Runner(op, case).compare(baselines)
