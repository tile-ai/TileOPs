"""Benchmark TileOPs DeepSeek sparse-attention (DSA) decode, against FlashMLA and PyTorch."""

import pytest
import torch

from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference, vllm_op
from tileops.attention import DSADenseFwdOp
from tileops.validation import api as bench
from tileops.validation.workloads.attention.dsa import DSADecodeCall


def _torch_sdpa_dsa(workload: DSADecodeCall):
    """SDPA over the selection ``ref_program`` masks, or None for a row it cannot serve.

    Same computation, without the reference's float32 upcast and materialized score
    tensor. A single kv head lets the mask and the cache broadcast over the query heads.
    """
    if workload.heads_kv != 1 or workload.call.present("attn_sink"):
        return None

    def fn(q, kv, indices, attn_sink=None):
        b, sq, h, dim_q = q.shape
        sk = kv.shape[1]
        dim = workload.dim
        mask = workload.selection_mask(indices).expand(b, h, sq, sk)
        k = kv.permute(0, 2, 1, 3).expand(b, h, sk, dim_q)
        v = kv[..., :dim].permute(0, 2, 1, 3).expand(b, h, sk, dim)
        out = torch.nn.functional.scaled_dot_product_attention(
            q.permute(0, 2, 1, 3),
            k,
            v,
            attn_mask=mask,
            scale=workload.sm_scale if workload.sm_scale is not None else dim_q**-0.5,
        )
        return out.permute(0, 2, 1, 3).reshape(b, sq, h, dim).to(q.dtype)

    return fn


def _torch_gather_dsa(workload: DSADecodeCall):
    """Dense attention over only the gathered selection, or None when it buys nothing.

    Gathering beats masking only where the selection is smaller than the cache.
    """
    if (
        workload.heads_kv != 1
        or workload.topk >= workload.seq_len_kv
        or workload.call.present("attn_sink")
    ):
        return None

    def fn(q, kv, indices, attn_sink=None):
        b, sq, h, dim_q = q.shape
        sk = kv.shape[1]
        dim, topk = workload.dim, indices.shape[-1]
        idx = indices.transpose(1, 2).clamp(max=sk - 1).long()
        valid = torch.gather(workload.selection_mask(indices), 3, idx)
        gathered = torch.gather(
            kv.squeeze(2), 1, idx.reshape(b, sq * topk, 1).expand(-1, -1, dim_q)
        ).view(b, sq, topk, dim_q)
        scale = workload.sm_scale if workload.sm_scale is not None else dim_q**-0.5
        scores = torch.einsum("bhqd,bqkd->bhqk", q.permute(0, 2, 1, 3), gathered)
        probs = scores.float().mul(scale).masked_fill(~valid, float("-inf")).softmax(-1)
        out = torch.einsum("bhqk,bqkd->bhqd", probs.to(kv.dtype), gathered[..., :dim])
        return out.permute(0, 2, 1, 3).reshape(b, sq, h, dim).to(q.dtype)

    return fn


def _flashmla_sparse(workload: DSADecodeCall, inputs: tuple) -> bench.Implementation:
    """vLLM's FlashMLA sparse prefill, one launch over the batch's kv rows laid end to end.

    Its indices name rows of that flat kv, -1 for a slot the op skips, padded with -1 to the
    multiple of 128 FlashMLA takes; they are built here, outside the timed call.
    """
    run = vllm_op("flash_mla_sparse_fwd", "v1.attention.ops.flashmla")
    q, kv, indices, *sink = inputs
    b, sq, h, dim_q = q.shape
    sk, g = kv.shape[1], kv.shape[2]
    scale = workload.sm_scale if workload.sm_scale is not None else dim_q**-0.5
    valid = (indices >= 0) & (indices < sk)
    if workload.is_causal:
        query_pos = torch.arange(sq, device=q.device) + workload.q_start_index_s
        valid &= (
            indices * workload.stride_kv + workload.stride_kv - 1 <= query_pos[None, :, None, None]
        )
    rows = indices + sk * torch.arange(b, device=q.device, dtype=indices.dtype).view(b, 1, 1, 1)
    rows = torch.nn.functional.pad(
        rows.masked_fill(~valid, -1), (0, -rows.shape[-1] % 128), value=-1
    )
    out_shape = (b, sq, h, workload.dim)

    def fn(q, kv, rows, attn_sink=None):
        return run(q, kv, rows, scale, d_v=workload.dim, attn_sink=attn_sink)[0].view(out_shape)

    return bench.Implementation(
        run=fn,
        args=(q.view(b * sq, h, dim_q), kv.view(b * sk, g, dim_q), rows.view(b * sq, g, -1), *sink),
    )


@pytest.mark.parametrize("case", bench.cases(DSADenseFwdOp))
def test_dsa_decode_bench(case) -> None:
    workload = case.workload
    op = DSADenseFwdOp(**case.arguments)
    if workload.dtype == torch.bfloat16:
        implementations = {"flashmla": _flashmla_sparse(workload, case.inputs)}
    else:
        implementations = {
            "torch-ref": case.reference,
            TORCH_COMPILE_TAG: compiled_reference(case.reference),
        }
        sdpa_fn = _torch_sdpa_dsa(workload)
        if sdpa_fn is not None:
            implementations["torch-sdpa"] = sdpa_fn
        gather_fn = _torch_gather_dsa(workload)
        if gather_fn is not None:
            implementations["torch-gather"] = gather_fn
    bench.Runner(op, case).compare(implementations)
