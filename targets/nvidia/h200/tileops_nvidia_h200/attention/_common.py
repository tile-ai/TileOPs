"""What the attention kernels share: the calls they refuse and the arguments they build from."""

from typing import Any

import torch

from tileops.contracts.attention import AttentionCall

ATTENTION_DTYPES = (torch.float16, torch.bfloat16)


def check_head_groups(heads: int, heads_kv: int) -> None:
    """Raise ``ValueError`` unless *heads_kv* is positive and divides *heads*."""
    if heads_kv <= 0 or heads % heads_kv != 0:
        raise ValueError(f"heads ({heads}) must be a positive multiple of heads_kv ({heads_kv})")


def rope_args(call: AttentionCall) -> dict[str, Any]:
    """The fused-RoPE construction arguments the contiguous kernels take."""
    return {
        "fuse_rope": call.fuse_rope,
        "max_position": call.max_position if call.max_position is not None else 1,
        "rotary_dim": call.rotary_dim if call.rotary_dim is not None else 0,
        "rope_layout": call.rope_layout,
    }


def contiguous_args(call: AttentionCall) -> dict[str, Any]:
    """The construction arguments every contiguous kernel takes, its device included."""
    return {
        "batch": call.batch,
        "heads": call.heads,
        "heads_kv": call.heads_kv,
        "dim": call.dim,
        "dtype": call.dtype,
        "sm_scale": call.sm_scale,
        "softcap": call.softcap,
        "has_sinks": call.has_sinks,
        "device_index": call.device_index,
    }


def paged_args(call: AttentionCall) -> dict[str, Any]:
    """The construction arguments every paged GQA kernel takes, its device excluded."""
    return {
        "batch": call.batch,
        "heads": call.heads,
        "heads_kv": call.heads_kv,
        "dim": call.dim,
        "page_size": call.page_size,
        "max_pages_per_req": call.max_pages_per_req,
        "is_causal": call.is_causal,
        "dtype": call.dtype,
        "query_dtype": call.query_dtype or call.dtype,
        "per_request_kv_scale": call.per_request_kv_scale,
        "sm_scale": call.sm_scale,
        "softcap": call.softcap,
    }


def dense_decode_region(call: AttentionCall) -> bool:
    """The contiguous decode region: one query position, no window, not FP8."""
    return not call.is_fp8 and call.max_seqlen_q == 1 and not call.uses_sliding_window


def batch1_decode(
    call: AttentionCall, dtypes: tuple[torch.dtype, ...], dims: tuple[int, ...]
) -> bool:
    """Whether this is a batch-1 call in one of *dtypes* at one of *dims*, unsoftcapped, with
    1 to 64 query heads a KV head.
    """
    if not (call.batch == 1 and call.dtype in dtypes and call.dim in dims and call.softcap == 0.0):
        return False
    return call.whole_head_groups and 1 <= call.heads // call.heads_kv <= 64


def paged_decode_refusal(call: AttentionCall) -> str | None:
    """Why the paged-decode kernels cannot serve this call, or ``None`` when they can.

    They serve one query length shared by every request against a 16-bit cache of the query's
    dtype, with no window, sinks, RoPE or FP8.
    """
    if call.max_seqlen_q < 1 or not call.is_uniform:
        return "requires the same query length for every request"
    if call.dtype not in ATTENTION_DTYPES:
        return "requires float16 or bfloat16 Q"
    if call.cache_dtype != call.dtype:
        return "requires Q and KV to share a dtype"
    if call.is_fp8:
        return "does not serve FP8"
    if call.uses_sliding_window:
        return "does not serve sliding windows"
    if call.has_sinks:
        return "does not serve attention sinks"
    if call.fuse_rope:
        return "does not serve RoPE"
    return None


def tensor_core_dim_refusal(call: AttentionCall) -> str | None:
    """The contiguous prefill and windowed kernels step the head dimension by one MMA
    k-slice.
    """
    return None if call.dim % 16 == 0 else "requires head dimension a multiple of 16"


def nonpositive_scale_refusal(call: AttentionCall) -> str | None:
    """Why a kernel that needs a positive score scale cannot serve this call, or ``None``."""
    if call.sm_scale is not None and call.sm_scale <= 0.0:
        return f"requires a positive sm_scale, got {call.sm_scale}"
    return None
