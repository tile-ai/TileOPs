from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.attention.gqa.parameters import (
    attention_scale,
    attention_window,
    score_softcap,
)
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.attention import (
    AttentionCall,
    GQAPagedFwdInterface,
)

__all__ = ["GQAPagedFwdOp"]


class GQAPagedFwdOp(Op):
    """Grouped-Query Attention (GQA) over a caller-owned paged KV cache.

    Packed queries cover prefill and decode, a request with no query token included. The op only
    reads the cache: append new tokens with ``PagedKVCacheWriteFwdOp`` first and pass the
    post-append ``cache_seqlens``. For a rotated cache, apply ``RoPEFwdOp`` at the token positions
    to the new Q and K before writing, and use ``pos_encoding_mode="none"``. A query row with no
    visible key returns zeros.

    Q and the cache share ``float16`` or ``bfloat16``, or the cache, and optionally Q, is
    ``float8_e4m3fn``. FP8 products and probabilities run in a 16-bit type, ``float16``
    with an FP8 query. Fused RoPE rotates the dequantized Q and K, rounded to the output
    dtype.

    On Hopper, fused RoPE may allocate up to 512 MiB per call, and FP8-query prefill
    retains up to 64 MiB per call shape and stream; under CUDA Graph capture the graph
    pool holds this storage. Choosing and preparing this path needs no host readback, so
    device lengths stay live graph-replay inputs. Preparation writes only live cache pages,
    including the last page's padding. Well-formed ``cu_seqlens_q`` and in-range ``block_table`` and
    ``cache_seqlens`` are the caller's obligation unless ``validate_inputs=True``.
    """

    contraction_dtype_from = "q"

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"gqa_paged": GQAPagedFwdInterface}

    def roofline_data_terms(self) -> "dict[str, int]":
        """The cached tokens this call's lengths name, which its flops follow, and the
        counts its bytes follow (``gqa_paged_read_terms``)."""
        from tileops._perf.formulas import gqa_paged_read_terms

        call = self.last_call
        return {
            "cached_tokens": sum(call.metadata_values("cache_seqlens")),
            **gqa_paged_read_terms(call),
        }

    def __init__(
        self,
        is_causal: bool = False,
        window_size_left: int = -1,
        window_size_right: int = -1,
        sm_scale: float | None = None,
        softcap: float | None = None,
        out_dtype: torch.dtype | None = None,
        pos_encoding_mode: str = "none",
        rotary_dim: int | None = None,
        rope_layout: str = "neox",
        *,
        validate_inputs: bool = False,
        target: Target = None,
    ) -> None:
        """Configure paged GQA semantics without owning or mutating the cache.

        Args:
            is_causal: Apply a bottom-right-aligned causal mask per request. Default
                ``False``, as in flash-attn.
            window_size_left: Visible keys to the left; ``-1`` is unlimited.
            window_size_right: Visible keys to the right; ``-1`` is unlimited.
            sm_scale: Score scale, or ``None`` for ``1 / sqrt(D)``, ``D`` the head
                dimension of ``q`` and the keys.
            softcap: Positive score cap; ``None`` or zero disables it.
            out_dtype: Output dtype, inferred from the input when omitted.
            pos_encoding_mode: ``"none"`` or ``"rope"``.
            rotary_dim: Even rotated width; ``None`` uses the full head dimension.
            rope_layout: ``"neox"`` or ``"interleaved"``.
            validate_inputs: Check on the CPU that ``cu_seqlens_q`` starts at 0, never decreases
                and ends at the query token count, and that ``block_table`` and
                ``cache_seqlens`` lie in their manifest ranges.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.is_causal = is_causal
        self.sm_scale = sm_scale
        self.softcap = score_softcap(softcap)
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.out_dtype = out_dtype
        self.pos_encoding_mode = pos_encoding_mode
        self.rotary_dim = rotary_dim
        self.rope_layout = rope_layout
        self.validate_inputs = validate_inputs
        super().__init__(target=target)

    def _paged_call(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        block_table: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> AttentionCall:
        """State what one paged call is, for selection to filter against.

        Device offsets stay runtime data. Only a single request is provably uniform
        from shapes; total tokens / batch never establishes per-request lengths.
        """
        _, heads, dim = q.shape
        num_pages, page_size, heads_kv, _ = k_cache.shape
        batch, max_pages_per_req = block_table.shape
        # A request caches its queries, and at most the pages its table row holds.
        positions = max_pages_per_req * page_size
        return AttentionCall(
            # The type the call computes and returns in: an FP8 query names it.
            dtype=self.out_dtype or q.dtype,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            dim=dim,
            max_seqlen_q=q.shape[0],
            seqlen_kv=num_pages * page_size,
            page_size=page_size,
            max_pages_per_req=max_pages_per_req,
            is_causal=self.is_causal,
            sm_scale=attention_scale(dim, self.sm_scale),
            softcap=self.softcap,
            window_size_left=attention_window(self.window_size_left, positions),
            window_size_right=attention_window(self.window_size_right, positions),
            is_fp8=torch.float8_e4m3fn in (q.dtype, k_cache.dtype),
            is_uniform=batch == 1,
            cache_dtype=k_cache.dtype,
            query_dtype=q.dtype,
            per_request_kv_scale=k_scale is not None and k_scale.dim() == 2,
            has_sinks=sinks is not None,
            fuse_rope=self.pos_encoding_mode == "rope",
            max_position=rope_cos.shape[0] if rope_cos is not None else None,
            rotary_dim=self.rotary_dim or dim,
            rope_layout=self.rope_layout,
            device=q.device,
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run read-only paged GQA over packed Q and rank-4 KV pages.

        Args:
            q: Packed queries ``[total_q, heads, dim]``; the columns of a fused projection
                may be passed in place.
            k_cache: Key pages ``[num_pages, page_size, heads_kv, dim]``. K and V
                interleaved in one buffer are read in place when both caches share strides,
                channels are contiguous, token and head strides are multiples of 16 bytes
                and the page stride spans whole token rows; other layouts may be copied.
            v_cache: Value pages ``[num_pages, page_size, heads_kv, dim]``.
            block_table: Physical page of each request's logical page ``[batch, pages]``;
                it must cover each request's cache length.
            cache_seqlens: Each request's cached length, its query tokens included
                ``[batch]``.
            cu_seqlens_q: Request boundaries in the packed queries ``[batch + 1]``.
            q_scale: ``float32`` dequantization scale of an FP8 query
                ``[batch, heads_kv]``.
            k_scale: ``float32`` dequantization scale of an FP8 key cache, per tensor or
                ``[batch, heads_kv]``.
            v_scale: ``float32`` dequantization scale of an FP8 value cache, per tensor or
                ``[batch, heads_kv]``.
            rope_cos: Rotary cosine table when ``pos_encoding_mode="rope"``, at least
                ``max(cache_seqlens)`` rows.
            rope_sin: Rotary sine table when ``pos_encoding_mode="rope"``, at least
                ``max(cache_seqlens)`` rows.
            sinks: Optional ``float32`` logits ``[heads]``, added unscaled and uncapped to
                the softmax denominator only; ``-inf`` disables a sink and ``+inf`` zeroes
                the head's output.

        Returns:
            The attention output ``[total_q, heads, dim]``.
        """
        block_table, cache_seqlens, cu_seqlens_q = (
            t.contiguous() for t in (block_table, cache_seqlens, cu_seqlens_q)
        )
        inputs = (
            q,
            k_cache,
            v_cache,
            cache_seqlens,
            block_table,
            cu_seqlens_q,
            *(t.contiguous() if t is not None else None for t in (q_scale, k_scale, v_scale)),
            rope_cos.contiguous() if rope_cos is not None else None,
            rope_sin.contiguous() if rope_sin is not None else None,
            sinks.contiguous() if sinks is not None else None,
        )
        return self.kernel_for(
            "gqa_paged", lambda: self._paged_call(q, k_cache, block_table, k_scale, rope_cos, sinks)
        )(*inputs)
