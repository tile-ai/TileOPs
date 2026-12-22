"""Causal GQA over a paged KV cache with a sigmoid-gated output, and its loader."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch

from tileops.models._components.step import Step

__all__ = [
    "GatedAttention",
    "GatedAttentionConfig",
    "load_gated_attention",
    "project_qkv",
    "stack_gated_attention",
]


class GatedAttentionConfig(Protocol):
    """The config fields that size a gated attention layer."""

    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int


def project_qkv(
    gemm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    proj: torch.Tensor,
    qkv_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` projected by ``proj``, split into its first ``qkv_rows`` columns and the rest."""
    if x.shape[0] == 1:
        return gemm(x, proj).split([qkv_rows, proj.shape[0] - qkv_rows], dim=-1)
    return gemm(x, proj[:qkv_rows]), gemm(x, proj[qkv_rows:])


class GatedAttention:
    """Causal GQA over a paged KV cache, its output gated by ``sigmoid(gate)``.

    ``qkv_gate_proj`` stacks the q rows of HF's ``q_proj`` (the first half of each head's
    rows), then ``k_proj`` and ``v_proj``, then the gate rows (the second half of each head's
    rows of ``q_proj``). A one-token call projects all of them in one product, whose q, k and
    v part is contiguous; a longer one projects q, k and v apart from the gate, as the q and
    k norm rewrites them in place and takes them contiguous.

    A call reads the model's ops ``gemm``, ``qk_norm_rope``, ``kv_write``, ``attention``,
    ``sigmoid`` and ``mul``.
    """

    def __init__(self, cfg: GatedAttentionConfig, max_seq_len: int, device: torch.device) -> None:
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.qkv_gate_proj: torch.Tensor
        self.q_norm: torch.Tensor
        self.k_norm: torch.Tensor
        self.o_proj: torch.Tensor
        # Rows of a KV-cache page. GQAPagedFwdOp's batch-1 decode kernel serves pages of 64 rows
        # or a multiple of 128, so a fixed page keeps decode on that kernel whatever max_seq_len is.
        page_size = 64
        pages = -(-max_seq_len // page_size)
        shape = (pages, page_size, self.kv_heads, self.head_dim)
        self.k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.v_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        self.block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)

    def __call__(self, ops: Any, x: torch.Tensor, step: Step) -> torch.Tensor:
        tokens = x.shape[0]
        h, hkv, d = self.heads, self.kv_heads, self.head_dim
        qkv_rows = (h + 2 * hkv) * d
        qkv, gate = project_qkv(ops.gemm, x, self.qkv_gate_proj, qkv_rows)
        ops.qk_norm_rope(qkv, self.q_norm, self.k_norm, step.cos_sin, step.positions)
        q, k, v = qkv.split([h * d, hkv * d, hkv * d], dim=-1)
        # The block table is the identity, so a token's cache slot is its position.
        ops.kv_write(
            k.view(tokens, hkv, d),
            v.view(tokens, hkv, d),
            self.k_cache,
            self.v_cache,
            step.positions[0],
        )
        o = ops.attention(
            q.view(tokens, h, d),
            self.k_cache,
            self.v_cache,
            self.block_table,
            step.cache_seqlens,
            step.cu_seqlens,
        )
        o = ops.mul(o.view(tokens, h * d), ops.sigmoid(gate))
        return ops.gemm(o, self.o_proj)


def load_gated_attention(
    layer: GatedAttention, t: dict[str, torch.Tensor], prefix: str = ""
) -> None:
    """Fill a gated attention layer from HF's tensors named ``<prefix><name>``."""
    layer.qkv_gate_proj = stack_gated_attention(
        t.pop(f"{prefix}q_proj.weight"),
        t.pop(f"{prefix}k_proj.weight"),
        t.pop(f"{prefix}v_proj.weight"),
        layer.heads,
        layer.head_dim,
    )
    layer.q_norm = t.pop(f"{prefix}q_norm.weight")
    layer.k_norm = t.pop(f"{prefix}k_norm.weight")
    layer.o_proj = t.pop(f"{prefix}o_proj.weight")


def stack_gated_attention(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    heads: int,
    head_dim: int,
    *rest: torch.Tensor,
) -> torch.Tensor:
    """Stack HF's gated-attention projections as the q, k, v, then gate rows, then ``rest``."""
    # Each head's q_proj rows are its query, then its output gate.
    q, gate = q_proj.view(heads, 2, head_dim, -1).unbind(1)
    return torch.cat([q.flatten(0, 1), k_proj, v_proj, gate.flatten(0, 1), *rest])
