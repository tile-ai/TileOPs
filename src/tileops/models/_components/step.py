"""The index metadata of a call to a decoder over a paged KV cache, and its RoPE table."""

from __future__ import annotations

import dataclasses
from typing import Protocol

import torch

__all__ = ["RoPEConfig", "Step", "rope_cos_sin"]


@dataclasses.dataclass(frozen=True)
class Step:
    """The index metadata of one forward call on one device, shared by its layers.

    ``positions`` is ``[3, T]`` int64, contiguous as the q/k norm and RoPE reads it, each
    token's position repeated over the temporal, height and width axes, as text tokens take
    it; ``cu_seqlens`` is int32 ``[0, T]``; ``cu_seqlens_k`` is int32 ``[0, start_pos + T]``;
    ``cache_seqlens`` is int32 ``[start_pos + T]``; ``cos_sin`` is the device's RoPE table.
    A layer's one host-side branch on ``start_pos``, whether a call is a decode step, goes the
    same way for every decode step, and the layers read the position from these tensors, so a
    decode step moved in place to a new position serves a CUDA graph captured at an earlier one.
    """

    start_pos: int
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cache_seqlens: torch.Tensor
    cos_sin: torch.Tensor

    @classmethod
    def build(cls, start_pos: int, tokens: int, cos_sin: torch.Tensor) -> Step:
        if start_pos < 0 or tokens <= 0:
            raise ValueError(
                f"a step needs start_pos >= 0 and tokens > 0, got {start_pos} and {tokens}"
            )
        device, end = cos_sin.device, start_pos + tokens
        pos = torch.arange(start_pos, end, dtype=torch.int64, device=device)
        # Filled on the device: a tensor copied from the host waits for the queued work. The
        # check above keeps each arange step, tokens and end, positive.
        return cls(
            start_pos=start_pos,
            positions=pos.repeat(3, 1),
            cu_seqlens=torch.arange(0, 2 * tokens, tokens, dtype=torch.int32, device=device),
            cu_seqlens_k=torch.arange(0, 2 * end, end, dtype=torch.int32, device=device),
            cache_seqlens=torch.full((1,), end, dtype=torch.int32, device=device),
            cos_sin=cos_sin,
        )

    def moved_to(self, start_pos: int) -> Step:
        """This one-token step at ``start_pos``: its tensors rewritten in place."""
        self.positions.fill_(start_pos)
        self.cu_seqlens_k[1:].fill_(start_pos + 1)
        self.cache_seqlens.fill_(start_pos + 1)
        return dataclasses.replace(self, start_pos=start_pos)


class RoPEConfig(Protocol):
    """The config fields that size a RoPE table."""

    rotary_dim: int
    rope_theta: float


def rope_cos_sin(cfg: RoPEConfig, max_seq_len: int, device: torch.device) -> torch.Tensor:
    """``[max_seq_len, rotary_dim]`` float32: per position, the cosines then the sines of its
    ``rotary_dim / 2`` rotary angles."""
    dim = cfg.rotary_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    return torch.cat([angles.cos(), angles.sin()], dim=-1).to(device)
