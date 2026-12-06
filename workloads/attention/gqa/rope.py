import torch

from workloads.rope import rotate_pairs

__all__ = ["apply_dense_rope", "apply_packed_rope"]


def _rotated(x, positions, cos, sin, rotary_dim, layout, table_shape) -> torch.Tensor:
    """Rotate the first `rotary_dim` channels in float32 with broadcast position tables."""
    half = rotary_dim // 2
    c = cos[positions].view(*table_shape, half).float()
    s = sin[positions].view(*table_shape, half).float()
    return rotate_pairs(x[..., :rotary_dim].float(), c, s, layout == "neox")


def apply_dense_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rotary_dim: int,
    layout: str,
) -> torch.Tensor:
    """Rotate the first *rotary_dim* channels of a BSHD tensor at *positions*.

    ``neox`` pairs channel ``i`` with ``i + rotary_dim // 2``, ``interleaved``
    pairs adjacent channels, and channels past *rotary_dim* pass through.
    """
    rotated = _rotated(x, positions, cos, sin, rotary_dim, layout, (1, x.shape[1], 1))
    return torch.cat((rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1).contiguous()


def apply_packed_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rotary_dim: int,
    layout: str,
) -> torch.Tensor:
    """Rotate the first *rotary_dim* channels of a packed THD tensor at *positions*, in float32.

    ``neox`` pairs channel ``i`` with ``i + rotary_dim // 2``, ``interleaved``
    pairs adjacent channels, and channels past *rotary_dim* pass through.
    """
    rotated = _rotated(x, positions, cos, sin, rotary_dim, layout, (x.shape[0], 1))
    return torch.cat((rotated, x[..., rotary_dim:].float()), dim=-1)
