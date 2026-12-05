"""The channel padding the Engram programs' aligned row width needs, applied on the host."""

import torch
import torch.nn.functional as F

__all__ = ["pad_channels", "trim_channels"]


def pad_channels(pad: int, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """*tensors* with *pad* zero channels appended to their last dimension."""
    if not pad:
        return tensors
    return tuple(F.pad(t, (0, pad)) for t in tensors)


def trim_channels(d: int, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """*tensors* cut to their first *d* channels along the last dimension."""
    return tuple(t if t.shape[-1] == d else t[..., :d] for t in tensors)
