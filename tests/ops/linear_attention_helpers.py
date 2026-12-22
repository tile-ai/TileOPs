"""Input layouts shared by the linear-attention op tests."""

import math

import torch


def projection_columns(tensors: list[torch.Tensor], pad: int) -> list[torch.Tensor]:
    """*tensors*, each ``(B, S, *row)``, copied into the columns of one ``(B * S, width)``
    tensor, as a fused projection lays them out: each starts on a 16-byte boundary, and the
    rows hold *pad* columns past the last. Returns views of those columns."""
    first = tensors[0]
    widths = [math.prod(t.shape[2:]) for t in tensors]
    starts = [sum(-(-w // 8) * 8 for w in widths[:i]) for i in range(len(widths))]
    wide = torch.randn(
        first.shape[0] * first.shape[1], starts[-1] + widths[-1] + pad, device=first.device
    ).to(first.dtype)
    views = [
        wide[:, a : a + w].view(t.shape) for t, a, w in zip(tensors, starts, widths, strict=True)
    ]
    for view, t in zip(views, tensors, strict=True):
        view.copy_(t)
    return views
