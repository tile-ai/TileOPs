"""The INT4 input the tests of the op and of its H200 kernel share."""

import torch


def int4_special_groups(w: torch.Tensor) -> torch.Tensor:
    """Constant groups, one sign, tiny ranges and signed rounding boundaries."""
    w = w.clone()
    groups = w.view(-1, 128)
    groups[0] = 0
    groups[1] = 0.75
    groups[2] = groups[2].abs()
    groups[3] = torch.linspace(0.0, 1e-4, 128)
    groups[4] = (torch.arange(128, device=w.device) % 15 - 7.5) * 1.5
    groups[4, :2] = torch.tensor([-12.0, 12.0])
    groups[5] = torch.linspace(-0.7646484375, 1.0, 128)
    return w
