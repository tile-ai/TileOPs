"""Case builders shared by the softmax tests of the op and of its H200 kernels."""

import torch

from tileops.validation.workloads.device import run_device


def scaled_rows(shape: tuple, dtype) -> torch.Tensor:
    """Standard normal rows times four, from a fixed seed."""
    torch.manual_seed(1235)
    return torch.randn(shape, dtype=dtype, device=run_device()) * 4


def special_value_rows(shape: tuple, dtype) -> torch.Tensor:
    """``scaled_rows`` with special values in the first four rows.

    The first eighth of row 0 is ``-inf``, row 1 is only ``-inf``, row 2 holds a ``+inf``
    and row 3 a NaN.
    """
    x = scaled_rows(shape, dtype)
    x[0, : shape[1] // 8] = float("-inf")
    x[1, :] = float("-inf")
    x[2, shape[1] // 2] = float("inf")
    # A NaN among negative infinities must propagate even if the warp maximum is -inf.
    x[3, : shape[1] // 2] = float("-inf")
    x[3, 0] = float("nan")
    return x
