"""Case builders shared by the activation tests of the op and of its H200 kernels."""

import torch

from tests.workload_test_base import check
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.elementwise import (
    UnaryActivationCase,
)


def randn(n: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(n, device=run_device(), dtype=dtype)


def make_activation_test(n_total, dtype, gen_fn, op_cls, **op_kwargs):
    workload = UnaryActivationCase(n_total, dtype, op_cls.__name__, gen_fn=gen_fn, **op_kwargs)
    op = op_cls(**op_kwargs)
    check(workload, op, *workload.gen_inputs())
