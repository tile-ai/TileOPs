"""The rings and the one-request call the gated_pool_compress tests share."""

import torch

from tileops.validation.workloads.device import run_device


def ring(dim, ratio, overlap):
    c = 2 if overlap else 1
    shape = (2, c * ratio, c * dim)
    return torch.randn(shape, device=run_device()), torch.randn(shape, device=run_device())


def call(op, kv, score, ape, kv_state, score_state, start, slot=1):
    cu = torch.tensor([0, kv.shape[0]], dtype=torch.int32, device=run_device())
    position = torch.tensor([start], dtype=torch.int32, device=run_device())
    slots = torch.tensor([slot], dtype=torch.int32, device=run_device())
    return op(kv, score, ape, kv_state, score_state, cu, position, slots)
