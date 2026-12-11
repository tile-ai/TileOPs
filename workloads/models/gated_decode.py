"""Full-width inputs for fused decoder integration and CUDA graph replay."""

import torch

from workloads.device import run_device


def decoder_inputs(seed, context=64, steps=16):
    """Independent residual streams and token IDs at the published dimensions."""
    device = run_device()
    rng = torch.Generator(device=device).manual_seed(seed)
    inputs = (
        torch.randn(context + steps, 10240, device=device, dtype=torch.bfloat16, generator=rng)
        * 0.02
    )
    tokens = torch.zeros((1, context + steps), dtype=torch.int64, device=device)
    return inputs, tokens
