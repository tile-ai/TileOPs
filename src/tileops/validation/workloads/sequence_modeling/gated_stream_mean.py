"""Sigmoid-gated mean across residual streams."""

import torch

from tileops.validation.workloads.workload_base import CallWorkload


class GatedStreamMeanWorkload(CallWorkload):
    """Keep the BF16 rounding points at the gate and product."""

    def ref_program(self, logits, values):
        gate = torch.sigmoid(logits.float()).bfloat16()
        product = (gate.float() * values.float()).bfloat16()
        return product.float().mean(dim=1).bfloat16()

    def torch_program(self, logits, values):
        return (torch.sigmoid(logits) * values).mean(dim=1)
