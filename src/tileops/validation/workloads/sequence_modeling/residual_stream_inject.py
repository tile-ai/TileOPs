"""Weighted branch injection into residual streams."""

from tileops.validation.workloads.workload_base import CallWorkload


class ResidualStreamInjectWorkload(CallWorkload):
    """Round the broadcast product before adding the residual."""

    def ref_program(self, residual, branch, injection):
        update = (branch.float().unsqueeze(1) * injection.float()).bfloat16()
        return (residual.float() + update.float()).bfloat16()

    def torch_program(self, residual, branch, injection):
        return residual + branch.unsqueeze(1) * injection
