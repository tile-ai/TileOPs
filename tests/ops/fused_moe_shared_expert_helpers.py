"""Case builders shared by the fused_moe_shared_expert tests of the op and of its H200 kernels."""

from tileops.validation.workloads.moe import FusedMoESharedExpertWorkload
from tileops.validation.workloads.workload_base import manifest_call


def shared_expert_workload(T, E, K, H, F, S=None, **params) -> FusedMoESharedExpertWorkload:
    """One bfloat16 ``FusedMoESharedExpertFwdOp`` call, with the shared expert's weights when
    *S* is given; *params* are its other manifest parameters."""
    if S is not None:
        params.update(S=S, some=["shared_w_gate_up", "shared_w_down"])
    call = manifest_call(
        "FusedMoESharedExpertFwdOp", {"D": "bfloat16"}, T=T, E=E, H=H, F=F, top_k=K, **params
    )
    return FusedMoESharedExpertWorkload(call)
