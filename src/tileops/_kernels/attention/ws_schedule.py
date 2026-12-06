"""Work claiming of persistent warp-specialized kernels."""

import tilelang.language as T

__all__ = ["claim_work"]


@T.macro
def claim_work(Sched, lane, work):
    """Claim the next work item of a persistent launch into work[0]: lane 0 claims, the warp
    shares it."""
    if lane == 0:
        work[0] = T.atomic_add(Sched[0], 1, return_prev=True)
    work[0] = T.tvm_warp_shuffle(T.uint32(0xFFFFFFFF), work[0], 0, 32, 32)
