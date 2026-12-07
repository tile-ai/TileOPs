"""Work claiming of persistent warp-specialized kernels."""

import tilelang.language as T

__all__ = ["claim_work", "release_work", "stop_consumers"]


@T.macro
def claim_work(Sched, lane, work):
    """Claim the next work item of a persistent launch into work[0]: lane 0 claims, the warp
    shares it."""
    if lane == 0:
        work[0] = T.atomic_add(Sched[0], 1, return_prev=True)
    work[0] = T.tvm_warp_shuffle(T.uint32(0xFFFFFFFF), work[0], 0, 32, 32)


@T.macro
def release_work(Sched, lane, num_ctas):
    """Record this CTA's completion; the last CTA resets the scheduler for the next launch."""
    if lane == 0:
        finished = T.atomic_add(Sched[1], 1, memory_order="acq_rel", return_prev=True)
        if finished == num_ctas - 1:
            Sched[0] = 0
            Sched[1] = 0


@T.macro
def stop_consumers(qfree, q_bar, item_slot, loaded: T.Ref, slots, stop_column):
    """Publish the stop item, -1 in column *stop_column*, to query slot *loaded* % *slots*
    once its consumers have freed it."""
    T.mbarrier_wait_parity(qfree[loaded % slots], ((loaded // slots) % 2) ^ 1)
    item_slot[loaded % slots, stop_column] = -1
    T.mbarrier_arrive(q_bar[loaded % slots])
