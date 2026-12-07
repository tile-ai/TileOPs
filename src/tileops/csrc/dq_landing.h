#pragma once

// Per-head counts that let the dQ landing kernel, launched as a programmatic
// dependent of the backward, land a head as soon as every addition into its
// f32 accumulator has landed, while the backward still runs other heads.

namespace tileops {

// The calling thread's bulk additions into one head's accumulator have
// completed: count them.
__device__ __forceinline__ void count_landed_head(int* count) {
  asm volatile("fence.proxy.async;" ::: "memory");
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(count)
               : "memory");
}

}  // namespace tileops
