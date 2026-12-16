#pragma once

#include <cuda.h>

#include <cstdint>

namespace tileops {

// FIXME(staged-rollout): a hand-written bulk tensor L2 prefetch.
//
// Broken invariant: a TileLang primitive replaces csrc where one exists.
// Why: TileLang 0.1.16 has no bulk tensor L2 prefetch.
// Cleanup: call TileLang's form once it has one.
//
// Prefetches one 2-D TMA box into L2 without a shared-memory destination or
// barrier.
__device__ __forceinline__ void fp8_tma_prefetch_2d(
    const CUtensorMap& descriptor, int x, int y) {
  uint64_t desc = reinterpret_cast<uint64_t>(&descriptor);
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
               :
               : "l"(desc), "r"(x), "r"(y)
               : "memory");
}

}  // namespace tileops
