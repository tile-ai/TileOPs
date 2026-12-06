#pragma once

#include <cstdint>

namespace tileops {

// An L2 cache policy covering every line, evict-first: for data no later read
// of the kernel needs.
__device__ __forceinline__ uint64_t l2_policy_evict_first() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// An L2 cache policy covering every line, evict-last: for data a later read
// needs.
__device__ __forceinline__ uint64_t l2_policy_evict_last() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

}  // namespace tileops
