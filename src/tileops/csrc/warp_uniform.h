#pragma once

namespace tileops {

// A pointer broadcast from lane 0. Under register pressure ptxas may keep a
// shared-memory base in an ordinary register; a WGMMA descriptor built from it
// then needs an R2UR before every issue. The broadcast value is provably
// uniform, so the descriptor stays in uniform registers.
template <typename T>
__device__ __forceinline__ T* warp_uniform_ptr(T* ptr) {
  return reinterpret_cast<T*>(
      __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(ptr), 0));
}

// Marks a kernel whose WGMMA descriptor bases a CUDA post-processing pass
// wraps in warp_uniform_ptr. It emits no code.
__device__ __forceinline__ void uniform_wgmma_bases() {}

}  // namespace tileops
