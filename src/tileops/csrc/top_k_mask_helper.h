#pragma once

namespace tileops {

// Stores the 16 bytes at src to dst in global memory.
__device__ __forceinline__ void store16(void* dst, const void* src) {
  uint4 v;
  __builtin_memcpy(&v, src, 16);
  *reinterpret_cast<uint4*>(dst) = v;
}

}  // namespace tileops
