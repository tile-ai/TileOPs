#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <tl_templates/cuda/common.h>

#include <cstdint>
#include <type_traits>

namespace tileops {

// Byte permutation of the eight bytes of {b, a} by the selector's four nibbles,
// as prmt.b32 itself: __byte_perm masks each nibble to three bits, dropping
// the sign-fill bit.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// lo and hi rounded to nearest into two T (bfloat16_t or half_t) of one
// 32-bit word, lo in the low half.
template <typename T>
__device__ __forceinline__ uint32_t pack_f32x2(float lo, float hi) {
  if constexpr (std::is_same_v<T, bfloat16_t>) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    uint32_t word;
    __builtin_memcpy(&word, &v, 4);
    return word;
  } else {
    static_assert(std::is_same_v<T, half_t>, "packs bfloat16_t or half_t");
    __half2 v = __floats2half2_rn(lo, hi);
    uint32_t word;
    __builtin_memcpy(&word, &v, 4);
    return word;
  }
}

}  // namespace tileops
