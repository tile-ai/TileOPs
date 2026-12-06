#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

namespace tileops {

// Dequantizes 8 float8_e4m3 values at `src` by `scale` into 8 values of Out
// (bfloat16 or half) at `dst`, rounding once to Out.
template <typename Out = __nv_bfloat16>
__device__ __forceinline__ void dequant8(void* dst, const void* src,
                                         float scale) {
  static_assert(
      std::is_same_v<Out, __nv_bfloat16> || std::is_same_v<Out, __half>,
      "dequant8 writes bfloat16 or half");
  const unsigned* in = static_cast<const unsigned*>(src);
  unsigned* out = static_cast<unsigned*>(dst);
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    unsigned lo, hi;
    asm("{\n\t.reg .b16 a, b;\n\t"
        "mov.b32 {a, b}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, a;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, b;\n\t}"
        : "=r"(lo), "=r"(hi)
        : "r"(in[w]));
    float2 a = __half22float2(*reinterpret_cast<__half2*>(&lo));
    float2 b = __half22float2(*reinterpret_cast<__half2*>(&hi));
    if constexpr (std::is_same_v<Out, __half>) {
      __half2 pa = __floats2half2_rn(a.x * scale, a.y * scale);
      __half2 pb = __floats2half2_rn(b.x * scale, b.y * scale);
      out[2 * w] = *reinterpret_cast<unsigned*>(&pa);
      out[2 * w + 1] = *reinterpret_cast<unsigned*>(&pb);
    } else {
      __nv_bfloat162 pa = __floats2bfloat162_rn(a.x * scale, a.y * scale);
      __nv_bfloat162 pb = __floats2bfloat162_rn(b.x * scale, b.y * scale);
      out[2 * w] = *reinterpret_cast<unsigned*>(&pa);
      out[2 * w + 1] = *reinterpret_cast<unsigned*>(&pb);
    }
  }
}

// 16-byte cp.async with a 256-byte L2 fetch; `live` false fills zeros.
__device__ __forceinline__ void cp_async16_l2_256(void* dst, const void* src,
                                                  bool live) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile(
      "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" ::"r"(s),
      "l"(src), "r"(live ? 16 : 0)
      : "memory");
}

}  // namespace tileops
