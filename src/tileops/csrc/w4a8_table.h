#pragma once

#include <cstdint>

#include "pack.h"

namespace tileops {

// Writes the table of e4m3 scale byte s (below 256) at dst: byte c = e4m3 value
// of SM2 code c times the scale, rounded to nearest even and saturated to 448:
// (m1..m4) (m5, m6, m7, 0) (-m1..-m4) (-m5..-m8), m_j = e4m3(j * s).
__device__ __forceinline__ void w4a8_store_table(uint8_t* dst, uint32_t s) {
  uint32_t sh2;
  asm("{\n .reg .b16 b;\n cvt.u16.u32 b, %1;\n cvt.rn.f16x2.e4m3x2 %0, b;\n}"
      : "=r"(sh2)
      : "r"(s));
  sh2 = (sh2 & 0xFFFFu) | (sh2 << 16);
  const uint32_t k12 = 0x40003C00u, k34 = 0x44004200u, k56 = 0x46004500u,
                 k78 = 0x48004700u;
  uint32_t p12, p34, p56, p78, A, B;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p12) : "r"(sh2), "r"(k12));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p34) : "r"(sh2), "r"(k34));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p56) : "r"(sh2), "r"(k56));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p78) : "r"(sh2), "r"(k78));
  asm("{\n .reg .b16 l, h;\n cvt.rn.satfinite.e4m3x2.f16x2 l, %1;\n"
      " cvt.rn.satfinite.e4m3x2.f16x2 h, %2;\n mov.b32 %0, {l, h};\n}"
      : "=r"(A)
      : "r"(p12), "r"(p34));
  asm("{\n .reg .b16 l, h;\n cvt.rn.satfinite.e4m3x2.f16x2 l, %1;\n"
      " cvt.rn.satfinite.e4m3x2.f16x2 h, %2;\n mov.b32 %0, {l, h};\n}"
      : "=r"(B)
      : "r"(p56), "r"(p78));
  uint4 o;
  o.x = A;
  o.y = prmt(B, 0u, 0x4210u);
  o.z = A ^ 0x80808080u;
  o.w = B ^ 0x80808080u;
  *reinterpret_cast<uint4*>(dst) = o;
}

}  // namespace tileops
