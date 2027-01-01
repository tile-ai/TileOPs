#pragma once

namespace tileops {

// (a & b) | c in one LOP3; TileLang 0.1.16 has no lop3.
__device__ __forceinline__ unsigned and_or(unsigned a, unsigned b, unsigned c) {
  static constexpr unsigned kLut = (0xf0 & 0xcc) | 0xaa;
  unsigned result;
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(result)
      : "r"(a), "r"(b), "r"(c), "n"(kLut));
  return result;
}

}  // namespace tileops
