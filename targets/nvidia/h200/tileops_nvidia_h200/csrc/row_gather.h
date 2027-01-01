#pragma once

namespace tileops {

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
