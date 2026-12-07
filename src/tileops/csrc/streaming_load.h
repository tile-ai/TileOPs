#pragma once

#include <cstdint>

#include "l2_policy.h"

namespace tileops {

// Loads 16 bytes of read-once global memory into dst, evict-first in L1 and L2.
// Not volatile: the source is read-only for the kernel, so loads may issue
// ahead.
__device__ __forceinline__ void load16_evict_first(void* dst, const void* src) {
  const uint64_t policy = l2_policy_evict_first();
  uint4 v;
  asm("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], "
      "%5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(src), "l"(policy));
  __builtin_memcpy(dst, &v, 16);
}

// Loads one element of read-once global memory, evict-first in L2. Not
// volatile: the source is read-only for the kernel. T is 4 or 2 bytes wide.
template <typename T>
__device__ __forceinline__ T load_evict_first(const T* src) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 2, "a 4- or 2-byte element");
  const uint64_t policy = l2_policy_evict_first();
  T v;
  if constexpr (sizeof(T) == 4) {
    uint32_t bits;
    asm("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;"
        : "=r"(bits)
        : "l"(src), "l"(policy));
    __builtin_memcpy(&v, &bits, 4);
  } else {
    uint16_t bits;
    asm("ld.global.nc.L2::cache_hint.b16 %0, [%1], %2;"
        : "=h"(bits)
        : "l"(src), "l"(policy));
    __builtin_memcpy(&v, &bits, 2);
  }
  return v;
}

// Loads one element of global memory, evict-last in L1 and L2. T is 4 or 2
// bytes wide.
template <typename T>
__device__ __forceinline__ T load_evict_last(const T* src) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 2, "a 4- or 2-byte element");
  const uint64_t policy = l2_policy_evict_last();
  T v;
  if constexpr (sizeof(T) == 4) {
    uint32_t bits;
    asm("ld.global.L1::evict_last.L2::cache_hint.b32 %0, [%1], %2;"
        : "=r"(bits)
        : "l"(src), "l"(policy));
    __builtin_memcpy(&v, &bits, 4);
  } else {
    uint16_t bits;
    asm("ld.global.L1::evict_last.L2::cache_hint.b16 %0, [%1], %2;"
        : "=h"(bits)
        : "l"(src), "l"(policy));
    __builtin_memcpy(&v, &bits, 2);
  }
  return v;
}

// Loads one float that every block of a kernel reads, evict-last in L1 so that
// later blocks on the same SM find it there rather than queueing on the one L2
// line.
__device__ __forceinline__ float load_f32_evict_last(const float* src) {
  float v;
  asm volatile("ld.global.nc.L1::evict_last.f32 %0, [%1];"
               : "=f"(v)
               : "l"(src));
  return v;
}

// Loads 16 bytes of global memory into dst, evict-last in L2: for data a later
// read needs, such as a row many blocks share or the first of two passes.
__device__ __forceinline__ void load16_evict_last(void* dst, const void* src) {
  const uint64_t policy = l2_policy_evict_last();
  uint4 v;
  asm("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(src), "l"(policy));
  __builtin_memcpy(dst, &v, 16);
}

// load16_evict_last where pred holds; dst holds zeros where it does not. The
// predicate guards the PTX load instruction.
__device__ __forceinline__ void load16_evict_last_if(void* dst, const void* src,
                                                     bool pred) {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  uint4 v = make_uint4(0, 0, 0, 0);
  asm("{\n"
      "  .reg .pred p;\n"
      "  setp.ne.b32 p, %5, 0;\n"
      "  @p ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %6;\n"
      "}\n"
      : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
      : "l"(src), "r"((int)pred), "l"(policy));
  __builtin_memcpy(dst, &v, 16);
}

// Starts a 16-byte cp.async from global src to shared dst. The caller commits
// and waits for the group.
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared),
               "l"(src));
}

// Loads 16 bytes of read-only global memory into dst through the non-coherent
// path (ld.global.nc), with no cache hint. Not volatile: the source is
// read-only for the kernel.
__device__ __forceinline__ void load16_nc(void* dst, const void* src) {
  uint4 v;
  asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(src));
  __builtin_memcpy(dst, &v, 16);
}

// Loads 16 bytes of global memory into dst with the default cache policy.
__device__ __forceinline__ void load16(void* dst, const void* src) {
  uint4 v = *reinterpret_cast<const uint4*>(src);
  __builtin_memcpy(dst, &v, 16);
}

// Copies the 16 bytes at src to dst, both 16-byte aligned, in any state space,
// as one 16-byte load and one 16-byte store.
__device__ __forceinline__ void copy16(void* dst, const void* src) {
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}

// Starts bringing the line holding src into L2 without waiting for it.
__device__ __forceinline__ void prefetch_l2(const void* src) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(src));
}

// Loads one 2-byte element as fp32 with a coherent load, which ptxas keeps
// ahead of the next barrier; it sinks a read-only (.nc) load to its first use.
template <typename T>
__device__ __forceinline__ float load_before_barrier_f32(const T* src) {
  static_assert(sizeof(T) == 2, "a 2-byte element");
  uint16_t bits;
  asm volatile("ld.global.b16 %0, [%1];" : "=h"(bits) : "l"(src));
  T v;
  __builtin_memcpy(&v, &bits, 2);
  return static_cast<float>(v);
}

}  // namespace tileops
