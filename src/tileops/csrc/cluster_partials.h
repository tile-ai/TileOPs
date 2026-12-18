#pragma once

#include <cstdint>

namespace tileops {

// Stores one float from registers into peer CTA ``peer``'s ``slot``; the store
// completes its four bytes of the transaction on the peer's ``bar``.
__device__ __forceinline__ void send_partial(void* slot, void* bar, int peer,
                                             float value) {
  unsigned slot_addr = static_cast<unsigned>(__cvta_generic_to_shared(slot));
  unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n\t.reg .b32 rs, rm;\n\t"
      "mapa.shared::cluster.u32 rs, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rm, %1, %2;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [rs], %3, "
      "[rm];\n\t}" ::"r"(slot_addr),
      "r"(bar_addr), "r"(peer), "f"(value)
      : "memory");
}

// Stores two floats, ``first`` then ``second``, the way send_partial
// stores one; the store completes eight bytes on the peer's ``bar``.
__device__ __forceinline__ void send_partial2(void* slot, void* bar, int peer,
                                              float first, float second) {
  unsigned slot_addr = static_cast<unsigned>(__cvta_generic_to_shared(slot));
  unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n\t.reg .b32 rs, rm;\n\t"
      "mapa.shared::cluster.u32 rs, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rm, %1, %2;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [rs], {%3, "
      "%4}, [rm];\n\t}" ::"r"(slot_addr),
      "r"(bar_addr), "r"(peer), "f"(first), "f"(second)
      : "memory");
}

// Stores four floats, ``first`` to ``fourth``, the way send_partial stores
// one; the store completes sixteen bytes on the peer's ``bar``. ``slot`` is
// 16-byte aligned.
__device__ __forceinline__ void send_partial4(void* slot, void* bar, int peer,
                                              float first, float second,
                                              float third, float fourth) {
  unsigned slot_addr = static_cast<unsigned>(__cvta_generic_to_shared(slot));
  unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n\t.reg .b32 rs, rm;\n\t"
      "mapa.shared::cluster.u32 rs, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rm, %1, %2;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [rs], {%3, "
      "%4, %5, %6}, [rm];\n\t}" ::"r"(slot_addr),
      "r"(bar_addr), "r"(peer), "f"(first), "f"(second), "f"(third), "f"(fourth)
      : "memory");
}

// Arrives on ``bar`` once, expecting ``bytes`` from the peers' stores.
__device__ __forceinline__ void expect_partials(void* bar, unsigned bytes) {
  unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_addr),
      "r"(bytes)
      : "memory");
}

// Arrives once on ``bar`` expecting a peer warpgroup's send_partials<R>.
// ``landing`` is taken only so that its shared-memory lifetime starts here: the
// peer may store into it while this CTA still runs its own mainloop.
template <int R>
__device__ __forceinline__ void expect_peer_partials(void* bar,
                                                     float* landing) {
  (void)landing;
  expect_partials(bar, 128 * R * 4);
}

// Stores the R floats from ``acc[FIRST]`` on, per thread of a 128-thread
// warpgroup, into peer CTA ``peer``'s ``landing`` as float4s and completes
// their bytes on its ``bar``. Thread ``thread``'s i-th float4 lands at float4
// index i * 128 + thread, so one float4 read per thread is conflict-free.
template <int R, int FIRST = 0>
__device__ __forceinline__ void send_partials(float const* acc, float* landing,
                                              void* bar, int peer, int thread) {
#pragma unroll
  for (int i = 0; i < R / 4; ++i) {
    send_partial4(landing + (i * 128 + thread) * 4, bar, peer,
                  acc[FIRST + i * 4 + 0], acc[FIRST + i * 4 + 1],
                  acc[FIRST + i * 4 + 2], acc[FIRST + i * 4 + 3]);
  }
}

// Writes the sum of the R floats from ``acc[FIRST]`` on and the peer's
// send_partials<R> in ``landing`` into ``acc[0]`` to ``acc[R - 1]``. The
// caller has waited on ``bar``; the reads of ``landing`` stay after that wait.
template <int R, int FIRST = 0>
__device__ __forceinline__ void add_partials(float* acc, float const* landing,
                                             int thread) {
  asm volatile("" ::: "memory");
#pragma unroll
  for (int i = 0; i < R / 4; ++i) {
    float4 const peer_partial =
        reinterpret_cast<float4 const*>(landing)[i * 128 + thread];
    acc[i * 4 + 0] = acc[FIRST + i * 4 + 0] + peer_partial.x;
    acc[i * 4 + 1] = acc[FIRST + i * 4 + 1] + peer_partial.y;
    acc[i * 4 + 2] = acc[FIRST + i * 4 + 2] + peer_partial.z;
    acc[i * 4 + 3] = acc[FIRST + i * 4 + 3] + peer_partial.w;
  }
}

// Stores the 16 bytes at ``src`` into peer CTA ``peer``'s shared memory at the
// address ``dst`` names in this CTA, completing them on the peer's ``bar``.
__device__ __forceinline__ void send16(void* dst, void* bar, int peer,
                                       const void* src) {
  unsigned dst_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  const unsigned* words = static_cast<const unsigned*>(src);
  asm volatile(
      "{\n\t.reg .b32 rs, rm;\n\t"
      "mapa.shared::cluster.u32 rs, %0, %2;\n\t"
      "mapa.shared::cluster.u32 rm, %1, %2;\n\t"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [rs], {%3, "
      "%4, %5, %6}, "
      "[rm];\n\t}" ::"r"(dst_addr),
      "r"(bar_addr), "r"(peer), "r"(words[0]), "r"(words[1]), "r"(words[2]),
      "r"(words[3])
      : "memory");
}

// Arrives once on peer CTA ``peer``'s mbarrier at the address ``bar`` names
// here.
__device__ __forceinline__ void arrive_peer(void* bar, int peer) {
  unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n\t.reg .b32 rm;\n\t"
      "mapa.shared::cluster.u32 rm, %0, %1;\n\t"
      "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [rm];\n\t}" ::"r"(
          bar_addr),
      "r"(peer)
      : "memory");
}

// Stores one float to ``local``'s offset in the shared memory of CTA ``rank``
// of this cluster. A cluster barrier orders it before the owner's reads.
__device__ __forceinline__ void cluster_store_f32(void* local, unsigned rank,
                                                  float value) {
  unsigned remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote)
               : "r"(static_cast<unsigned>(__cvta_generic_to_shared(local))),
                 "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(remote), "f"(value)
               : "memory");
}

// Loads the 4 bytes at ``local``'s offset in the shared memory of CTA ``rank``
// of this cluster.
__device__ __forceinline__ uint32_t cluster_load_u32(const void* local,
                                                     uint32_t rank) {
  uint32_t remote, value;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(local))),
                 "r"(rank));
  asm volatile("ld.shared::cluster.u32 %0, [%1];"
               : "=r"(value)
               : "r"(remote)
               : "memory");
  return value;
}

}  // namespace tileops
