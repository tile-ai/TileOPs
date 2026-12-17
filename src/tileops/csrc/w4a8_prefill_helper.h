#pragma once

// FIXME(staged-rollout): the W4A8 prefill K step stays hand-written CUDA.
//
// Broken invariant: a TileLang primitive replaces csrc where one exists.
// Why: TileLang 0.1.16 schedules the K step's WGMMAs of w4a8_decode_mma and
// w4a8_decode_mma_whole differently from this form.
// Cleanup: remove once a TileLang form of the K step matches this one per row.
//
// The packed weight is in the unified order (W4A8RepackFwdInterface): per
// 64-row block and 128-K group a 4 KB tile; thread t of a consumer warpgroup
// reads its 16 bytes of each 64-K half at byte t * 16; word j = 2p + h of those
// 16 bytes is row r0 + 8h (r0 = 16 * (t / 32) + (t % 32) / 4) at K/32 step p,
// its low 16 bits K 4c..4c+3 and its high 16 bits K 16+4c..16+4c+3 (c = t % 4),
// one nibble per weight in the code repack_w4a8_weight defines.

#include <cuda.h>
#include <cuda_bf16.h>
#include <tl_templates/cuda/common.h>
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/instruction/wgmma.h>
#include <tl_templates/cuda/intrin.h>

#include "pack.h"

namespace tileops {

// Decodes one word against its row's 16-byte table t (t byte c = e4m3 value of
// SM2 code c): the low 16 bits into lo, the high 16 bits into hi, four e4m3
// values each. Selector nibble i is i + 4 * (bit 3 of code i). With Imm the
// selector is a shift-and-add with immediates, which compiles to LEA.HI, so no
// selector constant occupies a register.
template <bool Imm>
__device__ __forceinline__ void w4a8_decode_word(uint32_t w, const uint4& t,
                                                 uint32_t& lo, uint32_t& hi) {
  uint32_t idx = w & 0x77777777u;
  uint32_t sel_lo, sel_hi;
  if constexpr (Imm) {
    uint32_t neg = w & 0x88888888u;
    sel_lo = (neg >> 1) + 0x32103210u;
    sel_hi = (neg >> 17) + 0x3210u;
  } else {
    uint32_t sel = ((w >> 1) & 0x44444444u) | 0x32103210u;
    sel_lo = sel;
    sel_hi = sel >> 16;
  }
  uint32_t p0 = prmt(t.x, t.y, idx);
  uint32_t n0 = prmt(t.z, t.w, idx);
  lo = prmt(p0, n0, sel_lo);
  uint32_t idx1 = idx >> 16;
  uint32_t p1 = prmt(t.x, t.y, idx1);
  uint32_t n1 = prmt(t.z, t.w, idx1);
  hi = prmt(p1, n1, sel_hi);
}

// Arrives once on bar in cluster CTA cta.
template <class B>
__device__ __forceinline__ void w4a8_arrive_remote(B* bar, int cta) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(r)
               : "r"(smem_ptr_to_uint(bar)), "r"(cta));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(r)
               : "memory");
}

// Decodes this thread's 64 weights of warpgroup wg's 64 x 128 tile into a[16]
// and issues the group's four RS WGMMAs (m64 nN k32) against the 128B-swizzled
// [N tokens][128 K] activation tile at b_base + b_off, accumulating unless
// first. w_block is the tile, half_stride the byte distance of its second 64-K
// half (2048, or W * 512 for a compact last block of W 16-row units); tab the
// stage's 128 tables.
template <int N, int Cluster, class B>
__device__ __forceinline__ void w4a8_decode_mma(float* acc, uint32_t* a,
                                                const uint8_t* w_block,
                                                const uint8_t* tab, int wg,
                                                fp8_e4_t* b_base, int b_off,
                                                int first, int half_stride,
                                                B* release_bar, int release) {
  int const t = static_cast<int>(threadIdx.x) & 127;
  int const r0 = (t >> 5) * 16 + ((t & 31) >> 2);
  uint4 t0 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0) * 16);
  uint4 t1 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0 + 8) * 16);
  uint4 h0 = *reinterpret_cast<const uint4*>(w_block + t * 16);
  uint4 h1 = *reinterpret_cast<const uint4*>(w_block + half_stride + t * 16);
  tl::GmmaDescriptor desc_b;
  tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b, b_base + b_off);
  // One WGMMA group per K32 slice. Slice ki's registers were last read by slice
  // ki of the previous step, four groups back: waiting for at most three groups
  // in flight retires it, and leaves the rest of the tensor queue full while
  // this slice decodes.
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    uint32_t const wx = ki == 0 ? h0.x : ki == 1 ? h0.z : ki == 2 ? h1.x : h1.z;
    uint32_t const wy = ki == 0 ? h0.y : ki == 1 ? h0.w : ki == 2 ? h1.y : h1.w;
    tl::warpgroup_wait<3>();
    if (ki == 3 && release && (threadIdx.x & 31) == 0) {
      // The wait just retired the previous step's last group: its stage is
      // free.
      int const warp = (threadIdx.x >> 5) & 3;
      if (Cluster == 1) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(
                         smem_ptr_to_uint(release_bar))
                     : "memory");
      } else if (warp < Cluster) {
        // Warp c of each consumer warpgroup frees the stage in cluster CTA c.
        w4a8_arrive_remote(release_bar, warp);
      }
    }
    tl::warpgroup_fence_operand(a + 4 * ki, 4);
    w4a8_decode_word<true>(wx, t0, a[4 * ki + 0], a[4 * ki + 2]);
    w4a8_decode_word<true>(wy, t1, a[4 * ki + 1], a[4 * ki + 3]);
    tl::warpgroup_fence_operand(a + 4 * ki, 4);
    tl::warpgroup_fence_operand(acc, N / 2);
    tl::warpgroup_arrive();
    tl::wgmma_rs<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3,
                 tl::DataType::kFloat32, 64, N, 32, false, false, 1, 1>(
        a + 4 * ki, uint64_t(desc_b + ((ki * 32) >> 4)),
        reinterpret_cast<uint32_t*>(acc), (ki > 0) || !first);
    tl::warpgroup_commit_batch();
    tl::warpgroup_fence_operand(acc, N / 2);
  }
}

// One WGMMA group per K step: the whole step's operand registers decoded first.
// Imm picks the selector form of w4a8_decode_word.
template <int N, bool Imm>
__device__ __forceinline__ void w4a8_decode_mma_whole(
    float* acc, uint32_t* a, const uint8_t* w_block, const uint8_t* tab, int wg,
    fp8_e4_t* b_base, int b_off, int first, int half_stride) {
  int const t = static_cast<int>(threadIdx.x) & 127;
  int const r0 = (t >> 5) * 16 + ((t & 31) >> 2);
  uint4 t0 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0) * 16);
  uint4 t1 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0 + 8) * 16);
  uint4 h0 = *reinterpret_cast<const uint4*>(w_block + t * 16);
  uint4 h1 = *reinterpret_cast<const uint4*>(w_block + half_stride + t * 16);
  w4a8_decode_word<Imm>(h0.x, t0, a[0], a[2]);
  w4a8_decode_word<Imm>(h0.y, t1, a[1], a[3]);
  w4a8_decode_word<Imm>(h0.z, t0, a[4], a[6]);
  w4a8_decode_word<Imm>(h0.w, t1, a[5], a[7]);
  w4a8_decode_word<Imm>(h1.x, t0, a[8], a[10]);
  w4a8_decode_word<Imm>(h1.y, t1, a[9], a[11]);
  w4a8_decode_word<Imm>(h1.z, t0, a[12], a[14]);
  w4a8_decode_word<Imm>(h1.w, t1, a[13], a[15]);
  tl::GmmaDescriptor desc_b;
  tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b, b_base + b_off);
  tl::warpgroup_fence_operand(a, 16);
  tl::warpgroup_fence_operand(acc, N / 2);
  tl::warpgroup_arrive();
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    tl::wgmma_rs<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3,
                 tl::DataType::kFloat32, 64, N, 32, false, false, 1, 1>(
        a + 4 * ki, uint64_t(desc_b + ((ki * 32) >> 4)),
        reinterpret_cast<uint32_t*>(acc), (ki > 0) || !first);
  }
  tl::warpgroup_commit_batch();
  tl::warpgroup_fence_operand(acc, N / 2);
}

}  // namespace tileops
