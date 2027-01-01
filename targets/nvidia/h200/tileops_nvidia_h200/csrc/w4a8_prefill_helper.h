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

// Decodes one word against its row's 16-byte table (table byte c = e4m3 value
// of SM2 code c): the low 16 bits into lo, the high 16 bits into hi, four e4m3
// values each. Selector nibble i is i + 4 * (bit 3 of code i). With Imm the
// selector is a shift-and-add with immediates, which compiles to LEA.HI, so no
// selector constant occupies a register.
template <bool Imm>
__device__ __forceinline__ void w4a8_decode_word(uint32_t word,
                                                 const uint4& table,
                                                 uint32_t& lo, uint32_t& hi) {
  uint32_t idx = word & 0x77777777u;
  uint32_t sel_lo, sel_hi;
  if constexpr (Imm) {
    uint32_t neg = word & 0x88888888u;
    sel_lo = (neg >> 1) + 0x32103210u;
    sel_hi = (neg >> 17) + 0x3210u;
  } else {
    uint32_t sel = ((word >> 1) & 0x44444444u) | 0x32103210u;
    sel_lo = sel;
    sel_hi = sel >> 16;
  }
  uint32_t pos_lo = prmt(table.x, table.y, idx);
  uint32_t neg_lo = prmt(table.z, table.w, idx);
  lo = prmt(pos_lo, neg_lo, sel_lo);
  uint32_t idx1 = idx >> 16;
  uint32_t pos_hi = prmt(table.x, table.y, idx1);
  uint32_t neg_hi = prmt(table.z, table.w, idx1);
  hi = prmt(pos_hi, neg_hi, sel_hi);
}

// Decodes this thread's 64 weights of warpgroup wg's 64 x 128 tile into
// a_frag[16] and issues the group's four RS WGMMAs (m64 nN k32) against the
// 128B-swizzled [N tokens][128 K] activation tile at b_base + b_off,
// accumulating unless first. w_block is the tile, half_stride the byte
// distance of its second 64-K half (2048, or W * 512 for a compact last block
// of W 16-row units); tab the stage's 128 tables.
template <int N, int Cluster, class B>
__device__ __forceinline__ void w4a8_decode_mma(float* acc, uint32_t* a_frag,
                                                const uint8_t* w_block,
                                                const uint8_t* tab, int wg,
                                                fp8_e4_t* b_base, int b_off,
                                                int first, int half_stride,
                                                B* release_bar, int release) {
  int const thread = static_cast<int>(threadIdx.x) & 127;
  int const r0 = (thread >> 5) * 16 + ((thread & 31) >> 2);
  uint4 table0 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0) * 16);
  uint4 table1 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0 + 8) * 16);
  uint4 k_lo_words = *reinterpret_cast<const uint4*>(w_block + thread * 16);
  uint4 k_hi_words =
      *reinterpret_cast<const uint4*>(w_block + half_stride + thread * 16);
  tl::GmmaDescriptor desc_b;
  tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b, b_base + b_off);
  // One WGMMA group per K32 slice. Slice ki's registers were last read by slice
  // ki of the previous step, four groups back: waiting for at most three groups
  // in flight retires it, and leaves the rest of the tensor queue full while
  // this slice decodes.
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    uint32_t const row0_word = ki == 0   ? k_lo_words.x
                               : ki == 1 ? k_lo_words.z
                               : ki == 2 ? k_hi_words.x
                                         : k_hi_words.z;
    uint32_t const row8_word = ki == 0   ? k_lo_words.y
                               : ki == 1 ? k_lo_words.w
                               : ki == 2 ? k_hi_words.y
                                         : k_hi_words.w;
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
        uint32_t remote_bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                     : "=r"(remote_bar)
                     : "r"(smem_ptr_to_uint(release_bar)), "r"(warp));
        asm volatile(
            "mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(remote_bar)
            : "memory");
      }
    }
    tl::warpgroup_fence_operand(a_frag + 4 * ki, 4);
    w4a8_decode_word<true>(row0_word, table0, a_frag[4 * ki + 0],
                           a_frag[4 * ki + 2]);
    w4a8_decode_word<true>(row8_word, table1, a_frag[4 * ki + 1],
                           a_frag[4 * ki + 3]);
    tl::warpgroup_fence_operand(a_frag + 4 * ki, 4);
    tl::warpgroup_fence_operand(acc, N / 2);
    tl::warpgroup_arrive();
    tl::wgmma_rs<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3,
                 tl::DataType::kFloat32, 64, N, 32, false, false, 1, 1>(
        a_frag + 4 * ki, uint64_t(desc_b + ((ki * 32) >> 4)),
        reinterpret_cast<uint32_t*>(acc), (ki > 0) || !first);
    tl::warpgroup_commit_batch();
    tl::warpgroup_fence_operand(acc, N / 2);
  }
}

// One WGMMA group per K step: the whole step's operand registers decoded first.
// Imm picks the selector form of w4a8_decode_word.
template <int N, bool Imm>
__device__ __forceinline__ void w4a8_decode_mma_whole(
    float* acc, uint32_t* a_frag, const uint8_t* w_block, const uint8_t* tab,
    int wg, fp8_e4_t* b_base, int b_off, int first, int half_stride) {
  int const thread = static_cast<int>(threadIdx.x) & 127;
  int const r0 = (thread >> 5) * 16 + ((thread & 31) >> 2);
  uint4 table0 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0) * 16);
  uint4 table1 = *reinterpret_cast<const uint4*>(tab + (wg * 64 + r0 + 8) * 16);
  uint4 k_lo_words = *reinterpret_cast<const uint4*>(w_block + thread * 16);
  uint4 k_hi_words =
      *reinterpret_cast<const uint4*>(w_block + half_stride + thread * 16);
  w4a8_decode_word<Imm>(k_lo_words.x, table0, a_frag[0], a_frag[2]);
  w4a8_decode_word<Imm>(k_lo_words.y, table1, a_frag[1], a_frag[3]);
  w4a8_decode_word<Imm>(k_lo_words.z, table0, a_frag[4], a_frag[6]);
  w4a8_decode_word<Imm>(k_lo_words.w, table1, a_frag[5], a_frag[7]);
  w4a8_decode_word<Imm>(k_hi_words.x, table0, a_frag[8], a_frag[10]);
  w4a8_decode_word<Imm>(k_hi_words.y, table1, a_frag[9], a_frag[11]);
  w4a8_decode_word<Imm>(k_hi_words.z, table0, a_frag[12], a_frag[14]);
  w4a8_decode_word<Imm>(k_hi_words.w, table1, a_frag[13], a_frag[15]);
  tl::GmmaDescriptor desc_b;
  tl::initialize_wgmma_descriptor<1, 1, 64>(desc_b, b_base + b_off);
  tl::warpgroup_fence_operand(a_frag, 16);
  tl::warpgroup_fence_operand(acc, N / 2);
  tl::warpgroup_arrive();
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    tl::wgmma_rs<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3,
                 tl::DataType::kFloat32, 64, N, 32, false, false, 1, 1>(
        a_frag + 4 * ki, uint64_t(desc_b + ((ki * 32) >> 4)),
        reinterpret_cast<uint32_t*>(acc), (ki > 0) || !first);
  }
  tl::warpgroup_commit_batch();
  tl::warpgroup_fence_operand(acc, N / 2);
}

}  // namespace tileops
