#pragma once

// Decode, WGMMA, epilogue, scale-table and stream-K helpers of the W4A8 prefill
// GEMM (tileops/_kernels/gemm/w4a8_prefill.py).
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

// Writes pass `pass` (PM tokens) of warpgroup wg's accumulator as bf16(acc * cs
// * as) into a 128B-swizzled [PM tokens][128 rows] tile, two [PM][64] halves:
// byte offset of (m, n8 = n / 8) is (n8 / 8) * PM * 128 + m * 128 + ((n8 % 8) ^
// (m % 8)) * 16. act_scale points at the pass's first token; tokens from mlim
// on read the scale of token mlim - 1 (they are never stored).
// Reads only the live accumulator prefix and zeros inactive eight-token groups.
template <int N, int PM, int ActiveRegs = N / 2>
__device__ __forceinline__ void w4a8_epilogue(float* acc, bfloat16_t* out_smem,
                                              int wg, int pass,
                                              const float* act_scale, float cs0,
                                              float cs1, int mlim) {
  static_assert(ActiveRegs > 0 && ActiveRegs * 2 <= N && ActiveRegs % 4 == 0,
                "active prefix is whole eight-token MMA groups");
  static_assert(N % PM == 0 && PM % 16 == 0,
                "a pass is whole 16-token stmatrix groups of the tile");
  int const t = static_cast<int>(threadIdx.x) & 127;
  int const lane = t & 31;
  int const w = t >> 5;
  int const c = lane & 3;
  uint32_t const base = smem_ptr_to_uint(out_smem);
  int const q = lane >> 3, rr = lane & 7;
  int const n8 = wg * 8 + w * 2 + (q & 1);
  constexpr int kChunks = PM / 8;
  auto bf16x2_bits = [](float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    __nv_bfloat162_raw const raw = v;
    return uint32_t(raw.x) | (uint32_t(raw.y) << 16);
  };
#pragma unroll
  for (int ii = 0; ii < kChunks; ii += 2) {
    int const i = pass * (PM / 8) + ii;
    int const lm = mlim - 1;
    uint32_t r0 = 0, r1 = 0;
    if (i * 4 < ActiveRegs) {
      float const a0 = act_scale[min(ii * 8 + 2 * c, lm)];
      float const a1 = act_scale[min(ii * 8 + 2 * c + 1, lm)];
      r0 = bf16x2_bits(acc[i * 4 + 0] * cs0 * a0, acc[i * 4 + 1] * cs0 * a1);
      r1 = bf16x2_bits(acc[i * 4 + 2] * cs1 * a0, acc[i * 4 + 3] * cs1 * a1);
    }
    uint32_t r2 = 0, r3 = 0;
    if (i * 4 + 4 < ActiveRegs) {
      float const b0 = act_scale[min(ii * 8 + 8 + 2 * c, lm)];
      float const b1 = act_scale[min(ii * 8 + 8 + 2 * c + 1, lm)];
      r2 = bf16x2_bits(acc[i * 4 + 4] * cs0 * b0, acc[i * 4 + 5] * cs0 * b1);
      r3 = bf16x2_bits(acc[i * 4 + 6] * cs1 * b0, acc[i * 4 + 7] * cs1 * b1);
    }
    int const m = ii * 8 + (q >> 1) * 8 + rr;
    uint32_t addr =
        base + (n8 >> 3) * (PM * 128) + m * 128 + (((n8 & 7) ^ (m & 7)) << 4);
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, "
        "%4};\n" ::"r"(addr),
        "r"(r0), "r"(r1), "r"(r2), "r"(r3));
  }
}

// TMA of the 2D box at (c0, c1) into smem_base + off of every CTA in `mask`,
// completing on each CTA's barrier at the same offset as bar.
template <class B>
__device__ __forceinline__ void w4a8_tma_multicast_2d(const CUtensorMap& desc,
                                                      B* bar, void* smem_base,
                                                      int off, int mask, int c0,
                                                      int c1) {
  void* smem = reinterpret_cast<char*>(smem_base) + off;
  uint64_t d = reinterpret_cast<uint64_t>(&desc);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::"
      "bytes."
      "multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(
          smem_ptr_to_uint(smem)),
      "l"(d), "r"(smem_ptr_to_uint(bar)), "r"(c0), "r"(c1), "h"((uint16_t)mask)
      : "memory");
}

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

// rom[s * 16 + c] = the table of scale byte s, for every s. Every thread of the
// block takes part.
__device__ __forceinline__ void w4a8_scale_rom_fill(const uint8_t* rom_c) {
  uint8_t* rom = const_cast<uint8_t*>(rom_c);
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    w4a8_store_table(rom + i * 16, static_cast<uint32_t>(i));
  }
}

// A table lane serves rows row0 and row0 + 32 of a 128-row tile; ring[d * 2 +
// j] holds the scale byte of row row0 + 32 * j at the d-th of Depth K steps
// ahead. With Clamp, rows from rlim on read row rlim - 1 (rows past N, whose
// results are never stored).
template <bool Clamp>
__device__ __forceinline__ int w4a8_ring_row(int row, int rlim) {
  return Clamp ? min(row, rlim - 1) : row;
}

// Loads K steps kb .. kb + Depth - 1 into slots 0 .. Depth - 1; steps from ke
// on read step ke - 1.
template <int Depth, bool Clamp>
__device__ __forceinline__ void w4a8_ring_fill(uint32_t* ring,
                                               const fp8_e4_t* gs, int ld,
                                               int row0, int kb, int ke,
                                               int rlim) {
  const uint8_t* g = reinterpret_cast<const uint8_t*>(gs);
#pragma unroll
  for (int d = 0; d < Depth; ++d) {
    int kk = min(kb + d, ke - 1);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      ring[d * 2 + j] =
          __ldg(g + w4a8_ring_row<Clamp>(row0 + 32 * j, rlim) * ld + kk);
  }
}

// Copies the tables of ring slot `slot` from rom into the stage's tables.
__device__ __forceinline__ void w4a8_ring_tables(const uint8_t* tab_stage_c,
                                                 int row0, const uint32_t* ring,
                                                 const uint8_t* rom, int slot) {
  uint8_t* tab_stage = const_cast<uint8_t*>(tab_stage_c);
#pragma unroll
  for (int j = 0; j < 2; ++j)
    *reinterpret_cast<uint4*>(tab_stage + (row0 + 32 * j) * 16) =
        *reinterpret_cast<const uint4*>(rom + ring[slot * 2 + j] * 16);
}

// Shifting ring (even K-step counts): drops slot 0 and loads K step kk_next
// into the last slot.
template <int Depth, bool Clamp>
__device__ __forceinline__ void w4a8_ring_shift(uint32_t* ring,
                                                const fp8_e4_t* gs, int ld,
                                                int row0, int kk_next, int ke,
                                                int rlim) {
  const uint8_t* g = reinterpret_cast<const uint8_t*>(gs);
#pragma unroll
  for (int i = 0; i < (Depth - 1) * 2; ++i) ring[i] = ring[i + 2];
  int kk = min(kk_next, ke - 1);
#pragma unroll
  for (int j = 0; j < 2; ++j)
    ring[(Depth - 1) * 2 + j] =
        __ldg(g + w4a8_ring_row<Clamp>(row0 + 32 * j, rlim) * ld + kk);
}

// Unrolled ring (odd K-step counts): slot `slot` always holds the K step it
// serves; loads K step kk_next into it. `slot` is a literal at every call, so
// the ring stays in registers.
template <bool Clamp>
__device__ __forceinline__ void w4a8_ring_load(uint32_t* ring,
                                               const fp8_e4_t* gs, int ld,
                                               int row0, int kk_next, int ke,
                                               int rlim, int slot) {
  const uint8_t* g = reinterpret_cast<const uint8_t*>(gs);
  int kk = min(kk_next, ke - 1);
#pragma unroll
  for (int j = 0; j < 2; ++j)
    ring[slot * 2 + j] =
        __ldg(g + w4a8_ring_row<Clamp>(row0 + 32 * j, rlim) * ld + kk);
}

// Stores this thread's R accumulators at ws_c + off, the caller's off ending in
// lt * 4 for consumer thread lt of Threads: float4 chunk j at j * Threads * 4
// floats past it, through L2. The caller's barrier and w4a8_count_partial order
// the stores before the count.
template <int R, int Threads>
__device__ __forceinline__ void w4a8_store_partial(const float* acc,
                                                   const float* ws_c, int off) {
  float* p = const_cast<float*>(ws_c) + off;
#pragma unroll
  for (int j = 0; j < R / 4; ++j)
    __stcg(reinterpret_cast<float4*>(p + j * Threads * 4),
           make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2],
                       acc[4 * j + 3]));
}

// Adds to acc the partial w4a8_store_partial<R, Threads> stored at ws + off.
template <int R, int Threads>
__device__ __forceinline__ void w4a8_add_partial(float* acc, const float* ws,
                                                 int off) {
  const float* p = ws + off;
#pragma unroll
  for (int j = 0; j < R / 4; ++j) {
    float4 v = __ldcg(reinterpret_cast<const float4*>(p + j * Threads * 4));
    acc[4 * j] += v.x;
    acc[4 * j + 1] += v.y;
    acc[4 * j + 2] += v.z;
    acc[4 * j + 3] += v.w;
  }
}

// Counts one stored partial of tile idx (acquire-release); the call that
// completes nc returns 1 after clearing the count. One thread calls it, after a
// barrier over every thread that stored.
__device__ __forceinline__ int w4a8_count_partial(const int* cnt_base, int idx,
                                                  int nc) {
  int* cnt = const_cast<int*>(cnt_base) + idx;
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
               : "=r"(old)
               : "l"(cnt)
               : "memory");
  if (old != nc - 1) return 0;
  *cnt = 0;
  return 1;
}

// Returns 1, after clearing the count, when tile idx already has `parts`
// stored partials (acquire); 0 otherwise. One thread calls it.
__device__ __forceinline__ int w4a8_take_partials(const int* cnt_base, int idx,
                                                  int parts) {
  int* cnt = const_cast<int*>(cnt_base) + idx;
  int seen;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];"
               : "=r"(seen)
               : "l"(cnt)
               : "memory");
  if (seen != parts) return 0;
  *cnt = 0;
  return 1;
}

}  // namespace tileops
