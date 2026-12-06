#pragma once

#include <cuda.h>
#include <cutlass/float8.h>
#include <tl_templates/cuda/barrier.h>
#include <tl_templates/cuda/common.h>
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/instruction/wgmma.h>
#include <tl_templates/cuda/intrin.h>

#include <cstring>
#include <cute/algorithm/gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90.hpp>
#include <cute/arch/mma_sm90.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/builders/sm90_common.inl>
#include <type_traits>

#include "dense_wgmma_helper.h"
#include "pack.h"

namespace tileops {

// Promote one 64xNx128 WGMMA partial in its per-thread accumulator layout,
// with no 2-D fragment between K blocks. The three scales arrive by value:
// the stage is already released, so nothing here may read its shared memory.
template <int BlockN>
__device__ __forceinline__ void fp8_gemm_1d2d_promote(float* partial,
                                                      float* final_accum,
                                                      float scale_a_row0,
                                                      float scale_a_row1,
                                                      float scale_b) {
  float const scale0 = scale_a_row0 * scale_b;
  float const scale1 = scale_a_row1 * scale_b;
#pragma unroll
  for (int i = 0; i < BlockN / 8; ++i) {
    final_accum[i * 4 + 0] += scale0 * partial[i * 4 + 0];
    final_accum[i * 4 + 1] += scale0 * partial[i * 4 + 1];
  }
#pragma unroll
  for (int i = 0; i < BlockN / 8; ++i) {
    final_accum[i * 4 + 2] += scale1 * partial[i * 4 + 2];
    final_accum[i * 4 + 3] += scale1 * partial[i * 4 + 3];
  }
}

template <int BlockN>
__device__ __forceinline__ void fp8_gemm_raw_acc_stsm_bf16(
    float* accumulator, bfloat16_t* output_smem) {
  int const lane = static_cast<int>(threadIdx.x) & 31;
  int const warp_in_group = (static_cast<int>(threadIdx.x) >> 5) & 3;
#pragma unroll
  for (int i = 0; i < (BlockN / 2) / 8; ++i) {
    auto* dst = reinterpret_cast<cute::uint128_t*>(
        reinterpret_cast<__nv_bfloat16*>(output_smem) +
        (warp_in_group * 16 + lane % 16) * BlockN + i * 16 + 8 * (lane / 16));
    cute::SM90_U32x4_STSM_N::copy(
        pack_f32x2<bfloat16_t>(accumulator[i * 8 + 0], accumulator[i * 8 + 1]),
        pack_f32x2<bfloat16_t>(accumulator[i * 8 + 2], accumulator[i * 8 + 3]),
        pack_f32x2<bfloat16_t>(accumulator[i * 8 + 4], accumulator[i * 8 + 5]),
        pack_f32x2<bfloat16_t>(accumulator[i * 8 + 6], accumulator[i * 8 + 7]),
        *dst);
  }
}

template <int BlockN, typename OutT>
__device__ __forceinline__ void fp8_gemm_raw_acc_store_global_vec2(
    float* accumulator, OutT* output, int leading_dim, int m_start, int n_start,
    int shape_m, int shape_n) {
  using MutableOutT = std::remove_const_t<OutT>;
  MutableOutT* out = const_cast<MutableOutT*>(output);
  int const lane = static_cast<int>(threadIdx.x) & 31;
  int const warp_in_group = (static_cast<int>(threadIdx.x) >> 5) & 3;
  int const row0 = m_start + warp_in_group * 16 + lane / 4;
  int const row1 = row0 + 8;
#pragma unroll
  for (int i = 0; i < BlockN / 8; ++i) {
    int const col = n_start + i * 8 + (lane % 4) * 2;
    if (col + 1 < shape_n) {
      if (row0 < shape_m) {
        uint32_t packed;
        MutableOutT values[2];
        values[0] = static_cast<MutableOutT>(accumulator[i * 4 + 0]);
        values[1] = static_cast<MutableOutT>(accumulator[i * 4 + 1]);
        memcpy(&packed, values, sizeof(packed));
        *reinterpret_cast<uint32_t*>(out + row0 * leading_dim + col) = packed;
      }
      if (row1 < shape_m) {
        uint32_t packed;
        MutableOutT values[2];
        values[0] = static_cast<MutableOutT>(accumulator[i * 4 + 2]);
        values[1] = static_cast<MutableOutT>(accumulator[i * 4 + 3]);
        memcpy(&packed, values, sizeof(packed));
        *reinterpret_cast<uint32_t*>(out + row1 * leading_dim + col) = packed;
      }
    }
  }
}

// Prefetch one 2-D TMA box into L2 without a shared-memory destination or
// barrier.
__device__ __forceinline__ void fp8_tma_prefetch_2d(
    const CUtensorMap& descriptor, int x, int y) {
  uint64_t desc = reinterpret_cast<uint64_t>(&descriptor);
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
               :
               : "l"(desc), "r"(x), "r"(y)
               : "memory");
}

// Warpgroup g's 64 rows, 64g..64g+63, of a 128-row A wave times a B stage, both
// 128B-swizzled and K-major. ``group`` is the consumer warpgroup index, which
// the caller broadcasts from lane 0 once (``T.shfl_sync``), so the compiler can
// prove it warp-uniform and keeps both descriptors in uniform registers.
template <int BlockN>
__device__ __forceinline__ void fp8_wave_wgmma_64xN(float* accumulator,
                                                    fp8_e4_t* a_wave,
                                                    fp8_e4_t* b_stage,
                                                    int group) {
  dense_wgmma_8bit_64xN<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32,
                        BlockN, 1>(accumulator, a_wave + group * 64 * 128,
                                   b_stage, 0, 0);
}

// Fold one 64xN WGMMA partial into its accumulator under per-row A scales and
// per-column B scales (1x128 ``scale_b``). ``row_scale`` holds this thread's
// two rows' A scales; ``scale_b_col`` is the K-step's column of a [N][Group]
// staging of ``scale_b``, so column j's scale sits Group floats past column j
// - 1. Each column pair is read once, not once per accumulator element.
template <int BlockN, int Group>
__device__ __forceinline__ void fp8_wave_fold_per_column(
    float* final_accum, float const* partial, float const* row_scale,
    float const* scale_b_col) {
  int const lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int i = 0; i < BlockN / 8; ++i) {
    int const col = i * 8 + (lane % 4) * 2;
    float const b0 = scale_b_col[col * Group];
    float const b1 = scale_b_col[(col + 1) * Group];
    final_accum[i * 4 + 0] += partial[i * 4 + 0] * (row_scale[0] * b0);
    final_accum[i * 4 + 1] += partial[i * 4 + 1] * (row_scale[0] * b1);
    final_accum[i * 4 + 2] += partial[i * 4 + 2] * (row_scale[1] * b0);
    final_accum[i * 4 + 3] += partial[i * 4 + 3] * (row_scale[1] * b1);
  }
}

// Fold one 64xN WGMMA partial into its accumulator when the tile can span two
// 128x128 ``scale_b`` blocks: columns below ``former`` (a multiple of 8) take
// ``row_scale``, the rest ``row_scale1``. Each 8-column chunk picks its pair of
// row scales once, not once an element.
template <int BlockN>
__device__ __forceinline__ void fp8_wave_fold_split(float* final_accum,
                                                    float const* partial,
                                                    float const* row_scale,
                                                    float const* row_scale1,
                                                    int former) {
#pragma unroll
  for (int i = 0; i < BlockN / 8; ++i) {
    bool const first = i * 8 < former;
    float const s0 = first ? row_scale[0] : row_scale1[0];
    float const s1 = first ? row_scale[1] : row_scale1[1];
    final_accum[i * 4 + 0] += partial[i * 4 + 0] * s0;
    final_accum[i * 4 + 1] += partial[i * 4 + 1] * s0;
    final_accum[i * 4 + 2] += partial[i * 4 + 2] * s1;
    final_accum[i * 4 + 3] += partial[i * 4 + 3] * s1;
  }
}

// Fold one 64xN WGMMA partial into its accumulator when the tile can span three
// 128x128 ``scale_b`` blocks: columns below ``Former`` take ``row_scale``, the
// next 128 ``row_scale1``, the rest ``row_scale2``. ``Former`` is a template
// argument, so each 8-column chunk's scales are fixed at compile time; a
// runtime ``former`` costs a select or a move per chunk and K block.
template <int BlockN, int Former>
__device__ __forceinline__ void fp8_wave_fold_three(float* final_accum,
                                                    float const* partial,
                                                    float const* row_scale,
                                                    float const* row_scale1,
                                                    float const* row_scale2) {
#pragma unroll
  for (int i = 0; i < BlockN / 8; ++i) {
    float const* scale = i * 8 < Former         ? row_scale
                         : i * 8 < Former + 128 ? row_scale1
                                                : row_scale2;
    final_accum[i * 4 + 0] += partial[i * 4 + 0] * scale[0];
    final_accum[i * 4 + 1] += partial[i * 4 + 1] * scale[0];
    final_accum[i * 4 + 2] += partial[i * 4 + 2] * scale[1];
    final_accum[i * 4 + 3] += partial[i * 4 + 3] * scale[1];
  }
}

}  // namespace tileops
