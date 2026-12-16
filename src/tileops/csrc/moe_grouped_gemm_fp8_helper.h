#pragma once

#include <tl_templates/cuda/common.h>
#include <tl_templates/cuda/cuda_fp8.h>
#include <tl_templates/cuda/instruction/wgmma.h>
#include <tl_templates/cuda/intrin.h>

namespace tileops {

// FIXME(staged-rollout): a hand-written K step of the FP8 M-grouped GEMM.
//
// Broken invariant: a TileLang primitive replaces csrc where one exists.
// Why: moe_fp8_wgmma_descriptor_low_word and moe_fp8_wgmma_k128_step broadcast
// a descriptor's low word from lane 0 and hold it in uniform registers across
// the persistent loop; TileLang 0.1.16's WGMMA descriptor has no word access.
// Cleanup: form the descriptors in TileLang once it can broadcast a
// descriptor word.

// The low 32 bits of a 128B-swizzled K-major WGMMA descriptor, broadcast from
// lane 0.
__device__ __forceinline__ uint32_t moe_fp8_wgmma_descriptor_low_word(fp8_e4_t* smem) {
  tl::GmmaDescriptor descriptor;
  tl::initialize_wgmma_descriptor<1, 1, 64>(descriptor, smem);
  return __shfl_sync(0xffffffff, descriptor.reg32_[0], 0);
}

// One 64 x BlockN x 128 product of a warp-group, overwriting ``accumulator``.
// ``a_descriptor_low_word`` and ``b_descriptor_low_word`` are the low words of
// moe_fp8_wgmma_descriptor_low_word.
template <int BlockN>
__device__ __forceinline__ void moe_fp8_wgmma_k128_step(
    float* accumulator, uint32_t a_descriptor_low_word,
    uint32_t b_descriptor_low_word) {
  // The descriptors' high 32 bits, as initialize_wgmma_descriptor<1, 1, 64>
  // sets them: the 1024-byte stride byte offset and the 128B swizzle mode.
  constexpr uint64_t kDescriptorHighWord = uint64_t(0x40000040u) << 32;
  tl::warpgroup_fence_operand(accumulator, BlockN / 2);
  tl::warpgroup_arrive();
#pragma unroll
  for (int ki = 0; ki < 4; ++ki) {
    tl::wgmma_ss<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3,
                 tl::DataType::kFloat32, 64, BlockN, 32, false, false, 1, 1>(
        kDescriptorHighWord | uint64_t(a_descriptor_low_word + ki * 2),
        kDescriptorHighWord | uint64_t(b_descriptor_low_word + ki * 2),
        reinterpret_cast<uint32_t*>(accumulator), 0 < ki ? 1 : 0);
  }
  tl::warpgroup_commit_batch();
  tl::warpgroup_fence_operand(accumulator, BlockN / 2);
}

}  // namespace tileops
