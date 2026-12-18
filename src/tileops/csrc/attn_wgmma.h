#pragma once

#include <tl_templates/cuda/common.h>

namespace tileops {

// FIXME(staged-rollout): a WGMMA descriptor built in CUDA, not TileLang.
//
// Broken invariant: a TileLang primitive replaces csrc where one exists.
// Why: TileLang 0.1.16 has no register move that is opaque to ptxas
//   without a memory clobber.
// Cleanup: TileLang gains an opaque register move.

// The WGMMA descriptor of a shared tile under swizzle mode Layout (1: 128-byte,
// 3: 32-byte), with its leading and stride byte offsets in 16-byte units. The
// opaque copy keeps ptxas from rebuilding the value from the shared window base
// inside the key loop.
template <int Layout, int LeadingByteOffset, int StrideByteOffset, typename T>
__device__ __forceinline__ uint64_t attn_desc_swizzled(T* tile) {
  tl::GmmaDescriptor desc;
  tl::initialize_wgmma_descriptor<Layout, LeadingByteOffset, StrideByteOffset>(
      desc, tile);
  uint64_t opaque;
  asm volatile("mov.b64 %0, %1;" : "=l"(opaque) : "l"(desc.desc_));
  return opaque;
}

}  // namespace tileops
