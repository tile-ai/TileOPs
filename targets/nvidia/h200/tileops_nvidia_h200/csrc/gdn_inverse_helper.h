#pragma once

#include <cstdint>

namespace tileops {

// FIXME(staged-rollout): the GDN chunk inverse transposes its 8 x 8 register
// tiles through hand-written PTX.
//
// Broken invariant: the GDN prefill kernels are written in TileLang alone.
// Why: TileLang 0.1.16 has no movmatrix.
// Cleanup: call TileLang's movmatrix once it has one, and delete this header.

// An 8 x 8 16-bit tile held as one register a lane, transposed across the warp.
__device__ __forceinline__ uint32_t gdn_transpose8(uint32_t packed_tile) {
  uint32_t transposed_tile;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n"
               : "=r"(transposed_tile)
               : "r"(packed_tile));
  return transposed_tile;
}

}  // namespace tileops
