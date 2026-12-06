#pragma once

#include <cuda.h>
#include <tl_templates/cuda/common.h>

namespace tileops {

// One TMA store of a staged box to a rank-2 tensor at {x, y}; the box is
// clipped at the tensor's extents. The caller commits the bulk group
// (``T.tma_store_arrive``) and waits for it (``T.tma_store_wait``), so the wait
// can be deferred to the next tile's epilogue and overlap its mainloop.
__device__ __forceinline__ void tma_store_2d_issue(
    const CUtensorMap& descriptor, void const* smem_ptr, int x, int y) {
  uint64_t desc = reinterpret_cast<uint64_t>(&descriptor);
  uint32_t src = smem_ptr_to_uint(smem_ptr);
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
      "[%0, {%2, %3}], [%1];"
      :
      : "l"(desc), "r"(src), "r"(x), "r"(y)
      : "memory");
}

// One TMA store of a staged box to a rank-3 tensor at {x, y, z}, committed and
// waited for as tma_store_2d_issue's.
__device__ __forceinline__ void tma_store_3d_issue(
    const CUtensorMap& descriptor, void const* smem_ptr, int x, int y, int z) {
  uint64_t desc = reinterpret_cast<uint64_t>(&descriptor);
  uint32_t src = smem_ptr_to_uint(smem_ptr);
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group "
      "[%0, {%2, %3, %4}], [%1];"
      :
      : "l"(desc), "r"(src), "r"(x), "r"(y), "r"(z)
      : "memory");
}

}  // namespace tileops
