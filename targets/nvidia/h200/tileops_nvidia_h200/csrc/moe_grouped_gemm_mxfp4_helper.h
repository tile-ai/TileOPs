#pragma once

namespace tileops {

// FIXME(staged-rollout): a hand-written vote over a named barrier.
//
// Broken invariant: a TileLang primitive replaces csrc where one exists.
// Why: TileLang 0.1.16 has no barrier.red, the vote over a named barrier that
// only some of the block's threads reach.
// Cleanup: call TileLang's form once it has one.
//
// Whether ``value`` holds for every one of ``count`` threads at named barrier
// ``id``, which they all reach.
__device__ __forceinline__ int mxfp4_all_threads(int value, int id, int count) {
  int result;
  asm volatile(
      "{\n .reg .pred p, q;\n setp.ne.s32 p, %1, 0;\n"
      " barrier.red.and.pred q, %2, %3, p;\n selp.s32 %0, 1, 0, q;\n}"
      : "=r"(result)
      : "r"(value), "r"(id), "r"(count)
      : "memory");
  return result;
}

}  // namespace tileops
