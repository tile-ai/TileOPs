"""Windowed BF16 query-key contractions followed by a ReLU head sum."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import ReLUIndexScoresCall, ReLUIndexScoresFwdInterface
from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import Entry, Kernel

__all__ = ["ReLUIndexScoresKernel"]


@target_cache(maxsize=32)
def _relu_index_scores_kernel(heads, dim):
    padded_heads = 1 << (heads - 1).bit_length()
    padded_dim = max(16, 1 << (dim - 1).bit_length())
    # At least sixteen query-head rows feed the tensor-core contraction.
    block_q = max(1, 16 // padded_heads)

    @tilelang.jit(out_idx=[-1])
    def build(block_n):
        # Extents also form flattened global offsets, which can exceed int32.
        batch = T.dynamic("batch", "int64")
        queries = T.dynamic("queries", "int64")
        keys = T.dynamic("keys", "int64")

        @T.prim_func
        def main(
            Q: T.Tensor((batch, queries, heads, dim), "bfloat16"),
            K: T.Tensor((batch, keys, dim), "bfloat16"),
            Starts: T.Tensor((batch, queries), "int32"),
            Ends: T.Tensor((batch, queries), "int32"),
            Scores: T.Tensor((batch, queries, keys), "float32"),
        ):
            key_tiles = T.cast(T.ceildiv(keys, block_n), "uint32")
            query_tiles = T.cast(T.ceildiv(queries, block_q), "uint32")
            # Flatten the grid so long queries are not limited by CUDA's grid.y extent.
            with T.Kernel(T.cast(key_tiles, "int64") * query_tiles * batch, threads=128) as tile:
                # Tile IDs are nonnegative; widen them before computing global element offsets.
                tile32 = T.cast(tile, "uint32")
                bn = T.cast(tile32 % key_tiles, "int64")
                bq = T.cast((tile32 // key_tiles) % query_tiles, "int64")
                b = T.cast(tile32 // (key_tiles * query_tiles), "int64")
                q_s = T.alloc_shared((block_q * padded_heads, padded_dim), "bfloat16")
                k_s = T.alloc_shared((block_n, padded_dim), "bfloat16")
                dots = T.alloc_fragment((block_n, block_q * padded_heads), "float32")
                rectified = T.reshape(dots, (block_n, block_q, padded_heads))
                sums = T.alloc_fragment((block_n, block_q), "float32")
                live = T.alloc_var("int32", init=0)
                for i in T.serial(block_q):
                    s = bq * block_q + i
                    if s < queries:
                        lo = Starts[b, s]
                        hi = Ends[b, s]
                        if lo < hi and lo < (bn + 1) * block_n and hi > bn * block_n:
                            live = 1
                # A wholly invisible key tile loads neither operand and does no dot products.
                if live != 0:
                    for i, d in T.Parallel(block_q * padded_heads, padded_dim):
                        s = bq * block_q + i // padded_heads
                        h = i % padded_heads
                        q_s[i, d] = T.if_then_else(
                            s < queries and h < heads and d < dim, Q[b, s, h, d], 0
                        )
                    for n, d in T.Parallel(block_n, padded_dim):
                        row = bn * block_n + n
                        k_s[n, d] = T.if_then_else(row < keys and d < dim, K[b, row, d], 0)
                    T.gemm(k_s, q_s, dots, transpose_B=True, clear_accum=True)
                    for n, i, h in T.Parallel(block_n, block_q, padded_heads):
                        rectified[n, i, h] = T.max(rectified[n, i, h], 0)
                    T.reduce_sum(rectified, sums, dim=2)
                    for i, n in T.Parallel(block_q, block_n):
                        s, key = bq * block_q + i, bn * block_n + n
                        if s < queries and key < keys:
                            Scores[b, s, key] = T.if_then_else(
                                key >= Starts[b, s] and key < Ends[b, s],
                                sums[n, i],
                                -T.infinity("float32"),
                            )
                else:
                    for i, n in T.Parallel(block_q, block_n):
                        s, key = bq * block_q + i, bn * block_n + n
                        if s < queries and key < keys:
                            Scores[b, s, key] = -T.infinity("float32")

        return main

    return build


class ReLUIndexScoresKernel(Kernel, ReLUIndexScoresFwdInterface):
    """BF16 tensor-core tiles, culled by the device-resident query windows."""

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def refusal(cls, call: ReLUIndexScoresCall) -> str | None:
        if call.heads > 32 or call.dim > 256:
            return "head tiles support at most 32 heads and head dimension 256"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: ReLUIndexScoresCall) -> Entry:
        index = call.device_index
        return (call.heads, call.dim, index), lambda: cls(call.heads, call.dim, index)

    def __init__(self, heads: int, dim: int, device_index: int) -> None:
        super().__init__(device_index=device_index)
        self.heads, self.dim = heads, dim
        self.kernel = _relu_index_scores_kernel(heads, dim)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"block_n": 64}

    @property
    def autotune_configs(self) -> list[dict]:
        return [{"block_n": n} for n in (32, 64, 128)]

    @property
    def autotune_supply_prog(self):
        def supply(params):
            # A fixed decode workload tunes the shared entry independently of its first call.
            batch, queries, keys = 1, 1, 1032
            device = torch.device("cuda", self.device_index)
            return [
                torch.randn(
                    (batch, queries, self.heads, self.dim), dtype=torch.bfloat16, device=device
                ),
                torch.randn((batch, keys, self.dim), dtype=torch.bfloat16, device=device),
                torch.zeros((batch, queries), dtype=torch.int32, device=device),
                torch.full((batch, queries), keys, dtype=torch.int32, device=device),
            ]

        return supply

    def forward(self, q, k, starts, ends):
        if not q.shape[0] or not q.shape[1] or not k.shape[1]:
            return torch.empty((*q.shape[:2], k.shape[1]), dtype=torch.float32, device=q.device)
        return self.program(lambda cfg: self.kernel(**cfg))(q, k, starts, ends)
