"""Windowed BF16 query-key contractions followed by a ReLU head sum."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import ReLUIndexScoresCall, ReLUIndexScoresFwdInterface
from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import WGMMA_ROWS
from tileops._kernels.kernel_base import Entry, Kernel

__all__ = ["ReLUIndexScoresKernel"]


def _padded(heads, dim):
    """The head count and head dimension a program pads to: powers of two, the dimension at
    least 16."""
    return 1 << (heads - 1).bit_length(), max(16, 1 << (dim - 1).bit_length())


@target_cache(maxsize=32)
def _relu_index_scores_kernel(heads, dim, weighted):
    padded_heads, padded_dim = _padded(heads, dim)
    # At least sixteen query-head rows feed the tensor-core contraction.
    min_block_q = max(1, 16 // padded_heads)

    @tilelang.jit(out_idx=[-1])
    def build(block_n, block_q=min_block_q, threads=128):
        # Extents also form flattened global offsets, which can exceed int32.
        batch = T.dynamic("batch", "int64")
        queries = T.dynamic("queries", "int64")
        keys = T.dynamic("keys", "int64")

        @T.macro
        def score(Q, K, Starts, Ends, Weights, Scores):
            key_tiles = T.cast(T.ceildiv(keys, block_n), "uint32")
            query_tiles = T.cast(T.ceildiv(queries, block_q), "uint32")
            # Flatten the grid so long queries are not limited by CUDA's grid.y extent.
            with T.Kernel(
                T.cast(key_tiles, "int64") * query_tiles * batch, threads=threads
            ) as tile:
                # Tile IDs are nonnegative; widen them before computing global element offsets.
                tile32 = T.cast(tile, "uint32")
                bn = T.cast(tile32 % key_tiles, "int64")
                bq = T.cast((tile32 // key_tiles) % query_tiles, "int64")
                b = T.cast(tile32 // (key_tiles * query_tiles), "int64")
                q_s = T.alloc_shared((block_q * padded_heads, padded_dim), "bfloat16")
                k_s = T.alloc_shared((block_n, padded_dim), "bfloat16")
                if weighted:
                    w_s = T.alloc_shared((block_q, padded_heads), "float32")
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
                    if weighted:
                        for i, h in T.Parallel(block_q, padded_heads):
                            s = bq * block_q + i
                            w_s[i, h] = T.if_then_else(
                                s < queries and h < heads, Weights[b, s, h], 0
                            )
                    for n, d in T.Parallel(block_n, padded_dim):
                        row = bn * block_n + n
                        k_s[n, d] = T.if_then_else(row < keys and d < dim, K[b, row, d], 0)
                    T.gemm(k_s, q_s, dots, transpose_B=True, clear_accum=True)
                    for n, i, h in T.Parallel(block_n, block_q, padded_heads):
                        if weighted:
                            rectified[n, i, h] = T.max(rectified[n, i, h], 0) * w_s[i, h]
                        else:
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

        if weighted:

            @T.prim_func
            def weighted_main(
                Q: T.Tensor((batch, queries, heads, dim), "bfloat16"),
                K: T.Tensor((batch, keys, dim), "bfloat16"),
                Starts: T.Tensor((batch, queries), "int32"),
                Ends: T.Tensor((batch, queries), "int32"),
                Weights: T.Tensor((batch, queries, heads), "float32"),
                Scores: T.Tensor((batch, queries, keys), "float32"),
            ):
                score(Q, K, Starts, Ends, Weights, Scores)

            return weighted_main

        @T.prim_func
        def main(
            Q: T.Tensor((batch, queries, heads, dim), "bfloat16"),
            K: T.Tensor((batch, keys, dim), "bfloat16"),
            Starts: T.Tensor((batch, queries), "int32"),
            Ends: T.Tensor((batch, queries), "int32"),
            Scores: T.Tensor((batch, queries, keys), "float32"),
        ):
            score(Q, K, Starts, Ends, None, Scores)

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
        args = (call.heads, call.dim, call.device_index, call.weighted)
        return args, lambda: cls(*args[:3], weighted=call.weighted)

    def __init__(self, heads: int, dim: int, device_index: int, *, weighted: bool = False) -> None:
        super().__init__(device_index=device_index)
        self.heads, self.dim, self.weighted = heads, dim, weighted
        self.kernel = _relu_index_scores_kernel(heads, dim, weighted)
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
            inputs = [
                torch.randn(
                    (batch, queries, self.heads, self.dim), dtype=torch.bfloat16, device=device
                ),
                torch.randn((batch, keys, self.dim), dtype=torch.bfloat16, device=device),
                torch.zeros((batch, queries), dtype=torch.int32, device=device),
                torch.full((batch, queries), keys, dtype=torch.int32, device=device),
            ]
            if self.weighted:
                inputs.append(torch.randn((batch, queries, self.heads), device=device))
            return inputs

        return supply

    def forward(self, q, k, starts, ends, head_weights=None):
        if not q.shape[0] or not q.shape[1] or not k.shape[1]:
            return torch.empty((*q.shape[:2], k.shape[1]), dtype=torch.float32, device=q.device)
        inputs = (
            (q, k, starts, ends) if head_weights is None else (q, k, starts, ends, head_weights)
        )
        # A wide block takes 128 query-head rows of 128 keys under two warpgroups, so each key
        # tile is read once for several queries instead of once per query.
        wide_rows, wide_keys = 128, 128
        # With fewer heads a wide tile spans so many queries that its longer epilogue outweighs
        # the key reads it shares. 16 is chosen between 4 heads, which lost on most shapes timed,
        # and 32, which won on every shape past the tile-count gate (8 was mixed); it is not a
        # measured break-even.
        wide_min_heads = 16
        # A small grid of wide tiles leaves SMs idle that the narrow tiles' larger grid keeps
        # busy. Three quarters of the SMs is chosen between the losing and winning tile counts
        # timed at 32 heads on one SM90 part; it is not a measured break-even on others.
        wide_min_tiles = self.build_target.sm_count * 3 // 4
        # Only SM90 sums a query's heads in the same order in both programs (a run of heads per
        # thread, then a lane shuffle); SM80-89's narrow program joins two warps' partial sums
        # through shared memory, so the wide tile would change their rounding.
        sm90 = self.build_target.arch == 90
        # `refusal`'s head-dimension bound of 256 keeps the wide block's shared memory, BF16 query
        # rows and keys plus FP32 head weights, at 128.5 KiB, within what an SM90 block may hold.
        padded_heads = _padded(self.heads, self.dim)[0]
        block_q = max(1, wide_rows // padded_heads)
        batch, queries, keys = q.shape[0], q.shape[1], k.shape[1]
        tiles = batch * -(-queries // block_q) * -(-keys // wide_keys)
        # A call of fewer queries than a wide block, such as a decode step over a long cache,
        # would leave rows of every block empty.
        wide = (
            sm90 and self.heads >= wide_min_heads and queries >= block_q and tiles >= wide_min_tiles
        )

        def build(cfg, wide):
            # A narrow program of fewer keys than a WGMMA's rows lowers to warp MMA and sums heads
            # through shared memory, as on SM80-89, so the wide tile serves only beside WGMMA ones.
            if wide and cfg["block_n"] >= WGMMA_ROWS:
                return self.kernel(block_n=wide_keys, block_q=block_q, threads=256)
            return self.kernel(**cfg)

        return self.program(build, wide)(*inputs)
