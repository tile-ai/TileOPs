"""Causal NSA prefill over short, densely selected sequences on Hopper."""

import tilelang
import torch
from tilelang import language as T
from tilelang.layout import make_swizzled_layout

from tileops._kernels.attention.call_spec import NSACall, NSAFwdInterface
from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Entry, Kernel

_HEADS = 24
_KV_HEADS = 2
_HEAD_DIM = 256
_SCALE = _HEAD_DIM**-0.5
_BLOCK_SIZE = 4
# Two consumer warpgroups share the same KV tile across 120 of their 128 rows.
_QUERIES = 10
# Both programs use one counter per four-key block, up to 4096 keys.
_BLOCKS = 1024
_MAX_KEYS = _BLOCK_SIZE * _BLOCKS


@target_cache(maxsize=32)
def _selection_counts_kernel(slots: int):
    @tilelang.jit
    def build():
        tokens = T.dynamic("tokens")
        groups = T.dynamic("groups")

        @T.prim_func
        def selection_counts(
            ids: T.Tensor([tokens, _KV_HEADS, slots], "int32"),
            lengths: T.Tensor([tokens, _KV_HEADS], "int32"),
            counts: T.Tensor([groups, _KV_HEADS, _QUERIES, _BLOCKS], "int16"),
        ):
            with T.Kernel(groups, _KV_HEADS, _QUERIES, threads=128) as (g, h, r):
                query = g * _QUERIES + r
                hist = T.alloc_shared([_BLOCKS], "int32")
                T.clear(hist)
                T.sync_threads()
                if query < tokens:
                    for j in T.Parallel(slots):
                        b = ids[query, h, j]
                        if (j < lengths[query, h]) & (b >= 0) & (b <= query // _BLOCK_SIZE):
                            T.atomic_add(hist[b], 1)
                T.sync_threads()
                for b in T.Parallel(_BLOCKS):
                    counts[g, h, r, b] = T.cast(hist[b], "int16")

        return selection_counts

    return build()


@target_cache(maxsize=32)
def _tiled_prefill_kernel(block_n: int, num_stages: int):
    @tilelang.jit(out_idx=[-1], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
    def build():
        tokens = T.dynamic("tokens")
        groups = T.dynamic("groups")
        rows, dim, heads = 128, _HEAD_DIM, _HEADS // _KV_HEADS
        dtype, fp = "bfloat16", "float32"
        scale = LOG2E * _SCALE

        @T.prim_func
        def tiled_prefill(
            Q: T.Tensor([tokens, _HEADS, dim], dtype),
            K: T.StridedTensor([_KV_HEADS, tokens, dim], (dim, _KV_HEADS * dim, 1), dtype),
            V: T.StridedTensor([_KV_HEADS, tokens, dim], (dim, _KV_HEADS * dim, 1), dtype),
            counts: T.Tensor([groups, _KV_HEADS, _QUERIES, _BLOCKS], "int16"),
            O: T.Tensor([tokens, _HEADS, dim], dtype),
        ):
            with T.Kernel(groups, _KV_HEADS, threads=256) as (ix, h):
                T.assume(tokens <= _MAX_KEYS)
                T.assume(groups <= (_MAX_KEYS + _QUERIES - 1) // _QUERIES)
                # Schedule the longest causal prefixes first.
                g = groups - 1 - ix
                start = g * _QUERIES
                qs = T.alloc_shared([rows, dim], dtype)
                ks = T.alloc_shared([block_n, dim], dtype)
                vs = T.alloc_shared([block_n, dim], dtype)
                hist = T.alloc_shared([_QUERIES, _BLOCKS], "int16")
                T.annotate_layout(
                    {
                        qs: make_swizzled_layout(qs),
                        ks: make_swizzled_layout(ks),
                        vs: make_swizzled_layout(vs),
                    }
                )
                scores = T.alloc_fragment([rows, block_n], fp)
                p = T.alloc_fragment([rows, block_n], dtype)
                out = T.alloc_fragment([rows, dim], fp)
                maximum = T.alloc_fragment([rows], fp)
                previous = T.alloc_fragment([rows], fp)
                alpha = T.alloc_fragment([rows], fp)
                denom = T.alloc_fragment([rows], fp)
                sums = T.alloc_fragment([rows], fp)
                # Copy each token's contiguous heads together for vectorized loads.
                for r in T.unroll(_QUERIES):
                    T.copy(
                        Q[start + r, h * heads : (h + 1) * heads, :],
                        qs[r * heads : (r + 1) * heads, :],
                        disable_tma=True,
                    )
                for i, d in T.Parallel(rows - _QUERIES * heads, dim):
                    qs[i + _QUERIES * heads, d] = T.cast(0, dtype)
                for qi, bj in T.Parallel(_QUERIES, _BLOCKS):
                    hist[qi, bj] = counts[g, h, qi, bj]
                T.clear(out)
                T.clear(denom)
                # Below any finite FP32 dot product scaled by log2(e)/16. A finite
                # initial maximum keeps fully masked tiles from subtracting -inf from itself.
                T.fill(maximum, -1.0e38)
                for t in T.Pipelined(
                    T.ceildiv(T.min(start + _QUERIES, tokens), block_n), num_stages=num_stages
                ):
                    T.copy(K[h, t * block_n : (t + 1) * block_n, :], ks)
                    T.copy(V[h, t * block_n : (t + 1) * block_n, :], vs)
                    T.gemm(
                        qs,
                        ks,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    for i, j in T.Parallel(rows, block_n):
                        key = t * block_n + j
                        r = T.min(i // heads, _QUERIES - 1)
                        scores[i, j] = T.if_then_else(
                            (hist[r, key // _BLOCK_SIZE] > 0) & (key <= start + r),
                            scores[i, j] * scale,
                            -T.infinity(fp),
                        )
                    T.copy(maximum, previous)
                    T.reduce_max(scores, maximum, dim=1, clear=False)
                    for i in T.Parallel(rows):
                        alpha[i] = T.exp2(previous[i] - maximum[i])
                    for i, j in T.Parallel(rows, block_n):
                        # Count repeated slots in both the denominator and the value sum.
                        r = T.min(i // heads, _QUERIES - 1)
                        copies = T.cast(hist[r, (t * block_n + j) // _BLOCK_SIZE], fp)
                        scores[i, j] = copies * T.exp2(scores[i, j] - maximum[i])
                    T.reduce_sum(scores, sums, dim=1)
                    for i in T.Parallel(rows):
                        denom[i] = denom[i] * alpha[i] + sums[i]
                    for i, d in T.Parallel(rows, dim):
                        out[i, d] *= alpha[i]
                    T.copy(scores, p)
                    T.gemm(p, vs, out, clear_accum=False, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(rows, dim):
                    query = start + i // heads
                    if (i < _QUERIES * heads) & (query < tokens):
                        O[query, h * heads + i % heads, d] = T.cast(
                            T.if_then_else(denom[i] > 0, out[i, d] / denom[i], 0.0), dtype
                        )

        return tiled_prefill

    return build()


class NSAFwdVarlenTiledKernel(Kernel, NSAFwdInterface):
    """Read contiguous KV tiles once for ten queries with independent selections."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        if call.batch != 1 or call.key_rows != call.c_seq_len or not call.is_causal:
            return "requires one causal request with as many keys as queries"
        shape = (call.heads, call.heads_kv, call.dim)
        if shape != (_HEADS, _KV_HEADS, _HEAD_DIM) or call.dtype != torch.bfloat16:
            return f"requires {_HEADS}:{_KV_HEADS} bfloat16 heads of width {_HEAD_DIM}"
        if call.scale != _SCALE or call.block_size != _BLOCK_SIZE:
            return f"requires scale {_SCALE} and {_BLOCK_SIZE}-key blocks"
        if call.selected_blocks not in (512, 513):
            return "requires 512 selection slots with an optional tail slot"
        if not 2048 <= call.c_seq_len <= _MAX_KEYS:
            return f"tiles causal prefixes of 2048 to {_MAX_KEYS} keys"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: NSACall) -> Entry:
        return (call.selected_blocks,), lambda: cls(call.selected_blocks)

    def __init__(self, slots: int) -> None:
        super().__init__()
        self.slots = slots
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"block_n": 64, "num_stages": 2}

    def _compile(self, cfg: dict):
        return _selection_counts_kernel(self.slots), _tiled_prefill_kernel(**cfg)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
        offsets: torch.Tensor,
        token_indices: torch.Tensor,
        offsets_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prepare, attend = self.program(self._compile)
        groups = (q.shape[0] + _QUERIES - 1) // _QUERIES
        counts = torch.empty(
            (groups, _KV_HEADS, _QUERIES, _BLOCKS), dtype=torch.int16, device=q.device
        )
        prepare(block_indices, block_counts, counts)
        return attend(q, k.transpose(0, 1), v.transpose(0, 1), counts)
