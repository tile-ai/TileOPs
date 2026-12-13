"""Build Mamba-2 SSD chunk states as a weighted ``x.T @ B`` tile.

The input is sequence-fused while the float32 output is ``(B, C, H, P,
N)``. The weight uses the chunk-local decay ending at the chunk's last token; its
exponent is clamped to zero from above for numerical safety.
"""

import itertools
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.mamba.call_spec import SSDChunkStateCall, SSDChunkStateFwdInterface
from tileops._kernels.tiling import align_up

__all__ = ["SSDChunkStateFwdKernel"]


@target_cache(maxsize=32)
def _ssd_chunk_state_fwd_kernel(
    batch: int,
    num_chunks: int,
    chunk_len: int,
    n_heads: int,
    d_head: int,
    d_state: int,
    n_groups: int,
    dtype: str = "float16",
) -> Callable:
    accum_dtype = "float"

    B = batch
    C = num_chunks
    Q = chunk_len
    H = n_heads
    P = d_head
    N = d_state
    G = n_groups
    S = C * Q
    HEADS_PER_GROUP = H // G

    @tilelang.jit(out_idx=[-1])
    def kernel_func(
        block_n: int,
        block_p: int,
        block_l: int,
        threads: int,
        num_stages: int,
    ):
        @T.prim_func
        def main(
            x: T.Tensor((B, S, H, P), dtype),  # type: ignore
            Bmat: T.Tensor((B, S, G, N), dtype),  # type: ignore
            dt: T.Tensor((B, H, C, Q), dtype),  # type: ignore
            dA_cumsum: T.Tensor((B, H, C, Q), accum_dtype),  # type: ignore
            out: T.Tensor((B, C, H, P, N), accum_dtype),  # type: ignore
        ):
            with T.Kernel(
                B * H * C,
                T.ceildiv(P, block_p),
                T.ceildiv(N, block_n),
                threads=threads,
            ) as (bhc, bp, bn):
                bz = bhc // (C * H)
                bc = (bhc % (C * H)) // H
                bh = bhc % H

                n0 = bn * block_n
                p0 = bp * block_p

                bg = bh // HEADS_PER_GROUP

                chunk_start = bc * Q

                acc = T.alloc_fragment((block_p, block_n), accum_dtype)
                T.clear(acc)

                dA_end = dA_cumsum[bz, bh, bc, Q - 1]

                # Share one fp32 weight per chunk position across output columns; the barrier
                # makes it visible before scaling x. Only the scaled tile rounds to storage dtype.
                w_tile = T.alloc_shared((block_l,), accum_dtype)
                x_scaled = T.alloc_shared((block_l, block_p), dtype)
                b_tile = T.alloc_shared((block_l, block_n), dtype)

                for l_blk in T.Pipelined(
                    T.ceildiv(Q, block_l),
                    num_stages=num_stages,
                ):
                    l0 = l_blk * block_l

                    for ll in T.Parallel(block_l):
                        l_idx = l0 + ll
                        dA_l = T.if_then_else(
                            l_idx < Q,
                            dA_cumsum[bz, bh, bc, l_idx],
                            T.float32(0.0),
                        )
                        dt_l = T.if_then_else(
                            l_idx < Q,
                            T.cast(dt[bz, bh, bc, l_idx], accum_dtype),
                            T.float32(0.0),
                        )
                        w_tile[ll] = T.exp(T.min(dA_end - dA_l, T.float32(0.0))) * dt_l
                    T.sync_threads()

                    for ll, pp in T.Parallel(block_l, block_p):
                        l_idx = l0 + ll
                        p_idx = p0 + pp
                        x_val = T.if_then_else(
                            (l_idx < Q) and (p_idx < P),
                            T.cast(x[bz, chunk_start + l_idx, bh, p_idx], accum_dtype),
                            T.float32(0.0),
                        )
                        x_scaled[ll, pp] = T.cast(x_val * w_tile[ll], dtype)

                    for ll, nn in T.Parallel(block_l, block_n):
                        l_idx = l0 + ll
                        n_idx = n0 + nn
                        b_tile[ll, nn] = T.if_then_else(
                            (l_idx < Q) and (n_idx < N),
                            Bmat[bz, chunk_start + l_idx, bg, n_idx],
                            T.cast(T.float32(0.0), dtype),
                        )

                    T.gemm(x_scaled, b_tile, acc, transpose_A=True)

                for pp, nn in T.Parallel(block_p, block_n):
                    p_idx = p0 + pp
                    n_idx = n0 + nn
                    if p_idx < P and n_idx < N:
                        out[bz, bc, bh, p_idx, n_idx] = acc[pp, nn]

        return main

    return kernel_func


class SSDChunkStateFwdKernel(Kernel, SSDChunkStateFwdInterface):
    """Mamba-2 SSD chunk state forward kernel.

    Computes the chunk-end SSM state for each chunk:

      out[b, c, h, p, n] =
          sum_{l=0}^{Q-1}
              x[b, c*Q+l, h, p]
              * B[b, c*Q+l, g(h), n]
              * exp(dA_cumsum[b,h,c,Q-1] - dA_cumsum[b,h,c,l])
              * dt[b, h, c, l]
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    def __init__(self, call: SSDChunkStateCall) -> None:
        super().__init__(device_index=call.device_index)
        self.batch = call.batch
        self.num_chunks = call.num_chunks
        self.chunk_len = call.chunk_len
        self.n_heads = call.n_heads
        self.d_head = call.d_head
        self.d_state = call.d_state
        self.dtype = call.dtype
        self.kernel = _ssd_chunk_state_fwd_kernel(
            call.batch,
            call.num_chunks,
            call.chunk_len,
            call.n_heads,
            call.d_head,
            call.d_state,
            call.n_groups,
            self.dtype_str,
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        # Small grids split N for more CTAs; saturated grids avoid reloading X.
        grid_size = self.batch * self.num_chunks * self.n_heads
        primary_mamba_geometry = self.chunk_len == 256 and self.d_head == 64 and self.d_state == 128
        if primary_mamba_geometry:
            small_grid = grid_size <= 640
            return {
                "block_n": 64 if small_grid else 128,
                "block_p": 64,
                "block_l": 128 if small_grid else 64,
                "threads": 128,
                "num_stages": 2,
            }
        # The GEMM's N extent splits across warps in 16-column steps; a d_state
        # that is not a whole number of them rounds up, and the tail is masked.
        n_step = 16
        return {
            "block_n": min(128, align_up(self.d_state, n_step)),
            "block_p": 64,
            "block_l": 32,
            "threads": 128,
            "num_stages": 2,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        # block_p 16 is the minimum MMA M-atom.
        block_n = [64, 128]
        block_p = [16, 32, 64]
        block_l = [32, 64, 128]
        threads = [128, 256]
        _configs = list(itertools.product(block_n, block_p, block_l, threads))
        return [
            {
                "block_n": c[0],
                "block_p": c[1],
                "block_l": c[2],
                "threads": c[3],
                "num_stages": 2,
            }
            for c in _configs
        ]

    def forward(
        self,
        x: torch.Tensor,
        Bmat: torch.Tensor,
        dt: torch.Tensor,
        dA_cumsum: torch.Tensor,
    ) -> torch.Tensor:
        return self.program(self._compile)(x, Bmat, dt, dA_cumsum)

    def _compile(self, cfg: dict):
        """The program ``forward`` launches, compiled from *cfg*."""
        return self.kernel(
            cfg["block_n"],
            cfg["block_p"],
            cfg["block_l"],
            cfg["threads"],
            cfg["num_stages"],
        )
