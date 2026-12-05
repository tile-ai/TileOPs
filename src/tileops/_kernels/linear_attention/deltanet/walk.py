"""The DeltaNet chunk walk the forward and the backward share, its sizing, and the extents
both chunk kernels serve."""

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.linear_attention.call_spec import DeltaNetChunkCall
from tileops._kernels.linear_attention.v_tile import gemm_threads, min_gemm_n, min_gemm_n_threads


@target_cache(maxsize=32)
def walk_tl(
    batch: int,
    head: int,
    seq_len: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
    backward: bool,
):
    """Sequential walk of the state (forward) or its gradient (backward) over chunks.

    Grid: (dim_v / block_v, batch, head). Each CTA carries one ``[dim_k, block_v]`` column tile
    from the first chunk to the last (forward) or back. With h_{c+1} = h_c + K_c^T v_new and
    v_new = U_c - W_c h_c, both are one matmul a chunk:

        forward:  h_{c+1} = h_c + K_c^T U_c - (K_c^T W_c) h_c,  from ``(neg_kw, ku)``;
        backward: dh_c = dh_{c+1} + dh_local[c] - (W_c^T K_c) dh_{c+1},  from ``(neg_wk, dh_local)``.

    Output, forward: S[c], the FP32 state chunk c starts from, and S[num_chunks], the final
    state. Backward: dh_out[c] = dh_{c+1}, transposed and in the input dtype, which the w/u
    program reads.
    """
    accum_dtype = "float32"
    num_chunks = seq_len // chunk_size

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        },
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _func(block_v, num_stages, threads=128):
        if block_v < min_gemm_n(threads):
            raise ValueError(
                f"block_v ({block_v}) is below the minimum T.gemm N extent "
                f"({min_gemm_n(threads)}) at {threads} threads"
            )

        @T.macro
        def walk(operator, local, out):
            with T.Kernel(dim_v // block_v, batch, head, threads=threads) as (vid, bid, hid):
                op_s = T.alloc_shared([dim_k, dim_k], dtype)
                local_s = T.alloc_shared([dim_k, block_v], accum_dtype)
                # The forward holds the state transposed, so the matmul reads it K-major.
                x_s = T.alloc_shared([dim_k, block_v] if backward else [block_v, dim_k], dtype)
                x_frag = T.alloc_fragment([dim_k, block_v], accum_dtype)
                v0 = vid * block_v

                T.clear(x_frag)
                for t in T.Pipelined(num_chunks, num_stages=num_stages):
                    c = num_chunks - 1 - t if backward else t
                    T.copy(operator[bid, hid, c, :, :], op_s, disable_tma=True)
                    T.copy(local[bid, hid, c, :, v0 : v0 + block_v], local_s, disable_tma=True)
                    if backward:
                        T.copy(x_frag, x_s)
                        for j, i in T.Parallel(block_v, dim_k):
                            out[bid, hid, c, v0 + j, i] = x_s[i, j]
                    else:
                        for i, j in T.Parallel(dim_k, block_v):
                            x_s[j, i] = x_frag[i, j]
                        T.copy(x_frag, out[bid, hid, c, :, v0 : v0 + block_v], disable_tma=True)
                    for i, j in T.Parallel(dim_k, block_v):
                        x_frag[i, j] = x_frag[i, j] + local_s[i, j]
                    T.gemm(op_s, x_s, x_frag, transpose_B=not backward)
                if not backward:
                    T.copy(
                        x_frag, out[bid, hid, num_chunks, :, v0 : v0 + block_v], disable_tma=True
                    )

        if backward:

            @T.prim_func
            def dh_walk_kernel(
                neg_wk: T.Tensor([batch, head, num_chunks, dim_k, dim_k], dtype),
                dh_local: T.Tensor([batch, head, num_chunks, dim_k, dim_v], accum_dtype),
                dh_out: T.Tensor([batch, head, num_chunks, dim_v, dim_k], dtype),
            ):
                walk(neg_wk, dh_local, dh_out)

            return dh_walk_kernel

        @T.prim_func
        def state_walk_kernel(
            neg_kw: T.Tensor([batch, head, num_chunks, dim_k, dim_k], dtype),
            ku: T.Tensor([batch, head, num_chunks, dim_k, dim_v], accum_dtype),
            S: T.Tensor([batch, head, num_chunks + 1, dim_k, dim_v], accum_dtype),
        ):
            walk(neg_kw, ku, S)

        return state_walk_kernel

    return _func


def walk_block_v_options(dim_v: int) -> list[int]:
    """Value-tile widths of a DeltaNet walk (the backward's dh, the forward's state) that divide
    *dim_v*, narrowest first, else all of *dim_v*."""
    widths = [b for b in (8, 16, 32, 64, 128) if b <= dim_v and dim_v % b == 0]
    return widths or [dim_v]


def walk_threads(block_v: int, dim_k: int, wgmma: bool) -> int:
    """A DeltaNet walk's launch over its ``[dim_k, block_v]`` state tile: one warp group at
    most, narrowed by ``gemm_threads`` over the tile's matmul."""
    return gemm_threads(min_gemm_n_threads(128, block_v), wgmma, (dim_k, block_v))


def walk_shared_bytes(dim_k: int, block_v: int, elem: int, num_stages: int) -> int:
    """Shared memory of a walk over a ``[dim_k, block_v]`` tile: the chunk operator and the
    FP32 local tile per pipeline stage, then the tile the matmul reads."""
    return num_stages * (dim_k * dim_k * elem + dim_k * block_v * 4) + dim_k * block_v * elem


def walk_block_v(budget: int, sm_count: int, heads: int, dim_k: int, dim_v: int, elem: int) -> int:
    """The walk's value tile at *budget* bytes of shared memory per block.

    The narrowest width whose CTAs fit one wave, among widths whose one stage fits *budget*: a
    narrower tile shortens each CTA's chain of matmuls, a second wave doubles it. The
    narrowest width stays where none fits, as ``refusal`` vets it.
    """
    widths = [
        b for b in walk_block_v_options(dim_v) if walk_shared_bytes(dim_k, b, elem, 1) <= budget
    ] or walk_block_v_options(dim_v)[:1]
    return next((b for b in widths if heads * (dim_v // b) <= sm_count), widths[-1])


def walk_stage_options(budget: int, dim_k: int, block_v: int, elem: int) -> list[int]:
    """Walk stage counts to choose from: two only where they fit *budget*; one stays, as
    ``refusal`` vets it."""
    return [1, 2] if walk_shared_bytes(dim_k, block_v, elem, 2) <= budget else [1]


def extent_refusal(call: DeltaNetChunkCall, reduces_v: bool) -> str | None:
    """Why no launch builds these extents, or ``None``: every matmul output spans whole
    16-row tiles of chunk_size or dim_k and 8-column tiles of dim_v, and a 16-bit matmul
    reduces in steps of 16, which a reduction over dim_v (*reduces_v*) also takes."""
    step_v = 16 if reduces_v and call.dtype.itemsize == 2 else 8
    for name, extent, step in (
        ("chunk_size", call.chunk_size, 16),
        ("dim_k", call.dim_k, 16),
        ("dim_v", call.dim_v, step_v),
    ):
        if extent % step:
            return f"needs {name} a multiple of {step} in {call.dtype}, got {extent}"
    return None
