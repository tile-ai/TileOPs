"""GLA prefill over packed sequences, and over a batch whose rows are not a whole chunk.

A contiguous ``[batch, seq_len, heads, dim]`` tensor is the same bytes as a packed
``[1, batch * seq_len, heads, dim]`` one whose sequence offsets step by ``seq_len``, so an
equal-length call with a ragged ``seq_len`` is a packed call and runs the same four passes.
"""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import BF16_SPLIT_EXP2_SPAN, LOG2E
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.linear_attention.call_spec import build_entry
from tileops._kernels.linear_attention.chunk_plan import packed_offsets
from tileops._kernels.linear_attention.gla.call_spec import (
    PASS_CONFIGS,
    GLACall,
    GLAFwdInterface,
    extents_refusal,
)
from tileops._kernels.linear_attention.v_tile import GEMM_MIN_N
from tileops._kernels.tiling import align_up

__all__ = ["GLAVarlenPrefillFwdKernel"]

# The tokens one chunk of the recurrence contracts over. Every pass is laid out on it, and
# it is the width the state GEMM tiles.
CHUNK_TOKENS = 64


@target_cache(maxsize=32)
def gla_varlen_cumsum_kernel(total_tokens: int, num_seqs: int, heads: int, dim_k: int, dtype: str):
    """Accumulate the log gate inside each chunk, restarting at every sequence start.

    A token past its sequence's end contributes a zero gate, so the accumulated row the
    state pass reads at the end of a short chunk is the last real token's.
    """
    tiling = GroupTiling(num_seqs, CHUNK_TOKENS)
    num_chunks = tiling.tile_upper_bound(total_tokens)

    @tilelang.jit(out_idx=[-1], pass_configs=PASS_CONFIGS)
    def _fn(threads: int = 128):
        @T.prim_func
        def _main(
            g: T.Tensor([1, total_tokens, heads, dim_k], dtype),
            cu_seqlens: T.Tensor([num_seqs + 1], "int64"),
            g_cumsum: T.Tensor([1, total_tokens, heads, dim_k], "float32"),
        ):
            with T.Kernel(num_chunks, heads, threads=threads) as (chunk, i_h):
                tile_cum = T.alloc_shared([num_seqs + 1], "int32")
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                seq = T.alloc_local([1], "int32")
                first = T.alloc_local([1], "int32")
                gate = T.alloc_shared([CHUNK_TOKENS, dim_k], dtype)
                total = T.alloc_shared([CHUNK_TOKENS, dim_k], "float32")

                tiling.cumsum_offsets(cu_seqlens, tile_cum)
                if chunk < tile_cum[num_seqs]:
                    tiling.decode(chunk, tile_cum, lo, hi, seq, first)
                    start = T.cast(cu_seqlens[seq[0]], "int32") + first[0]
                    end = T.cast(cu_seqlens[seq[0] + 1], "int32")

                    for i, d in T.Parallel(CHUNK_TOKENS, dim_k):
                        gate[i, d] = T.if_then_else(
                            start + i < end,
                            g[0, T.min(start + i, end - 1), i_h, d],
                            T.cast(0, dtype),
                        )
                    for d in T.Parallel(dim_k):
                        total[0, d] = T.cast(gate[0, d], "float32")
                    for i in T.Serial(1, CHUNK_TOKENS):
                        for d in T.Parallel(dim_k):
                            total[i, d] = total[i - 1, d] + T.cast(gate[i, d], "float32")
                    for i, d in T.Parallel(CHUNK_TOKENS, dim_k):
                        if start + i < end:
                            g_cumsum[0, start + i, i_h, d] = total[i, d]

        return _main

    return _fn


@target_cache(maxsize=32)
def gla_varlen_state_kernel(
    total_tokens: int,
    num_seqs: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: str,
    num_k_partitions: int,
    num_v_partitions: int,
    num_stages: int,
    has_initial_state: bool = True,
):
    """Walk one sequence's chunks in order, publishing the state each chunk starts from.

    The walk's trip count is the sequence's own chunk count, so a short sequence's block
    retires early rather than stepping over the longest sequence's chunks.

    The published states carry the activation dtype: they exist only for the output pass,
    which contracts them on tensor cores and so casts them anyway. The state the caller is
    returned stays float32, which is the dtype the recurrence carries.
    """
    tiling = GroupTiling(num_seqs, CHUNK_TOKENS)
    num_chunks = tiling.tile_upper_bound(total_tokens)
    dim_k_part = dim_k // num_k_partitions
    dim_v_part = dim_v // num_v_partitions
    num_partitions = num_k_partitions * num_v_partitions
    if dim_v_part < GEMM_MIN_N:
        raise ValueError(
            f"dim_v ({dim_v}) split across num_v_partitions ({num_v_partitions}) gives a "
            f"{dim_v_part}-column T.gemm B operand, below the minimum N extent ({GEMM_MIN_N})"
        )

    @tilelang.jit(out_idx=[-2, -1], pass_configs=PASS_CONFIGS)
    def _fn(threads: int = 128):
        initial_shape = [num_seqs, heads, dim_k, dim_v] if has_initial_state else [1]
        annotations = {"pragma_unroll_explicit": True}
        if num_stages > 0:
            annotations["num_stages"] = T.int32(num_stages)

        @T.prim_func
        def _main(
            k: T.Tensor([1, total_tokens, heads, dim_k], dtype),
            v: T.Tensor([1, total_tokens, heads, dim_v], dtype),
            g_cumsum: T.Tensor([1, total_tokens, heads, dim_k], "float32"),
            initial_state: T.Tensor(initial_shape, "float32"),
            cu_seqlens: T.Tensor([num_seqs + 1], "int64"),
            chunk_state: T.Tensor([num_chunks, heads, dim_k, dim_v], dtype),
            final_state: T.Tensor([num_seqs, heads, dim_k, dim_v], "float32"),
        ):
            with T.Kernel(num_seqs * num_partitions, heads, threads=threads) as (bx, i_h):
                seq = bx // num_partitions
                k_offset = (bx % num_partitions) // num_v_partitions * dim_k_part
                v_offset = (bx % num_partitions) % num_v_partitions * dim_v_part

                tile_cum = T.alloc_shared([num_seqs + 1], "int32")
                # The state is the GEMM's own accumulator: decaying it and adding the
                # chunk's update in place keeps it off shared memory between chunks.
                state = T.alloc_fragment([dim_k_part, dim_v_part], "float32")
                keys = T.alloc_shared([CHUNK_TOKENS, dim_k_part], dtype)
                values = T.alloc_shared([CHUNK_TOKENS, dim_v_part], dtype)
                gate = T.alloc_shared([CHUNK_TOKENS, dim_k_part], "float32")
                # The sequence's last chunk stages into its own tiles: the pipelined loop
                # multi-buffers the ones it reads, and one buffer cannot carry both layouts.
                tail_keys = T.alloc_shared([CHUNK_TOKENS, dim_k_part], dtype)
                tail_values = T.alloc_shared([CHUNK_TOKENS, dim_v_part], dtype)
                tail_gate = T.alloc_shared([CHUNK_TOKENS, dim_k_part], "float32")
                decayed = T.alloc_fragment([CHUNK_TOKENS, dim_k_part], dtype)
                last = T.alloc_fragment([dim_k_part], "float32")

                tiling.cumsum_offsets(cu_seqlens, tile_cum)
                start = T.cast(cu_seqlens[seq], "int32")
                end = T.cast(cu_seqlens[seq + 1], "int32")
                base = tile_cum[seq]

                if has_initial_state:
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        state[i_k, i_v] = initial_state[seq, i_h, k_offset + i_k, v_offset + i_v]
                else:
                    T.clear(state)

                # The chunks that lie whole inside the sequence are the pipelined walk, and
                # the body holds no branch, which is what lets the loads for the chunks ahead
                # issue while this one's product runs. The trip count comes from the offsets
                # rather than from ``tile_cum``: a shared-memory read cannot stand in a loop
                # extent.
                whole = (end - start) // CHUNK_TOKENS
                for i_c in T.serial(whole, annotations=annotations):
                    first = start + i_c * CHUNK_TOKENS
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        chunk_state[base + i_c, i_h, k_offset + i_k, v_offset + i_v] = T.cast(
                            state[i_k, i_v], dtype
                        )
                    T.copy(
                        k[0, first : first + CHUNK_TOKENS, i_h, k_offset : k_offset + dim_k_part],
                        keys,
                        disable_tma=True,
                    )
                    T.copy(
                        v[0, first : first + CHUNK_TOKENS, i_h, v_offset : v_offset + dim_v_part],
                        values,
                        disable_tma=True,
                    )
                    T.copy(
                        g_cumsum[
                            0, first : first + CHUNK_TOKENS, i_h, k_offset : k_offset + dim_k_part
                        ],
                        gate,
                        disable_tma=True,
                    )
                    # The chunk decays the state by its own last accumulated gate, then adds the
                    # keys it decays by the distance back to that row, contracted with the values.
                    for d in T.Parallel(dim_k_part):
                        last[d] = gate[CHUNK_TOKENS - 1, d]
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        state[i_k, i_v] = state[i_k, i_v] * T.exp2(last[i_k] * LOG2E)
                    for i, d in T.Parallel(CHUNK_TOKENS, dim_k_part):
                        decayed[i, d] = T.cast(
                            T.cast(keys[i, d], "float32") * T.exp2((last[d] - gate[i, d]) * LOG2E),
                            dtype,
                        )
                    T.gemm(
                        decayed, values, state, transpose_A=True, policy=T.GemmWarpPolicy.FullRow
                    )

                # The sequence's last chunk, where a token past the end reads as a zero key
                # and value and repeats the last accumulated gate.
                if start + whole * CHUNK_TOKENS < end:
                    first = start + whole * CHUNK_TOKENS
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        chunk_state[base + whole, i_h, k_offset + i_k, v_offset + i_v] = T.cast(
                            state[i_k, i_v], dtype
                        )
                    for i, d in T.Parallel(CHUNK_TOKENS, dim_k_part):
                        tail_gate[i, d] = g_cumsum[0, T.min(first + i, end - 1), i_h, k_offset + d]
                        tail_keys[i, d] = T.if_then_else(
                            first + i < end,
                            k[0, T.min(first + i, end - 1), i_h, k_offset + d],
                            T.cast(0, dtype),
                        )
                    for i, d in T.Parallel(CHUNK_TOKENS, dim_v_part):
                        tail_values[i, d] = T.if_then_else(
                            first + i < end,
                            v[0, T.min(first + i, end - 1), i_h, v_offset + d],
                            T.cast(0, dtype),
                        )
                    for d in T.Parallel(dim_k_part):
                        last[d] = tail_gate[CHUNK_TOKENS - 1, d]
                    for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                        state[i_k, i_v] = state[i_k, i_v] * T.exp2(last[i_k] * LOG2E)
                    for i, d in T.Parallel(CHUNK_TOKENS, dim_k_part):
                        decayed[i, d] = T.cast(
                            T.cast(tail_keys[i, d], "float32")
                            * T.exp2((last[d] - tail_gate[i, d]) * LOG2E),
                            dtype,
                        )
                    T.gemm(
                        decayed,
                        tail_values,
                        state,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for i_k, i_v in T.Parallel(dim_k_part, dim_v_part):
                    final_state[seq, i_h, k_offset + i_k, v_offset + i_v] = state[i_k, i_v]

        return _main

    return _fn


@target_cache(maxsize=32)
def gla_varlen_causal_kernel(
    total_tokens: int,
    num_seqs: int,
    heads: int,
    dim_k: int,
    scale: float,
    dtype: str,
):
    """Form the causal query-key product of one chunk, one 16-token sub-block at a time.

    A pair below the diagonal anchors both exponents on the query sub-block's first row,
    where the causal pairing makes both nonpositive, so neither factor can overflow and the
    product runs on tensor cores. The diagonal pair's key exponent is positive, and the two
    factors together span the sub-block's whole gate decay; it takes the same product where
    that span is representable and the exact per-pair form where it is not.
    """
    # The sub-block the chunk's causal product is tiled by. It bounds how far the two
    # exponents around one anchor row can travel, which is what keeps them representable.
    SUBCHUNK_TOKENS = 16

    tiling = GroupTiling(num_seqs, CHUNK_TOKENS)
    num_chunks = tiling.tile_upper_bound(total_tokens)
    num_subchunks = CHUNK_TOKENS // SUBCHUNK_TOKENS
    # Only the pairs at or below the diagonal are launched; the output pass masks the rest,
    # which is where the product it reads is zero anyway.
    num_pairs = num_subchunks * (num_subchunks + 1) // 2

    @tilelang.jit(out_idx=[-1], pass_configs=PASS_CONFIGS)
    def _fn(threads: int = 128):
        @T.prim_func
        def _main(
            q: T.Tensor([1, total_tokens, heads, dim_k], dtype),
            k: T.Tensor([1, total_tokens, heads, dim_k], dtype),
            g_cumsum: T.Tensor([1, total_tokens, heads, dim_k], "float32"),
            cu_seqlens: T.Tensor([num_seqs + 1], "int64"),
            causal: T.Tensor([1, total_tokens, heads, CHUNK_TOKENS], dtype),
        ):
            with T.Kernel(num_chunks * num_pairs, heads, threads=threads) as (bx, i_h):
                chunk = bx // num_pairs
                pair = bx % num_pairs
                rows = T.alloc_local([1], "int32")

                # The pair's query sub-block is the last one whose triangular number the
                # pair index reaches, and its key sub-block is the remainder.
                rows[0] = 0
                for b in range(num_subchunks):
                    if b * (b + 1) // 2 <= pair:
                        rows[0] = b
                bi = rows[0]
                bj = pair - bi * (bi + 1) // 2

                tile_cum = T.alloc_shared([num_seqs + 1], "int32")
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                seq = T.alloc_local([1], "int32")
                first = T.alloc_local([1], "int32")
                queries = T.alloc_shared([SUBCHUNK_TOKENS, dim_k], dtype)
                keys = T.alloc_shared([SUBCHUNK_TOKENS, dim_k], dtype)
                g_q = T.alloc_shared([SUBCHUNK_TOKENS, dim_k], "float32")
                g_k = T.alloc_shared([SUBCHUNK_TOKENS, dim_k], "float32")
                block = T.alloc_shared([SUBCHUNK_TOKENS, SUBCHUNK_TOKENS], dtype)
                # The gate-scaled operands are staged in bfloat16 whatever the activations
                # are: it is the wider exponent of the two, and the diagonal pair needs every
                # bit of it. Where even bfloat16 is too narrow the pair takes the exact form.
                q_gated = T.alloc_shared([SUBCHUNK_TOKENS, dim_k], "bfloat16")
                k_gated = T.alloc_shared([SUBCHUNK_TOKENS, dim_k], "bfloat16")
                product = T.alloc_fragment([SUBCHUNK_TOKENS, SUBCHUNK_TOKENS], "float32")
                spans = T.alloc_fragment([dim_k], "float32")
                span = T.alloc_fragment([1], "float32")
                terms = T.alloc_fragment([SUBCHUNK_TOKENS, dim_k], "float32")
                sums = T.alloc_fragment([SUBCHUNK_TOKENS], "float32")

                # Only the diagonal pair reads a span, and it is the one that measures it.
                span[0] = 0.0
                tiling.cumsum_offsets(cu_seqlens, tile_cum)
                if chunk < tile_cum[num_seqs]:
                    tiling.decode(chunk, tile_cum, lo, hi, seq, first)
                    start = T.cast(cu_seqlens[seq[0]], "int32") + first[0]
                    end = T.cast(cu_seqlens[seq[0] + 1], "int32")
                    row = start + bi * SUBCHUNK_TOKENS
                    col = start + bj * SUBCHUNK_TOKENS

                    for i, d in T.Parallel(SUBCHUNK_TOKENS, dim_k):
                        queries[i, d] = q[0, T.min(row + i, end - 1), i_h, d]
                        g_q[i, d] = g_cumsum[0, T.min(row + i, end - 1), i_h, d]
                    for j, d in T.Parallel(SUBCHUNK_TOKENS, dim_k):
                        keys[j, d] = T.if_then_else(
                            col + j < end,
                            k[0, T.min(col + j, end - 1), i_h, d],
                            T.cast(0, dtype),
                        )
                        g_k[j, d] = g_cumsum[0, T.min(col + j, end - 1), i_h, d]

                    if bj == bi:
                        for d in T.Parallel(dim_k):
                            spans[d] = (g_q[0, d] - g_k[SUBCHUNK_TOKENS - 1, d]) * LOG2E
                        T.reduce_max(spans, span, dim=0)

                    if bj < bi or span[0] < BF16_SPLIT_EXP2_SPAN:
                        for i, d in T.Parallel(SUBCHUNK_TOKENS, dim_k):
                            q_gated[i, d] = T.cast(
                                T.cast(queries[i, d], "float32")
                                * T.exp2((g_q[i, d] - g_q[0, d]) * LOG2E)
                                * scale,
                                "bfloat16",
                            )
                        for j, d in T.Parallel(SUBCHUNK_TOKENS, dim_k):
                            k_gated[j, d] = T.cast(
                                T.cast(keys[j, d], "float32")
                                * T.exp2((g_q[0, d] - g_k[j, d]) * LOG2E),
                                "bfloat16",
                            )
                        T.fill(product, 0.0)
                        T.gemm(q_gated, k_gated, product, transpose_B=True)
                        for i, j in T.Parallel(SUBCHUNK_TOKENS, SUBCHUNK_TOKENS):
                            block[i, j] = T.cast(
                                T.if_then_else(bj < bi or j <= i, product[i, j], 0.0), dtype
                            )
                    else:
                        for j in T.Serial(SUBCHUNK_TOKENS):
                            for i, d in T.Parallel(SUBCHUNK_TOKENS, dim_k):
                                terms[i, d] = (
                                    T.cast(queries[i, d], "float32")
                                    * T.cast(keys[j, d], "float32")
                                    * T.exp2((g_q[i, d] - g_k[j, d]) * LOG2E)
                                )
                            T.reduce_sum(terms, sums, dim=1)
                            for i in T.Parallel(SUBCHUNK_TOKENS):
                                block[i, j] = T.cast(
                                    T.if_then_else(j <= i, sums[i] * scale, 0.0), dtype
                                )

                    for i, j in T.Parallel(SUBCHUNK_TOKENS, SUBCHUNK_TOKENS):
                        if row + i < end:
                            causal[0, row + i, i_h, bj * SUBCHUNK_TOKENS + j] = block[i, j]

        return _main

    return _fn


@T.macro
def stage_chunk_operands(q, v, g_cumsum, causal, q_gated, values, weights, start, end, i_h):
    """Stage a chunk's gated query, its values and its causal weights for the output
    contractions; rows past the sequence's *end* repeat its last row."""
    # The query and its gate are read into the gated query and not staged: each is read
    # once, and the two tiles they would occupy bound the block's shared footprint.
    for i, d in T.Parallel(CHUNK_TOKENS, q_gated.shape[1]):
        q_gated[i, d] = T.cast(
            T.cast(q[0, T.min(start + i, end - 1), i_h, d], "float32")
            * T.exp2(g_cumsum[0, T.min(start + i, end - 1), i_h, d] * LOG2E),
            q_gated.dtype,
        )
    for i, d in T.Parallel(CHUNK_TOKENS, values.shape[1]):
        values[i, d] = v[0, T.min(start + i, end - 1), i_h, d]
    # The causal pass launches only the sub-block pairs at or below the diagonal, so the
    # product above the diagonal is read as the zero it is.
    for i, j in T.Parallel(CHUNK_TOKENS, CHUNK_TOKENS):
        weights[i, j] = T.if_then_else(
            j <= i, causal[0, T.min(start + i, end - 1), i_h, j], T.cast(0, weights.dtype)
        )


@T.macro
def contract_chunk(q_gated, state, weights, values, acc, o, start, end, i_h, scale):
    """Store ``scale * q_gated @ state + weights @ values`` for the chunk's rows before *end*."""
    T.fill(acc, 0.0)
    T.gemm(q_gated, state, acc)
    for i, j in T.Parallel(CHUNK_TOKENS, values.shape[1]):
        acc[i, j] *= scale
    T.gemm(weights, values, acc)
    for i, j in T.Parallel(CHUNK_TOKENS, values.shape[1]):
        if start + i < end:
            o[0, start + i, i_h, j] = T.cast(acc[i, j], o.dtype)


@target_cache(maxsize=32)
def gla_varlen_output_kernel(
    total_tokens: int,
    num_seqs: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    scale: float,
    dtype: str,
):
    """Read the chunk's own state and causal product into the two output contractions."""
    tiling = GroupTiling(num_seqs, CHUNK_TOKENS)
    num_chunks = tiling.tile_upper_bound(total_tokens)

    @tilelang.jit(out_idx=[-1], pass_configs=PASS_CONFIGS)
    def _fn(threads: int = 128):
        @T.prim_func
        def _main(
            q: T.Tensor([1, total_tokens, heads, dim_k], dtype),
            v: T.Tensor([1, total_tokens, heads, dim_v], dtype),
            g_cumsum: T.Tensor([1, total_tokens, heads, dim_k], "float32"),
            chunk_state: T.Tensor([num_chunks, heads, dim_k, dim_v], dtype),
            causal: T.Tensor([1, total_tokens, heads, CHUNK_TOKENS], dtype),
            cu_seqlens: T.Tensor([num_seqs + 1], "int64"),
            o: T.Tensor([1, total_tokens, heads, dim_v], dtype),
        ):
            with T.Kernel(num_chunks, heads, threads=threads) as (chunk, i_h):
                tile_cum = T.alloc_shared([num_seqs + 1], "int32")
                lo = T.alloc_local([1], "int32")
                hi = T.alloc_local([1], "int32")
                seq = T.alloc_local([1], "int32")
                first = T.alloc_local([1], "int32")
                values = T.alloc_shared([CHUNK_TOKENS, dim_v], dtype)
                weights = T.alloc_shared([CHUNK_TOKENS, CHUNK_TOKENS], dtype)
                q_gated = T.alloc_shared([CHUNK_TOKENS, dim_k], dtype)
                state = T.alloc_shared([dim_k, dim_v], dtype)
                acc = T.alloc_fragment([CHUNK_TOKENS, dim_v], "float32")

                tiling.cumsum_offsets(cu_seqlens, tile_cum)
                if chunk < tile_cum[num_seqs]:
                    tiling.decode(chunk, tile_cum, lo, hi, seq, first)
                    start = T.cast(cu_seqlens[seq[0]], "int32") + first[0]
                    end = T.cast(cu_seqlens[seq[0] + 1], "int32")

                    stage_chunk_operands(
                        q, v, g_cumsum, causal, q_gated, values, weights, start, end, i_h
                    )
                    for d, j in T.Parallel(dim_k, dim_v):
                        state[d, j] = chunk_state[chunk, i_h, d, j]
                    contract_chunk(q_gated, state, weights, values, acc, o, start, end, i_h, scale)

        return _main

    return _fn


class _GLAVarlenPrefillKernel(Kernel, GLAFwdInterface):
    """A GLA prefill that reads every call as packed sequences: the call's extents, the
    state walk's partitions, and the admission by shared memory.

    A subclass states its walk's partitions in ``_partitions``, the shared memory of one
    prefetch stage plus everything else its largest program holds in ``_shared_bytes``, and
    its launches in ``_programs``.
    """

    supported_archs = [80, 89, 90]

    @classmethod
    def _partitions(cls, dim_k: int, dim_v: int) -> tuple[int, int]:
        """Key and value partitions of the state walk."""
        raise NotImplementedError

    @classmethod
    def _shared_bytes(cls, dim_k: int, dim_v: int, elem: int, num_sequences: int) -> int:
        """Shared memory of the largest program as TileLang compiles it."""
        raise NotImplementedError

    @classmethod
    def _stage_bytes(cls, dim_k: int, dim_v: int, elem: int) -> int:
        """Shared memory of one prefetch stage of the walk: a chunk of the block's key and
        value slices and of its float32 gate slice."""
        k_partitions, v_partitions = cls._partitions(dim_k, dim_v)
        k, v = dim_k // k_partitions, dim_v // v_partitions
        return CHUNK_TOKENS * ((k + v) * elem + k * 4)

    @staticmethod
    def _offsets_bytes(num_sequences: int) -> int:
        """The int32 sequence offsets, which TileLang places apart from the tiles in 16-byte
        steps."""
        return align_up(4 * (num_sequences + 1), 16)

    @classmethod
    def _budget_refusal(cls, call: GLACall) -> str | None:
        """The arch refusal, or why the largest program does not fit the device's shared
        memory."""
        reason = super().refusal(call)
        if reason is not None or not call.smem_budget:
            return reason
        need = cls._shared_bytes(call.dim_k, call.dim_v, call.dtype.itemsize, call.num_sequences)
        if need <= call.smem_budget:
            return None
        return (
            f"needs {need} bytes of shared memory per block for {call.num_sequences} sequences "
            f"at head dim {call.dim_k}; the device gives {call.smem_budget}"
        )

    @classmethod
    def _build_entry(cls, call: GLACall, **arguments: object) -> Entry:
        """The entry of *call*, with the walk's partitions and the subclass's *arguments*."""
        k_partitions, v_partitions = cls._partitions(call.dim_k, call.dim_v)
        return build_entry(
            cls,
            call,
            scale=call.scale,
            dtype=call.dtype,
            batch=call.batch,
            seq_len=call.seq_len,
            num_sequences=call.num_sequences,
            heads=call.heads,
            dim_k=call.dim_k,
            dim_v=call.dim_v,
            has_initial_state=call.has_initial_state,
            k_partitions=k_partitions,
            v_partitions=v_partitions,
            **arguments,
        )

    @classmethod
    def entry_for(cls, call: GLACall) -> Entry:
        return cls._build_entry(call)

    def __init__(
        self,
        batch: int,
        seq_len: int,
        num_sequences: int,
        heads: int,
        dim_k: int,
        dim_v: int,
        k_partitions: int,
        v_partitions: int,
        scale: float,
        dtype: torch.dtype,
        has_initial_state: bool = False,
        device_index: int | None = None,
    ) -> None:
        self.has_initial_state = has_initial_state
        super().__init__(device_index=device_index)
        self.batch = batch
        self.seq_len = seq_len
        self.num_sequences = num_sequences
        self.heads = heads
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.dtype = dtype
        self.scale = scale
        self.k_partitions = k_partitions
        self.v_partitions = v_partitions
        self.program(self._programs)
        self._unread_state = torch.empty(1, dtype=torch.float32, device=self._build_device)

    def _packed(
        self,
        q: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[int, int, int, int], torch.Tensor]:
        """``(cu_seqlens, packed_shape, state)``: the device offsets, the packed view of a
        ``[batch, seq_len, heads, dim]`` input, and the state the launches read."""
        # Built per call rather than held: a tensor allocated on one stream and reused
        # on another is read before its own write unless the second stream is made to
        # wait, and an equal-length call's offsets cost one launch of ``batch + 1``.
        cu_seqlens = packed_offsets(self.batch, self.seq_len, cu_seqlens, q.device)
        packed = (1, self.batch * self.seq_len, self.heads, -1)
        state = initial_state if self.has_initial_state else self._unread_state
        return cu_seqlens, packed, state


class GLAVarlenPrefillFwdKernel(_GLAVarlenPrefillKernel):
    """Run the chunked recurrence per sequence, with every launch bounded by the shapes.

    Each chunk-parallel launch covers ``total_tokens // 64 + num_sequences`` chunks, the most
    the offsets can describe, and a block past the count the offsets give retires at once.
    """

    # Threads per block. The state walk and the causal product run two warps: their GEMMs
    # tile a 16-wide operand, which a wider block cannot partition into whole warps. The
    # gate accumulation and the output contractions run eight, which is what their
    # full-width tiles fill.
    _state_threads = 64
    _wide_threads = 256

    # Chunks the state walk prefetches ahead. The walk is serial, so without them every
    # chunk's product waits on its own loads; the depth only pays once the loop body holds
    # no branch, which is why the sequence's last chunk is taken outside it. More stages cost
    # shared memory the state tile also needs.
    _state_stages = 4

    @classmethod
    def refusal(cls, call: GLACall) -> str | None:
        """Either the call is packed, or its rows are equal-length and not a whole chunk.

        The two are the same work once the rows are read as one packed sequence each.
        """
        reason = extents_refusal(call)
        if reason is not None:
            return reason
        if not (call.varlen or (call.seq_len > 1 and call.seq_len % CHUNK_TOKENS != 0)):
            return f"serves a packed call or equal rows that are not a whole number of {CHUNK_TOKENS}-token chunks"
        return cls._budget_refusal(call)

    @classmethod
    def _partitions(cls, dim_k: int, dim_v: int) -> tuple[int, int]:
        """Key and value partitions of the state walk."""
        # What the launch waits on is one state block's walk, so the state tile is split
        # until the device is covered. The key axis is split first and all the way: a block
        # then reads only its own key channels and its own slice of the float32 gate, and
        # nothing is read twice. The value axis is split once more, which halves the tile a
        # prefetch stage stages and so raises how many blocks stay resident at the walk's
        # prefetch depth; splitting it further reads the keys and the gate again per slice.
        return dim_k // GEMM_MIN_N, 2 if dim_v // 2 >= GEMM_MIN_N else 1

    @classmethod
    def _shared_bytes(cls, dim_k: int, dim_v: int, elem: int, num_sequences: int) -> int:
        """Shared memory of the largest program as TileLang compiles it: the state walk's
        prefetch stages or the output's four tiles, and the sequence offsets."""
        stage = cls._stage_bytes(dim_k, dim_v, elem)
        output = (CHUNK_TOKENS * (dim_v + CHUNK_TOKENS + dim_k) + dim_k * dim_v) * elem
        return max(cls._state_stages * stage, output) + cls._offsets_bytes(num_sequences)

    def _programs(self, cfg: dict) -> tuple:
        """The gate accumulation, state walk, causal product and output launches."""
        total = self.batch * self.seq_len
        name = self.dtype_to_str(self.dtype)
        cumsum = gla_varlen_cumsum_kernel(total, self.num_sequences, self.heads, self.dim_k, name)(
            self._wide_threads
        )
        state = gla_varlen_state_kernel(
            total,
            self.num_sequences,
            self.heads,
            self.dim_k,
            self.dim_v,
            name,
            self.k_partitions,
            self.v_partitions,
            self._state_stages,
            has_initial_state=self.has_initial_state,
        )(self._state_threads)
        causal = gla_varlen_causal_kernel(
            total, self.num_sequences, self.heads, self.dim_k, self.scale, name
        )(self._state_threads)
        output = gla_varlen_output_kernel(
            total, self.num_sequences, self.heads, self.dim_k, self.dim_v, self.scale, name
        )(self._wide_threads)
        return tuple(CompiledProgram(fn) for fn in (cumsum, state, causal, output))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The offsets are read on the device, so the host copy is never needed.
        del cu_seqlens_cpu
        cu_seqlens, packed, state = self._packed(q, initial_state, cu_seqlens)
        cumsum_fn, state_fn, causal_fn, output_fn = self.program(self._programs)
        gate = cumsum_fn(g.view(packed), cu_seqlens)
        chunk_state, final_state = state_fn(k.view(packed), v.view(packed), gate, state, cu_seqlens)
        causal = causal_fn(q.view(packed), k.view(packed), gate, cu_seqlens)
        o = output_fn(q.view(packed), v.view(packed), gate, chunk_state, causal, cu_seqlens)
        return o.view(self.batch, self.seq_len, self.heads, self.dim_v), final_state
