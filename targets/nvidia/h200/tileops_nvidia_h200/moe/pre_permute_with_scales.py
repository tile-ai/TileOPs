"""Layout-specialized contiguous materialization for staged MoE PrePermute."""

import dataclasses
import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import (
    CUDA_BF16_COMPILE_FLAGS,
    CUDA_COMPILE_FLAGS,
    target_cache,
)
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops.contracts.moe import PrePermuteCall, PrePermuteFwdInterface
from tileops_nvidia_h200.moe.layout import count_routes, permute_refusal, row_threads, zero_counts

__all__ = ["MoEPrePermuteContiguousKernel"]

# Dtypes the gathers copy as bytes; the kernel's dtype and its tensor views must agree.
_BYTE_CODES = (torch.float8_e4m3fn, torch.float8_e8m0fnu)
# Ranking avoids a scan launch but grows quadratically; cap it at 64 to limit gather delay.
_RANKED_ROUTES = 64
# The routes a scan block takes; the schedule, the scan programs and the extent of
# ``block_offsets`` agree on it.
_SCAN_ROUTES = 512
# From this many blocks on, a tight table is scanned by several blocks. Their prefix reads the
# blocks in chunks of a multiple of the step, up to the largest; the schedule picks the chunk and
# the prefix program assumes the block counts it is picked for.
_PARALLEL_SCAN_BLOCKS = 8
_PREFIX_CHUNK_STEP = 16
_MAX_PREFIX_CHUNK = 64


def _copy_dtype(dtype: torch.dtype) -> str:
    """The TileLang dtype rows of ``dtype`` are copied as: an FP8 or e8m0 value as its byte,
    the code the gathers move unchanged."""
    return "uint8" if dtype in _BYTE_CODES else Kernel.dtype_to_str(dtype)


def _as_copied(t: torch.Tensor | None) -> torch.Tensor | None:
    """``t`` viewed as the dtype its rows are copied as."""
    return t.view(torch.uint8) if t is not None and t.dtype in _BYTE_CODES else t


@T.macro
def _exclusive_prefix(offsets, counts, num_experts, tx):
    """``offsets[e]``, the sum of ``counts[0:e]``, by thread 0 for ``e`` in
    ``[0, num_experts]``."""
    if tx == 0:
        offsets[0] = T.int32(0)
        for expert in T.serial(num_experts):
            offsets[expert + 1] = offsets[expert] + counts[expert]


@T.macro
def _load_routes(ids, flat_ids, first, numel, passes, threads, tx):
    """``ids[i]``, the expert of route ``first + i * threads + tx``, -1 from ``numel`` on."""
    for i in T.unroll(passes, explicit=True):
        route = first + i * threads + tx
        ids[i] = T.if_then_else(route < numel, flat_ids[route], -1)


@T.macro
def _load_counts(held, block_offsets, first, blocks, chunk, expert):
    """``held[j]``, the count of *expert* in block ``first + j``, 0 from ``blocks`` on."""
    for j in T.unroll(chunk, explicit=True):
        block = first + j
        held[j] = T.if_then_else(block < blocks, block_offsets[block, expert], 0)


@target_cache(maxsize=32)
def _make_tight_scan(num_experts: int):
    """Count assignments and produce tight physical-PSUM metadata.

    A program reads all its routes at once, at most ``passes`` of them a thread, and serves
    the numbers of routes that ``_tight_schedule`` gives its ``threads`` and ``passes``.
    """
    numel = T.dynamic("numel")

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _scan(threads: int, passes: int):
        @T.prim_func
        def _scan_main(
            flat_ids: T.Tensor([numel], "int32"),
            physical_ends: T.Tensor([num_experts], "int32"),
            inverse_indices: T.Tensor([numel], "int32"),
        ):
            with T.Kernel(1, threads=threads) as (_,):
                counts = T.alloc_shared([num_experts], "int32")
                offsets = T.alloc_shared([num_experts + 1], "int32")
                slot_buf = T.alloc_local([1], "int32")
                ids = T.alloc_local([passes], "int32")
                tx = T.get_thread_binding()
                T.assume(numel > threads * (passes // 2))
                T.assume(numel <= threads * passes)

                zero_counts(counts, num_experts, threads, tx)
                _load_routes(ids, flat_ids, 0, numel, passes, threads, tx)
                T.sync_threads()

                for i in T.unroll(passes, explicit=True):
                    if i * threads + tx < numel:
                        T.atomic_add(counts[ids[i]], 1)
                T.sync_threads()

                _exclusive_prefix(offsets, counts, num_experts, tx)
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        physical_ends[expert] = offsets[expert + 1]
                        counts[expert] = offsets[expert]
                T.sync_threads()

                for i in T.unroll(passes, explicit=True):
                    if i * threads + tx < numel:
                        slot_buf[0] = T.atomic_add(counts[ids[i]], T.int32(1), return_prev=True)
                        inverse_indices[i * threads + tx] = slot_buf[0]

        return _scan_main

    return _scan


@target_cache(maxsize=32)
def _make_parallel_tight_scan(num_experts: int):
    """Count and scatter large route tables across independent CTAs.

    The prefix program reads the counts of ``chunk`` blocks at once and serves the numbers of
    blocks that ``_tight_schedule`` gives its ``chunk``. Its second pass over the blocks runs
    backwards to start with the counts that its first pass read last and, with one expert a
    thread, still holds.
    """
    numel, blocks = T.dynamic("numel, blocks")
    threads = 256
    passes = _SCAN_ROUTES // threads
    prefix_threads = min(1024, 1 << max(0, (num_experts - 1).bit_length()))
    reread = num_experts > prefix_threads

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _count():
        @T.prim_func
        def _count_main(
            flat_ids: T.Tensor([numel], "int32"),
            block_counts: T.Tensor([blocks, num_experts], "int32"),
        ):
            with T.Kernel(blocks, threads=threads) as (bid,):
                tx = T.get_thread_binding()
                counts = T.alloc_shared([num_experts], "int32")
                ids = T.alloc_local([passes], "int32")

                zero_counts(counts, num_experts, threads, tx)
                _load_routes(ids, flat_ids, bid * _SCAN_ROUTES, numel, passes, threads, tx)
                T.sync_threads()

                for i in T.unroll(passes):
                    if ids[i] >= 0:
                        T.atomic_add(counts[ids[i]], 1)
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        block_counts[bid, expert] = counts[expert]

        return _count_main

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _prefix(chunk: int):
        @T.prim_func
        def _prefix_main(
            block_offsets: T.Tensor([blocks, num_experts], "int32"),
            physical_ends: T.Tensor([num_experts], "int32"),
        ):
            with T.Kernel(1, threads=prefix_threads) as (_,):
                tx = T.get_thread_binding()
                totals = T.alloc_shared([num_experts], "int32")
                offsets = T.alloc_shared([num_experts + 1], "int32")
                total = T.alloc_local([1], "int32")
                running = T.alloc_local([1], "int32")
                held = T.alloc_local([chunk], "int32")
                chunks = T.ceildiv(blocks, chunk)
                T.assume(blocks > max(_PARALLEL_SCAN_BLOCKS - 1, chunk - _PREFIX_CHUNK_STEP))
                if chunk < _MAX_PREFIX_CHUNK:
                    T.assume(blocks <= chunk)

                for i in T.serial(T.ceildiv(num_experts, prefix_threads)):
                    expert = i * prefix_threads + tx
                    if expert < num_experts:
                        total[0] = T.int32(0)
                        for c in T.serial(chunks):
                            _load_counts(held, block_offsets, c * chunk, blocks, chunk, expert)
                            for j in T.unroll(chunk):
                                total[0] = total[0] + held[j]
                        totals[expert] = total[0]
                T.sync_threads()

                _exclusive_prefix(offsets, totals, num_experts, tx)
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, prefix_threads)):
                    expert = i * prefix_threads + tx
                    if expert < num_experts:
                        physical_ends[expert] = offsets[expert + 1]
                        running[0] = offsets[expert + 1]
                        for back in T.serial(chunks):
                            first = (chunks - 1 - back) * chunk
                            if reread | (back > 0):
                                _load_counts(held, block_offsets, first, blocks, chunk, expert)
                            for j in T.unroll(chunk):
                                block = first + chunk - 1 - j
                                if block < blocks:
                                    running[0] = running[0] - held[chunk - 1 - j]
                                    block_offsets[block, expert] = running[0]

        return _prefix_main

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _scatter():
        @T.prim_func
        def _scatter_main(
            flat_ids: T.Tensor([numel], "int32"),
            block_offsets: T.Tensor([blocks, num_experts], "int32"),
            inverse_indices: T.Tensor([numel], "int32"),
        ):
            with T.Kernel(blocks, threads=threads) as (bid,):
                tx = T.get_thread_binding()
                cursors = T.alloc_shared([num_experts], "int32")
                slot_buf = T.alloc_local([1], "int32")
                ids = T.alloc_local([passes], "int32")

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        cursors[expert] = block_offsets[bid, expert]
                first = bid * _SCAN_ROUTES
                _load_routes(ids, flat_ids, first, numel, passes, threads, tx)
                T.sync_threads()

                for i in T.unroll(passes):
                    if ids[i] >= 0:
                        slot_buf[0] = T.atomic_add(cursors[ids[i]], T.int32(1), return_prev=True)
                        inverse_indices[first + i * threads + tx] = slot_buf[0]

        return _scatter_main

    return _count, _prefix, _scatter


def _make_aligned_per_row_scan(
    num_tokens: int,
    numel: int,
    num_experts: int,
    top_k: int,
    alignment: int,
    capacity: int,
    weights: bool,
):
    """Produce aligned slots, per-row expert IDs, and inverse indices.

    With *weights* the program also takes each route's weight, ``[numel]`` float32, and writes
    it at the route's row of a ``[capacity]`` float32 table whose other rows it zeroes.
    """
    owner_search_steps = max(1, num_experts.bit_length())

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _scan(threads: int):
        @T.macro
        def scan(
            flat_ids, row_expert_ids, permuted_idx, inverse_indices, flat_weights, row_weights
        ):
            with T.Kernel(1, threads=threads) as (_,):
                tx = T.get_thread_binding()
                counts = T.alloc_shared([num_experts], "int32")
                offsets = T.alloc_shared([num_experts + 1], "int32")
                slot_buf = T.alloc_local([1], "int32")
                owner_buf = T.alloc_local([1], "int32")
                lower_buf = T.alloc_local([1], "int32")
                upper_buf = T.alloc_local([1], "int32")
                middle_buf = T.alloc_local([1], "int32")

                zero_counts(counts, num_experts, threads, tx)
                for i in T.serial(T.ceildiv(capacity, threads)):
                    row = i * threads + tx
                    if row < capacity:
                        row_expert_ids[row] = T.int32(num_experts)
                        permuted_idx[row] = T.int32(num_tokens)
                        if row_weights is not None:
                            row_weights[row] = T.float32(0)
                T.sync_threads()

                count_routes(counts, flat_ids, numel, threads, tx)
                T.sync_threads()

                if tx == 0:
                    offsets[0] = T.int32(0)
                    for expert in T.serial(num_experts):
                        physical_size = (
                            (counts[expert] + T.int32(alignment - 1)) // T.int32(alignment)
                        ) * T.int32(alignment)
                        offsets[expert + 1] = offsets[expert] + physical_size
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        counts[expert] = offsets[expert]
                for i in T.serial(T.ceildiv(capacity, threads)):
                    row = i * threads + tx
                    if row < capacity:
                        owner_buf[0] = T.int32(num_experts)
                        if row < offsets[num_experts]:
                            lower_buf[0] = T.int32(0)
                            upper_buf[0] = T.int32(num_experts)
                            for _ in T.serial(owner_search_steps):
                                middle_buf[0] = (lower_buf[0] + upper_buf[0]) // T.int32(2)
                                if row < offsets[middle_buf[0] + 1]:
                                    upper_buf[0] = middle_buf[0]
                                else:
                                    lower_buf[0] = middle_buf[0] + T.int32(1)
                            owner_buf[0] = lower_buf[0]
                        row_expert_ids[row] = owner_buf[0]
                T.sync_threads()

                for i in T.serial(T.ceildiv(numel, threads)):
                    idx = i * threads + tx
                    if idx < numel:
                        expert = flat_ids[idx]
                        slot_buf[0] = T.atomic_add(counts[expert], T.int32(1), return_prev=True)
                        slot = slot_buf[0]
                        permuted_idx[slot] = idx // T.int32(top_k)
                        inverse_indices[idx] = slot
                        if row_weights is not None:
                            row_weights[slot] = flat_weights[idx]

        if weights:

            @T.prim_func
            def _scan_weights_main(
                flat_ids: T.Tensor([numel], "int32"),
                row_expert_ids: T.Tensor([capacity], "int32"),
                permuted_idx: T.Tensor([capacity], "int32"),
                inverse_indices: T.Tensor([numel], "int32"),
                flat_weights: T.Tensor([numel], "float32"),
                row_weights: T.Tensor([capacity], "float32"),
            ):
                scan(
                    flat_ids,
                    row_expert_ids,
                    permuted_idx,
                    inverse_indices,
                    flat_weights,
                    row_weights,
                )

            return _scan_weights_main

        @T.prim_func
        def _scan_main(
            flat_ids: T.Tensor([numel], "int32"),
            row_expert_ids: T.Tensor([capacity], "int32"),
            permuted_idx: T.Tensor([capacity], "int32"),
            inverse_indices: T.Tensor([numel], "int32"),
        ):
            scan(flat_ids, row_expert_ids, permuted_idx, inverse_indices, None, None)

        return _scan_main

    return _scan


def _make_aligned_gather(
    num_tokens: int,
    physical_rows: int,
    hidden_size: int,
    dtype: str,
    vector: int,
    scale_groups: int,
    scale_dtype: str,
    *,
    rows_per_block: int,
):
    """Gather real rows and zero-fill padding and capacity rows, copying ``vector`` elements
    at a time.

    With *scale_groups* the program also takes each token's ``scale_groups`` scales, in
    *scale_dtype*, and gathers them with its row into a table whose other rows it zeroes.
    """
    threads = row_threads(hidden_size, vector)
    grid = (physical_rows + rows_per_block - 1) // rows_per_block

    @tilelang.jit(out_idx=[], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _gather():
        @T.macro
        def gather(hidden_states, permuted_idx, expert_input, hidden_scales, expert_scales):
            with T.Kernel(grid, threads=threads) as (bid,):
                tx = T.get_thread_binding()
                for local_row in T.serial(rows_per_block):
                    row = bid * rows_per_block + local_row
                    if row < physical_rows:
                        source = permuted_idx[row]
                        if source < num_tokens:
                            T.copy(
                                hidden_states[source, 0:hidden_size],
                                expert_input[row, 0:hidden_size],
                            )
                        else:
                            for i in T.serial(T.ceildiv(hidden_size, threads)):
                                column = i * threads + tx
                                if column < hidden_size:
                                    expert_input[row, column] = T.Cast(dtype, 0)
                        if hidden_scales is not None:
                            for i in T.serial(T.ceildiv(scale_groups, threads)):
                                group = i * threads + tx
                                if group < scale_groups:
                                    expert_scales[row, group] = T.if_then_else(
                                        source < num_tokens,
                                        hidden_scales[source, group],
                                        T.Cast(scale_dtype, 0),
                                    )

        if scale_groups:

            @T.prim_func
            def _gather_scales_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                permuted_idx: T.Tensor([physical_rows], "int32"),
                expert_input: T.Tensor([physical_rows, hidden_size], dtype),
                hidden_scales: T.Tensor([num_tokens, scale_groups], scale_dtype),
                expert_scales: T.Tensor([physical_rows, scale_groups], scale_dtype),
            ):
                gather(hidden_states, permuted_idx, expert_input, hidden_scales, expert_scales)

            return _gather_scales_main

        @T.prim_func
        def _gather_main(
            hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
            permuted_idx: T.Tensor([physical_rows], "int32"),
            expert_input: T.Tensor([physical_rows, hidden_size], dtype),
        ):
            gather(hidden_states, permuted_idx, expert_input, None, None)

        return _gather_main

    return _gather


@target_cache(maxsize=32)
def _make_token_gather(
    top_k: int,
    hidden_size: int,
    dtype: str,
    vector: int,
    splits: int,
    scale_groups: int,
    scale_dtype: str,
    weights: bool,
    ranked_experts: int = 0,
    one_token: bool = False,
):
    """Copy each token to its routed rows, loading it once per block and copying ``vector``
    elements at a time.

    Block ``split`` handles routes ``split + i * splits``. With *scale_groups* the program also
    takes each token's ``scale_groups`` scales, in *scale_dtype*, and copies them to the
    token's rows of a scale table; with *weights* it takes each route's float32 weight,
    ``[num_tokens, top_k]``, and writes it at the route's row.

    With *ranked_experts* the program also takes the routes' experts and lays the tight
    physical-PSUM table out itself: a route's row is the number of routes before it by (expert,
    route index), which it writes to ``inverse_indices``, and block ``(0, 0)`` writes each
    expert's segment end. Every block counts over all routes, a thread each, so the program
    takes one route a block, ``splits = top_k``, and at most ``_RANKED_ROUTES`` of them. With
    *one_token* the program serves that number alone, as tests and loops over a number read at
    launch take a large share of so short a run.
    """
    num_tokens = 1 if one_token else T.dynamic("num_tokens")
    threads = row_threads(hidden_size, vector)
    per_block = (top_k + splits - 1) // splits
    rows = num_tokens * top_k

    @tilelang.jit(out_idx=[], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _gather():
        @T.macro
        def gather(
            hidden_states,
            inverse_indices,
            expert_input,
            hidden_scales,
            expert_scales,
            topk_weights,
            expert_weights,
            flat_ids=None,
            physical_ends=None,
        ):
            with T.Kernel(num_tokens, splits, threads=threads) as (token, split):
                T.assume(num_tokens > 0)
                tx = T.get_thread_binding()
                row = T.alloc_fragment((hidden_size,), dtype)
                T.copy(hidden_states[token, 0:hidden_size], row)
                if flat_ids is not None:
                    T.assume(rows <= _RANKED_ROUTES)
                    own = T.alloc_var("int32", init=token * top_k + split)
                    mine = T.alloc_var("int32", init=flat_ids[own])
                    expert = T.alloc_var("int32")
                    rank = T.alloc_var("int32", init=0)
                    count = T.alloc_var("int32")
                    experts = T.alloc_shared((_RANKED_ROUTES,), "int32")
                    for i in T.serial(T.ceildiv(_RANKED_ROUTES, threads)):
                        route = i * threads + tx
                        expert = T.if_then_else(route < rows, flat_ids[route], ranked_experts)
                        if route < _RANKED_ROUTES:
                            experts[route] = expert
                        before = (expert < mine) | ((expert == mine) & (route < own))
                        rank += T.syncthreads_count(T.cast(before, "int32"))
                    if token == 0 and split == 0:
                        for i in T.serial(T.ceildiv(ranked_experts, threads)):
                            expert = i * threads + tx
                            if expert < ranked_experts:
                                count = 0
                                for c in T.serial(T.ceildiv(rows, 8)):
                                    for j in T.unroll(8):
                                        count += T.if_then_else(experts[c * 8 + j] <= expert, 1, 0)
                                physical_ends[expert] = count
                for i in T.serial(per_block):
                    k = split + i * splits
                    if k < top_k:
                        if flat_ids is not None:
                            if tx == 0:
                                inverse_indices[own] = rank
                            target = rank
                        else:
                            target = inverse_indices[token * top_k + k]
                        T.copy(row, expert_input[target, 0:hidden_size])
                        if hidden_scales is not None:
                            for j in T.serial(T.ceildiv(scale_groups, threads)):
                                group = j * threads + tx
                                if group < scale_groups:
                                    expert_scales[target, group] = hidden_scales[token, group]
                        # A build-time test of the weights, then a run-time one of the thread.
                        if topk_weights is not None:  # noqa: SIM102
                            if tx == 0:
                                expert_weights[target] = topk_weights[token, k]

        if ranked_experts and scale_groups and weights:

            @T.prim_func
            def _ranked_scales_weights_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                flat_ids: T.Tensor([rows], "int32"),
                physical_ends: T.Tensor([ranked_experts], "int32"),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
                hidden_scales: T.Tensor([num_tokens, scale_groups], scale_dtype),
                expert_scales: T.Tensor([rows, scale_groups], scale_dtype),
                topk_weights: T.Tensor([num_tokens, top_k], "float32"),
                expert_weights: T.Tensor([rows], "float32"),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    hidden_scales,
                    expert_scales,
                    topk_weights,
                    expert_weights,
                    flat_ids,
                    physical_ends,
                )

            return _ranked_scales_weights_main

        if ranked_experts and scale_groups:

            @T.prim_func
            def _ranked_scales_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                flat_ids: T.Tensor([rows], "int32"),
                physical_ends: T.Tensor([ranked_experts], "int32"),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
                hidden_scales: T.Tensor([num_tokens, scale_groups], scale_dtype),
                expert_scales: T.Tensor([rows, scale_groups], scale_dtype),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    hidden_scales,
                    expert_scales,
                    None,
                    None,
                    flat_ids,
                    physical_ends,
                )

            return _ranked_scales_main

        if ranked_experts and weights:

            @T.prim_func
            def _ranked_weights_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                flat_ids: T.Tensor([rows], "int32"),
                physical_ends: T.Tensor([ranked_experts], "int32"),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
                topk_weights: T.Tensor([num_tokens, top_k], "float32"),
                expert_weights: T.Tensor([rows], "float32"),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    None,
                    None,
                    topk_weights,
                    expert_weights,
                    flat_ids,
                    physical_ends,
                )

            return _ranked_weights_main

        if ranked_experts:

            @T.prim_func
            def _ranked_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                flat_ids: T.Tensor([rows], "int32"),
                physical_ends: T.Tensor([ranked_experts], "int32"),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    None,
                    None,
                    None,
                    None,
                    flat_ids,
                    physical_ends,
                )

            return _ranked_main

        if scale_groups and weights:

            @T.prim_func
            def _token_gather_scales_weights_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
                hidden_scales: T.Tensor([num_tokens, scale_groups], scale_dtype),
                expert_scales: T.Tensor([rows, scale_groups], scale_dtype),
                topk_weights: T.Tensor([num_tokens, top_k], "float32"),
                expert_weights: T.Tensor([rows], "float32"),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    hidden_scales,
                    expert_scales,
                    topk_weights,
                    expert_weights,
                )

            return _token_gather_scales_weights_main

        if scale_groups:

            @T.prim_func
            def _token_gather_scales_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
                hidden_scales: T.Tensor([num_tokens, scale_groups], scale_dtype),
                expert_scales: T.Tensor([rows, scale_groups], scale_dtype),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    hidden_scales,
                    expert_scales,
                    None,
                    None,
                )

            return _token_gather_scales_main

        if weights:

            @T.prim_func
            def _token_gather_weights_main(
                hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
                inverse_indices: T.Tensor([rows], "int32"),
                expert_input: T.Tensor([rows, hidden_size], dtype),
                topk_weights: T.Tensor([num_tokens, top_k], "float32"),
                expert_weights: T.Tensor([rows], "float32"),
            ):
                gather(
                    hidden_states,
                    inverse_indices,
                    expert_input,
                    None,
                    None,
                    topk_weights,
                    expert_weights,
                )

            return _token_gather_weights_main

        @T.prim_func
        def _token_gather_main(
            hidden_states: T.Tensor([num_tokens, hidden_size], dtype),
            inverse_indices: T.Tensor([rows], "int32"),
            expert_input: T.Tensor([rows, hidden_size], dtype),
        ):
            gather(hidden_states, inverse_indices, expert_input, None, None, None, None)

        return _token_gather_main

    return _gather


class MoEPrePermuteContiguousKernel(Kernel, PrePermuteFwdInterface):
    """Build one contiguous PrePermute specialization from ``call.layout``.

    One build serves every number of tokens of a tight layout that takes the same schedule.
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def refusal(cls, call: PrePermuteCall) -> str | None:
        return permute_refusal(
            call.layout.selection_key,
            call.input_dtype,
            (torch.bfloat16, torch.float16, torch.float8_e4m3fn),
        ) or super().refusal(call)

    @classmethod
    def entry_for(cls, call: PrePermuteCall) -> Entry:
        """One build per call of an aligned layout; of a tight one, per schedule and the call's
        other facts than its number of tokens."""
        if call.layout.selection_key != "tight_physical_psum":
            return call, lambda: cls(call)
        schedule = cls._tight_schedule(call.num_tokens, call.top_k, call.num_experts, call.sm_count)
        facts = dataclasses.replace(call, num_tokens=0)
        return (facts, *schedule.items()), lambda: cls(call)

    @staticmethod
    def _tight_schedule(num_tokens: int, top_k: int, num_experts: int, sm_count: int) -> dict:
        """The config of a tight call: the blocks that split a token's routes, and how the
        routes are scanned: by one block of ``scan_threads`` threads and ``scan_passes`` passes,
        or by blocks whose prefix reads ``prefix_chunk`` at once. At most ``_RANKED_ROUTES``
        routes are ranked by the gather instead, and ``one_token`` picks its one-token
        program."""
        routes = num_tokens * top_k
        if routes <= _RANKED_ROUTES:
            return {"splits": top_k, "one_token": num_tokens == 1}
        # Fewer tokens than SMs split each token's routes so the grid still covers them.
        splits = min(top_k, -(-sm_count // num_tokens))
        blocks = -(-routes // _SCAN_ROUTES)
        if routes < _PARALLEL_SCAN_BLOCKS * _SCAN_ROUTES:
            threads = min(_SCAN_ROUTES, 1 << (max(routes, num_experts) - 1).bit_length())
            passes = 1 << (blocks - 1).bit_length()
            return {"splits": splits, "scan_threads": threads, "scan_passes": passes}
        chunk = -(-blocks // _PREFIX_CHUNK_STEP) * _PREFIX_CHUNK_STEP
        return {"splits": splits, "prefix_chunk": min(_MAX_PREFIX_CHUNK, chunk)}

    def __init__(self, call: PrePermuteCall) -> None:
        super().__init__(device_index=call.device_index)
        self.layout_key = call.layout.selection_key
        self.num_tokens = call.num_tokens
        self.top_k = call.top_k
        self.num_experts = call.num_experts
        self.hidden_size = call.hidden_size
        self.dtype = call.input_dtype
        self.scale_dtype = call.scale_dtype
        self.scale_groups = call.scale_groups
        self.has_weights = call.has_weights
        self.numel = call.num_tokens * call.top_k
        self.alignment = call.layout.alignment
        self.capacity = (
            math.ceil((self.numel + self.num_experts * (self.alignment - 1)) / self.alignment)
            * self.alignment
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        if self.layout_key == "tight_physical_psum":
            return self._tight_schedule(
                self.num_tokens, self.top_k, self.num_experts, self.build_target.sm_count
            )
        work = max(self.numel, self.num_experts)
        threads = min(512, 1 << max(0, (work - 1).bit_length()))
        if self.capacity <= 512:
            rows_per_block = 2
        elif self.capacity <= 4096:
            rows_per_block = 4
        else:
            rows_per_block = 8
        return {"threads": threads, "gather_rows_per_block": rows_per_block}

    def forward(
        self,
        hidden_states: torch.Tensor,
        local_expert_ids: torch.Tensor,
        hidden_scales: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return expert input, layout metadata, inverse indices, expert scales and expert
        weights."""
        self._require_devices(
            hidden_states=hidden_states,
            local_expert_ids=local_expert_ids,
            hidden_scales=hidden_scales,
            topk_weights=topk_weights,
        )

        device = hidden_states.device
        flat_ids = local_expert_ids.flatten().contiguous()
        numel = flat_ids.shape[0]
        tight = self.layout_key == "tight_physical_psum"
        capacity = numel if tight else self.capacity
        metadata_rows = self.num_experts if tight else capacity
        layout_metadata = torch.empty(metadata_rows, dtype=torch.int32, device=device)
        inverse_indices = torch.empty(numel, dtype=torch.int32, device=device)

        expert_input = torch.empty((capacity, self.hidden_size), dtype=self.dtype, device=device)
        expert_scales = expert_weights = None
        scales = weights = ()
        if hidden_scales is not None:
            expert_scales = torch.empty(
                (capacity, self.scale_groups), dtype=self.scale_dtype, device=device
            )
            scales = (_as_copied(hidden_scales), _as_copied(expert_scales))
        if topk_weights is not None:
            expert_weights = torch.empty(capacity, dtype=torch.float32, device=device)
            weights = (topk_weights, expert_weights)
        rows = (_as_copied(hidden_states),)
        routed = (_as_copied(expert_input), *scales)
        scan, gather = self.program(self._compile)
        if isinstance(scan, tuple):
            block_offsets = torch.empty(
                (-(-numel // _SCAN_ROUTES), self.num_experts), dtype=torch.int32, device=device
            )
            count, prefix, scatter = scan
            count(flat_ids, block_offsets)
            prefix(block_offsets, layout_metadata)
            scatter(flat_ids, block_offsets, inverse_indices)
            gather(*rows, inverse_indices, *routed, *weights)
        elif scan is None:
            gather(*rows, flat_ids, layout_metadata, inverse_indices, *routed, *weights)
        elif tight:
            scan(flat_ids, layout_metadata, inverse_indices)
            gather(*rows, inverse_indices, *routed, *weights)
        else:
            permuted_idx = torch.empty(capacity, dtype=torch.int32, device=device)
            flat_weights = () if topk_weights is None else (topk_weights.flatten(), expert_weights)
            scan(flat_ids, layout_metadata, permuted_idx, inverse_indices, *flat_weights)
            gather(*rows, permuted_idx, *routed)
        return expert_input, layout_metadata, inverse_indices, expert_scales, expert_weights

    def _compile(self, cfg: dict) -> tuple:
        """The programs of config *cfg*: ``(scan, gather)``.

        A tight table of at least ``_PARALLEL_SCAN_BLOCKS`` blocks of routes is scanned by the
        three programs ``(count, prefix, scatter)``; one of at most ``_RANKED_ROUTES`` routes by
        its gather, with ``scan`` ``None``; any other table by one program.
        """
        dtype, vector = _copy_dtype(self.dtype), VECTOR_ACCESS_BYTES // self.dtype.itemsize
        scale_dtype = _copy_dtype(self.scale_dtype) if self.scale_groups else ""
        if self.layout_key != "tight_physical_psum":
            scan = _make_aligned_per_row_scan(
                self.num_tokens,
                self.numel,
                self.num_experts,
                self.top_k,
                self.alignment,
                self.capacity,
                self.has_weights,
            )(cfg["threads"])
            gather = _make_aligned_gather(
                self.num_tokens,
                self.capacity,
                self.hidden_size,
                dtype,
                vector,
                self.scale_groups,
                scale_dtype,
                rows_per_block=cfg["gather_rows_per_block"],
            )
            return CompiledProgram(scan), CompiledProgram(gather())
        ranked = "one_token" in cfg
        gather = CompiledProgram(
            _make_token_gather(
                self.top_k,
                self.hidden_size,
                dtype,
                vector,
                cfg["splits"],
                self.scale_groups,
                scale_dtype,
                self.has_weights,
                self.num_experts if ranked else 0,
                cfg.get("one_token", False),
            )()
        )
        if ranked:
            return None, gather
        if "scan_passes" in cfg:
            scan = _make_tight_scan(self.num_experts)(cfg["scan_threads"], cfg["scan_passes"])
            return CompiledProgram(scan), gather
        count, prefix, scatter = _make_parallel_tight_scan(self.num_experts)
        scan = (count(), prefix(cfg["prefix_chunk"]), scatter())
        return tuple(CompiledProgram(program) for program in scan), gather
