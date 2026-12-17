"""Layout-specialized contiguous materialization for staged MoE PrePermute."""

import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, CUDA_COMPILE_FLAGS
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops._kernels.moe.call_spec import PrePermuteCall, PrePermuteFwdInterface
from tileops._kernels.moe.layout import count_routes, permute_refusal, row_threads, zero_counts

__all__ = ["MoEPrePermuteContiguousKernel"]

# Dtypes the gathers copy as bytes; the kernel's dtype and its tensor views must agree.
_BYTE_CODES = (torch.float8_e4m3fn, torch.float8_e8m0fnu)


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


def _make_tight_scan(numel: int, num_experts: int):
    """Count assignments and produce tight physical-PSUM metadata."""

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _scan(threads: int):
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
                tx = T.get_thread_binding()

                zero_counts(counts, num_experts, threads, tx)
                T.sync_threads()

                count_routes(counts, flat_ids, numel, threads, tx)
                T.sync_threads()

                _exclusive_prefix(offsets, counts, num_experts, tx)
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        physical_ends[expert] = offsets[expert + 1]
                        counts[expert] = offsets[expert]
                T.sync_threads()

                for i in T.serial(T.ceildiv(numel, threads)):
                    idx = i * threads + tx
                    if idx < numel:
                        expert = flat_ids[idx]
                        slot_buf[0] = T.atomic_add(counts[expert], T.int32(1), return_prev=True)
                        inverse_indices[idx] = slot_buf[0]

        return _scan_main

    return _scan


def _make_parallel_tight_scan(
    numel: int,
    num_experts: int,
    routes_per_block: int,
    threads: int,
):
    """Count and scatter large route tables across independent CTAs."""
    blocks = (numel + routes_per_block - 1) // routes_per_block
    prefix_threads = min(1024, 1 << max(0, (num_experts - 1).bit_length()))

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

                zero_counts(counts, num_experts, threads, tx)
                T.sync_threads()

                for i in T.serial(T.ceildiv(routes_per_block, threads)):
                    idx = bid * routes_per_block + i * threads + tx
                    if idx < numel:
                        T.atomic_add(counts[flat_ids[idx]], 1)
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        block_counts[bid, expert] = counts[expert]

        return _count_main

    @tilelang.jit(out_idx=[], compile_flags=[*CUDA_COMPILE_FLAGS])
    def _prefix():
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
                count = T.alloc_local([1], "int32")

                for i in T.serial(T.ceildiv(num_experts, prefix_threads)):
                    expert = i * prefix_threads + tx
                    if expert < num_experts:
                        total[0] = T.int32(0)
                        for block in T.serial(blocks):
                            total[0] = total[0] + block_offsets[block, expert]
                        totals[expert] = total[0]
                T.sync_threads()

                _exclusive_prefix(offsets, totals, num_experts, tx)
                T.sync_threads()

                for i in T.serial(T.ceildiv(num_experts, prefix_threads)):
                    expert = i * prefix_threads + tx
                    if expert < num_experts:
                        physical_ends[expert] = offsets[expert + 1]
                        running[0] = offsets[expert]
                        for block in T.serial(blocks):
                            count[0] = block_offsets[block, expert]
                            block_offsets[block, expert] = running[0]
                            running[0] = running[0] + count[0]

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

                for i in T.serial(T.ceildiv(num_experts, threads)):
                    expert = i * threads + tx
                    if expert < num_experts:
                        cursors[expert] = block_offsets[bid, expert]
                T.sync_threads()

                for i in T.serial(T.ceildiv(routes_per_block, threads)):
                    idx = bid * routes_per_block + i * threads + tx
                    if idx < numel:
                        expert = flat_ids[idx]
                        slot_buf[0] = T.atomic_add(cursors[expert], T.int32(1), return_prev=True)
                        inverse_indices[idx] = slot_buf[0]

        return _scatter_main

    return (_count, _prefix, _scatter), blocks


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


def _make_token_gather(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    dtype: str,
    vector: int,
    splits: int,
    scale_groups: int,
    scale_dtype: str,
    weights: bool,
    ranked_experts: int = 0,
):
    """Copy each token to its routed rows, loading it once per block and copying ``vector``
    elements at a time.

    Block ``split`` handles routes ``split + i * splits``. Reusing the row avoids
    repeated DRAM reads when the hidden states exceed L2. With *scale_groups* the program also
    takes each token's ``scale_groups`` scales, in *scale_dtype*, and copies them to the
    token's rows of a scale table; with *weights* it takes each route's float32 weight,
    ``[num_tokens, top_k]``, and writes it at the route's row.

    With *ranked_experts* the program also takes the routes' experts and lays the tight
    physical-PSUM table out itself, with no scan before it: a route's row is the number of
    routes before it by (expert, route index), which it writes to ``inverse_indices``, and
    block ``(0, 0)`` writes each of the ``ranked_experts`` experts' segment end. Every block
    counts over all routes, so the program suits a few routes.
    """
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
                tx = T.get_thread_binding()
                row = T.alloc_fragment((hidden_size,), dtype)
                T.copy(hidden_states[token, 0:hidden_size], row)
                if flat_ids is not None:
                    count = T.alloc_var("int32")
                    experts = T.alloc_shared((rows,), "int32")
                    for i in T.serial(T.ceildiv(rows, threads)):
                        route = i * threads + tx
                        if route < rows:
                            experts[route] = flat_ids[route]
                    T.sync_threads()
                    if token == 0 and split == 0:
                        for i in T.serial(T.ceildiv(ranked_experts, threads)):
                            expert = i * threads + tx
                            if expert < ranked_experts:
                                count = 0
                                for route in T.serial(rows):
                                    count += T.if_then_else(experts[route] <= expert, 1, 0)
                                physical_ends[expert] = count
                for i in T.serial(per_block):
                    k = split + i * splits
                    if k < top_k:
                        if flat_ids is not None:
                            mine = experts[token * top_k + k]
                            count = 0
                            for route in T.serial(rows):
                                count += T.if_then_else(
                                    (experts[route] < mine)
                                    | ((experts[route] == mine) & (route < token * top_k + k)),
                                    1,
                                    0,
                                )
                            if tx == 0:
                                inverse_indices[token * top_k + k] = count
                            target = count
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
    """Build one contiguous PrePermute specialization from ``call.layout``."""

    supported_archs: list[int] = [80, 86, 89, 90]
    # The most routes a tight table lays out in its gather. Every block ranks each of its routes
    # against all routes in series, so the ranking grows with the square of the table, and the
    # longer rows it gathers start later. On H200 under a CUDA graph, at 64 routes the ranked
    # gather beats the scan and gather by 7% (16 KiB rows) to 38% (4 KiB rows); 80 routes of
    # 16 KiB rows, and 96 of 14 KiB rows, are already slower.
    _RANKED_ROUTES = 64

    @classmethod
    def refusal(cls, call: PrePermuteCall) -> "str | None":
        return permute_refusal(
            call.layout.selection_key,
            call.input_dtype,
            (torch.bfloat16, torch.float16, torch.float8_e4m3fn),
        ) or super().refusal(call)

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
            self.numel
            if self.layout_key == "tight_physical_psum"
            else math.ceil((self.numel + self.num_experts * (self.alignment - 1)) / self.alignment)
            * self.alignment
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        work = max(self.numel, self.num_experts)
        threads = min(512, 1 << max(0, (work - 1).bit_length()))
        if self.layout_key == "tight_physical_psum":
            return {"threads": threads, "parallel_scan_threads": 256, "scan_routes_per_block": 512}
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
        metadata_rows = (
            self.num_experts if self.layout_key == "tight_physical_psum" else self.capacity
        )
        layout_metadata = torch.empty(metadata_rows, dtype=torch.int32, device=device)
        inverse_indices = torch.empty(self.numel, dtype=torch.int32, device=device)

        expert_input = torch.empty(
            (self.capacity, self.hidden_size), dtype=self.dtype, device=device
        )
        expert_scales = expert_weights = None
        scales = weights = ()
        if hidden_scales is not None:
            expert_scales = torch.empty(
                (self.capacity, self.scale_groups), dtype=self.scale_dtype, device=device
            )
            scales = (_as_copied(hidden_scales), _as_copied(expert_scales))
        if topk_weights is not None:
            expert_weights = torch.empty(self.capacity, dtype=torch.float32, device=device)
            weights = (topk_weights, expert_weights)
        rows = (_as_copied(hidden_states),)
        routed = (_as_copied(expert_input), *scales)
        scan, gather, scan_blocks = self.program(self._compile)
        if scan_blocks is not None:
            block_offsets = torch.empty(
                (scan_blocks, self.num_experts), dtype=torch.int32, device=device
            )
            count, prefix, scatter = scan
            count(flat_ids, block_offsets)
            prefix(block_offsets, layout_metadata)
            scatter(flat_ids, block_offsets, inverse_indices)
            gather(*rows, inverse_indices, *routed, *weights)
        elif scan is None:
            gather(*rows, flat_ids, layout_metadata, inverse_indices, *routed, *weights)
        elif self.layout_key == "tight_physical_psum":
            scan(flat_ids, layout_metadata, inverse_indices)
            gather(*rows, inverse_indices, *routed, *weights)
        else:
            permuted_idx = torch.empty(self.capacity, dtype=torch.int32, device=device)
            flat_weights = () if topk_weights is None else (topk_weights.flatten(), expert_weights)
            scan(flat_ids, layout_metadata, permuted_idx, inverse_indices, *flat_weights)
            gather(*rows, permuted_idx, *routed)
        return expert_input, layout_metadata, inverse_indices, expert_scales, expert_weights

    def _compile(self, cfg: dict) -> tuple:
        """The programs of config *cfg*: ``(scan, gather, scan_blocks)``.

        A tight table of at least eight blocks of routes is scanned by three programs
        across ``scan_blocks`` blocks, ``scan`` being the tuple ``(count, prefix, scatter)``;
        a tight table of at most ``_RANKED_ROUTES`` routes by its gather, with ``scan``
        ``None``; any other table by one program, with ``scan_blocks`` ``None``.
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
            return CompiledProgram(scan), CompiledProgram(gather()), None
        # Fewer tokens than SMs split each token's routes so the grid still covers them.
        splits = min(self.top_k, -(-self.build_target.sm_count // self.num_tokens))
        ranked = self.numel <= self._RANKED_ROUTES
        gather = CompiledProgram(
            _make_token_gather(
                self.num_tokens,
                self.top_k,
                self.hidden_size,
                dtype,
                vector,
                splits,
                self.scale_groups,
                scale_dtype,
                self.has_weights,
                self.num_experts if ranked else 0,
            )()
        )
        if ranked:
            return None, gather, None
        routes_per_block = cfg["scan_routes_per_block"]
        if self.numel >= 8 * routes_per_block:
            builders, scan_blocks = _make_parallel_tight_scan(
                self.numel, self.num_experts, routes_per_block, cfg["parallel_scan_threads"]
            )
            return tuple(CompiledProgram(make()) for make in builders), gather, scan_blocks
        scan = _make_tight_scan(self.numel, self.num_experts)(cfg["threads"])
        return CompiledProgram(scan), gather, None
