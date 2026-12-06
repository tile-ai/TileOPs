"""Route-indexed small-M expert MLP kernels."""

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import (
    IndexedExpertCall,
    IndexedExpertMLPFwdInterface,
    route_metadata_size,
)

__all__ = ["IndexedExpertMLPKernel"]


@target_cache(maxsize=32)
def _route_stats(num_tokens: int, top_k: int, num_experts: int):
    num_routes = num_tokens * top_k
    rank_base = num_experts
    list_base = num_experts + num_routes

    @tilelang.jit(out_idx=[])
    def _kernel(threads: int):
        @T.prim_func
        def main(
            expert_ids: T.Tensor((num_tokens, top_k), "int32"),
            metadata: T.Tensor((route_metadata_size(num_experts, num_tokens, top_k),), "int32"),
        ):
            with T.Kernel(1, threads=threads):
                for expert in T.Parallel(num_experts):
                    metadata[expert] = 0
                T.sync_threads()
                for route in T.Parallel(num_routes):
                    expert = expert_ids[route // top_k, route % top_k]
                    rank = T.atomic_add(metadata[expert], 1, return_prev=True)
                    metadata[rank_base + route] = rank
                    if rank < num_tokens:
                        metadata[list_base + expert * num_tokens + rank] = route

        return main

    return _kernel


@target_cache(maxsize=64)
def _indexed_expert_gemm(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    n: int,
    k: int,
    dtype: str,
    activation: str,
    route_input: bool,
    dispatch_mode: str,
):
    num_routes = num_tokens * top_k
    gated = activation != "none"
    weight_n = 2 * n if gated else n
    a_shape = (num_tokens, top_k, k) if route_input else (num_tokens, k)
    metadata_size = (
        route_metadata_size(num_experts, num_tokens, top_k) if dispatch_mode == "grouped" else 1
    )
    rank_base = num_experts
    list_base = num_experts + num_routes

    @tilelang.jit(
        out_idx=[],
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
        # The A tile is rewritten inside the K loop, so producer/consumer WS would race.
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    def _kernel(block_n: int, block_k: int, threads: int, num_stages: int):
        block_m = 16

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, dtype),
            weights: T.Tensor((num_experts, weight_n, k), dtype),
            expert_ids: T.Tensor((num_tokens, top_k), "int32"),
            route_metadata: T.Tensor((metadata_size,), "int32"),
            out: T.Tensor((num_tokens, top_k, n), dtype),
        ):
            n_blocks = T.ceildiv(n, block_n)
            with T.Kernel(num_routes * n_blocks, threads=threads) as pid:
                route = pid // n_blocks
                n_block = pid % n_blocks
                route_count = T.alloc_var("int32", init=1)
                is_leader = T.alloc_var("int32", init=1)
                group_start = T.alloc_var("int32", init=0)
                token = route // top_k
                slot = route % top_k
                expert = expert_ids[token, slot]
                if dispatch_mode == "grouped":
                    # The first route in each block_m-sized group computes that group.
                    # Unlisted duplicate routes are computed independently.
                    rank = route_metadata[rank_base + route]
                    if rank < num_tokens:
                        group_start = rank - rank % block_m
                        if rank != group_start:
                            is_leader = 0
                        route_count = T.min(
                            block_m, T.min(route_metadata[expert], num_tokens) - group_start
                        )

                a_shared = T.alloc_shared((block_m, block_k), dtype)
                weight_shared = T.alloc_shared((2 * block_n if gated else block_n, block_k), dtype)
                acc = T.alloc_fragment((block_m, 2 * block_n if gated else block_n), "float32")
                acc_out = T.alloc_shared((block_m, 2 * block_n if gated else block_n), "float32")

                if is_leader != 0:
                    T.clear(acc)
                    for ko in T.Pipelined(T.ceildiv(k, block_k), num_stages=num_stages):
                        if dispatch_mode == "direct" or route_count == 1:
                            for ki in T.Parallel(block_k):
                                offset = ko * block_k + ki
                                if offset < k:
                                    if route_input:
                                        a_shared[0, ki] = a[token, slot, offset]
                                    else:
                                        a_shared[0, ki] = a[token, offset]
                                else:
                                    a_shared[0, ki] = T.Cast(dtype, 0)
                        else:
                            for mi, ki in T.Parallel(block_m, block_k):
                                offset = ko * block_k + ki
                                if mi < route_count:
                                    selected_route = route_metadata[
                                        list_base + expert * num_tokens + group_start + mi
                                    ]
                                    selected_token = selected_route // top_k
                                    selected_slot = selected_route % top_k
                                    if offset < k:
                                        if route_input:
                                            a_shared[mi, ki] = a[
                                                selected_token, selected_slot, offset
                                            ]
                                        else:
                                            a_shared[mi, ki] = a[selected_token, offset]
                                    else:
                                        a_shared[mi, ki] = T.Cast(dtype, 0)
                        T.copy(
                            weights[
                                expert,
                                n_block * block_n : (n_block + 1) * block_n,
                                ko * block_k : (ko + 1) * block_k,
                            ],
                            weight_shared[0:block_n, :],
                            eviction_policy="evict_first",
                        )
                        if gated:
                            T.copy(
                                weights[
                                    expert,
                                    n + n_block * block_n : n + (n_block + 1) * block_n,
                                    ko * block_k : (ko + 1) * block_k,
                                ],
                                weight_shared[block_n : 2 * block_n, :],
                                eviction_policy="evict_first",
                            )
                        T.sync_threads()
                        T.gemm(a_shared, weight_shared, acc, transpose_B=True)

                    T.copy(acc, acc_out)
                    if dispatch_mode == "direct" or route_count == 1:
                        for j in T.Parallel(block_n):
                            col = n_block * block_n + j
                            if col < n:
                                if gated:
                                    gate = acc_out[0, j]
                                    value = gate * T.sigmoid(gate) * acc_out[0, block_n + j]
                                else:
                                    value = acc_out[0, j]
                                out[token, slot, col] = T.Cast(dtype, value)
                    else:
                        for mi, j in T.Parallel(block_m, block_n):
                            col = n_block * block_n + j
                            if mi < route_count and col < n:
                                selected_route = route_metadata[
                                    list_base + expert * num_tokens + group_start + mi
                                ]
                                selected_token = selected_route // top_k
                                selected_slot = selected_route % top_k
                                if gated:
                                    gate = acc_out[mi, j]
                                    value = gate * T.sigmoid(gate) * acc_out[mi, block_n + j]
                                else:
                                    value = acc_out[mi, j]
                                out[selected_token, selected_slot, col] = T.Cast(dtype, value)

        return main

    return _kernel


@target_cache(maxsize=32)
def _weighted_reduce(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    dtype: str,
    scaling: float,
):
    @tilelang.jit(out_idx=[])
    def _kernel(threads: int):
        @T.prim_func
        def main(
            expert_output: T.Tensor((num_tokens, top_k, hidden_size), dtype),
            topk_weights: T.Tensor((num_tokens, top_k), "float32"),
            output: T.Tensor((num_tokens, hidden_size), dtype),
        ):
            with T.Kernel(T.ceildiv(num_tokens * hidden_size, threads), threads=threads) as bid:
                tid = T.get_thread_binding()
                index = bid * threads + tid
                if index < num_tokens * hidden_size:
                    token = index // hidden_size
                    col = index % hidden_size
                    acc = T.alloc_local((1,), "float32")
                    acc[0] = 0
                    for slot in T.serial(top_k):
                        acc[0] += (
                            T.Cast("float32", expert_output[token, slot, col])
                            * topk_weights[token, slot]
                        )
                    output[token, col] = T.Cast(dtype, acc[0] * scaling)

        return main

    return _kernel


class IndexedExpertMLPKernel(Kernel, IndexedExpertMLPFwdInterface):
    """The route statistics, the gate/up and down GEMMs and the weighted reduction, one
    program each, over intermediate buffers this kernel allocates.

    The GEMMs compute expert-selected rows directly from ``topk_ids``. Several tokens run
    the route statistics first, and each GEMM block computes one bounded group of an
    expert's routes from that metadata; a single token skips the statistics.
    """

    supported_archs = [80, 86, 89, 90]

    @classmethod
    def entry_for(cls, call: IndexedExpertCall) -> Entry:
        """One build per route extents, projection widths, dtype, scale and device."""
        identity = (
            call.num_tokens,
            call.top_k,
            call.num_experts,
            call.hidden_size,
            call.ffn_size,
            call.dtype,
            call.routed_scaling_factor,
            call.device_index,
        )
        return identity, lambda: cls(call)

    def __init__(self, call: IndexedExpertCall) -> None:
        super().__init__(device_index=call.device_index)
        self.num_tokens = call.num_tokens
        self.top_k = call.top_k
        self.num_experts = call.num_experts
        self.hidden_size = call.hidden_size
        self.ffn_size = call.ffn_size
        self.dtype = call.dtype
        self.scaling = float(call.routed_scaling_factor)
        self.grouped = call.grouped_dispatch
        self.init_config()

    def _gemm_config(self, route_input: bool, gated: bool) -> dict:
        """Tile, threads and stages of one GEMM: the gate/up GEMM reads token rows with the
        gated activation, the down GEMM one row per route."""
        tokens = self.num_tokens
        block_n = 128 if route_input and (tokens == 1 or tokens >= 16) else 64
        block_k = 128
        num_stages = 3 if 1 < tokens < 16 else 2
        if route_input and (tokens == 1 or (self.grouped and 4 <= tokens <= 8)):
            block_k = 256
            num_stages = 2
        # A stage holds the 16-row A tile and the weight tile. Where the stages do not fit a
        # block's shared memory, take fewer, then a narrower K step.
        rows = 16 + (2 if gated else 1) * block_n
        limit = self.build_target.smem_budget
        while num_stages > 1 and num_stages * rows * block_k * self.dtype.itemsize > limit:
            num_stages -= 1
        while block_k > 64 and num_stages * rows * block_k * self.dtype.itemsize > limit:
            block_k //= 2
        return {"block_n": block_n, "block_k": block_k, "threads": 128, "num_stages": num_stages}

    @property
    def default_config(self) -> dict:
        gate_up = self._gemm_config(route_input=False, gated=True)
        down = self._gemm_config(route_input=True, gated=False)
        return {
            "route_threads": 128,
            **{f"gate_up_{key}": value for key, value in gate_up.items()},
            **{f"down_{key}": value for key, value in down.items()},
            "reduce_threads": 256,
        }

    def _route_stats_program(self, config: dict):
        return _route_stats(self.num_tokens, self.top_k, self.num_experts)(config["route_threads"])

    def _gemm_program(self, config: dict, stage: str):
        """The gate/up or the down GEMM's program, as *stage* names it."""
        gate_up = stage == "gate_up"
        n, k = (self.ffn_size, self.hidden_size) if gate_up else (self.hidden_size, self.ffn_size)
        builder = _indexed_expert_gemm(
            self.num_tokens,
            self.top_k,
            self.num_experts,
            n,
            k,
            self.dtype_str,
            "silu_and_mul" if gate_up else "none",
            not gate_up,
            "grouped" if self.grouped else "direct",
        )
        prefix = f"{stage}_"
        return builder(
            **{key[len(prefix) :]: value for key, value in config.items() if key.startswith(prefix)}
        )

    def _reduce_program(self, config: dict):
        builder = _weighted_reduce(
            self.num_tokens, self.top_k, self.hidden_size, self.dtype_str, self.scaling
        )
        return builder(config["reduce_threads"])

    def forward(
        self,
        hidden_states: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.grouped:
            size = route_metadata_size(self.num_experts, self.num_tokens, self.top_k)
            metadata = torch.empty(size, dtype=torch.int32, device=topk_ids.device)
            self.program(self._route_stats_program)(topk_ids, metadata)
        else:
            # The direct program declares a one-element metadata it never reads.
            metadata = topk_ids.reshape(-1)[:1]
        hidden_rows = hidden_states.new_empty(self.num_tokens, self.top_k, self.ffn_size)
        route_output = hidden_states.new_empty(self.num_tokens, self.top_k, self.hidden_size)
        self.program(self._gemm_program, "gate_up")(
            hidden_states, w_gate_up, topk_ids, metadata, hidden_rows
        )
        self.program(self._gemm_program, "down")(
            hidden_rows, w_down, topk_ids, metadata, route_output
        )
        output = hidden_states.new_empty(self.num_tokens, self.hidden_size) if out is None else out
        self.program(self._reduce_program)(route_output, topk_weights, output)
        return output
