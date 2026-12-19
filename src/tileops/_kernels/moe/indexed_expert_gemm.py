"""Route-indexed small-M expert MLP kernels."""

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import (
    IndexedExpertCall,
    IndexedExpertDownFwdInterface,
    IndexedExpertGateUpFwdInterface,
    IndexedRouteStatsFwdInterface,
    IndexedWeightedReduceFwdInterface,
    route_metadata_size,
)

__all__ = [
    "IndexedExpertDownKernel",
    "IndexedExpertGateUpKernel",
    "IndexedRouteStatsKernel",
    "IndexedWeightedReduceKernel",
]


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
    has_residual: bool,
):
    @tilelang.jit(out_idx=[])
    def _kernel(threads: int):
        @T.macro
        def reduce_routes(expert_output, topk_weights, residual, output):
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
                    if residual is None:
                        output[token, col] = T.Cast(dtype, acc[0] * scaling)
                    else:
                        output[token, col] = T.Cast(
                            dtype, acc[0] * scaling + T.Cast("float32", residual[token, col])
                        )

        if has_residual:

            @T.prim_func
            def residual_main(
                expert_output: T.Tensor((num_tokens, top_k, hidden_size), dtype),
                topk_weights: T.Tensor((num_tokens, top_k), "float32"),
                residual: T.Tensor((num_tokens, hidden_size), dtype),
                output: T.Tensor((num_tokens, hidden_size), dtype),
            ):
                reduce_routes(expert_output, topk_weights, residual, output)

            return residual_main

        @T.prim_func
        def main(
            expert_output: T.Tensor((num_tokens, top_k, hidden_size), dtype),
            topk_weights: T.Tensor((num_tokens, top_k), "float32"),
            output: T.Tensor((num_tokens, hidden_size), dtype),
        ):
            reduce_routes(expert_output, topk_weights, None, output)

        return main

    return _kernel


class IndexedRouteStatsKernel(Kernel, IndexedRouteStatsFwdInterface):
    """Describe same-expert route groups on device."""

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def entry_for(cls, call: IndexedExpertCall) -> Entry:
        """One build per route extents and device."""
        index = call.device_index
        args = (call.num_tokens, call.top_k, call.num_experts)
        return (*args, index), lambda: cls(*args, device_index=index)

    def __init__(
        self,
        num_tokens: int,
        top_k: int,
        num_experts: int,
        *,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.num_tokens = num_tokens
        self.top_k = top_k
        self.num_experts = num_experts
        self.kernel = _route_stats(num_tokens, top_k, num_experts)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"threads": 128}

    def forward(self, expert_ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.program(self._compile)(expert_ids, out)
        return out


class IndexedExpertGEMMTemplate(Kernel):
    """Compute expert-selected rows directly from ``expert_ids``.

    ``a`` is ``[T,K]`` or ``[T,top_k,K]``; weights are ``[E,N,K]`` or
    ``[E,2N,K]`` for a gated activation; output is ``[T,top_k,N]``.
    """

    supported_archs: list[int] = [80, 86, 89, 90]

    def __init__(
        self,
        num_tokens: int,
        num_experts: int,
        top_k: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        *,
        activation: str = "none",
        route_input: bool = False,
        dispatch_mode: str = "direct",
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        if activation not in ("none", "silu_and_mul"):
            raise ValueError("activation must be 'none' or 'silu_and_mul'")
        if dispatch_mode not in ("direct", "grouped"):
            raise ValueError("dispatch_mode must be 'direct' or 'grouped'")
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.top_k = top_k
        self.n = n
        self.k = k
        self.dtype = dtype
        self.activation = activation
        self.route_input = route_input
        self.dispatch_mode = dispatch_mode
        self.kernel = _indexed_expert_gemm(
            num_tokens,
            top_k,
            num_experts,
            n,
            k,
            self.dtype_str,
            activation,
            route_input,
            dispatch_mode,
        )
        self.init_config()

    @classmethod
    def _entry(cls, call: IndexedExpertCall, n: int, k: int, **kwargs) -> Entry:
        """One build per route extents, projection widths ``n`` and ``k``, dtype and device;
        ``grouped_dispatch`` decides whether the program reads route metadata."""
        index = call.device_index
        args = (call.num_tokens, call.num_experts, call.top_k, n, k, call.dtype)
        dispatch_mode = "grouped" if call.grouped_dispatch else "direct"
        return (*args, call.grouped_dispatch, index), lambda: cls(
            *args, dispatch_mode=dispatch_mode, device_index=index, **kwargs
        )

    @property
    def default_config(self) -> dict:
        block_n = (
            128 if self.route_input and (self.num_tokens == 1 or self.num_tokens >= 16) else 64
        )
        block_k = 128
        num_stages = 3 if 1 < self.num_tokens < 16 else 2
        if self.route_input and (
            self.num_tokens == 1 or (self.dispatch_mode == "grouped" and 4 <= self.num_tokens <= 8)
        ):
            block_k = 256
            num_stages = 2
        # A stage holds the 16-row A tile and the weight tile. Where the stages do not fit a
        # block's shared memory, take fewer, then a narrower K step.
        rows = 16 + (2 if self.activation != "none" else 1) * block_n
        limit = self.build_target.smem_budget
        while num_stages > 1 and num_stages * rows * block_k * self.dtype.itemsize > limit:
            num_stages -= 1
        while block_k > 64 and num_stages * rows * block_k * self.dtype.itemsize > limit:
            block_k //= 2
        return {
            "block_n": block_n,
            "block_k": block_k,
            "threads": 128,
            "num_stages": num_stages,
        }

    def forward(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if route_metadata is None:
            route_metadata = expert_ids.reshape(-1)[:1]
        if out is None:
            out = a.new_empty((self.num_tokens, self.top_k, self.n))
        self.program(self._compile)(a, weights, expert_ids, route_metadata, out)
        return out


class IndexedWeightedReduceKernel(Kernel, IndexedWeightedReduceFwdInterface):
    """Apply routing weights, reduce route-major expert output to tokens and add the residual."""

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def entry_for(cls, call: IndexedExpertCall) -> Entry:
        """One build per token count, route width, hidden width, scale, residual presence, dtype
        and device."""
        index = call.device_index
        args = (
            call.num_tokens,
            call.top_k,
            call.hidden_size,
            call.dtype,
            call.routed_scaling_factor,
            call.has_residual,
        )
        return (*args, index), lambda: cls(*args, device_index=index)

    def __init__(
        self,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        dtype: torch.dtype,
        scaling: float,
        has_residual: bool,
        *,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.num_tokens = num_tokens
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.dtype = dtype
        self.kernel = _weighted_reduce(
            num_tokens, top_k, hidden_size, self.dtype_str, float(scaling), has_residual
        )
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"threads": 256}

    def forward(
        self,
        expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs = (
            (expert_output, topk_weights)
            if residual is None
            else (expert_output, topk_weights, residual)
        )
        self.program(self._compile)(*inputs, output)
        return output


class IndexedExpertGateUpKernel(IndexedExpertGEMMTemplate, IndexedExpertGateUpFwdInterface):
    """The gate/up projection on the indexed template, with SiLU fused into the epilogue."""

    @classmethod
    def entry_for(cls, call: IndexedExpertCall) -> Entry:
        return cls._entry(call, call.ffn_size, call.hidden_size, activation="silu_and_mul")


class IndexedExpertDownKernel(IndexedExpertGEMMTemplate, IndexedExpertDownFwdInterface):
    """The down projection on the indexed template, reading one row per route."""

    @classmethod
    def entry_for(cls, call: IndexedExpertCall) -> Entry:
        return cls._entry(call, call.hidden_size, call.ffn_size, route_input=True)
