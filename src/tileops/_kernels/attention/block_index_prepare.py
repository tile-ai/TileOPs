"""Index-query normalization and rotation with an in-place raw-key ring update."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import (
    BlockIndexPrepareCall,
    BlockIndexPrepareFwdInterface,
)
from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import Entry, Kernel


@target_cache(maxsize=32)
def _prepare_kernel(heads, rotary_dim, eps, table_dtype):
    half = rotary_dim // 2

    @tilelang.jit(out_idx=[-4, -3, -2, -1])
    def build(threads):
        batch = T.dynamic("batch", "int64")
        capacity = T.dynamic("capacity", "int64")
        table_rows = T.dynamic("table_rows", "int64")

        @T.prim_func
        def main(
            q: T.Tensor((batch, heads, 128), "bfloat16"),
            raw: T.Tensor((batch, 128), "bfloat16"),
            q_weight: T.Tensor((128,), "bfloat16"),
            k_weight: T.Tensor((128,), "bfloat16"),
            positions: T.Tensor((batch,), "int64"),
            table: T.Tensor((table_rows, rotary_dim), table_dtype),
            ring: T.Tensor((batch, 4, 128), "bfloat16"),
            blocks: T.Tensor((batch, capacity, 128), "bfloat16"),
            query: T.Tensor((batch, heads, 128), "bfloat16"),
            starts: T.Tensor((batch, 1), "int32"),
            ends: T.Tensor((batch, 1), "int32"),
            tail: T.Tensor((batch, 1), "int32"),
        ):
            with T.Kernel(2 * batch, threads=threads) as tile:
                request = T.cast(tile, "int64") // 2
                block = tile % 2
                tx = T.get_thread_binding()
                pos = positions[request]
                slot = pos % 4
                # Match the library RMSNorm's power-of-two fragment and default tile.
                values = T.alloc_fragment((16, 128), "bfloat16")
                squared = T.alloc_fragment((16, 128), "float32")
                sums = T.alloc_fragment((16,), "float32")
                inv = T.alloc_fragment((16,), "float32")
                normalized = T.alloc_shared((16, 128), "bfloat16")
                rotated_output = T.alloc_fragment((heads, 128), "bfloat16")
                if block == 1:
                    for j in T.Parallel(128):
                        ring[request, slot, j] = raw[request, j]
                    if tx == 0:
                        starts[request, 0] = 0
                        ends[request, 0] = T.cast((pos + 1) // 4, "int32")
                        tail[request, 0] = T.cast(
                            T.if_then_else(slot != 3, (pos + 1) // 4, -1), "int32"
                        )
                if (block == 0) | (slot == 3):
                    for i, j in T.Parallel(16, 128):
                        values[i, j] = 0
                        if j < 128:
                            if block == 0:
                                if i < heads:
                                    values[i, j] = q[request, i, j]
                            else:
                                if i == 0:
                                    # Current raw key comes directly from raw, not from
                                    # a concurrent global write. Other slots are previous steps.
                                    a = T.cast(ring[request, 0, j], "float32")
                                    b = T.cast(ring[request, 1, j], "float32")
                                    c = T.cast(ring[request, 2, j], "float32")
                                    d = T.cast(raw[request, j], "float32")
                                    values[i, j] = T.cast(((a + c) + (b + d)) * 0.25, "bfloat16")
                    for i, j in T.Parallel(16, 128):
                        v = T.cast(values[i, j], "float32")
                        squared[i, j] = v * v
                    T.reduce_sum(squared, sums, dim=1)
                    for i in T.Parallel(16):
                        inv[i] = T.rsqrt(sums[i] / 128.0 + eps)
                    for i, j in T.Parallel(16, 128):
                        w = T.if_then_else(block == 0, q_weight[j], k_weight[j])
                        normalized[i, j] = T.cast(
                            (T.cast(values[i, j], "float32") * inv[i])
                            * (T.cast(w, "float32") + 1.0),
                            "bfloat16",
                        )
                    T.sync_threads()
                    for i, j in T.Parallel(heads, 128):
                        if (block == 0) | (i == 0):
                            value = T.cast(normalized[i, j], "float32")
                            rotated_output[i, j] = normalized[i, j]
                            if j < rotary_dim:
                                row = T.if_then_else(block == 0, pos, pos - 3)
                                cosine = T.cast(table[row, j % half], "bfloat16")
                                sine = T.cast(table[row, half + j % half], "bfloat16")
                                other = T.cast(normalized[i, (j + half) % rotary_dim], "float32")
                                rotated = T.if_then_else(j < half, -other, other)
                                # HF rounds each product before the BF16 addition.
                                left = T.cast(value * T.cast(cosine, "float32"), "bfloat16")
                                right = T.cast(rotated * T.cast(sine, "float32"), "bfloat16")
                                rotated_output[i, j] = T.cast(
                                    T.cast(left, "float32") + T.cast(right, "float32"),
                                    "bfloat16",
                                )
                            if block == 0:
                                query[request, i, j] = rotated_output[i, j]
                            else:
                                blocks[request, pos // 4, j] = rotated_output[i, j]

        return main

    return build


class BlockIndexPrepareKernel(Kernel, BlockIndexPrepareFwdInterface):
    """Two CTAs per request: queries, and the four-slot ring with its closing block."""

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def refusal(cls, call: BlockIndexPrepareCall) -> str | None:
        if call.dim != 128 or call.ratio != 4 or call.heads > 16:
            return "requires dimension 128, compression ratio 4 and at most 16 query heads"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: BlockIndexPrepareCall) -> Entry:
        args = (call.heads, call.rotary_dim, call.eps, call.table_dtype, call.device_index)
        return args, lambda: cls(*args)

    def __init__(self, heads, rotary_dim, eps, table_dtype, device_index):
        super().__init__(device_index=device_index)
        self.heads, self.rotary_dim = heads, rotary_dim
        self.table_dtype = table_dtype
        self.kernel = _prepare_kernel(heads, rotary_dim, eps, self.dtype_to_str(table_dtype))
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"threads": 128}

    @property
    def autotune_configs(self) -> list[dict]:
        return [self.default_config]

    @property
    def autotune_supply_prog(self):
        def supply(params):
            device = torch.device("cuda", self.device_index)

            def random(shape):
                return torch.randn(shape, dtype=torch.bfloat16, device=device)

            return [
                random((1, self.heads, 128)),
                random((1, 128)),
                random((128,)),
                random((128,)),
                torch.full((1,), 511, dtype=torch.int64, device=device),
                torch.randn((512, self.rotary_dim), dtype=self.table_dtype, device=device),
                random((1, 4, 128)),
                random((1, 128, 128)),
            ]

        return supply

    def forward(self, q, raw_key, q_weight, k_weight, positions, cos_sin, raw_ring, block_keys):
        return self.program(lambda cfg: self.kernel(**cfg))(
            q, raw_key, q_weight, k_weight, positions, cos_sin, raw_ring, block_keys
        )
