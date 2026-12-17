"""One request's indexed, sigmoid-gated attention over a contiguous KV cache."""

import math
from abc import abstractmethod
from dataclasses import dataclass

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.nsa.varlen import nsa_fwd_varlen_gather_kernel
from tileops._kernels.build_target import target_cache
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Kernel, KernelInterface

__all__ = [
    "IndexedAttentionDecodeCall",
    "IndexedAttentionDecodeFwdInterface",
    "IndexedAttentionDecodeKernel",
]


@dataclass(frozen=True)
class IndexedAttentionDecodeCall(CallSpec):
    """The program specializes on head layout and selection width, not cache capacity."""

    batch: int = 0
    heads: int = 0
    kv_heads: int = 0
    dim: int = 0
    slots: int = 0
    capacity: int = 0


class IndexedAttentionDecodeFwdInterface(KernelInterface):
    """Append one KV row, attend to selected four-token blocks and gate the result."""

    request = IndexedAttentionDecodeCall

    @abstractmethod
    def forward(self, q, k, v, gate, blocks, position, k_cache, v_cache):
        """Update both caches at position and return BF16 [B,H,D]."""


@target_cache(maxsize=16)
def _prepare(slots):
    """Two CTAs cover the 512 KV channels and the selected blocks in the same pass."""

    @tilelang.jit
    def build():
        capacity = T.dynamic("capacity", "int64")

        @T.prim_func
        def main(
            k: T.Tensor((1, 512), "bfloat16"),
            v: T.Tensor((1, 512), "bfloat16"),
            blocks: T.Tensor((1, slots), "int32"),
            position: T.Tensor((1,), "int64"),
            keys: T.Tensor((capacity, 512), "bfloat16"),
            values: T.Tensor((capacity, 512), "bfloat16"),
            selected: T.Tensor((1, 2, slots), "int32"),
            counts: T.Tensor((1, 2), "int32"),
            offsets: T.Tensor((2,), "int32"),
            tokens: T.Tensor((1, 2), "int32"),
            offsets_k: T.Tensor((2,), "int32"),
        ):
            with T.Kernel(2, threads=128) as block:
                lane = block * 128 + T.get_thread_binding()
                pos = position[0]
                valid = (pos >= 0) & (pos < capacity)
                if valid:
                    for j in T.vectorized(2):
                        col = lane * 2 + j
                        keys[pos, col] = k[0, col]
                        values[pos, col] = v[0, col]
                # NSA uses a block beyond the visible range for padding. Keep the
                # caller's original selection, including the optional tail, intact.
                padding = T.cast(T.ceildiv(capacity, 4), "int32")
                for j in T.unroll(T.ceildiv(slots, 256)):
                    slot = lane + j * 256
                    if slot < slots:
                        idx = blocks[0, slot]
                        label = T.if_then_else(idx < 0, padding, idx)
                        selected[0, 0, slot] = label
                        selected[0, 1, slot] = label
                if lane < 2:
                    counts[0, lane] = slots
                    offsets[lane] = lane
                    tokens[0, lane] = 0
                    offsets_k[lane] = T.if_then_else(valid, T.cast(pos + 1, "int32") * lane, 0)

        return main

    return build


class IndexedAttentionDecodeKernel(Kernel, IndexedAttentionDecodeFwdInterface):
    """One gather CTA per KV head and 64 keys, one merge CTA per query head."""

    supported_archs = [90]

    @classmethod
    def refusal(cls, call):
        if call.batch != 1:
            return "requires single-token decode"
        if (call.heads, call.kv_heads, call.dim) != (24, 2, 256):
            return "requires 24 query heads, 2 KV heads and head dimension 256"
        if not 17 <= call.slots <= 513:
            return "requires between 17 and 513 selected block slots"
        if call.capacity * call.kv_heads * call.dim >= 2**31:
            return "requires 32-bit KV element offsets"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device_index)
        self.slots = call.slots
        self.splits = (call.slots + 15) // 16
        self.kernel = _prepare(self.slots)
        self.init_config()

    def _compile(self, cfg):
        return self.kernel()

    def _compile_attention(self, cfg):
        return nsa_fwd_varlen_gather_kernel(
            heads=24,
            heads_kv=2,
            dim=256,
            is_causal=True,
            separate_keys=True,
            block_size=4,
            selected_blocks=self.slots,
            splits=self.splits,
            dtype="bfloat16",
            gated=True,
        )(block_n=64, num_stages=1, threads=64)

    def forward(self, q, k, v, gate, blocks, position, k_cache, v_cache):
        prepare = self.program(self._compile)
        attend = self.program(self._compile_attention)
        selected = blocks.new_empty(1, 2, self.slots)
        counts = blocks.new_empty(1, 2)
        offsets = blocks.new_empty(2)
        tokens = blocks.new_empty(1, 2)
        offsets_k = blocks.new_empty(2)
        peak = q.new_empty((self.splits, 1, 24), dtype=torch.float32)
        total = torch.empty_like(peak)
        parts = q.new_empty((self.splits, 1, 24, 256), dtype=torch.float32)
        prepare(
            k.view(1, 512),
            v.view(1, 512),
            blocks,
            position,
            k_cache.view(-1, 512),
            v_cache.view(-1, 512),
            selected,
            counts,
            offsets,
            tokens,
            offsets_k,
        )
        return attend(
            q,
            k_cache[0],
            v_cache[0],
            selected,
            counts,
            offsets,
            tokens,
            offsets_k,
            math.sqrt(2 * LOG2E / 16),
            peak,
            total,
            parts,
            gate,
        )
