"""Repack a signed INT4 weight into the order the W4A8 GEMM kernels read."""

from collections.abc import Callable
from dataclasses import dataclass

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import WARP_MMA_ROWS, WGMMA_ROWS
from tileops._kernels.gemm.call_spec import W4A8RepackCall, W4A8RepackFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel

__all__ = [
    "GROUP_SIZE",
    "W4A8_LAYOUT",
    "W4A8RepackKernel",
    "store_scale_table",
    "stored_scale_tables",
]


@dataclass(frozen=True)
class W4A8Layout:
    """Extents fixed by the prepacked-weight ABI the repack and both W4A8 GEMMs share.

    A unit is 512 bytes, ``unit_rows`` rows by ``unit_k`` K: one warp's slice of the
    ``m64nNk32`` FP8 WGMMA A operand for two K/32 steps, each lane's 16 bytes the fragment
    of rows ``r`` and ``r + 8``. A tile is the ``tile_rows`` by ``tile_k`` block of units,
    one WGMMA M extent, stored contiguously; the last row block holds
    ``(N % tile_rows) / unit_rows`` units per K half when ``tile_rows`` does not divide N.
    """

    unit_rows: int = WARP_MMA_ROWS
    unit_k: int = 64
    tile_rows: int = WGMMA_ROWS
    tile_k: int = 128
    # A row's scale table for one tile_k step: the e4m3 value of each of the 16 SM2 codes.
    table_bytes: int = 16
    # Table rows are padded to the prefill's n-tile, two row blocks, so its TMA boxes stay
    # in bounds.
    table_rows: int = 2 * WGMMA_ROWS

    def table_row_count(self, n: int) -> int:
        """Rows of the scale tables of an N-row weight."""
        return -(-n // self.table_rows) * self.table_rows

    @property
    def tile_bytes(self) -> int:
        """Bytes of one full tile, two INT4 per byte."""
        return self.tile_rows * self.tile_k // 2

    @property
    def unit_bytes(self) -> int:
        """Bytes of one unit."""
        return self.unit_rows * self.unit_k // 2


W4A8_LAYOUT = W4A8Layout()
# The only weight group along K the W4A8 GEMMs serve.
GROUP_SIZE = 128


@target_cache(maxsize=32)
def _w4a8_repack_kernel(n: int, k: int) -> Callable:
    unit_rows, unit_k = W4A8_LAYOUT.unit_rows, W4A8_LAYOUT.unit_k
    tile_rows, tile_k = W4A8_LAYOUT.tile_rows, W4A8_LAYOUT.tile_k
    # A unit's 512 bytes are 128 32-bit words, one per thread.
    words_per_unit = unit_rows * unit_k // 8
    units_per_tile_half = tile_rows // unit_rows
    full_blocks = n // tile_rows
    ragged_units = (n % tile_rows) // unit_rows
    words_per_block = (k // tile_k) * 2 * units_per_tile_half * words_per_unit

    @tilelang.jit(out_idx=[-1])
    def build() -> Callable:
        def encode_byte(byte):
            # Two's complement q in [-8, 7] to the code the GEMMs decode: q - 1 for q in [1, 7],
            # 7 for q = 0, 8 | (-q - 1) for q < 0.
            wide = T.cast(byte, "uint32")
            low, high = wide & T.uint32(0xF), wide >> 4
            return T.if_then_else(low >= 8, low ^ 7, (low + 7) & 7) | (
                T.if_then_else(high >= 8, high ^ 7, (high + 7) & 7) << 4
            )

        @T.prim_func
        def main(
            packed_weight: T.Tensor((n, k // 2), "uint8"),
            prepacked: T.Tensor((n * k // 8,), "uint32"),
        ) -> None:
            with T.Kernel(n // unit_rows, k // unit_k, threads=words_per_unit) as (
                unit,
                half,
            ):
                block = unit // units_per_tile_half
                units = T.if_then_else(block < full_blocks, units_per_tile_half, ragged_units)
                for word in T.Parallel(words_per_unit):
                    # word = 4 * (4r + t) + 2p + hr holds row r + 8hr of the unit, K 4t..4t+3
                    # and 4t+16..4t+19 of its K/32 step p.
                    lane = word // 4
                    row = unit_rows * unit + 8 * (word % 2) + lane // 4
                    col = (unit_k // 2) * half + 16 * ((word // 2) % 2) + 2 * (lane % 4)
                    prepacked[
                        block * words_per_block
                        + (half // 2) * units * 2 * words_per_unit
                        + (half % 2) * units * words_per_unit
                        + (unit % units_per_tile_half) * words_per_unit
                        + word
                    ] = (
                        encode_byte(packed_weight[row, col])
                        | (encode_byte(packed_weight[row, col + 1]) << 8)
                        | (encode_byte(packed_weight[row, col + 8]) << 16)
                        | (encode_byte(packed_weight[row, col + 9]) << 24)
                    )

        return main

    return build


@T.macro
def store_scale_table(dst, scale_byte):
    """Write the 16-byte decode table of e4m3 scale byte ``scale_byte`` to the four uint32 of
    ``dst``: byte c is the e4m3 value of SM2 code c times the scale s, rounded to nearest even
    and saturated to 448: (m1..m4) (m5, m6, m7, 0) (-m1..-m4) (-m5..-m8), m_j = e4m3(j * s).
    Every product j * s is exact in fp16, so the e4m3 conversion is the only rounding."""
    scale = T.alloc_local((2,), "float16")
    magnitudes = T.alloc_local((8,), "float8_e4m3")
    table = T.alloc_local((4,), "uint32")
    scale[0] = T.cast(T.reinterpret(T.Cast("uint8", scale_byte), "float8_e4m3"), "float16")
    scale[1] = scale[0]
    # fp16 (2j + 1, 2j + 2) for j = 0..3.
    for j, pair in enumerate((0x40003C00, 0x44004200, 0x46004500, 0x48004700)):
        magnitudes[T.Ramp(2 * j, 1, 2)] = T.cast(
            scale[T.Ramp(0, 1, 2)] * T.reinterpret(T.uint32(pair), "float16x2"), "float8_e4m3x2"
        )
    lo = T.reinterpret(magnitudes[T.Ramp(0, 1, 4)], "uint32")
    hi = T.reinterpret(magnitudes[T.Ramp(4, 1, 4)], "uint32")
    table[0] = lo
    table[1] = hi & T.uint32(0x00FFFFFF)
    table[2] = lo ^ T.uint32(0x80808080)
    table[3] = hi ^ T.uint32(0x80808080)
    for v in T.vectorized(4):
        dst[v] = table[v]


def stored_scale_tables(weight: torch.Tensor) -> torch.Tensor | None:
    """The ``[K/128, table_row_count(N), 16]`` decode tables stored after the bytes of a
    ``[N, K/2]`` prepacked weight, or None when its storage holds no tables.

    The repack stores them in the weight's own storage, so a view of the whole weight keeps
    them and a copy drops them.
    """
    if weight.dtype != torch.uint8 or weight.dim() != 2 or not weight.is_contiguous():
        return None
    n, k = weight.shape[0], 2 * weight.shape[1]
    if k % W4A8_LAYOUT.tile_k or weight.storage_offset():
        return None
    k_groups, n_rows = k // W4A8_LAYOUT.tile_k, W4A8_LAYOUT.table_row_count(n)
    row_bytes = W4A8_LAYOUT.table_bytes
    if weight.untyped_storage().nbytes() != weight.numel() + k_groups * n_rows * row_bytes:
        return None
    return weight.as_strided(
        (k_groups, n_rows, row_bytes), (n_rows * row_bytes, row_bytes, 1), weight.numel()
    )


@target_cache(maxsize=32)
def _w4a8_table_kernel(n: int, k_groups: int, n_rows: int) -> Callable:
    """Writes tables[group, row] = the 16-byte decode table of scale
    gscale[min(row, n - 1), group]."""
    # A CTA writes `groups` K groups of 128 rows; a warp stores 32 consecutive rows' tables
    # (512 contiguous bytes) per group.
    rows, groups = W4A8_LAYOUT.table_rows, 16
    threads = 256
    per_thread = groups * rows // threads

    @tilelang.jit(out_idx=[], compile_flags=list(CUDA_BF16_COMPILE_FLAGS))
    def _table_func():
        @T.prim_func
        def _w4a8_tables(
            gscale: T.Tensor((n, k_groups), "uint8"),
            tables: T.Tensor((k_groups, n_rows, W4A8_LAYOUT.table_bytes), "uint8"),
        ) -> None:
            with T.Kernel(n_rows // rows, T.ceildiv(k_groups, groups), threads=threads) as (
                row_block,
                group_block,
            ):
                thread = T.get_thread_binding()
                row = row_block * rows + thread % rows
                for j in T.unroll(per_thread):
                    group = group_block * groups + thread // rows * per_thread + j
                    if group < k_groups:
                        store_scale_table(
                            T.make_tensor_from_addr(
                                T.access_ptr(tables[group, row, 0], "w"), (4,), "uint32"
                            ),
                            gscale[T.min(row, n - 1), group],
                        )

        return _w4a8_tables

    return _table_func()


class W4A8RepackKernel(Kernel, W4A8RepackFwdInterface):
    """Move each weight into its tensor-core fragment slot and re-encode its nibble, and write
    each group scale's decode table when the scales are given; ``n`` is a multiple of 16 and
    ``k`` of 128."""

    # `packed_weight` is a uint8 payload, not an extent.
    autotune_accepts_random_int_inputs: bool = True

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: W4A8RepackCall) -> str | None:
        n, k = call.n, call.k
        if n <= 0 or k <= 0:
            return f"repack needs positive N and K, got N={n}, K={k}"
        if n % W4A8_LAYOUT.unit_rows or k % W4A8_LAYOUT.tile_k:
            return (
                f"repack needs N={n} to be a multiple of {W4A8_LAYOUT.unit_rows} and K={k} of"
                f" {W4A8_LAYOUT.tile_k}, the extents of one packed unit"
            )
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: W4A8RepackCall) -> Entry:
        """The program depends on ``(n, k)`` only; the architecture is validated, not read."""
        return (call.n, call.k), lambda: cls(call)

    def __init__(self, call: W4A8RepackCall) -> None:
        super().__init__(device_index=call.device_index)
        self.n = call.n
        self.k = call.k
        self.kernel = _w4a8_repack_kernel(call.n, call.k)
        self.init_config()

    def forward(
        self, packed_weight: torch.Tensor, weight_group_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        words = self.program(self._compile)(packed_weight).view(torch.uint8)
        if weight_group_scale is None:
            return words.reshape(packed_weight.shape)
        n, k_groups = self.n, self.k // W4A8_LAYOUT.tile_k
        n_rows = W4A8_LAYOUT.table_row_count(n)
        storage = torch.empty(
            words.numel() + k_groups * n_rows * W4A8_LAYOUT.table_bytes,
            dtype=torch.uint8,
            device=packed_weight.device,
        )
        weight = storage[: words.numel()].view(packed_weight.shape)
        weight.view(-1).copy_(words.view(-1))
        self.program(self._compile_tables)(
            weight_group_scale.view(torch.uint8), stored_scale_tables(weight)
        )
        return weight

    def _compile_tables(self, config: dict) -> Callable:
        """The program writing the scale tables, which reads no config."""
        return _w4a8_table_kernel(
            self.n, self.k // W4A8_LAYOUT.tile_k, W4A8_LAYOUT.table_row_count(self.n)
        )
