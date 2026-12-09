"""Block-scaled FP8 grouped GEMM for decode-sized calls on SM90: few rows of ``a`` in all.

One CTA computes one weight tile of one expert against a group of up to eight of the expert's
rows, so a decode step's experts stream over every SM in one wave instead of running each row
in a 64-row tile. The weight tile is the WGMMA's M operand and the rows its N operand; each
128-wide K step is contracted from the raw e4m3 values and promoted as the general kernel's
step is.
"""

import dataclasses
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import QUANT_SCALE_BLOCK, WARPGROUP_THREADS
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import MGroupedGEMMFP8Call, MGroupedGEMMFP8FwdInterface
from tileops._kernels.moe.grouped_tasks import GroupedGEMMConfigMixin
from tileops._kernels.moe.moe_grouped_gemm_fp8 import fp8_tuning_operands

__all__ = ["MoEGroupedGEMMFP8DecodeKernel"]


def _decode_smem_bytes(block_n: int, num_stages: int, row_tile: int) -> int:
    """Bytes of a config: the ring of weight, row and scale stages and the run lookup."""
    return num_stages * ((block_n + row_tile) * QUANT_SCALE_BLOCK + (row_tile + 1) * 4) + 3 * 4


@target_cache(maxsize=32)
def _moe_grouped_gemm_fp8_decode_kernel(num_groups: int, n: int, k: int) -> Callable:
    """Build the decode FP8 grouped GEMM over tight contiguous rows and ``physical_psum``
    metadata.

    The grid is one CTA per ``block_n``-row weight tile and row of ``a``. The CTA of row ``r``
    looks up the expert run that holds ``r``. It runs when ``r`` starts a group of up to
    ``row_tile`` rows of that run, and otherwise exits after the lookup, as does the CTA of a
    row no expert owns. A group's rows past its run are contracted, from the next expert's rows
    or as zeros past ``m``, and are not stored.
    """
    kernel = MoEGroupedGEMMFP8DecodeKernel
    block_k = QUANT_SCALE_BLOCK
    scale_k = k // block_k
    row_tile, threads = kernel._ROW_TILE, kernel._THREADS

    # Without warp specialization every thread issues its share of each stage's asynchronous
    # copies and then contracts. With it, a producer warp-group streams the ring by TMA, and its
    # hand-off to the math warp-group adds a latency to every K step that a decode call's few
    # steps a CTA cannot hide.
    @tilelang.jit(
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=CUDA_BF16_COMPILE_FLAGS,
    )
    def _moe_grouped_gemm_fp8_decode_func(block_n: int, num_stages: int) -> Callable:
        m = T.dynamic("m")

        @T.prim_func
        def _moe_grouped_gemm_fp8_decode_main(
            A: T.Tensor((m, k), "float8_e4m3fn"),  # type: ignore
            A_scale: T.Tensor((m, scale_k), "float32"),  # type: ignore
            B: T.Tensor((num_groups, n, k), "float8_e4m3fn"),  # type: ignore
            B_scale: T.Tensor((num_groups, n // block_k, scale_k), "float32"),  # type: ignore
            layout: T.Tensor((num_groups,), "int32"),  # type: ignore
            C: T.Tensor((m, n), "bfloat16"),  # type: ignore
        ) -> None:
            with T.Kernel(n // block_n, m, threads=threads) as (tile, row):
                run = T.alloc_shared((3,), "int32")
                a_shared = T.alloc_shared((row_tile, block_k), "float8_e4m3fn")
                b_shared = T.alloc_shared((block_n, block_k), "float8_e4m3fn")
                a_scale = T.alloc_shared((row_tile, 1), "float32")
                b_scale = T.alloc_shared((1, 1), "float32")
                step = T.alloc_fragment((block_n, row_tile), "float32")
                final = T.alloc_fragment((block_n, row_tile), "float32")
                tx = T.get_thread_binding()
                # The run of ``row``: (expert, first row, end row); expert -1 for a row past
                # every run. Each thread checks every ``threads``-th expert's run.
                if tx == 0:
                    run[0] = -1
                T.sync_threads()
                for i in T.unroll(T.ceildiv(num_groups, threads)):
                    g = tx + i * threads
                    if g < num_groups:
                        lo = T.if_then_else(g > 0, layout[T.max(g - 1, 0)], 0)
                        hi = layout[g]
                        if T.And(lo <= row, row < hi):
                            run[0] = g
                            run[1] = lo
                            run[2] = hi
                T.sync_threads()
                g = run[0]
                if T.And(g >= 0, (row - run[1]) % row_tile == 0):
                    rows = T.min(T.min(run[2], m) - row, row_tile)
                    n0 = tile * block_n
                    T.clear(final)
                    # A step's scales ride the ring with its operands, so no load of them waits
                    # for the run lookup apart from the stage loads.
                    for kk in T.Pipelined(scale_k, num_stages=num_stages):
                        T.copy(A[row : row + row_tile, kk * block_k : (kk + 1) * block_k], a_shared)
                        T.copy(B[g, n0 : n0 + block_n, kk * block_k : (kk + 1) * block_k], b_shared)
                        T.copy(A_scale[row : row + row_tile, kk : kk + 1], a_scale)
                        T.copy(B_scale[g, n0 // block_k : n0 // block_k + 1, kk : kk + 1], b_scale)
                        T.gemm(b_shared, a_shared, step, transpose_B=True, clear_accum=True)
                        # final += step * (a scale * b scale), the scales multiplied first, as
                        # the general kernel's promotion does.
                        for i, j in T.Parallel(block_n, row_tile):
                            final[i, j] += (a_scale[j, 0] * b_scale[0, 0]) * step[i, j]
                    for i, j in T.Parallel(block_n, row_tile):
                        if j < rows:
                            C[row + j, n0 + i] = final[i, j]

        return _moe_grouped_gemm_fp8_decode_main

    return _moe_grouped_gemm_fp8_decode_func


class MoEGroupedGEMMFP8DecodeKernel(Kernel, MGroupedGEMMFP8FwdInterface):
    """FP8 grouped GEMM over few rows in all: up to ``_MAX_ROWS`` tight contiguous rows of
    ``physical_psum`` metadata.

    Each CTA takes one ``block_n``-row weight tile of one expert against a group of up to
    ``_ROW_TILE`` of its rows, contracting each 128-wide K step on one fp8 WGMMA chain with the
    weights as the M operand and promoting it under the step's two scales, multiplied first, as
    the general kernel does. A run longer than ``_ROW_TILE`` rows takes one group a
    ``_ROW_TILE`` rows and reads its weights once a group.

    ``_ROW_TILE`` is the fp8 WGMMA's least N. ``_MAX_ROWS`` bounds the rows a call may bring:
    up to it, the general kernel's 64-row tiles hold mostly rows no expert of theirs owns and
    run few tasks in more waves than SMs, which costs more than this kernel's reading an
    expert's weight tiles once a group even when every row falls on one expert.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"grouped_gemm_fp8"})
    _ROW_TILE = 8
    _MAX_ROWS = 64
    _THREADS = WARPGROUP_THREADS
    _BLOCK_N = (64, 128)
    _NUM_STAGES = (2, 3, 4, 6)
    _SMEM_HEADROOM = 1024

    @classmethod
    def refusal(cls, call: MGroupedGEMMFP8Call) -> str | None:
        """At most ``_MAX_ROWS`` rows in all, in tight ``physical_psum`` runs of e4m3 operands,
        ``K`` and ``N`` multiples of 128, the scale grids it reads, and the shallowest ring
        fitting in shared memory."""
        if call.kind != "contiguous" or call.packing != "tight":
            return f"reads tight contiguous rows, got {call.kind} {call.packing}"
        if call.metadata_kind != "physical_psum":
            return f"finds runs from physical_psum ends, got {call.metadata_kind}"
        if call.ab_dtype is not torch.float8_e4m3fn:
            return f"serves float8_e4m3fn operands, got {call.ab_dtype}"
        if call.m > cls._MAX_ROWS:
            return f"serves at most {cls._MAX_ROWS} rows, got m = {call.m}"
        if call.k <= 0 or call.k % QUANT_SCALE_BLOCK or call.n % QUANT_SCALE_BLOCK:
            return f"needs K and N multiples of {QUANT_SCALE_BLOCK}, got K = {call.k}, N = {call.n}"
        scale_k = call.k // QUANT_SCALE_BLOCK
        a_scale = (call.m, scale_k)
        b_scale = (call.num_groups, call.n // QUANT_SCALE_BLOCK, scale_k)
        if tuple(call.a_scale_shape) != a_scale or tuple(call.b_scale_shape) != b_scale:
            return (
                f"reads a_scale {a_scale} and b_scale {b_scale}, got "
                f"{tuple(call.a_scale_shape)} and {tuple(call.b_scale_shape)}"
            )
        least = _decode_smem_bytes(min(cls._BLOCK_N), min(cls._NUM_STAGES), cls._ROW_TILE)
        room = call.smem_budget - cls._SMEM_HEADROOM
        if least > room:
            return f"takes {least} bytes of shared memory on its ring, past {room}"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: MGroupedGEMMFP8Call) -> Entry:
        """One entry for the calls of every row count, built from the first: the program takes
        the rows as a dynamic extent, and the first call's count sizes the tuning rows."""
        return dataclasses.replace(call, m=0), lambda: cls(call)

    def __init__(self, call: MGroupedGEMMFP8Call) -> None:
        super().__init__(device_index=call.device_index)
        self.call = call
        self.scale_k = call.k // QUANT_SCALE_BLOCK
        self.smem_limit = call.smem_budget - self._SMEM_HEADROOM
        self.kernel = _moe_grouped_gemm_fp8_decode_kernel(call.num_groups, call.n, call.k)
        self.init_config()

    # Tuning supplies the call's rows spread evenly over its experts, and a call runs, as the
    # general kernel's do.
    autotune_supply_prog = GroupedGEMMConfigMixin.autotune_supply_prog
    forward = GroupedGEMMConfigMixin.forward

    def _tuning_operands(self, rows: tuple, device) -> list:
        return fp8_tuning_operands(self.call, self.scale_k, rows, device)

    @property
    def autotune_configs(self) -> list[dict]:
        return [
            {"block_n": block_n, "num_stages": stages}
            for block_n in self._BLOCK_N
            for stages in self._NUM_STAGES
            if _decode_smem_bytes(block_n, stages, self._ROW_TILE) <= self.smem_limit
        ]

    @property
    def default_config(self) -> dict:
        # A 64-row weight tile's ring leaves room for twice the CTAs a SM of a 128-row one's,
        # whose rings keep more of a decode call's weight loads in flight; a deeper ring than
        # four stages adds none, the CTAs a SM falling as it grows.
        return {"block_n": 64, "num_stages": 4}
