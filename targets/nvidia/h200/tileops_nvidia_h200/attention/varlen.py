"""Shared construction contract and tile helpers for packed variable-length attention kernels."""

from collections.abc import Callable
from typing import Any

import tilelang.language as T
import torch

from tileops._kernels.constants import SHARED_BUFFER_ALIGN_BYTES, WARPGROUP_THREADS, WGMMA_ROWS
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops.contracts.attention import AttentionCall, GQAVarlenFwdInterface
from tileops_nvidia_h200.attention._common import check_head_groups
from tileops_nvidia_h200.attention.varlen_rope import VarlenKeyRoPE
from tileops_nvidia_h200.tiling import align_up

__all__ = [
    "VarlenKernel",
    "aligned_bytes",
    "stages_score_tile",
    "varlen_key_tiles",
    "varlen_visible",
]


def stages_score_tile(block_m: int, threads: int) -> bool:
    """Whether the score tile goes through shared memory: TileLang finds no register
    layout for it when a warpgroup holds fewer than ``WGMMA_ROWS`` rows."""
    warpgroups = threads // WARPGROUP_THREADS
    return block_m // warpgroups < WGMMA_ROWS


def varlen_key_tiles(q_row, rows, kv_len, offset, block_n, is_causal, window_left, window_right):
    """The first key tile a query tile of *rows* rows from position *q_row* scans, and how many.

    A request's queries are aligned to the end of its keys by *offset*; key tiles wholly left
    of the window are skipped, not masked.
    """
    if is_causal:
        stop = T.max(0, T.ceildiv(T.min(kv_len, offset + q_row + rows), block_n))
    elif window_right >= 0:
        stop = T.max(0, T.ceildiv(T.min(kv_len, offset + q_row + rows + window_right), block_n))
    else:
        stop = T.ceildiv(kv_len, block_n)
    if window_left < 0:
        return 0, stop
    first = T.max(0, offset + q_row - window_left) // block_n
    return first, T.max(0, stop - first)


def varlen_visible(q_pos, kv_pos, q_len, kv_len, offset, is_causal, window_left, window_right):
    """Whether query *q_pos* of a request sees its key *kv_pos* under the mask and window."""
    valid = (q_pos < q_len) & (kv_pos < kv_len)
    if is_causal:
        valid = valid & (kv_pos <= q_pos + offset)
    elif window_right >= 0:
        valid = valid & (kv_pos <= q_pos + offset + window_right)
    if window_left >= 0:
        valid = valid & (kv_pos >= q_pos + offset - window_left)
    return valid


def aligned_bytes(buffers: list[int]) -> int:
    """Shared memory *buffers* take, each rounded up to TileLang's allocation alignment."""
    align = SHARED_BUFFER_ALIGN_BYTES
    return sum(align_up(size, align) for size in buffers)


class VarlenKernel(Kernel, GQAVarlenFwdInterface):
    """Facts shared by in-tree kernels serving the Varlen Op."""

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """One object per call-independent fact set; it reads the packed totals from Q/K on
        every forward, and its program factory caches the specialization each needs."""
        args = dict(
            batch=call.batch,
            heads=call.heads,
            heads_kv=call.heads_kv,
            dim=call.dim,
            is_causal=call.is_causal,
            dtype=call.dtype,
            sm_scale=call.sm_scale,
            softcap=call.softcap,
            window_size_left=call.window_size_left,
            window_size_right=call.window_size_right,
            fuse_rope=call.fuse_rope,
            max_position=call.max_position if call.max_position is not None else 1,
            rotary_dim=call.rotary_dim if call.rotary_dim else call.dim,
            rope_layout=call.rope_layout,
            has_sinks=call.has_sinks,
            device_index=call.device_index,
        )
        return tuple(args.values()), lambda: cls(**args)

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        dim: int,
        is_causal: bool,
        dtype: torch.dtype,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        window_size_left: int = -1,
        window_size_right: int = -1,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        *,
        device_index: int | None = None,
        has_sinks: bool = False,
    ) -> None:
        super().__init__(device_index=device_index)
        check_head_groups(heads, heads_kv)
        self.has_sinks = has_sinks
        self._unused_sinks = (
            torch.empty(heads, dtype=torch.float32, device=torch.device("cuda", self.device_index))
            if not has_sinks
            else None
        )
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.dim = dim
        self.is_causal = is_causal
        self.dtype = dtype
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.fuse_rope = fuse_rope
        self.max_position = max_position
        self.rotary_dim = rotary_dim
        self.rope_layout = rope_layout
        # A rotated key row is read by every query tile of its request and by every query
        # head of its KV group, so it is rotated once here rather than inside the scan.
        self.key_rope = (
            VarlenKeyRoPE(
                self,
                batch,
                heads_kv,
                dim,
                max_position,
                rotary_dim,
                rope_layout,
                self.rotated_dtype_str,
                self.rope_table_dtype_str,
            )
            if fuse_rope
            else None
        )
        self.kernel = self._make_kernel()
        self._supply_prog = self._make_supply_prog()
        self.init_config()

    @property
    def rotated_dtype_str(self) -> str:
        """Element type of the Q and K the rotation reads and writes.

        It is this kernel's element type unless a subclass attends over narrower inputs
        than it emits, as an FP8 kernel does.
        """
        return self.dtype_str

    @property
    def rope_table_dtype_str(self) -> str:
        """Element type of the ``cos`` and ``sin`` tables, which the manifest ties to the
        output rather than to the rotated tensor."""
        return self.dtype_str

    def _make_kernel(self) -> Callable:
        """Return the dynamic TileLang program factory owned by this kernel."""
        raise NotImplementedError

    def _compile(self, cfg: dict):
        """The program for *cfg*."""
        return self.kernel(cfg["block_m"], cfg["block_n"], cfg["num_stages"], cfg["threads"])

    def _tuned_program(self, kernel: Any) -> tuple[Callable, CompiledProgram]:
        """The tuner's winner is the program ``_compile`` builds: packed lengths are runtime
        inputs. A subclass whose ``_compile`` builds another program overrides this."""
        return self._compile, CompiledProgram(kernel)

    def _make_supply_prog(self, *, with_sink_input: bool = True) -> Callable:
        """Supply valid packed tensors matching the program's input interface.

        Sink-capable programs retain their sink input even when the call omits sinks.
        A program without that parameter opts out independently of ``has_sinks``.
        """
        from tilelang.utils.device import get_current_device

        batch = self.batch
        heads = self.heads
        heads_kv = self.heads_kv
        dim = self.dim
        dtype = self.dtype
        # Two 128-token tiles exercise the tiled loop while keeping every
        # candidate probe bounded. This is a synthetic tuning point, not a
        # claim that one config is optimal for every packed total.
        tokens_per_request = 256
        total = batch * tokens_per_request
        rope_rows = self.max_position
        rope_half = self.rotary_dim // 2
        expected = 5 + 2 * int(self.fuse_rope) + int(with_sink_input)

        def supply_prog(params):
            if len(params) != expected:
                raise RuntimeError(
                    f"autotuning {type(self).__name__} expects {expected} input parameters, "
                    f"got {len(params)} parameters"
                )
            device = get_current_device()
            cu_seqlens = torch.arange(
                0,
                total + 1,
                tokens_per_request,
                dtype=torch.int32,
                device=device,
            )
            supplied = [
                torch.randn(total, heads, dim, dtype=dtype, device=device),
                torch.randn(total, heads_kv, dim, dtype=dtype, device=device),
                torch.randn(total, heads_kv, dim, dtype=dtype, device=device),
                cu_seqlens,
                cu_seqlens.clone(),
            ]
            if self.fuse_rope:
                angles = torch.randn(rope_rows, rope_half, device=device)
                supplied += [angles.cos().to(dtype), angles.sin().to(dtype)]
            if with_sink_input:
                supplied.append(torch.randn(heads, dtype=torch.float32, device=device))
            return supplied

        return supply_prog

    @property
    def autotune_supply_prog(self) -> Callable:
        return self._supply_prog
