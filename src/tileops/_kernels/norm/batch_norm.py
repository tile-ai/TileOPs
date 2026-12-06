"""What the Batch Normalization kernels share: the policy that decides what holds one channel,
and the tiled path the training forward and the backward both read.

Reference: Ioffe & Szegedy (2015) https://arxiv.org/abs/1502.03167

Every kernel takes the ``(N, C, S)`` view of the ``(N, C, *spatial)`` input, with S the
product of the spatial axes. C is the channel count and L = N * S the reduction length of
one channel, whose element *l* sits at ``[l // S, c, l % S]``.
"""

import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.norm.call_spec import (
    BatchNormCall,
)
from tileops._kernels.tiling import align_up

__all__: list[str] = []


def _vector_elements(dtype: torch.dtype) -> int:
    """Elements one thread accesses at once for a 128-bit vector in *dtype*."""
    return VECTOR_ACCESS_BYTES // dtype.itemsize


class _TiledPath:
    """A channel of ``self.L`` elements per block, streamed through shared memory.

    Chosen when no other path serves the shape. The training forward and the
    backward kernel both read this space: different prim_funcs, same reduction,
    same two parameters. Every bound in `for_length` holds for those two only.
    """

    @classmethod
    def for_length(cls, L: int) -> list[dict]:
        """The pairs accepted for *L*, best first; element zero runs untuned."""
        # Length at or below which one block holds a whole channel: x_shared costs
        # L * sizeof(dtype), 16 KB at L=8192 in fp16, and backward holds two of them.
        persistent_max_l = 8192
        # TileLang's AllReduce template needs a power-of-two thread count.
        reduce_threads = (256, 128, 64, 32)
        # Widest tile one block takes, bounding register pressure.
        max_block_l = 512
        configs: list[dict] = []

        # One tile per channel: the whole channel is the tile.
        if persistent_max_l >= L:
            configs += [{"block_l": L, "threads": t} for t in reduce_threads if L % t == 0]

        # Several tiles per channel. block_l need not be a power of two, only
        # the thread count must, so 448 is available at L=3136 where 512 is not.
        # No pair repeats: threads separates these, and the entry above has
        # block_l == L, which this loop excludes.
        for threads in reduce_threads:
            for k in range(max_block_l // threads, 0, -1):
                block_l = threads * k
                if block_l < L and L % block_l == 0:
                    configs.append({"block_l": block_l, "threads": threads})

        if configs:
            return configs

        # No tile divides L: the last tile is masked. Below the threshold one
        # block still holds the channel, rounded up to a whole thread count.
        threads = max((t for t in reduce_threads if t <= L), default=reduce_threads[-1])
        block_l = align_up(L, threads)
        if block_l <= persistent_max_l:
            return [{"block_l": block_l, "threads": threads}]
        return [{"block_l": max_block_l, "threads": reduce_threads[0]}]

    @property
    def default_config(self) -> dict:
        return self.for_length(self.L)[0]

    @property
    def autotune_configs(self) -> list[dict]:
        return self.for_length(self.L)


class _SplitPath:
    """A channel across ``splits`` blocks: sum, merge, then map."""

    @property
    def default_config(self) -> dict:
        # The untuned block width is the tiled path's untuned one.
        return {
            "splits": self.splits,
            "threads": _TiledPath.for_length(self.L)[0]["threads"],
        }


class _BatchNormKernel(Kernel):
    """What the BatchNorm candidates share: the policy that decides what holds one channel."""

    supported_archs: list[int] = [80, 89, 90]

    # Threads a register-holding block starts from, and the most it widens to; both
    # `_block_launch` and `BatchNormFwdTrainWideKernel._trimmed_launch` size blocks by them.
    _HOLDING_BLOCK_THREADS = 256
    _BLOCK_MAX_THREADS = 1024
    # Tensors a thread holds per channel element.
    _held_tensors: int
    # What may hold one channel of a call this kernel serves (see `_holder`); ``None`` serves any.
    _holders: tuple[str, ...] | None = None

    @classmethod
    def refusal(cls, call: BatchNormCall) -> "str | None":
        if cls._holders is not None:
            holder = cls._holder(call)
            if holder not in cls._holders:
                held_by = " or ".join(f"a {h}" for h in cls._holders)
                return f"a channel of this call is held by a {holder}, not {held_by}"
        return super().refusal(call)

    @classmethod
    def _entry(cls, call: BatchNormCall, *args, **kwargs) -> Entry:
        """The entry building ``cls(*args, **kwargs)`` on the call's device."""
        index = call.device_index
        return (*args, *kwargs.values(), index), lambda: cls(*args, **kwargs, device_index=index)

    @classmethod
    def _block_launch(cls, call: BatchNormCall) -> tuple[int, int] | None:
        """The ``(threads, num_per_thread)`` of a block holding one channel in registers.

        ``None`` where the channel does not fit. A thread holds ``_held_tensors`` elements per
        channel element, and its vector never straddles two batch items.
        """
        # Elements one thread keeps, over every tensor it holds.
        max_held = 256
        # The widest block once the grid alone covers every SM.
        max_threads_full_grid = 512
        L = call.n * call.spatial
        full_grid = call.sm_count <= call.c
        widest = max_threads_full_grid if full_grid else cls._BLOCK_MAX_THREADS
        vector = VECTOR_ACCESS_BYTES // call.dtype.itemsize
        for num_per_thread in (vector >> k for k in range(vector.bit_length())):
            if call.spatial % num_per_thread:
                continue
            # Halve the block while the channel would leave half of it empty.
            threads = cls._HOLDING_BLOCK_THREADS
            while threads > 32 and threads * num_per_thread >= L * 2:
                threads //= 2
            steps = -(-L // (threads * num_per_thread))
            # Widen while a step is left partly empty and a wider block takes fewer steps;
            # a one-element thread stays, since a wider block only scatters more requests.
            while (
                num_per_thread > 1
                and threads < widest
                and steps > 1
                and steps * threads * num_per_thread != L
            ):
                threads *= 2
                steps = -(-L // (threads * num_per_thread))
            if steps * num_per_thread * cls._held_tensors <= max_held:
                return threads, num_per_thread
        return None

    @classmethod
    def _holder(cls, call: BatchNormCall) -> str:
        """What holds one channel of ``_held_tensors`` tensors: the smallest of ``"thread"``,
        ``"block"``, ``"split"`` (across blocks) and ``"tiled"`` that fits it."""
        # The longest channel of one element per batch item that one thread holds.
        thread_max_l = 32
        # At or above this many channels one block per channel already fills the device.
        split_max_c = 1024
        split_min_l = 1 << 16
        if call.spatial <= 1 and call.n * call.spatial <= thread_max_l:
            return "thread"
        if cls._block_launch(call) is not None:
            return "block"
        if call.c < split_max_c and call.n * call.spatial >= split_min_l:
            return "split"
        return "tiled"

    @classmethod
    def _split_seed(cls, call: BatchNormCall) -> int:
        """Pieces a split channel is cut into before anything is measured."""
        # Blocks a split grid aims for before tuning.
        target_blocks = 512
        return max(1, min(call.n * call.spatial, -(-target_blocks // call.c)))
