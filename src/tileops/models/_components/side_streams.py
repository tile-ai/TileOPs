"""Side streams that a captured graph runs independent work on."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch

__all__ = ["SideStreams"]


class SideStreams:
    """Streams beside a device's current one, on which a captured graph runs work whose result
    the current stream needs only later, each stream with its own ``ModelOps``.

    ``fork(parallel)`` marks the current stream's work so far. Until the next ``fork``, the work
    of an ``on(i)`` block runs on side stream ``i`` after that mark, calling the ops the block
    binds, ``ops[i]``, and ``join(i)`` makes the current stream wait for all the work on side
    stream ``i``; the graph runs each block as a branch beside the current stream's work. Forked
    with ``parallel`` False, or while the current stream is not capturing a graph, the blocks run
    on the current stream, still calling ``ops[i]``, and ``join`` waits for nothing. So each op
    instance runs on one stream at a time, as the ops' support scope requires: an ``ops[i]``
    instance on side stream ``i`` within a captured graph and on the current stream otherwise,
    behind the graph's replays. A fork's blocks must follow it directly, the tensors a block
    reads from other streams' work must stay alive until its join, and the current stream reads
    a block's outputs only after its join: then no stream reads a tensor unfinished, and the
    caching allocator hands none to other work while a stream still reads it.
    """

    def __init__(self, device: torch.device, ops: list[Any]) -> None:
        self.device = device
        self.ops = ops
        self.streams = [torch.Stream(device) for _ in ops]
        self._mark: torch.Event | None = None

    def fork(self, parallel: bool) -> None:
        """Mark the current stream's work so far, where the next blocks start if ``parallel``
        and the current stream is capturing a graph."""
        current = torch.accelerator.current_stream(self.device)
        self._mark = current.record_event() if parallel and current.is_capturing() else None

    @contextlib.contextmanager
    def on(self, i: int) -> Iterator[Any]:
        """A block calling ``ops[i]``, whose work runs on side stream ``i`` after the last fork's
        mark, or on the current stream after a fork that marked nothing."""
        if self._mark is None:
            yield self.ops[i]
            return
        stream = self.streams[i]
        stream.wait_event(self._mark)
        with stream:
            yield self.ops[i]

    def join(self, i: int) -> None:
        """Make the current stream wait for the work queued on side stream ``i``."""
        if self._mark is not None:
            torch.accelerator.current_stream(self.device).wait_stream(self.streams[i])
