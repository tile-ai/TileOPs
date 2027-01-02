"""The decoding state of DeepSeek-V4-Flash requests, one slot a request in every layer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch

from tileops.models.deepseek_v4_flash.config import DeepseekV4FlashConfig

__all__ = ["IndexState", "LayerState", "PoolState", "RequestCache", "index_rows"]


def _at(state: Any, slot: int) -> Any:
    """The one-slot view of ``slot`` of a state, or of a tensor or None in one."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state[slot : slot + 1]
    return type(state)(*(_at(part, slot) for part in state))


def index_rows(entries: int) -> int:
    """``entries`` rounded up to a multiple of four, the key counts
    ``FP8LightningIndexerFwdOp``'s warp-specialized kernel takes."""
    return -(-entries // 4) * 4


class PoolState(NamedTuple):
    """A compressor's rings, float32 ``[slots, C * ratio, C * head_dim]``, as
    ``GatedPoolCompressFwdOp`` reads and writes them: ``C`` is 2 where windows overlap, else 1."""

    kv_state: torch.Tensor
    score_state: torch.Tensor

    @classmethod
    def zeros(
        cls, cfg: DeepseekV4FlashConfig, ratio: int, head_dim: int, slots: int, device: torch.device
    ) -> PoolState:
        """The rings of a compressor of ``ratio`` with entries ``head_dim`` wide."""
        windows = 2 if cfg.indexed(ratio) else 1
        shape = (slots, windows * ratio, windows * head_dim)
        return cls(*(torch.zeros(shape, dtype=torch.float32, device=device) for _ in range(2)))


class IndexState(NamedTuple):
    """An indexer's compressed entries and its compressor's rings.

    ``codes`` holds the entries as FP8 e4m3 rows, ``[slots, rows, 1, index_head_dim]``, and
    ``scales`` their power-of-two float32 scales, ``[slots, rows, 1]``, ``rows`` a multiple of
    four: one slot is the key batch ``FP8LightningIndexerFwdOp`` reads, and the slots lie end to
    end, so all of them are one key axis of ``slots * rows``.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    pool: PoolState


class LayerState(NamedTuple):
    """One layer's decoding state, which its calls advance in place.

    ``kv`` holds bfloat16 KV rows, ``[slots, window_size + 1 + entries, head_dim]``: the window
    ring, one spare row and the compressed entries. A slot is one batch row of
    ``DSADenseFwdOp``'s keys or one page of ``DSAPagedFwdOp``'s cache. ``pool`` holds the rings of
    a compressed layer, ``index`` the indexer's state of an indexed one.
    """

    kv: torch.Tensor
    pool: PoolState | None
    index: IndexState | None

    @classmethod
    def zeros(
        cls,
        cfg: DeepseekV4FlashConfig,
        ratio: int,
        slots: int,
        max_seq_len: int,
        device: torch.device,
    ) -> LayerState:
        """The state of a layer of compression ``ratio``."""
        entries = max_seq_len // ratio if ratio else 0
        shape = (slots, cfg.window_size + 1 + entries, cfg.head_dim)
        kv = torch.zeros(shape, dtype=torch.bfloat16, device=device)
        pool = PoolState.zeros(cfg, ratio, cfg.head_dim, slots, device) if ratio else None
        if not cfg.indexed(ratio):
            return cls(kv, pool, None)
        shape = (slots, index_rows(entries), 1)
        index = IndexState(
            torch.zeros(*shape, cfg.index_head_dim, dtype=torch.float8_e4m3fn, device=device),
            torch.zeros(shape, dtype=torch.float32, device=device),
            PoolState.zeros(cfg, ratio, cfg.index_head_dim, slots, device),
        )
        return cls(kv, pool, index)


class RequestCache:
    """The decoding state of up to ``slots`` requests of up to ``max_seq_len`` tokens.

    ``layers`` holds each decoder layer's state, then the MTP layer's with ``mtp``. The tensors
    are allocated once, so a CUDA graph may capture their addresses. A request holds a slot from
    ``allocate`` to ``free``; neither clears it, as no row an earlier request left in a slot
    reaches the outputs of one starting at position 0. ``passed`` maps each held slot to the number
    of its request's tokens that ``prefill_batch`` and ``decode_batch`` have run.
    """

    def __init__(
        self,
        cfg: DeepseekV4FlashConfig,
        slots: int,
        max_seq_len: int,
        device: torch.device,
        *,
        mtp: bool = False,
    ) -> None:
        """Allocate the state of ``slots`` requests of up to ``max_seq_len`` tokens.

        Args:
            cfg: The model config.
            slots: The most requests the cache holds at once.
            max_seq_len: The most tokens a request may hold.
            device: The device the state lives on.
            mtp: Also hold the MTP layer's state.
        """
        self.layers = [
            LayerState.zeros(cfg, ratio, slots, max_seq_len, device)
            for ratio in cfg.compress_ratios[: cfg.n_layers + mtp]
        ]
        self.config = cfg
        self.slots = slots
        self.max_seq_len = max_seq_len
        self.passed: dict[int, int] = {}

    def allocate(self) -> int:
        """Take the lowest free slot.

        Returns:
            The slot.

        Raises:
            RuntimeError: When no slot is free.
        """
        free = set(range(self.slots)) - self.passed.keys()
        if not free:
            raise RuntimeError(f"all {self.slots} slots hold a request")
        slot = min(free)
        self.passed[slot] = 0
        return slot

    def free(self, slot: int) -> None:
        """Give back ``slot``.

        Args:
            slot: A slot a request holds.

        Raises:
            ValueError: When no request holds ``slot``.
        """
        self.check([slot])
        del self.passed[slot]

    def states(self, slot: int) -> list[LayerState]:
        """Each layer's one-slot view of ``slot``, for calls that run its request alone.

        Args:
            slot: A slot a request holds.

        Returns:
            One state per layer.

        Raises:
            ValueError: When no request holds ``slot``.
        """
        self.check([slot])
        return [_at(layer, slot) for layer in self.layers]

    def check(self, slots: Sequence[int]) -> None:
        """Check that a request holds each of ``slots``, no two the same.

        Args:
            slots: The slots to check.

        Raises:
            ValueError: When a slot holds no request or is given twice.
        """
        for slot in slots:
            if slot not in self.passed:
                raise ValueError(f"slot {slot} holds no request")
        if len(set(slots)) != len(slots):
            raise ValueError(f"a slot is given twice: {list(slots)}")
