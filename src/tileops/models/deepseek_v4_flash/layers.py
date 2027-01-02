"""DeepSeek-V4-Flash blocks composed from TileOPs ops: attention with KV compression, MoE, mHC.

Each layer holds its weights as tensors on one device, in the layouts the ops read, and static
configuration; a call takes the state of its requests from the caller and advances it: the
one-slot state of one request at a ``Step`` or ``ChunkStep``, that of all slots at a ``BatchStep``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

import torch

from tileops.models._components.fp8_linear import FP8Linear
from tileops.models._components.hyper_connection import MixedLater
from tileops.models.deepseek_v4_flash.cache import IndexState, LayerState, PoolState, index_rows
from tileops.models.deepseek_v4_flash.config import DeepseekV4FlashConfig
from tileops.models.deepseek_v4_flash.ops import ModelOps, RoPETable

__all__ = [
    "Attention",
    "BatchStep",
    "Block",
    "ChunkStep",
    "Compressor",
    "Indexer",
    "MTPBlock",
    "MoE",
    "Step",
]


def _key_slots(keys: int) -> int:
    """``keys`` rounded up to whole 64-slot blocks, the unit ``DSADenseFwdOp``'s kernel reads, so
    prompts of the same block count share a program. The dead slots go after the keys, so the
    keys fill the same blocks as without them."""
    return -(-keys // 64) * 64


@dataclasses.dataclass(frozen=True)
class Step:
    """The index metadata of one forward call on one device, shared by its layers.

    ``window`` holds each query's sliding-window keys, int32, -1 where none: token positions in a
    prefill, ``[S, min(_key_slots(S), window_size)]``, cache rows in a decode step of one or two
    tokens, ``[S, window_size]``. ``offset`` is where the compressed entries start among a
    layer's keys: after the prompt in a prefill, after the ring and its spare row in a decode
    step.
    ``cu_seqlens`` and ``slots`` are the int32 ``[0, S]`` and ``[0]`` the pooling ops read, the
    layers' states holding one slot;
    ``starts``, int32 ``[start_pos]``, is the position the pooling ops, the RoPE offsets,
    ``closed`` and the cache writes read.
    ``ones``, float32 ``[S, n_activated_experts]``, are the weights the MoE's unpermute applies
    to routed rows its SwiGLU has already weighted. Past telling a prefill from a decode step,
    a layer branches on ``start_pos`` only through ``has_entries`` and ``close``, which picks the
    token ``closing`` names, and reads the position from the step's tensors, so a decode step
    moved in place to a position where ``closing`` and ``has_entries`` answer the same serves a
    CUDA graph captured earlier.

    The index tensors many layers read are derived once per ``Step`` object, by the first layer
    that reads them; ``moved_to`` returns a new object, whose first use derives them again. A
    value is derived on the stream of its first reader, so each is read on one stream only,
    and a later layer's reads follow that stream's join: the indexer's entry rows on side
    stream 1, the attention's on the current stream.
    """

    start_pos: int
    seqlen: int
    offset: int
    window: torch.Tensor
    cu_seqlens: torch.Tensor
    starts: torch.Tensor
    slots: torch.Tensor
    ones: torch.Tensor
    _derived: dict[tuple, Any] = dataclasses.field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def build(
        cls, cfg: DeepseekV4FlashConfig, start_pos: int, seqlen: int, device: torch.device
    ) -> Step:
        """The step of a call of ``seqlen`` tokens at ``start_pos``. A decode step takes up to
        two tokens: the KV cache holds one spare row, the second token's, and the pooling ops
        let the next call roll back one token."""
        if start_pos and seqlen > 2:
            raise ValueError(f"a decode step takes up to 2 tokens, got {seqlen}")
        win = cfg.window_size
        starts = torch.tensor([start_pos], dtype=torch.int32, device=device)
        if start_pos == 0:
            pos = torch.arange(seqlen, device=device).unsqueeze(1)
            idx = (pos - win + 1).clamp(min=0) + torch.arange(
                min(_key_slots(seqlen), win), device=device
            )
            window = torch.where(idx > pos, -1, idx)
        else:
            window = _ring_window(starts, seqlen, win)
        return cls(
            start_pos=start_pos,
            seqlen=seqlen,
            offset=seqlen if start_pos == 0 else win + 1,
            window=window.to(torch.int32),
            cu_seqlens=torch.tensor([0, seqlen], dtype=torch.int32, device=device),
            starts=starts,
            slots=torch.zeros(1, dtype=torch.int32, device=device),
            ones=torch.ones(seqlen, cfg.n_activated_experts, dtype=torch.float32, device=device),
        )

    @property
    def decoding(self) -> bool:
        """Whether this is a decode step."""
        return self.start_pos > 0

    @property
    def whole(self) -> bool:
        """Whether this is a prefill whose keys are the call's own rows and entries."""
        return self.start_pos == 0

    def closing(self, ratio: int) -> int | None:
        """Which token of this decode step closes a window of ``ratio`` tokens, or None."""
        for i in range(self.seqlen):
            if (self.start_pos + i + 1) % ratio == 0:
                return i
        return None

    def has_entries(self, ratio: int) -> bool:
        """Whether a window of ``ratio`` tokens has closed by this call's last token."""
        return self.start_pos + self.seqlen >= ratio

    def _once(self, key: tuple, derive: Callable[[], Any]) -> Any:
        """``derive()``, computed the first time this object is asked for ``key``."""
        if key not in self._derived:
            self._derived[key] = derive()
        return self._derived[key]

    def closed(self, ratio: int) -> torch.Tensor:
        """``[1, S]`` int32: how many compressed entries of ``ratio`` each query sees closed."""

        def derive() -> torch.Tensor:
            steps = torch.arange(1, self.seqlen + 1, device=self.window.device)
            return ((self.starts + steps) // ratio).int().unsqueeze(0)

        return self._once(("closed", ratio), derive)

    def first_entries(self) -> torch.Tensor:
        """``[1, S]`` int32 zeros: the first compressed entry each query may select."""
        device = self.window.device
        return self._once(
            ("first",), lambda: torch.zeros(1, self.seqlen, dtype=torch.int32, device=device)
        )

    def key_indices(self, ratio: int, width: int) -> torch.Tensor:
        """``[1, S, 1, W + width]`` int32, ``W`` the window's width: each query's window keys,
        then the first ``width`` compressed entries of ``ratio`` from ``offset``, -1 where the
        query does not see one closed: the keys of a layer that attends to every entry it sees
        closed, or with ``width`` 0 its window keys alone."""
        if not width:
            return self.window.view(1, self.seqlen, 1, -1)

        def derive() -> torch.Tensor:
            idx = torch.arange(width, dtype=torch.int32, device=self.window.device)
            closed = self.closed(ratio).view(-1, 1)
            entries = torch.where(idx < closed, idx + self.offset, -1)
            return torch.cat([self.window, entries], dim=-1).view(1, self.seqlen, 1, -1)

        return self._once(("key_indices", ratio, width), derive)

    def ring(self, ratio: int) -> torch.Tensor:
        """``[S]`` int64: the cache row each token of a decode step takes while its queries
        attend, the first token's window ring slot, the second token's the spare row after the
        ring, whatever the layer's ``ratio``."""

        def derive() -> torch.Tensor:
            win = self.window.shape[-1]
            first = torch.arange(self.seqlen, device=self.window.device) == 0
            return torch.where(first, self.starts % win, win).long()

        return self._once(("ring",), derive)

    def settled(self) -> torch.Tensor | None:
        """``[n]`` int64: the window ring slots of the call's last ``n`` tokens, which take their
        rows once the queries have attended: the second token's of a two-token decode step, which
        attends in the spare row; None for any other call."""
        if not self.decoding or self.seqlen == 1:
            return None
        win = self.window.shape[-1]
        return self._once(("settled",), lambda: ((self.starts + 1) % win).long())

    def code_row(self, ratio: int) -> torch.Tensor:
        """``[1]`` int64: the index of the compressed entry of ``ratio`` that holds a decode
        step's first token, the indexer's row of the entry the step's closing token, if any,
        writes."""
        return self._once(("code_row", ratio), lambda: (self.starts // ratio).long())

    def entry_row(self, ratio: int) -> torch.Tensor:
        """``[1]`` int64: the KV cache row of the entry ``code_row`` names."""
        return self._once(("entry_row", ratio), lambda: (self.starts // ratio + self.offset).long())

    def rope(self, table: RoPETable) -> tuple[torch.Tensor, ...]:
        """The cosines, sines and negated sines that rotate the tokens, and the int32 ``[1]``
        row of them that the first token reads."""
        return table.cos, table.sin, table.neg_sin, self.starts

    def close(self, table: RoPETable, ratio: int, entries: torch.Tensor) -> tuple | None:
        """Of ``entries`` (``[1, S, D]``), one a token, those of the tokens that close a window
        of ``ratio``, with the cosines and sines that rotate them and the int32 ``[1]`` row of
        them that the first reads; None when no token closes one."""
        if not self.decoding:
            n = self.seqlen // ratio
            closed = entries[:, ratio - 1 : n * ratio : ratio]
            return (closed, *table.entries[ratio], self.starts) if n else None
        last = self.closing(ratio)
        if last is None:
            return None
        first = self.starts + (last + 1 - ratio)
        return entries[:, last : last + 1], table.cos, table.sin, first

    def selectable(self, ratio: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """The first and the end, ``[1, S]``, of the entries of ``ratio`` each query may select,
        and what takes an entry to its key."""
        return self.first_entries(), self.closed(ratio), self.offset

    def moved_to(self, start_pos: int) -> Step:
        """This decode step at ``start_pos``: its tensors rewritten in place."""
        self.starts.fill_(start_pos)
        self.window.copy_(_ring_window(self.starts, self.seqlen, self.window.shape[-1]))
        return dataclasses.replace(self, start_pos=start_pos)


def _ring_window(starts: torch.Tensor, seqlen: int, win: int) -> torch.Tensor:
    """``[S, win]``: each decode query's window as cache rows, the ring slots of the positions
    it sees, -1 for those before position 0, and the spare row ``win`` for the second token's
    own position."""
    slots = torch.arange(win, device=starts.device)
    later = torch.arange(seqlen, device=starts.device).unsqueeze(1)
    pos = starts + later
    window = torch.where(slots > pos, -1, slots)
    return torch.where((later > 0) & (slots == pos % win), win, window)


@dataclasses.dataclass(frozen=True)
class ChunkStep(Step):
    """A prefill of the next ``seqlen`` tokens of one request, from ``start_pos`` on.

    A layer's keys are the KV rows of the call, then those of the request's slot, whose window
    ring keeps the rows before ``start_pos`` until the queries have attended. ``window`` and
    ``offset`` count among these keys.
    """

    decoding = False
    whole = False

    @classmethod
    def build(
        cls, cfg: DeepseekV4FlashConfig, start_pos: int, seqlen: int, device: torch.device
    ) -> ChunkStep:
        """The step of a chunk of ``seqlen`` tokens at ``start_pos``."""
        win = cfg.window_size
        pos = torch.arange(start_pos, start_pos + seqlen, device=device).unsqueeze(1)
        seen = (pos - win + 1).clamp(min=0) + torch.arange(win, device=device)
        keys = torch.where(seen < start_pos, seqlen + seen % win, seen - start_pos)
        return cls(
            start_pos=start_pos,
            seqlen=seqlen,
            offset=seqlen + win + 1,
            window=torch.where(seen > pos, -1, keys).int(),
            cu_seqlens=torch.tensor([0, seqlen], dtype=torch.int32, device=device),
            starts=torch.tensor([start_pos], dtype=torch.int32, device=device),
            slots=torch.zeros(1, dtype=torch.int32, device=device),
            ones=torch.ones(seqlen, cfg.n_activated_experts, dtype=torch.float32, device=device),
        )

    def settled(self) -> torch.Tensor:
        """As ``Step.settled``: those of every token, up to a window of them."""
        win, end = self.window.shape[-1], self.start_pos + self.seqlen
        return torch.arange(max(self.start_pos, end - win), end, device=self.window.device) % win

    def code_row(self, ratio: int) -> torch.Tensor:
        """``[n]`` int64: the indexer's rows of the entries of ``ratio`` that the tokens close."""
        first, end = self.start_pos // ratio, (self.start_pos + self.seqlen) // ratio
        return torch.arange(first, end, device=self.window.device)

    def entry_row(self, ratio: int) -> torch.Tensor:
        """``[n]`` int64: the KV rows of the entries ``code_row`` names."""
        return self.code_row(ratio) + self.offset - self.seqlen

    def close(self, table: RoPETable, ratio: int, entries: torch.Tensor) -> tuple | None:
        """As ``Step.close``."""
        closed = entries[:, ratio - 1 - self.start_pos % ratio :: ratio]
        return (closed, *table.entries[ratio], self.starts // ratio) if closed.shape[1] else None


class BatchStep:
    """A decode step of one token of each of ``B`` requests, each at its own position in its own
    slot of a ``RequestCache``, which the layers read as they read a ``Step``.

    ``states`` are the cache's layers, ``starts`` and ``slots``, int32 ``[B]``, the positions and
    the slots, and ``tables`` the layers' RoPE tables. Every index is computed on the device from
    ``starts`` and ``slots``, so a CUDA graph that captures the construction serves any positions
    and slots; built before the layers run, on the current stream, it is read on every stream. A
    layer's slots lie end to end, and an index of its rows is into the one axis of them all.
    Every token writes the entry of the window it is in, which no query sees before the token
    that closes the window writes it; for that entry to lie in the slot, the cache's
    ``max_seq_len`` must be a multiple of every ratio.
    """

    decoding = True
    whole = False
    _QUERIES = 4

    def __init__(
        self,
        cfg: DeepseekV4FlashConfig,
        states: Iterable[LayerState],
        starts: torch.Tensor,
        slots: torch.Tensor,
        tables: Iterable[RoPETable],
    ) -> None:
        batch, win, device = len(starts), cfg.window_size, starts.device
        self.seqlen, self.starts, self.slots = batch, starts, slots
        self.cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=device)
        self.ones = torch.ones(batch, cfg.n_activated_experts, dtype=torch.float32, device=device)
        self._zero = torch.zeros(1, dtype=torch.int32, device=device)
        self._ropes, self._entry_ropes = {}, {}
        for table in tables:
            self._ropes[table] = table.cos[starts], table.sin[starts], table.neg_sin[starts]
            for ratio in table.entries:
                first = (starts + 1 - ratio).clamp(min=0)
                self._entry_ropes[table, ratio] = table.cos[first], table.sin[first]
        self._rings, self._entry_rows, self._code_rows = {}, {}, {}
        self._keys, self._selectable = {}, {}
        ring = torch.arange(win, device=device)
        window = torch.where(ring > starts.view(-1, 1), -1, ring)
        for ratio, state in dict(zip(cfg.compress_ratios, states, strict=False)).items():
            base, keys = slots * state.kv.shape[1], window
            self._rings[ratio] = (base + starts % win).long()
            if ratio:
                closed = (starts + 1) // ratio
                self._entry_rows[ratio] = (base + win + 1 + starts // ratio).long()
                if state.index is not None:
                    first = slots * state.index.codes.shape[1]
                    self._code_rows[ratio] = (first + starts // ratio).long()
                    lo = first.view(-1, 1).repeat(1, self._QUERIES if batch > 1 else 1)
                    hi = lo.clone()
                    hi[:, 0] += closed
                    self._selectable[ratio] = lo, hi, base + win + 1 - first
                else:
                    entry = torch.arange(state.kv.shape[1] - win - 1, device=device)
                    seen = torch.where(entry < closed.view(-1, 1), entry + win + 1, -1)
                    keys = torch.cat([window, seen], dim=1)
            keys = torch.where(keys < 0, -1, keys + base.view(-1, 1))
            self._keys[ratio] = keys.int().view(1, batch, 1, -1)

    def has_entries(self, ratio: int) -> bool:
        """True: whether a query sees an entry of ``ratio`` is up to its ``selectable``."""
        return True

    def key_indices(self, ratio: int, width: int) -> torch.Tensor:
        """As ``Step.key_indices``, of a layer whose ``ratio`` gives its ``width``."""
        return self._keys[ratio]

    def ring(self, ratio: int) -> torch.Tensor:
        """``[B]`` int64: the KV row each token takes in a layer of ``ratio``."""
        return self._rings[ratio]

    def settled(self) -> None:
        """None: every token attends in its window ring slot."""
        return

    def code_row(self, ratio: int) -> torch.Tensor:
        """``[B]`` int64: the indexer's row of the window of ``ratio`` each token is in."""
        return self._code_rows[ratio]

    def entry_row(self, ratio: int) -> torch.Tensor:
        """``[B]`` int64: the KV row of the window of ``ratio`` each token is in."""
        return self._entry_rows[ratio]

    def rope(self, table: RoPETable) -> tuple[torch.Tensor, ...]:
        """As ``Step.rope``, of rows gathered for the step: token ``b`` reads row ``b``."""
        return *self._ropes[table], self._zero

    def close(self, table: RoPETable, ratio: int, entries: torch.Tensor) -> tuple:
        """As ``Step.close``, of every token: an entry is unspecified where its token closes no
        window."""
        return entries, *self._entry_ropes[table, ratio], self._zero

    def selectable(self, ratio: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """As ``Step.selectable``, each query a batch row with a shift of its own, ``[B, 1]`` or,
        of more than one, ``[B, _QUERIES]``: the query's window, then empty ones. At the published
        64 heads a block of the indexer's kernel scores ``_QUERIES`` queries. It walks every entry
        from the first to the last that any of them may select, so in a block of two requests it
        would walk every slot between theirs."""
        return self._selectable[ratio]


class Compressor:
    """Pools every ``ratio`` tokens of a request's KV into one compressed entry.

    An indexed ratio pools overlapping windows of twice the ratio. ``rotate`` marks the indexer's
    compressor, whose entries are Hadamard-rotated and FP4 fake-quantized; the attention
    compressor's entries are FP8 fake-quantized outside their trailing RoPE dimensions.
    """

    def __init__(self, cfg: DeepseekV4FlashConfig, ratio: int, rotate: bool) -> None:
        self.ratio = ratio
        self.rotate = rotate
        self.rope_dim = cfg.rope_head_dim
        self.wkv_gate: torch.Tensor
        self.ape: torch.Tensor
        self.norm: torch.Tensor

    def __call__(
        self,
        ops: ModelOps,
        rope: RoPETable,
        x: torch.Tensor,
        step: Step | BatchStep,
        state: PoolState,
    ) -> torch.Tensor | None:
        """Pool ``x`` (``[S, dim]``) over the rings ``state`` and return the entries ``step``
        closes, ``[1, n, head_dim]``, or None."""
        kv, score = ops.gemm_f32(x, self.wkv_gate).chunk(2, dim=1)
        entries, _ = ops.pools[self.ratio](
            kv,
            score,
            self.ape,
            state.kv_state,
            state.score_state,
            step.cu_seqlens,
            step.starts,
            step.slots,
        )
        picked = step.close(rope, self.ratio, entries.view(1, step.seqlen, -1))
        if picked is None:
            return None
        closed, cos, sin, first = picked
        if not self.rotate:
            closed = closed.transpose(0, 1)
            return ops.norm_rope_quant(closed, self.norm, cos, sin, first).transpose(0, 1)
        closed = ops.norm(closed.contiguous(), self.norm)
        ops.rope(
            closed.unsqueeze(2)[..., -self.rope_dim :],
            cos,
            sin,
            seqlen_offsets=0 if step.whole else first,
        )
        closed = ops.hadamard(closed)
        ops.fp4_fake_quant(closed)
        return closed


class Indexer:
    """The lightning indexer: selects each query's top compressed entries of an indexed layer.

    Its state holds the entries as FP8 rows and power-of-two scales, the layout
    ``FP8LightningIndexerFwdOp`` reads, so a decode step reads them in place. A query row is
    quantized the same way and its scale folded into its head weight, which the ReLU commutes
    with, the scale being positive. A power-of-two row scale keeps an FP4 fake-quantized row
    exact in FP8 while its block scales span at most 14 binades and none lies below 2^-30,
    ``act_quant``'s row scale being at least 2^-22; the logits then leave out only the official
    indexer's bfloat16 rounding of the scores, the weighted scores and the logits.
    """

    def __init__(self, cfg: DeepseekV4FlashConfig, ratio: int, device: torch.device) -> None:
        self.n_heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.ratio = ratio
        self.compressor = Compressor(cfg, ratio, rotate=True)
        self.weights_proj: torch.Tensor
        self.weight_scale = torch.tensor(
            [self.head_dim**-0.5 * self.n_heads**-0.5], dtype=torch.float32, device=device
        )

    def pool(
        self,
        ops: ModelOps,
        rope: RoPETable,
        x: torch.Tensor,
        step: Step | BatchStep,
        state: IndexState,
    ) -> torch.Tensor | None:
        """Pool ``x`` (``[S, dim]``) into ``state`` and return the queries' head weights,
        ``[S, n_heads]`` bfloat16, or None while no window of ``ratio`` tokens has closed. The
        pooling calls the ops of side stream 1 of ``ops.side`` and the head weights those of
        side stream 2, on those streams under a parallel fork, which ``__call__`` waits for
        before reading any of them."""
        with ops.side.on(1) as ops1:
            entries = self.compressor(ops1, rope, x, step, state.pool)
            if entries is not None:
                n = entries.shape[1]
                codes, scales, _ = ops1.act_quant(entries.view(n, self.head_dim))
                if step.whole:
                    state.codes[:, :n] = codes.view(1, n, 1, self.head_dim)
                    state.scales[:, :n] = scales.view(1, n, 1)
                else:
                    rows, flat = step.code_row(self.ratio), state.codes.view(torch.uint8)
                    flat.view(-1, self.head_dim).index_copy_(0, rows, codes.view(torch.uint8))
                    state.scales.view(-1).index_copy_(0, rows, scales.view(-1))
        if not step.has_entries(self.ratio):
            return None
        with ops.side.on(2) as ops2:
            weights = ops2.mul(ops2.gemm(x, self.weights_proj).float(), self.weight_scale)
            return weights.to(torch.bfloat16)

    def __call__(
        self,
        ops: ModelOps,
        rope: RoPETable,
        q: torch.Tensor,
        weights: torch.Tensor | None,
        step: Step | BatchStep,
        state: IndexState,
    ) -> torch.Tensor:
        """Return ``[1, S, index_topk]`` int32 indices of compressed entries, shifted to their
        keys and padded with -1, for the queries ``q`` (``[S, n_heads * head_dim]``) that the
        attention's ``indexer_wq_b`` projects from its low-rank queries, under the head
        ``weights`` that ``pool`` returned for the call into ``state``. The slots of ``state``
        are one key axis, of which each query scores the entries it may select. Where ``step``
        gives a query more than one window, the query repeats, and its first window counts."""
        seqlen = step.seqlen
        ops.side.join(2)
        if weights is None:
            ops.side.join(1)
            return torch.full(
                (1, seqlen, ops.index_topk.top_k), -1, dtype=torch.int32, device=q.device
            )
        cos, sin, _, offset = step.rope(rope)
        q = q.view(seqlen, self.n_heads, self.head_dim)
        q, weights = ops.index_query(q, weights, cos, sin, offset)
        ops.side.join(1)
        codes, scales = state.codes, state.scales
        if not step.decoding:
            width = index_rows((step.start_pos + seqlen) // self.ratio)
            codes, scales = codes[:, :width], scales[:, :width]
        first, end, shift = step.selectable(self.ratio)
        windows = first.numel() // seqlen
        if windows > 1:
            q, weights = (x.repeat_interleave(windows, 0) for x in (q, weights))
        logits = ops.index_logits(
            q.view(1, -1, self.n_heads, self.head_dim),
            codes.view(1, -1, 1, self.head_dim),
            weights,
            first.view(-1),
            end.view(-1),
            scales.view(1, -1, 1),
        )
        logits = logits.view(*first.shape, -1, 1)
        selected = ops.index_topk(logits, first, end, offset=shift)
        return selected.view(1, seqlen, windows, -1)[:, :, 0]


class Attention:
    """MQA over a sliding window plus, on compressed layers, pooled KV entries.

    Queries come from a low-rank projection; keys and values share one ``head_dim``-wide row whose
    trailing ``rope_head_dim`` dimensions carry interleaved RoPE. The output is rotated back,
    projected per group by ``wo_a`` and mixed by ``wo_b``. A call of at most 64 tokens runs ``wo_a``
    through ``BMMW8A16FwdOp`` on the checkpoint's FP8 codes and block scales; a longer call runs the
    bfloat16 batched matmul on a dequantized copy, the same weights. 64 is the most rows the W8A16
    kernel runs as one tile with K split over warpgroups. ``wq_a_kv`` stacks the rows of ``wq_a``
    and ``wkv``, which read the same input, and ``wq_b_index`` those of ``wq_b`` and
    ``indexer_wq_b``, the indexer's query projection; each layer of a pair is a row view of its
    stack. A one-token call runs one GEMM for each pair, whose output columns lie in place; a
    longer call's would be strided, so it runs the two views on one quantization of the input.

    A decode step of two tokens attends with its second token's KV row in the spare row, as its
    first token's window still holds the ring slot that row takes, and moves the row there after.

    A decode step captured in a CUDA graph runs independent work on ``ops.side``, as its kernels
    leave much of the device idle.
    """

    def __init__(self, cfg: DeepseekV4FlashConfig, layer_id: int, device: torch.device) -> None:
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.rope_head_dim
        self.window = cfg.window_size
        self.o_groups = cfg.o_groups
        self.o_rank = cfg.o_lora_rank
        self.q_rank = cfg.q_lora_rank
        self.q_width = cfg.n_heads * cfg.head_dim
        self.ratio = cfg.compress_ratios[layer_id]
        self.compressor = Compressor(cfg, self.ratio, rotate=False) if self.ratio else None
        self.indexer = Indexer(cfg, self.ratio, device) if cfg.indexed(self.ratio) else None
        self.wq_a_kv: FP8Linear
        self.wq_a: FP8Linear
        self.q_norm: torch.Tensor
        self.wq_b_index: FP8Linear | None
        self.wq_b: FP8Linear
        self.indexer_wq_b: FP8Linear | None
        self.wkv: FP8Linear
        self.kv_norm: torch.Tensor
        self.wo_a: torch.Tensor
        self.wo_a_codes: torch.Tensor
        self.wo_a_scales: torch.Tensor
        self.wo_b: FP8Linear
        self.attn_sink: torch.Tensor

    def __call__(
        self,
        ops: ModelOps,
        rope: RoPETable,
        x: torch.Tensor,
        step: Step | BatchStep,
        state: LayerState,
    ) -> torch.Tensor:
        """Attend ``x`` (``[S, dim]`` bfloat16) over ``state``, whose slots' rows are one key
        axis, and return ``[S, dim]``."""
        seqlen, parallel = step.seqlen, step.decoding
        win, rd = self.window, self.rope_dim
        one = seqlen == 1
        side = ops.side
        rows = state.kv.view(1, -1, self.head_dim)
        cos, sin, neg_sin, offset = step.rope(rope)
        entries = weights = None
        side.fork(parallel)
        if self.compressor is not None:
            with side.on(0) as ops0:
                entries = self.compressor(ops0, rope, x, step, state.pool)
        if self.indexer is not None:
            weights = self.indexer.pool(ops, rope, x, step, state.index)
        if one:
            q_kv = self.wq_a_kv(ops, x)
            q_low, kv_proj = q_kv[:, : self.q_rank], q_kv[:, self.q_rank :]
        else:
            xq = ops.act_quant(x)[:2]
        side.fork(parallel)
        with side.on(2) as ops2:
            if not one:
                kv_proj = self.wkv(ops2, xq)
            kv = kv_proj.view(seqlen, 1, self.head_dim)
            kv = ops2.norm_rope_quant(kv, self.kv_norm, cos, sin, offset)
            kv = kv.view(1, seqlen, self.head_dim)
            if step.decoding:
                rows.index_copy_(1, step.ring(self.ratio), kv)
        if not one:
            q_low = self.wq_a(ops, xq)
        qr = ops.norm(q_low, self.q_norm)
        if one and self.wq_b_index is not None:
            q_both = self.wq_b_index(ops, qr)
            q_proj, index_q = q_both[:, : self.q_width], q_both[:, self.q_width :]
        else:
            qrq = ops.act_quant(qr)[:2]
            q_proj = self.wq_b(ops, qrq)
            index_q = self.indexer_wq_b(ops, qrq) if self.indexer_wq_b is not None else None
        side.fork(parallel)
        with side.on(0) as ops0:
            q = q_proj.view(seqlen, self.n_heads, self.head_dim)
            q = ops0.norm_rope(q, None, cos, sin, offset).unsqueeze(0)

        if self.indexer is not None:
            selected = self.indexer(ops, rope, index_q, weights, step, state.index)
            used = win if step.decoding else min(step.start_pos + seqlen, win)
            window, dead = step.key_indices(self.ratio, 0).tensor_split((used,), dim=-1)
            idx = torch.cat([window, selected.unsqueeze(2), dead], dim=-1)
        else:
            width = state.kv.shape[1] - win - 1
            if step.whole:
                width = _key_slots(seqlen // self.ratio) if self.ratio else 0
            idx = step.key_indices(self.ratio, width)

        side.join(0)
        side.join(2)
        if step.whole:
            first = max(0, seqlen - win)
            slot = first % win
            head = min(win - slot, seqlen - first)
            state.kv[:, slot : slot + head] = kv[:, first : first + head]
            state.kv[:, : seqlen - first - head] = kv[:, first + head :]
            keys = kv
            if entries is not None:
                state.kv[:, win + 1 : win + 1 + entries.shape[1]] = entries
                keys = torch.cat([kv, entries], dim=1)
        else:
            if entries is not None:
                rows.index_copy_(1, step.entry_row(self.ratio), entries)
            keys = rows if step.decoding else torch.cat([kv, rows], dim=1)

        o = ops.attention(q, keys.unsqueeze(2).contiguous(), idx, attn_sink=self.attn_sink)
        settled = step.settled()
        if settled is not None:
            rows.index_copy_(1, settled, kv[:, -len(settled) :])
        ops.rope(o[..., -rd:], cos, neg_sin, seqlen_offsets=offset)
        grouped = o.view(seqlen, self.o_groups, -1).transpose(0, 1)
        projected = torch.empty(seqlen, self.o_groups, self.o_rank, dtype=o.dtype, device=o.device)
        if seqlen <= 64:
            ops.bmm_w8a16(grouped, self.wo_a_codes, self.wo_a_scales, out=projected.transpose(0, 1))
        else:
            ops.bmm(grouped, self.wo_a, out=projected.transpose(0, 1))
        return self.wo_b(ops, projected.view(seqlen, -1))


class MoE:
    """Routed MXFP4 experts plus one FP8 shared expert, with clamped SwiGLU.

    The first ``n_hash_layers`` route by a token-id table; the rest by ``score_func`` scores
    and a selection bias. The routing weights, times ``route_scale``, multiply the SwiGLU
    output before the down projection, and the shared expert joins the float32 combine. The
    input is quantized once, with UE8M0 scales that hold ``act_quant``'s powers of two exactly:
    the shared expert reads its codes, and the routed experts its rows gathered with their
    scales. A decode step captured in a CUDA graph runs independent work on ``ops.side``, as its
    kernels leave much of the device idle.
    """

    def __init__(self, cfg: DeepseekV4FlashConfig, layer_id: int) -> None:
        self.hash = layer_id < cfg.n_hash_layers
        self.gate: torch.Tensor
        self.bias: torch.Tensor | None = None
        self.tid2eid: torch.Tensor | None = None
        self.w13: torch.Tensor
        self.w13_scale: torch.Tensor
        self.w2: torch.Tensor
        self.w2_scale: torch.Tensor
        self.shared_w13: FP8Linear
        self.shared_w2: FP8Linear

    def __call__(
        self, ops: ModelOps, x: torch.Tensor, input_ids: torch.Tensor, step: Step | BatchStep
    ) -> torch.Tensor:
        """Return the MoE output for ``x`` (``[T, dim]`` bfloat16) and its ``[T]`` token ids
        in the call of ``step``."""
        parallel = step.decoding
        ops.side.fork(parallel)
        with ops.side.on(1) as ops1:
            codes, scales, _ = ops1.act_quant_e8m0(x)
        logits = ops.gemm_f32(x, self.gate)
        if self.hash:
            expert_ids = ops.embedding(input_ids, self.tid2eid)
            weights, ids = ops.route(logits, expert_ids=expert_ids)
        else:
            weights, ids = ops.route(logits, self.bias)
        ops.side.join(1)
        ops.side.fork(parallel)
        with ops.side.on(0) as ops0:
            shared = ops0.swiglu(self.shared_w13(ops0, (codes, scales.float())))
            shared = self.shared_w2(ops0, shared)
        a, metadata, inverse, a_scale, row_weights = ops.permute(
            codes, ids, hidden_scales=scales, topk_weights=weights
        )
        gate_up = ops.expert_gemm(a, a_scale, self.w13, self.w13_scale, metadata)
        hidden = ops.swiglu(gate_up, scale=row_weights)
        a, a_scale, _ = ops.act_quant_e8m0(hidden)
        expert_out = ops.expert_gemm(a, a_scale, self.w2, self.w2_scale, metadata)
        ops.side.join(0)
        return ops.unpermute(expert_out, step.ones, inverse, residual=shared)


class Block:
    """One decoder layer: mHC around attention and around the MoE, on ``hc_mult`` streams."""

    def __init__(self, cfg: DeepseekV4FlashConfig, layer_id: int, device: torch.device) -> None:
        self.layer_id = layer_id
        self.attn = Attention(cfg, layer_id, device)
        self.ffn = MoE(cfg, layer_id)
        self.attn_norm: torch.Tensor
        self.ffn_norm: torch.Tensor
        self.hc_attn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        self.hc_ffn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        self.rope: RoPETable

    def __call__(
        self,
        ops: ModelOps,
        h: torch.Tensor | MixedLater,
        input_ids: torch.Tensor,
        step: Step | BatchStep,
        state: LayerState,
    ) -> MixedLater:
        """Advance the streams ``h`` (``[1, S, hc_mult, dim]``) of the tokens ``input_ids``
        (``[1, S]``), or the previous layer's output not yet mixed into them, through this
        layer and its ``state``; its own MoE output is left for the next layer's pre step, or
        ``ops.hc_post``, to mix in."""
        seqlen, dim = step.seqlen, self.attn_norm.shape[-1]
        if isinstance(h, MixedLater):
            h, post, comb, x = ops.hc_post_pre(*h, *self.hc_attn, self.attn_norm)
        else:
            post, comb, x = ops.hc_pre(h, *self.hc_attn)
            x = ops.norm(x, self.attn_norm)
        x = self.attn(ops, self.rope, x.view(seqlen, dim), step, state)
        h, post, comb, x = ops.hc_post_pre(
            x.view(1, seqlen, dim), h, post, comb, *self.hc_ffn, self.ffn_norm
        )
        x = x.view(seqlen, dim)
        x = self.ffn(ops, x, input_ids.view(-1), step)
        return MixedLater(x.view(1, seqlen, dim), h, post, comb)


class MTPBlock:
    """The multi-token prediction (MTP) layer, the checkpoint's ``mtp.0``: from the last
    decoder layer's streams at a position and the embedding of the token after it, the streams
    whose logits draft the token after that.

    ``h_proj`` projects each ``hnorm``-normalized stream and ``e_proj`` the
    ``enorm``-normalized embedding, added to every stream, into ``block``, a decoder layer
    numbered ``n_layers``. ``hc_head`` and ``norm`` collapse its streams as the decoder's do
    theirs, for the decoder's LM head.
    """

    def __init__(self, cfg: DeepseekV4FlashConfig, device: torch.device) -> None:
        self.block = Block(cfg, cfg.n_layers, device)
        self.e_proj: FP8Linear
        self.h_proj: FP8Linear
        self.enorm: torch.Tensor
        self.hnorm: torch.Tensor
        self.norm: torch.Tensor
        self.hc_head: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    def __call__(
        self,
        ops: ModelOps,
        embeds: torch.Tensor,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        step: Step,
        state: LayerState,
    ) -> torch.Tensor:
        """The streams ``[1, S, hc_mult, dim]`` of the positions ``step`` covers, from the
        last decoder layer's streams ``h`` at them, of that shape, and the embeddings
        ``embeds`` (``[S, dim]``) of the tokens after them, ``input_ids`` (``[1, S]``)."""
        dim = h.shape[-1]
        x = self.h_proj(ops, ops.norm(h, self.hnorm).view(-1, dim)).view(h.shape)
        e = self.e_proj(ops, ops.norm(embeds, self.enorm))
        return ops.hc_post(*self.block(ops, x + e.view(1, -1, 1, dim), input_ids, step, state))
