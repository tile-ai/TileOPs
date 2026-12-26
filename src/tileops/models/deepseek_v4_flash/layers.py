"""DeepSeek-V4-Flash blocks composed from TileOPs ops: attention with KV compression, MoE, mHC.

Each layer holds its weights as tensors on one device, in the layouts the ops read, and the
decoding state of one request, allocated once on that device. A request starting at position 0
needs no clearing: no row an earlier request left in the state reaches a call's output.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import torch

from tileops.models._components.fp8_linear import FP8Linear
from tileops.models._components.hyper_connection import MixedLater
from tileops.models.deepseek_v4_flash.config import DeepseekV4FlashConfig
from tileops.models.deepseek_v4_flash.ops import ModelOps, RoPETable

__all__ = ["Attention", "Block", "Compressor", "Indexer", "MTPBlock", "MoE", "Step"]


@dataclasses.dataclass(frozen=True)
class Step:
    """The index metadata of one forward call on one device, shared by its layers.

    ``window`` holds each query's sliding-window keys, int32, -1 where none: token positions in a
    prefill, ``[S, min(S, window_size)]``, cache rows in a decode step of one or two tokens,
    ``[S, window_size]``. ``offset`` is where the compressed entries start among a layer's keys:
    after the prompt in a prefill, after the ring and its spare row in a decode step.
    ``cu_seqlens`` and ``slots`` are the int32 ``[0, S]`` and ``[0]`` the pooling ops read;
    ``starts``, int32 ``[start_pos]``, is the position the pooling ops, the RoPE offsets,
    ``closed`` and the cache writes read.
    ``ones``, float32 ``[S, n_activated_experts]``, are the weights the MoE's unpermute applies
    to routed rows its SwiGLU has already weighted. Past telling a prefill from a decode step,
    a layer branches on ``start_pos`` only through ``closing`` and ``has_entries`` and reads the
    position from the step's tensors, so a decode step moved in place to a position where those
    two answer the same serves a CUDA graph captured earlier.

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
            idx = (pos - win + 1).clamp(min=0) + torch.arange(min(seqlen, win), device=device)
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
        closed."""

        def derive() -> torch.Tensor:
            idx = torch.arange(width, dtype=torch.int32, device=self.window.device)
            closed = self.closed(ratio).view(-1, 1)
            entries = torch.where(idx < closed, idx + self.offset, -1)
            return torch.cat([self.window, entries], dim=-1).view(1, self.seqlen, 1, -1)

        return self._once(("key_indices", ratio, width), derive)

    def ring(self) -> torch.Tensor:
        """``[S]`` int64: the cache row each token of a decode step takes while its queries
        attend, the first token's window ring slot, the second token's the spare row after the
        ring."""

        def derive() -> torch.Tensor:
            win = self.window.shape[-1]
            first = torch.arange(self.seqlen, device=self.window.device) == 0
            return torch.where(first, self.starts % win, win).long()

        return self._once(("ring",), derive)

    def settled(self) -> torch.Tensor:
        """``[1]`` int64: the window ring slot of a two-token decode step's second token,
        which takes its row from the spare row once the queries have attended."""
        win = self.window.shape[-1]
        return self._once(("settled",), lambda: ((self.starts + 1) % win).long())

    def entry_row(self, ratio: int, base: int = 0) -> torch.Tensor:
        """``[1]`` int64: ``base`` plus the index of the compressed entry of ``ratio`` that
        holds a decode step's first token, the cache row of the entry the step's closing token,
        if any, writes."""
        return self._once(("entry_row", ratio, base), lambda: (self.starts // ratio + base).long())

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


class Compressor:
    """Pools every ``ratio`` tokens of a request's KV into one compressed entry.

    An indexed ratio pools overlapping windows of twice the ratio. ``rotate`` marks the indexer's
    compressor, whose entries are Hadamard-rotated and FP4 fake-quantized; the attention
    compressor's entries are FP8 fake-quantized outside their trailing RoPE dimensions.
    """

    def __init__(
        self,
        cfg: DeepseekV4FlashConfig,
        ratio: int,
        head_dim: int,
        rotate: bool,
        device: torch.device,
    ) -> None:
        windows = 2 if cfg.indexed(ratio) else 1
        self.ratio = ratio
        self.rotate = rotate
        self.rope_dim = cfg.rope_head_dim
        self.width = windows * head_dim
        self.wkv_gate: torch.Tensor
        self.ape: torch.Tensor
        self.norm: torch.Tensor
        shape = (1, windows * ratio, self.width)
        self.kv_state = torch.zeros(shape, dtype=torch.float32, device=device)
        self.score_state = torch.zeros(shape, dtype=torch.float32, device=device)

    def __call__(
        self, ops: ModelOps, rope: RoPETable, x: torch.Tensor, step: Step
    ) -> torch.Tensor | None:
        """Pool ``x`` (``[S, dim]``) and return the entries of the windows it closes,
        ``[1, n, head_dim]``, or None."""
        projected = ops.gemm_f32(x, self.wkv_gate)
        kv, score = projected[:, : self.width], projected[:, self.width :]
        entries, _ = ops.pools[self.ratio](
            kv,
            score,
            self.ape,
            self.kv_state,
            self.score_state,
            step.cu_seqlens,
            step.starts,
            step.slots,
        )
        ratio, start_pos = self.ratio, step.start_pos
        if start_pos == 0:
            n = step.seqlen // ratio
            if n == 0:
                return None
            closed = entries.view(1, step.seqlen, -1)[:, ratio - 1 : n * ratio : ratio]
            first = 0 if self.rotate else step.starts
            cos, sin = rope.entries[ratio]
        else:
            last = step.closing(ratio)
            if last is None:
                return None
            closed = entries.view(1, step.seqlen, -1)[:, last : last + 1]
            first = step.starts + (last + 1 - ratio)
            cos, sin = rope.cos, rope.sin
        if not self.rotate:
            closed = closed.transpose(0, 1)
            return ops.norm_rope_quant(closed, self.norm, cos, sin, first).transpose(0, 1)
        closed = ops.norm(closed.contiguous(), self.norm)
        ops.rope(
            closed.unsqueeze(2)[..., -self.rope_dim :],
            cos,
            sin,
            seqlen_offsets=first,
        )
        closed = ops.hadamard(closed)
        ops.fp4_fake_quant(closed)
        return closed


class Indexer:
    """The lightning indexer: selects each query's top compressed entries of an indexed layer.

    ``cache`` holds the entries as FP8 e4m3 rows, ``[1, n, 1, index_head_dim]``, and
    ``cache_scale`` their power-of-two scales, ``[1, n, 1]``, the layout
    ``FP8LightningIndexerFwdOp`` reads, so a decode step reads it in place; ``n`` is
    ``_keys(max_entries)``. A query row is quantized the same way and its scale folded into its
    head weight, which the ReLU commutes with, the scale being positive. A power-of-two row
    scale keeps an FP4 fake-quantized row exact in FP8 while its block scales span at most 14
    binades and none lies below 2^-30, ``act_quant``'s row scale being at least 2^-22; the
    logits then leave out only the official indexer's bfloat16 rounding of the scores, the
    weighted scores and the logits.
    """

    def __init__(
        self, cfg: DeepseekV4FlashConfig, ratio: int, max_entries: int, device: torch.device
    ) -> None:
        self.n_heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.ratio = ratio
        self.compressor = Compressor(cfg, ratio, self.head_dim, rotate=True, device=device)
        self.weights_proj: torch.Tensor
        self.weight_scale = torch.tensor(
            [self.head_dim**-0.5 * self.n_heads**-0.5], dtype=torch.float32, device=device
        )
        rows = self._keys(max_entries)
        self.cache = torch.zeros(
            1, rows, 1, self.head_dim, dtype=torch.float8_e4m3fn, device=device
        )
        self.cache_scale = torch.zeros(1, rows, 1, dtype=torch.float32, device=device)

    @staticmethod
    def _keys(entries: int) -> int:
        """``entries`` rounded up to a multiple of four, the key counts the op's
        warp-specialized kernel takes."""
        return -(-entries // 4) * 4

    def pool(
        self, ops: ModelOps, rope: RoPETable, x: torch.Tensor, step: Step
    ) -> torch.Tensor | None:
        """Pool ``x`` (``[S, dim]``) into ``cache`` and ``cache_scale`` and return the queries'
        head weights, ``[S, n_heads]`` bfloat16, or None while no window of ``ratio`` tokens has
        closed. The pooling calls the ops of side stream 1 of ``ops.side`` and the head weights
        those of side stream 2, on those streams under a parallel fork, which ``__call__`` waits
        for before reading any of them."""
        with ops.side.on(1) as ops1:
            entries = self.compressor(ops1, rope, x, step)
            if entries is not None:
                n = entries.shape[1]
                codes, scales, _ = ops1.act_quant(entries.view(n, self.head_dim))
                if step.start_pos == 0:
                    self.cache[:, :n] = codes.view(1, n, 1, self.head_dim)
                    self.cache_scale[:, :n] = scales.view(1, n, 1)
                else:
                    slot = step.entry_row(self.ratio)
                    codes = codes.view(torch.uint8).view(1, 1, 1, self.head_dim)
                    self.cache.view(torch.uint8).index_copy_(1, slot, codes)
                    self.cache_scale.index_copy_(1, slot, scales.view(1, 1, 1))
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
        step: Step,
    ) -> torch.Tensor:
        """Return ``[1, S, index_topk]`` int32 indices of compressed entries, shifted by
        ``step.offset`` and padded with -1, for the queries ``q`` (``[S, n_heads *
        head_dim]``) that the attention's ``indexer_wq_b`` projects from its low-rank
        queries, under the head ``weights`` that ``pool`` returned for the call."""
        start_pos, seqlen = step.start_pos, step.seqlen
        ops.side.join(2)
        if weights is None:
            ops.side.join(1)
            return torch.full(
                (1, seqlen, ops.index_topk.top_k), -1, dtype=torch.int32, device=q.device
            )
        q, weights = ops.index_query(
            q.view(seqlen, self.n_heads, self.head_dim), weights, rope.cos, rope.sin, step.starts
        )
        ops.side.join(1)
        width = self._keys(seqlen // self.ratio) if start_pos == 0 else self.cache.shape[1]
        logits = ops.index_logits(
            q.view(1, seqlen, self.n_heads, self.head_dim),
            self.cache[:, :width],
            weights,
            step.first_entries().view(-1),
            step.closed(self.ratio).view(-1),
            self.cache_scale[:, :width],
        )
        first, closed = step.first_entries(), step.closed(self.ratio)
        return ops.index_topk(logits, first, closed, offset=step.offset).squeeze(2)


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

    ``kv_cache`` holds the window ring, one spare row and the compressed entries. A decode step
    of two tokens attends with its second token's KV row in the spare row, as its first token's
    window still holds the ring slot that row takes, and moves the row there after.

    A decode step captured in a CUDA graph, whose kernels leave much of the device idle, runs
    work beside its chain of projections and index selection on ``ops.side``: the compressor, the
    indexer's pooling and its head weights from the input, the normalization, rotation and
    quantization of the KV rows, whose projection a step of two tokens also runs there, and the
    normalization and rotation of the queries. Any other call runs them in turn.
    """

    def __init__(
        self, cfg: DeepseekV4FlashConfig, layer_id: int, max_seq_len: int, device: torch.device
    ) -> None:
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.rope_head_dim
        self.window = cfg.window_size
        self.o_groups = cfg.o_groups
        self.o_rank = cfg.o_lora_rank
        self.q_rank = cfg.q_lora_rank
        self.q_width = cfg.n_heads * cfg.head_dim
        self.ratio = cfg.compress_ratios[layer_id]
        self.max_entries = max_seq_len // self.ratio if self.ratio else 0
        self.compressor = (
            Compressor(cfg, self.ratio, self.head_dim, rotate=False, device=device)
            if self.ratio
            else None
        )
        self.indexer = (
            Indexer(cfg, self.ratio, self.max_entries, device) if cfg.indexed(self.ratio) else None
        )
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
        self.kv_cache = torch.zeros(
            1,
            self.window + 1 + self.max_entries,
            self.head_dim,
            dtype=torch.bfloat16,
            device=device,
        )

    def __call__(self, ops: ModelOps, rope: RoPETable, x: torch.Tensor, step: Step) -> torch.Tensor:
        """Attend ``x`` (``[S, dim]`` bfloat16) and return ``[S, dim]``."""
        seqlen, start_pos = step.seqlen, step.start_pos
        win, rd = self.window, self.rope_dim
        one = seqlen == 1
        parallel = start_pos > 0
        side = ops.side
        entries = weights = None
        side.fork(parallel)
        if self.compressor is not None:
            with side.on(0) as ops0:
                entries = self.compressor(ops0, rope, x, step)
        if self.indexer is not None:
            weights = self.indexer.pool(ops, rope, x, step)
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
            kv = ops2.norm_rope_quant(kv, self.kv_norm, rope.cos, rope.sin, step.starts)
            kv = kv.view(1, seqlen, self.head_dim)
            if start_pos:
                self.kv_cache.index_copy_(1, step.ring(), kv)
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
            q = ops0.norm_rope(q, None, rope.cos, rope.sin, step.starts).unsqueeze(0)

        if self.indexer is not None:
            selected = self.indexer(ops, rope, index_q, weights, step)[0]
            idx = torch.cat([step.window, selected], dim=-1).view(1, seqlen, 1, -1)
        elif self.ratio:
            width = seqlen // self.ratio if start_pos == 0 else self.max_entries
            idx = step.key_indices(self.ratio, width)
        else:
            idx = step.window.view(1, seqlen, 1, -1)

        side.join(0)
        side.join(2)
        if start_pos == 0:
            first = max(0, seqlen - win)
            slot = first % win
            head = min(win - slot, seqlen - first)
            self.kv_cache[:, slot : slot + head] = kv[:, first : first + head]
            self.kv_cache[:, : seqlen - first - head] = kv[:, first + head :]
            keys = kv
            if entries is not None:
                self.kv_cache[:, win + 1 : win + 1 + entries.shape[1]] = entries
                keys = torch.cat([kv, entries], dim=1)
        else:
            if entries is not None:
                self.kv_cache.index_copy_(1, step.entry_row(self.ratio, win + 1), entries)
            keys = self.kv_cache

        o = ops.attention(q, keys.unsqueeze(2).contiguous(), idx, attn_sink=self.attn_sink)
        if start_pos and seqlen == 2:
            self.kv_cache.index_copy_(1, step.settled(), kv[:, 1:])
        ops.rope(o[..., -rd:], rope.cos, rope.neg_sin, seqlen_offsets=step.starts)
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
    scales. A decode step captured in a CUDA graph quantizes the input on one side stream while
    the router scores it, then runs the shared expert on another beside the routed experts.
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
        self, ops: ModelOps, x: torch.Tensor, input_ids: torch.Tensor, step: Step
    ) -> torch.Tensor:
        """Return the MoE output for ``x`` (``[T, dim]`` bfloat16) and its ``[T]`` token ids
        in the call of ``step``."""
        parallel = step.start_pos > 0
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

    def __init__(
        self, cfg: DeepseekV4FlashConfig, layer_id: int, max_seq_len: int, device: torch.device
    ) -> None:
        self.layer_id = layer_id
        self.attn = Attention(cfg, layer_id, max_seq_len, device)
        self.ffn = MoE(cfg, layer_id)
        self.attn_norm: torch.Tensor
        self.ffn_norm: torch.Tensor
        self.hc_attn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        self.hc_ffn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        self.rope: RoPETable

    def __call__(
        self, ops: ModelOps, h: torch.Tensor | MixedLater, input_ids: torch.Tensor, step: Step
    ) -> MixedLater:
        """Advance the streams ``h`` (``[1, S, hc_mult, dim]``) of the tokens ``input_ids``
        (``[1, S]``), or the previous layer's output not yet mixed into them, through this
        layer; its own MoE output is left for the next layer's pre step, or ``ops.hc_post``, to
        mix in."""
        seqlen, dim = step.seqlen, self.attn_norm.shape[-1]
        if isinstance(h, MixedLater):
            h, post, comb, x = ops.hc_post_pre(*h, *self.hc_attn, self.attn_norm)
        else:
            post, comb, x = ops.hc_pre(h, *self.hc_attn)
            x = ops.norm(x, self.attn_norm)
        x = self.attn(ops, self.rope, x.view(seqlen, dim), step)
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

    def __init__(self, cfg: DeepseekV4FlashConfig, max_seq_len: int, device: torch.device) -> None:
        self.block = Block(cfg, cfg.n_layers, max_seq_len, device)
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
    ) -> torch.Tensor:
        """The streams ``[1, S, hc_mult, dim]`` of the positions ``step`` covers, from the
        last decoder layer's streams ``h`` at them, of that shape, and the embeddings
        ``embeds`` (``[S, dim]``) of the tokens after them, ``input_ids`` (``[1, S]``)."""
        dim = h.shape[-1]
        x = self.h_proj(ops, ops.norm(h, self.hnorm).view(-1, dim)).view(h.shape)
        e = self.e_proj(ops, ops.norm(embeds, self.enorm))
        return ops.hc_post(*self.block(ops, x + e.view(1, -1, 1, dim), input_ids, step))
