"""DeepSeek-V4-Flash causal language model composed from TileOPs ops."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from weakref import WeakKeyDictionary

import torch

from tileops.models._causal_lm import CausalLM
from tileops.models.deepseek_v4_flash.cache import LayerState, RequestCache
from tileops.models.deepseek_v4_flash.config import DeepseekV4FlashConfig
from tileops.models.deepseek_v4_flash.layers import BatchStep, Block, ChunkStep, MTPBlock, Step
from tileops.models.deepseek_v4_flash.loader import load_weights
from tileops.models.deepseek_v4_flash.ops import ModelOps, RoPETable

__all__ = ["DeepseekV4FlashForCausalLM"]


class DeepseekV4FlashForCausalLM(CausalLM):
    """DeepSeek-V4-Flash text decoder: embedding, mHC blocks, mHC head collapse and LM head.

    A call at ``start_pos`` 0 is a prefill; a later call is a decode step. A decode phase is
    which token of the step closes each compressor's window, if any, and whether the indexers
    hold an entry.

    A decode step takes one token; with ``mtp``, up to ``DRAFTS``. The model then also builds
    and loads its MTP layer and keeps the last call's last decoder layer's streams, ``[S,
    hc_mult, dim]`` bfloat16, which ``draft`` reads. The MTP layer runs a request's
    positions as the decoder does: a draft at ``start_pos`` 0 the prefill's first positions, a
    later draft those of a decode step.

    The model runs its request in the one slot of its own ``RequestCache``.
    ``prefill_batch`` and ``decode_batch`` run the requests of a cache the caller holds.
    """

    _config_type = DeepseekV4FlashConfig
    _load_weights = staticmethod(load_weights)

    def __init__(self, config: DeepseekV4FlashConfig, *, mtp: bool = False, **options: Any) -> None:
        """Build the model for ``config``; ``options`` are ``CausalLM``'s keywords.

        Args:
            config: The model config.
            mtp: Build the multi-token prediction (MTP) layer, which the config must have,
                attending to a sliding window only.
        """
        super().__init__(config, **options)
        if mtp and config.n_mtp_layers != 1:
            raise ValueError(
                f"the model drafts with one MTP layer, the config has {config.n_mtp_layers}"
            )
        if mtp and config.compress_ratios[config.n_layers]:
            raise ValueError(
                "the MTP layer attends to a sliding window only, its compress ratio is "
                f"{config.compress_ratios[config.n_layers]}"
            )
        max_seq_len = self.max_seq_len
        self._ops = ModelOps(config, self.device)
        self._layers = [Block(config, i, self.device) for i in range(config.n_layers)]
        self._mtp = MTPBlock(config, self.device) if mtp else None
        cache = RequestCache(config, 1, max_seq_len, self.device, mtp=mtp)
        self._states = cache.states(cache.allocate())
        blocks = self._layers + ([self._mtp.block] if self._mtp is not None else [])
        self._ratios = tuple(sorted({layer.attn.ratio for layer in self._layers} - {0}))
        self._indexed_ratios = tuple(r for r in self._ratios if config.indexed(r))
        ropes: dict[bool, RoPETable] = {}
        for layer in blocks:
            compressed = layer.attn.ratio != 0
            if compressed not in ropes:
                base = config.compress_rope_theta if compressed else config.rope_theta
                ratios = self._ratios if compressed else ()
                ropes[compressed] = RoPETable(
                    config, base, compressed, max_seq_len, self.device, ratios
                )
            layer.rope = ropes[compressed]
        self._ropes = tuple({layer.rope for layer in self._layers})
        self._batch_graphs: WeakKeyDictionary[RequestCache, dict[int, tuple]] = WeakKeyDictionary()
        if self.device.type == "cuda":
            self._batch_stream = torch.cuda.Stream(self.device)
        self._embed: torch.Tensor
        self._norm: torch.Tensor
        self._head: torch.Tensor
        self._hc_head: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        if mtp:
            self._graph_lengths = tuple(range(1, self.DRAFTS + 1))
            self._step_hidden = torch.empty(
                self.DRAFTS, config.hc_mult, config.dim, dtype=torch.bfloat16, device=self.device
            )

    def _check_call(self, start_pos: int, seqlen: int) -> None:
        limit = self._graph_lengths[-1]
        if start_pos and seqlen > limit:
            raise ValueError(f"a call after position 0 got {seqlen} tokens, the most is {limit}")

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(self.config, start_pos, seqlen, self.device)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self._decode(ids, step, self._states)
        if self._mtp is not None:
            self._keep_hidden(h[0])
        return self._logits(h, rows=step.seqlen if step.start_pos else 1)

    def _decode(
        self, ids: torch.Tensor, step: Step | BatchStep, states: list[LayerState]
    ) -> torch.Tensor:
        """The last decoder layer's streams, ``[1, S, hc_mult, dim]``, of the call of ``ids``
        (``[1, S]``) at ``step``, advancing the layers' ``states``."""
        h = self._streams(ids)
        for layer, state in zip(self._layers, states, strict=False):
            h = layer(self._ops, h, ids, step, state)
        return self._ops.hc_post(*h)

    @torch.inference_mode()
    def prefill_batch(
        self,
        ids: Sequence[torch.Tensor],
        positions: Sequence[int],
        slots: Sequence[int],
        cache: RequestCache,
    ) -> torch.Tensor:
        """Run the next chunk of each of ``B`` requests, one after the other.

        However a prompt splits into chunks, ``decode_batch`` continues after it. The state of every
        other request stays as it is. A request whose chunk raises while it runs is left at
        position 0.

        Args:
            ids: Per request, its ``[S_b]`` tokens from ``positions[b]`` on.
            positions: Per request, the number of its tokens already run; 0 for a new one.
            slots: Per request, its slot in ``cache``.
            cache: The requests' decoding state.

        Returns:
            The float32 logits of each chunk's last token, ``[B, vocab_size]``.

        Raises:
            ValueError: A chunk is empty, starts at any other position or runs past the end of
                ``cache``, or a slot or the cache is one ``decode_batch`` refuses. Raised before any
                state changes.
        """
        self._check_requests([t.numel() for t in ids], positions, slots, cache)
        logits = []
        with torch.accelerator.device_index(self.device.index):
            for tokens, start, slot in zip(ids, positions, slots, strict=True):
                cache.passed[slot] = 0
                step = ChunkStep.build(self.config, start, tokens.numel(), self.device)
                row = tokens.to(self.device).view(1, -1)
                logits.append(self._logits(self._decode(row, step, cache.states(slot))))
                cache.passed[slot] = start + tokens.numel()
        return torch.cat(logits)

    def _check_requests(
        self,
        lengths: Sequence[int],
        positions: Sequence[int],
        slots: Sequence[int],
        cache: RequestCache,
    ) -> None:
        """Raise ``ValueError`` unless the requests in ``slots`` of ``cache`` continue at
        ``positions`` with ``lengths`` tokens, one or more, and the model can run ``cache``."""
        limit = cache.max_seq_len
        if not lengths or not all(lengths) or not len(lengths) == len(positions) == len(slots):
            raise ValueError(
                f"a call takes tokens, a position and a slot of each request, got {lengths} "
                f"tokens, positions {list(positions)} and slots {list(slots)}"
            )
        cache.check(slots)
        if cache.config != self.config:
            raise ValueError("the cache was built from another config than the model")
        if limit > self.max_seq_len or any(limit % r for r in self._ratios):
            raise ValueError(
                f"the cache holds {limit} tokens a request, must be at most {self.max_seq_len} "
                f"and a multiple of each of {self._ratios}"
            )
        passed = [cache.passed[slot] for slot in slots]
        if passed != list(positions):
            raise ValueError(f"the requests continue at positions {passed}, got {list(positions)}")
        end = max(p + n for p, n in zip(positions, lengths, strict=True))
        if end > limit:
            raise ValueError(f"position {end} exceeds the cache's {limit}")

    @torch.inference_mode()
    def decode_batch(
        self,
        ids: torch.Tensor,
        positions: Sequence[int],
        slots: Sequence[int],
        cache: RequestCache,
    ) -> torch.Tensor:
        """Decode one token of each of ``B`` requests in one step.

        The state of every other request, ``forward``'s included, stays as it is. With
        ``cuda_graph`` on a CUDA device, the first step of a number of requests over a cache
        captures a graph that later ones replay; the graphs of a cache share a memory pool and a
        logits buffer that are freed with it. A step that raises while it runs can be run again.

        Args:
            ids: ``[B]``, each request's token at its position.
            positions: Per request, the number of its tokens already run.
            slots: Per request, its slot in ``cache``, which holds the state of the tokens
                before it.
            cache: The requests' decoding state.

        Returns:
            The float32 logits, ``[B, vocab_size]``.

        Raises:
            ValueError: No request is given; ``ids``, ``positions`` and ``slots`` differ in length;
                a slot is given twice or holds no request; a position is not the number of the
                request's tokens already run, or lies outside ``cache``; or the cache has another
                config, is longer than the model, or has a ``max_seq_len`` that is not a multiple of
                every compression ratio. Raised before any state changes.
        """
        size = ids.numel()
        self._check_requests([1] * size, positions, slots, cache)
        by_slot = sorted(range(size), key=slots.__getitem__)
        rows = [[positions[b] for b in by_slot], [slots[b] for b in by_slot], by_slot]
        call = torch.cat([ids.to(self.device).view(1, -1), torch.tensor(rows, device=self.device)])
        graphs = self._batch_graphs.setdefault(cache, {})
        with torch.accelerator.device_index(self.device.index):
            if self.cuda_graph and size in graphs:
                graph, held, out = graphs[size]
                held.copy_(call)
                graph.replay()
                logits = out[:size].clone()
            else:
                logits = self._run_batch(call, cache)
                if self.cuda_graph and self.device.type == "cuda":
                    graph, pool = torch.cuda.CUDAGraph(), None
                    if graphs:
                        other, _, out = next(iter(graphs.values()))
                        pool = other.pool()
                    else:
                        out = logits.new_empty(cache.slots, logits.shape[1])
                    with torch.cuda.graph(graph, pool=pool, stream=self._batch_stream):
                        out[:size].copy_(self._run_batch(call, cache))
                    graphs[size] = graph, call, out
        cache.passed.update((slot, p + 1) for slot, p in zip(slots, positions, strict=True))
        return logits

    def _run_batch(self, call: torch.Tensor, cache: RequestCache) -> torch.Tensor:
        """The logits of a step over ``cache``, one row a token of ``call``, int64 ``[4, B]``: the
        tokens, then the positions, the slots and the token of each row the layers run."""
        ids, starts, slots, order = call.unbind()
        step = BatchStep(self.config, cache.layers, starts.int(), slots.int(), self._ropes)
        h = self._decode(ids[order].view(1, -1), step, cache.layers)
        return self._logits(h.index_copy(1, order, h), rows=step.seqlen)

    def _draft(
        self, ids: torch.Tensor, step: Step, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the MTP layer's logits for ``ids`` (``[1, S]``) at ``step``'s positions.

        ``rows`` holds the decoder's last-layer streams at those positions; it defaults to the
        leading rows of ``_step_hidden``."""
        ops = self._ops
        rows = self._step_hidden[: ids.shape[1]] if rows is None else rows
        embeds = ops.embedding(ids[0], self._embed)
        h = self._mtp(ops, embeds, rows.unsqueeze(0), ids, step, self._states[-1])
        return self._logits(h, self._mtp)

    def _phase(self, step: Step) -> tuple[int | bool | None, ...]:
        """For each compression ratio, which token of ``step`` closes a window, if any, then
        for each indexed ratio, whether the indexer holds an entry."""
        return tuple(step.closing(r) for r in self._ratios) + tuple(
            step.has_entries(r) for r in self._indexed_ratios
        )

    def _draft_phase(self, step: Step) -> tuple[()]:
        """Every draft of a length takes one path: the MTP layer has no compressor."""
        return ()

    def _streams(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The ``hc_mult`` residual streams ``[1, S, hc_mult, dim]`` the layers take for
        ``input_ids`` (``[1, S]`` on ``device``): copies of each token's embedding."""
        x = self._ops.embedding(input_ids, self._embed)
        return x.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

    def _logits(self, h: torch.Tensor, mtp: MTPBlock | None = None, rows: int = 1) -> torch.Tensor:
        """The float32 logits ``[rows, vocab_size]`` of the last ``rows`` tokens of the layers'
        output streams ``h``, collapsed by the mHC head and final norm, the MTP layer's if given."""
        hc_head, norm = (self._hc_head, self._norm) if mtp is None else (mtp.hc_head, mtp.norm)
        x = self._ops.hc_head(h[0, -rows:].contiguous(), *hc_head)
        return self._ops.gemm_f32(self._ops.norm(x, norm), self._head)
