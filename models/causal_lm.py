"""The request bookkeeping, decode-step CUDA graphs and greedy generation every model here
shares, and the linear layer of its FP8 checkpoints."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Hashable, Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Self

import torch

__all__ = ["CausalLM", "FP8Linear", "MixedLater", "SideStreams", "indexed_device"]


class CausalLM:
    """A decoder on one device that advances one request at a time.

    A subclass sets ``config_type`` (with ``from_hf``), ``load_weights``, ``ops`` (with
    ``argmax``) and ``layers``, and implements ``_step(start_pos, seqlen)``, the index metadata
    of a call, and ``_run(ids, step)``, the float32 logits ``[1, vocab_size]`` of the last of
    ``ids`` (``[1, S]`` on ``device``).

    With ``cuda_graph`` on a CUDA device, a decode step (one token at ``start_pos > 0``)
    replays the CUDA graph of its phase (``_phase``), which the phase's first decode step
    captures; ``moved_to`` rewrites the captured step's tensors in place for each position, so
    the weights and the decoding state must keep the addresses the graphs captured. A subclass
    whose ``_run`` serves continuing calls of a few tokens the same way lists their lengths in
    ``graph_lengths``; their graphs are captured and replayed per length and phase.

    A model built with a multi-token prediction (MTP) layer, ``mtp``, keeps the hidden states
    of its last call's tokens that the layer reads, ``hidden``, one row per token: a continuing
    call of a length in ``graph_lengths`` writes them into the first rows of ``_step_hidden``,
    a buffer of the subclass's that the call's graphs capture, any other call keeps its own.
    It implements ``_draft(ids, step, rows)``, the MTP layer's float32 logits ``[1,
    vocab_size]`` of the last of ``ids`` over the positions of ``step``, whose hidden states
    are ``rows``, which :meth:`draft` runs; with ``draft_graphs``, a draft from the first
    position of a call that wrote ``_step_hidden`` replays a graph as that call does, ``rows``
    then left to ``_draft``.
    """

    config_type: ClassVar[Any]
    load_weights: ClassVar[Callable[[Any, Path], None]]
    config: Any
    max_seq_len: int
    ops: Any
    device: torch.device
    layers: list[Any]
    cuda_graph: bool
    graph_lengths: tuple[int, ...] = (1,)
    _next_pos: int | None = None
    mtp: Any = None
    hidden: torch.Tensor
    _step_hidden: torch.Tensor
    draft_graphs: bool = False
    # First position and length of the request's last call; it ran if _next_pos follows it.
    _call: tuple[int, int] | None = None
    # Position the MTP layer drafts from next.
    _draft_pos: int = 0
    _graphs: dict[Hashable, tuple[torch.cuda.CUDAGraph, torch.Tensor]] | None = None
    _graph_pool: tuple[int, int]
    _graph_stream: torch.cuda.Stream
    # Per run and call length, the input and the step its graphs captured.
    _graph_ids: dict[Hashable, torch.Tensor]
    _graph_step: dict[Hashable, Any]

    def __init__(
        self,
        config: Any,
        *,
        device: torch.device | str = "cuda",
        max_seq_len: int = 4096,
        cuda_graph: bool = True,
    ) -> None:
        """Hold ``config`` on ``device``, a device without an index meaning the current one, for
        requests of up to ``max_seq_len`` tokens."""
        self.config = config
        self.max_seq_len = max_seq_len
        self.device = indexed_device(device)
        self.cuda_graph = cuda_graph

    @classmethod
    def from_pretrained(cls, path: str | Path, **options: Any) -> Self:
        """Load a Hugging Face checkpoint directory: ``config.json`` and ``safetensors``
        shards. ``options`` are the constructor's keywords."""
        path = Path(path)
        with open(path / "config.json") as f:
            model = cls(cls.config_type.from_hf(json.load(f)), **options)
        cls.load_weights(model, path)
        return model

    def reset(self) -> None:
        """End the request; the next call must start at position 0."""
        self._next_pos, self._call, self._draft_pos = None, None, 0

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        """Check that ``input_ids`` (``[1, S]``) is one request's tokens from ``start_pos``: 0
        resets and starts a new request, any later position must be the number of tokens
        already passed; then record the call. Returns ``S``."""
        batch, seqlen = input_ids.shape
        if batch != 1:
            raise ValueError(f"forward runs one request, got a batch of {batch}")
        if seqlen == 0:
            raise ValueError("forward takes at least one token")
        if start_pos + seqlen > self.max_seq_len:
            raise ValueError(
                f"position {start_pos + seqlen} exceeds max_seq_len {self.max_seq_len}"
            )
        self._check_call(start_pos, seqlen)
        if start_pos == 0:
            self.reset()
        elif self._next_pos is None:
            raise ValueError("a call at start_pos > 0 needs a prefill at start_pos 0 first")
        elif start_pos != self._next_pos:
            raise ValueError(f"the request continues at position {self._next_pos}, got {start_pos}")
        self._call = start_pos, seqlen
        self._draft_pos = min(self._draft_pos, start_pos)
        if self.mtp is not None:
            self.hidden = self._step_hidden
        return seqlen

    def _check_call(self, start_pos: int, seqlen: int) -> None:
        """Raise if the decoder or the MTP layer cannot run ``seqlen`` tokens at ``start_pos``;
        the default accepts every call."""

    def _keep_hidden(self, hidden: torch.Tensor) -> None:
        """Keep the call's ``hidden`` states, one row per token, for :meth:`draft`."""
        start_pos, seqlen = self._call
        if start_pos and seqlen in self.graph_lengths:
            self._step_hidden[:seqlen].copy_(hidden)
        else:
            self.hidden = hidden

    def _phase(self, step: Any) -> Hashable:
        """The host-side branches the decode step ``step`` takes; none by default."""
        return ()

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Run ``input_ids`` (``[1, S]``) from ``start_pos`` with ``device`` current; return the
        float32 logits of its last token, ``[1, vocab_size]``."""
        return self._forward(input_ids, start_pos)[-1:]

    __call__ = forward

    def _forward(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Run the call; return what ``_run`` returns for it."""
        seqlen = self._continue(input_ids, start_pos)
        ids = input_ids.to(self.device)
        graphed = self.cuda_graph and self.device.type == "cuda" and start_pos > 0
        with torch.accelerator.device_index(self.device.index):
            if graphed and seqlen in self.graph_lengths:
                logits = self._replay(ids, start_pos)
            else:
                logits = self._run(ids, self._step(start_pos, seqlen))
        self._next_pos = start_pos + seqlen
        return logits

    def _replay(
        self,
        ids: torch.Tensor,
        start_pos: int,
        run: Callable[[torch.Tensor, Any], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """What ``run`` (``_run`` unless given) returns for the continuing call of ``ids``
        (``[1, S]``) at ``start_pos``, replayed from the graph of the run, its length and its
        phase. A phase's first call runs eagerly on a step of its own, so the captured step
        derives anything it caches inside the capture."""
        run = run or self._run
        key = run.__name__, ids.shape[1]
        if self._graphs is None:
            self._graphs = {}
            self._graph_pool = torch.cuda.graph_pool_handle()
            self._graph_stream = torch.cuda.Stream(self.device)
            self._graph_ids, self._graph_step = {}, {}
        if key not in self._graph_ids:
            self._graph_ids[key] = torch.empty_like(ids)
            self._graph_step[key] = self._step(start_pos, ids.shape[1])
        self._graph_ids[key].copy_(ids)
        step = self._graph_step[key].moved_to(start_pos)
        phase = *key, self._phase(step)
        if phase in self._graphs:
            graph, logits = self._graphs[phase]
            graph.replay()
            return logits.clone()
        logits = run(ids, self._step(start_pos, ids.shape[1]))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool, stream=self._graph_stream):
            out = run(self._graph_ids[key], step)
        self._graphs[phase] = graph, out
        return logits

    @torch.inference_mode()
    def draft(self, next_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Run the MTP layer over positions ``start_pos`` to ``start_pos + S - 1`` of the last
        call; return the float32 logits ``[1, vocab_size]`` drafting the token after the last
        of ``next_ids``.

        ``next_ids`` (``[1, S]``) holds the token after each position: the request's next
        tokens, the last one chosen from the logits of the position before it. The MTP layer
        keeps its own decoding state, so it runs a request's positions in order, from 0, each
        once, in calls the decoder could run; the positions of a call it does not run before
        the next call are past.
        """
        if self.mtp is None:
            raise ValueError("the model was built without its MTP layer (mtp=False)")
        batch, seqlen = next_ids.shape
        if batch != 1 or seqlen == 0:
            raise ValueError(f"draft runs one request's tokens, got shape {tuple(next_ids.shape)}")
        if self._call is None or self._next_pos != sum(self._call):
            raise ValueError("draft follows a call of the request")
        if start_pos != self._draft_pos:
            raise ValueError(
                f"the MTP layer continues at position {self._draft_pos}, got {start_pos}"
            )
        first, length = self._call
        if start_pos < first or start_pos + seqlen > first + length:
            raise ValueError(
                f"the last call ran positions {first} to {first + length - 1}, the draft "
                f"positions {start_pos} to {start_pos + seqlen - 1}"
            )
        self._check_call(start_pos, seqlen)
        ids = next_ids.to(self.device)
        graphed = (
            self.draft_graphs
            and self.cuda_graph
            and self.device.type == "cuda"
            and start_pos == first > 0
            and length in self.graph_lengths
        )
        with torch.accelerator.device_index(self.device.index):
            if graphed:
                logits = self._replay(ids, start_pos, self._draft)
            else:
                rows = self.hidden[start_pos - first : start_pos - first + seqlen]
                logits = self._draft(ids, self._step(start_pos, seqlen), rows)
        self._draft_pos = start_pos + seqlen
        return logits

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        eos_token_id: int | Sequence[int] | None = None,
        **inputs: Any,
    ) -> list[int]:
        """Greedily extend one prompt by up to ``max_new_tokens`` tokens; stops after an EOS
        token (``config.eos_token_id`` unless given) or once prompt and new tokens fill
        ``max_seq_len``. ``inputs`` are the keywords of the prompt's call to ``forward``, such
        as a multimodal model's images."""
        _, logits, budget, eos_ids = self._prefill(prompt_ids, max_new_tokens, eos_token_id, inputs)
        pos = len(prompt_ids)
        out: list[int] = []
        for _ in range(budget):
            with torch.accelerator.device_index(self.device.index):
                nxt = self.ops.argmax(logits)
            token = int(nxt.item())
            out.append(token)
            if token in eos_ids or len(out) == budget:
                break
            logits = self.forward(nxt.view(1, 1), pos)
            pos += 1
        return out

    def _prefill(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None,
        inputs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, int, set[int]]:
        """Start a greedy generation: run the prompt (``inputs`` its call's keywords); return
        it as IDs ``[1, P]``, its last token's logits, how many tokens may follow it and the
        EOS token IDs, ``config.eos_token_id`` unless given."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        eos = self.config.eos_token_id if eos_token_id is None else eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
        prompt = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        logits = self.forward(prompt, 0, **inputs)
        budget = min(max_new_tokens, self.max_seq_len - prompt.shape[1])
        return prompt, logits, budget, eos_ids


def indexed_device(device: torch.device | str) -> torch.device:
    """``device`` with an index: a device without one takes the current device's."""
    device = torch.device(device)
    if device.index is None:
        return torch.device(device.type, torch.accelerator.current_device_index())
    return device


class MixedLater(NamedTuple):
    """A block's output not yet mixed into the mHC streams: the arguments of
    ``HyperConnectionPostFwdOp``, which the next block's pre step can take in one seam op."""

    x: torch.Tensor
    residual: torch.Tensor
    post_layer_mix: torch.Tensor
    comb_res_mix: torch.Tensor


class FP8Linear:
    """A dense linear layer: FP8 e4m3 weight ``[N, K]`` and float32 128x128 block scales."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self.weight = weight
        self.scale = scale

    def __call__(
        self, ops: Any, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Return ``x @ weight^T`` in bfloat16 for 2-D bfloat16 ``x``, which is quantized as
        ``ops.act_quant`` does, or for the codes and float32 scales of that quantization, which
        layers reading one input share."""
        q, s = ops.act_quant(x)[:2] if isinstance(x, torch.Tensor) else x
        return ops.gemm_fp8(q, self.weight, s, self.scale)

    def rows(self, start: int, stop: int) -> FP8Linear:
        """The layer of output rows ``[start, stop)``, viewing this one's weight and scales;
        ``start`` must open a 128-row scale block, as the loader's stacking ensures, so the
        view's scales are its own."""
        return FP8Linear(self.weight[start:stop], self.scale[start // 128 : -(-stop // 128)])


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
