"""The request bookkeeping, decode-step CUDA graphs and greedy generation every model here
shares."""

from __future__ import annotations

import abc
import json
from collections.abc import Callable, Hashable, Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Self

import torch

from tileops.models._loader import read_checkpoint

__all__ = ["CausalLM", "indexed_device"]


class CausalLM(abc.ABC):
    """A decoder on one device that advances one request at a time. A call or draft that raises
    while it runs ends the request, as it may have changed part of the decoding state.

    A subclass sets ``_config_type`` (with ``from_hf``), ``_load_weights``, ``_ops`` (with
    ``argmax``) and ``_layers``, and implements ``_step`` and ``_run``.

    With ``cuda_graph`` on a CUDA device, a decode step (one token at ``start_pos > 0``)
    replays the CUDA graph of its phase (``_phase``), which the phase's first decode step
    captures; ``moved_to`` rewrites the captured step's tensors in place for each position, so
    the weights and the decoding state must keep the addresses the graphs captured. A subclass
    whose ``_run`` serves continuing calls of a few tokens the same way lists their lengths in
    ``_graph_lengths``; their graphs are captured and replayed per length and phase.

    A model built with a multi-token prediction (MTP) layer, ``_mtp``, keeps the hidden states
    of its last call's tokens that the layer reads, ``_hidden``, one row per token: a continuing
    call of a length in ``_graph_lengths`` writes them into the first rows of ``_step_hidden``,
    a buffer of the subclass's that the call's graphs capture, any other call keeps its own.
    It implements ``_draft(ids, step, rows)``, the MTP layer's float32 logits ``[1,
    vocab_size]`` of the last of ``ids`` over the positions of ``step``, whose hidden states
    are ``rows``, which ``draft`` runs; a draft from the first position of a call that
    wrote ``_step_hidden`` replays the graph of its length and ``_draft_phase``, ``rows`` then
    left to ``_draft``. Its continuing calls of up to ``DRAFTS`` tokens, the last chosen token
    and its draft, return every token's logits from ``_run``, and the call after one may start
    after any of its tokens, rolling back the rest, the MTP layer's drafts of them included.
    ``speculate`` then decodes greedily with a draft a step.
    """

    DRAFTS: ClassVar[int] = 2

    _config_type: ClassVar[Any]
    _load_weights: ClassVar[Callable[[Any, Iterable[tuple[str, torch.Tensor]]], None]]
    config: Any
    max_seq_len: int
    _ops: Any
    device: torch.device
    _layers: list[Any]
    cuda_graph: bool
    _graph_lengths: tuple[int, ...] = (1,)
    _next_pos: int | None = None
    _mtp: Any = None
    _hidden: torch.Tensor
    _step_hidden: torch.Tensor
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
        """Hold ``config`` on ``device`` for requests of up to ``max_seq_len`` tokens.

        Args:
            config: The model config.
            device: The device to run on; one without an index means the current one.
            max_seq_len: The most tokens a request may hold.
            cuda_graph: Replay continuing calls (``start_pos > 0``) of the lengths the model
                captures from CUDA graphs on a CUDA device.
        """
        self.config = config
        self.max_seq_len = max_seq_len
        self.device = indexed_device(device)
        self.cuda_graph = cuda_graph

    @classmethod
    def from_pretrained(cls, path: str | Path, **options: Any) -> Self:
        """Load a Hugging Face checkpoint directory.

        Reads ``config.json`` and the ``safetensors`` shards, which needs the ``tileops[models]``
        extra. ``options`` are the constructor's keywords.

        Args:
            path: The checkpoint directory.

        Returns:
            The model with its weights loaded.
        """
        path = Path(path)
        with open(path / "config.json") as f:
            model = cls(cls._config_type.from_hf(json.load(f)), **options)
        model.load_weights(read_checkpoint(path))
        return model

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Fill the model from Hugging Face checkpoint tensors, once, before the model runs.

        A tensor already on the model's device is kept, not copied: its storage must not be
        overwritten or freed.

        Args:
            weights: ``(name, tensor)`` pairs, named as stored, in any order.

        Raises:
            ValueError: A tensor has no place in the model, is given twice, or is needed
                and not given.
        """
        self._load_weights(self, weights)

    def reset(self) -> None:
        """End the request; the next call must start at position 0."""
        self._next_pos, self._call, self._draft_pos = None, None, 0

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        """Check that ``input_ids`` (``[1, S]``) is one request's tokens from ``start_pos``: 0
        resets and starts a new request, any later position must be the number of tokens
        already passed, or after an MTP model's call of up to ``DRAFTS`` continuing tokens, the
        position after any of them; then record the call, which has the request continue only
        once it has run. Returns ``S``."""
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
            first, length = self._call
            drafted = self._mtp is not None and first > 0 and length <= self.DRAFTS
            if not (drafted and first < start_pos < self._next_pos):
                raise ValueError(
                    f"the request continues at position {self._next_pos}, got {start_pos}"
                )
        self._next_pos = None
        self._call = start_pos, seqlen
        self._draft_pos = min(self._draft_pos, start_pos)
        if self._mtp is not None:
            self._hidden = self._step_hidden
        return seqlen

    @abc.abstractmethod
    def _step(self, start_pos: int, seqlen: int) -> Any:
        """The index metadata of a call of ``seqlen`` tokens at ``start_pos``, which its layers
        share; that of a call a graph replays has ``moved_to(start_pos)``, which returns it at
        another position over the same tensors."""

    @abc.abstractmethod
    def _run(self, ids: torch.Tensor, step: Any) -> torch.Tensor:
        """The float32 logits ``[R, vocab_size]`` of the call of ``ids`` (``[1, S]`` on
        ``device``) at ``step``, the last row its last token's; ``forward`` returns that
        row."""

    def _check_call(self, start_pos: int, seqlen: int) -> None:
        """Raise if the decoder or the MTP layer cannot run ``seqlen`` tokens at ``start_pos``;
        the default accepts every call."""
        return

    def _keep_hidden(self, hidden: torch.Tensor) -> None:
        """Keep the call's ``_hidden`` states, one row per token, for ``draft``."""
        start_pos, seqlen = self._call
        if start_pos and seqlen in self._graph_lengths:
            self._step_hidden[:seqlen].copy_(hidden)
        else:
            self._hidden = hidden

    def _phase(self, step: Any) -> Hashable:
        """The host-side branches the decode step ``step`` takes; none by default."""
        return ()

    def _draft_phase(self, step: Any) -> Hashable:
        """The host-side branches the MTP layer takes at ``step``; the decoder's by default."""
        return self._phase(step)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Run one request's ``input_ids`` from ``start_pos`` with ``device`` current.

        ``start_pos`` 0 starts a new request. A later call continues it at the number of tokens
        already passed or, after an MTP model's continuing call of up to ``DRAFTS`` tokens, at
        a position after that call's first token and before its end.

        Args:
            input_ids: ``[1, S]`` token ids, ``S >= 1``.
            start_pos: The position of the first token.

        Returns:
            The float32 logits of the last token, ``[1, vocab_size]``.

        Raises:
            ValueError: The batch is not 1, ``S`` is 0, the request would pass
                ``max_seq_len``, or ``start_pos`` does not continue the request.
        """
        return self._forward(input_ids, start_pos)[-1:]

    __call__ = forward

    def _forward(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        seqlen = self._continue(input_ids, start_pos)
        ids = input_ids.to(self.device)
        graphed = self.cuda_graph and self.device.type == "cuda" and start_pos > 0
        with torch.accelerator.device_index(self.device.index):
            if graphed and seqlen in self._graph_lengths:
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
        phase: Callable[[Any], Hashable] | None = None,
    ) -> torch.Tensor:
        """What ``run`` (``_run`` unless given) returns for the continuing call of ``ids``
        (``[1, S]``) at ``start_pos``, replayed from the graph of the run, its length and its
        ``phase`` (``_phase`` unless given). A phase's first call runs eagerly on a step of its
        own, so the captured step derives anything it caches inside the capture."""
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
        phase = *key, (phase or self._phase)(step)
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
        """Draft the next token with the MTP layer over positions of the last call.

        The MTP layer keeps its own decoding state, so it runs a request's positions in order,
        from 0, each once, in calls the decoder could run; the positions of a call it does not
        run before the next call are past.

        Args:
            next_ids: ``[1, S]``, the token after each position: the request's next tokens,
                the last one chosen from the logits of the position before it.
            start_pos: First of the positions ``start_pos`` to ``start_pos + S - 1`` of the
                last call that the MTP layer runs over.

        Returns:
            ``float32`` logits ``[1, vocab_size]`` drafting the token after the last of
                ``next_ids``.
        """
        if self._mtp is None:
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
        self._next_pos = None
        ids = next_ids.to(self.device)
        graphed = (
            self.cuda_graph
            and self.device.type == "cuda"
            and start_pos == first > 0
            and length in self._graph_lengths
        )
        with torch.accelerator.device_index(self.device.index):
            if graphed:
                logits = self._replay(ids, start_pos, self._draft, self._draft_phase)
            else:
                rows = self._hidden[start_pos - first : start_pos - first + seqlen]
                logits = self._draft(ids, self._step(start_pos, seqlen), rows)
        self._next_pos, self._draft_pos = first + length, start_pos + seqlen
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
        """Greedily extend one prompt.

        Generation stops after an EOS token or once prompt and new tokens fill
        ``max_seq_len``.

        Args:
            prompt_ids: The prompt's token ids.
            max_new_tokens: The most tokens to add.
            eos_token_id: The token id, or ids, that end generation;
                ``config.eos_token_id`` when ``None``.
            **inputs: Keywords of the prompt's call to ``forward``, such as a multimodal
                model's images.

        Returns:
            The new tokens.
        """
        _, logits, budget, eos_ids = self._prefill(prompt_ids, max_new_tokens, eos_token_id, inputs)
        pos = len(prompt_ids)
        out: list[int] = []
        for _ in range(budget):
            with torch.accelerator.device_index(self.device.index):
                nxt = self._ops.argmax(logits)
            token = int(nxt.item())
            out.append(token)
            if token in eos_ids or len(out) == budget:
                break
            logits = self.forward(nxt.view(1, 1), pos)
            pos += 1
        return out

    @torch.inference_mode()
    def verify(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Continue the request with the last chosen token and the drafts after it.

        The next call may start after any of these tokens.

        Args:
            input_ids: ``[1, S]``, ``S`` up to ``DRAFTS``: the last chosen token, then the
                drafts after it.
            start_pos: Position of the first token of ``input_ids``.

        Returns:
            ``float32`` logits of every token, ``[S, vocab_size]``.
        """
        if self._mtp is None:
            raise ValueError("the model was built without its MTP layer (mtp=False)")
        if not start_pos or input_ids.shape[1] > self.DRAFTS:
            raise ValueError(
                f"verify continues a request with up to {self.DRAFTS} tokens, got "
                f"{input_ids.shape[1]} at position {start_pos}"
            )
        return self._forward(input_ids, start_pos)

    @torch.inference_mode()
    def speculate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        eos_token_id: int | Sequence[int] | None = None,
        **inputs: Any,
    ) -> tuple[list[int], int]:
        """Greedily extend one prompt as ``generate`` does, drafting with the MTP layer.

        A step passes the last chosen token and, unless one token is left, its draft, which the
        MTP layer drafts from the positions the step before accepted. The decoder's choice
        after the token is the next token; when it equals the draft, the decoder's choice after
        the draft follows it.

        Args:
            prompt_ids: The prompt's token ids.
            max_new_tokens: The most tokens to add.
            eos_token_id: The token id, or ids, that end generation;
                ``config.eos_token_id`` when ``None``.
            **inputs: Keywords of the prompt's call to ``forward``, such as a multimodal
                model's images.

        Returns:
            tokens: The new tokens. They can differ from ``generate``'s, as an op's rounding
                can depend on how many tokens its call has.
            accepted: How many drafts were accepted.
        """
        if self._mtp is None:
            raise ValueError("the model was built without its MTP layer (mtp=False)")
        prompt, logits, budget, eos_ids = self._prefill(
            prompt_ids, max_new_tokens, eos_token_id, inputs
        )
        pos = prompt.shape[1]
        out: list[int] = []
        accepted = 0
        if not budget:
            return out, accepted
        token = self._choose(logits)
        chosen = [int(token.item())]
        after, drafted_from = torch.cat([prompt[:, 1:], token.view(1, 1)], 1), 0
        while True:
            for t in chosen:
                out.append(t)
                if t in eos_ids or len(out) == budget:
                    return out, accepted
            ids = token.view(1, 1)
            if budget - len(out) > 1:
                draft = self._choose(self.draft(after, drafted_from))
                ids = torch.cat([ids, draft.view(1, 1)], 1)
            preds = self._choose(self.verify(ids, pos))
            # One host read a step: the decoder's choices and the draft they verify.
            choices = torch.cat([preds, ids[0, 1:]]).tolist()
            n = 2 if len(choices) == 3 and choices[0] == choices[2] else 1
            accepted += n - 1
            chosen = choices[:n]
            token = preds[n - 1]
            after, drafted_from = preds[:n].view(1, n), pos
            pos += n

    def _choose(self, logits: torch.Tensor) -> torch.Tensor:
        """The greedy token IDs ``[S]`` of the logits ``[S, vocab_size]``."""
        with torch.accelerator.device_index(self.device.index):
            return self._ops.argmax(logits).view(-1)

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
