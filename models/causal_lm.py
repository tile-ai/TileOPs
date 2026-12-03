"""The request bookkeeping, decode-step CUDA graphs and greedy generation every model here
shares, and the linear layer of its FP8 checkpoints."""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Self

import torch

__all__ = ["CausalLM", "FP8Linear", "indexed_device"]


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
        self._next_pos = None

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        """Check that ``input_ids`` (``[1, S]``) is one request's tokens from ``start_pos``: 0
        resets and starts a new request, any later position must be the number of tokens
        already passed. Returns ``S``."""
        batch, seqlen = input_ids.shape
        if batch != 1:
            raise ValueError(f"forward runs one request, got a batch of {batch}")
        if seqlen == 0:
            raise ValueError("forward takes at least one token")
        if start_pos + seqlen > self.max_seq_len:
            raise ValueError(
                f"position {start_pos + seqlen} exceeds max_seq_len {self.max_seq_len}"
            )
        if start_pos == 0:
            self.reset()
        elif self._next_pos is None:
            raise ValueError("a call at start_pos > 0 needs a prefill at start_pos 0 first")
        elif start_pos != self._next_pos:
            raise ValueError(f"the request continues at position {self._next_pos}, got {start_pos}")
        return seqlen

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
