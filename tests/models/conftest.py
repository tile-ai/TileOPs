"""Fixtures and helpers the model tests share."""

import collections
import contextlib
import itertools
from collections.abc import Callable
from typing import Any

import pytest
import torch

from tests.models.references.rounding import check_argmax_within_rounding
from tileops.models._components.side_streams import SideStreams
from tileops.validation.workloads.device import run_device


@pytest.fixture
def graph_calls(monkeypatch) -> collections.Counter:
    """How many CUDA graphs the test captures (``capture_end``) and replays (``replay``)."""
    calls = collections.Counter()
    for name in ("capture_end", "replay"):
        method = getattr(torch.cuda.CUDAGraph, name)

        def counted(graph, *args, method=method, name=name):
            calls[name] += 1
            return method(graph, *args)

        monkeypatch.setattr(torch.cuda.CUDAGraph, name, counted)
    return calls


class Recorded:
    """Wraps a model part: each call returns what the part returns, after passing the result
    and the call's arguments to ``record``."""

    def __init__(self, part: Any, record: Callable[..., None]) -> None:
        self._part = part
        self._record = record

    def __getattr__(self, name: str) -> Any:
        return getattr(self._part, name)

    def __call__(self, *args: Any) -> Any:
        out = self._part(*args)
        self._record(out, *args)
        return out


def check_generate_takes_the_hf_argmax(
    model_cls: Any,
    checkpoint: Any,
    vocab_size: int,
    reference_request: Callable[[Any], Callable[..., Any]],
    reference_model: Callable[..., Any],
    torch_paths: Callable[[], Any],
) -> None:
    """``generate`` from a three-token prompt: each token's HF float32 logit, given the tokens
    before it, is the HF float32 maximum to within twice HF bfloat16's largest logit error."""
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(0, vocab_size, (3,), generator=g).tolist()
    mine = model_cls.from_pretrained(checkpoint, device=run_device(), max_seq_len=64)
    out = mine.generate(prompt, 12, eos_token_id=-1)
    with torch_paths():
        exact, rounded = (
            reference_request(reference_model(checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        ids = torch.tensor([prompt + out[:-1]], device=run_device())
        steps = [(ids[:, : len(prompt)], 0)]
        steps += [(ids[:, pos : pos + 1], pos) for pos in range(len(prompt), ids.shape[1])]
        for token, (step, pos) in zip(out, steps, strict=True):
            check_argmax_within_rounding(
                token, exact(step, pos)[0], rounded(step, pos)[0], f"position {pos}"
            )


def _calls(ids: torch.Tensor, lengths: list[int]) -> list[tuple[torch.Tensor, int]]:
    """The calls of ``lengths`` tokens, from position 0, that run the request ``ids`` (``[1, S]``)."""
    calls, start = [], 0
    for n in lengths:
        calls.append((ids[:, start : start + n], start))
        start += n
    return calls


def check_request_logits_match(
    left: Any, right: Any, ids: torch.Tensor, lengths: list[int]
) -> None:
    """Run the request ``ids`` in calls of ``lengths`` tokens on both models: each call's logits
    are equal bitwise. Every call's logits are kept until the request ends, so a later call that
    writes over an earlier call's logits fails."""
    logits = {
        start: (left(call, start), right(call, start)) for call, start in _calls(ids, lengths)
    }
    for start, (expected, actual) in logits.items():
        assert torch.equal(actual, expected), f"call at position {start}"


def check_request_after_another(
    used: Any,
    fresh: Any,
    first: tuple[torch.Tensor, list[int]],
    second: tuple[torch.Tensor, list[int]],
    draft: bool = False,
) -> None:
    """Run the request ``first`` (its ids ``[1, S]`` and call lengths) on ``used``, then the
    request ``second`` on both models: each call's logits, and with ``draft`` the drafts after
    it, are equal bitwise. With ``draft``, each request's ids hold one token past its calls."""

    def run(model: Any, call: torch.Tensor, start: int, ids: torch.Tensor) -> tuple:
        out = model(call, start)
        if not draft:
            return (out,)
        return out, model.draft(ids[:, start + 1 : start + call.shape[1] + 1], start)

    ids, lengths = first
    for call, start in _calls(ids, lengths):
        run(used, call, start, ids)
    ids, lengths = second
    for call, start in _calls(ids, lengths):
        for actual, expected in zip(
            run(used, call, start, ids), run(fresh, call, start, ids), strict=True
        ):
            assert torch.equal(actual, expected), f"call at position {start}"


def delay_side_streams(monkeypatch, stream: int | None = None) -> None:
    """Queue a sleep at the head of every side-stream block of the graphs captured from here
    on, or only of the blocks on side stream *stream*, so the current stream, reading a block's
    result without waiting for it, reads it unfinished. Delaying one stream alone catches a
    missing join of that stream even where another stream's join would wait out the same
    sleep. The sleep must outlast, at the fastest clock the test runs at, the longest stretch
    of current-stream work between a fork and a join of one of the model's blocks."""
    on = SideStreams.on

    @contextlib.contextmanager
    def delayed_on(self, i):
        with on(self, i) as ops:
            if self._mark is not None and stream in (None, i):
                torch.cuda._sleep(400_000)
            yield ops

    monkeypatch.setattr(SideStreams, "on", delayed_on)


def verified(model: Any, tokens: torch.Tensor, start: int) -> torch.Tensor:
    """The logits of a continuing call of ``tokens`` (``[1, S]``): every token's from ``verify``
    for a token and its draft, the last token's from ``forward`` otherwise."""
    return model.verify(tokens, start) if tokens.shape[1] == 2 else model(tokens, start)


def assisted_draft(
    draft: Callable[..., torch.Tensor], prompt_len: int, greedy: list[int]
) -> Callable[..., torch.Tensor]:
    """A model's ``draft`` with every other call's logits, from the first, replaced by ones that
    pick the token ``greedy``, the generated tokens after ``prompt_len`` ones, holds there."""
    replace = itertools.cycle((True, False))

    def assisted(next_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        logits = draft(next_ids, start_pos)
        at = start_pos + next_ids.shape[1] + 1 - prompt_len
        if next(replace) and at < len(greedy):
            logits = torch.zeros_like(logits)
            logits[0, greedy[at]] = 1
        return logits

    return assisted
