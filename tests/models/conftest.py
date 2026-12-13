"""Fixtures and helpers the model tests share."""

import collections
import contextlib
from collections.abc import Callable
from typing import Any

import pytest
import torch

from models.components.side_streams import SideStreams
from workloads.device import run_device
from workloads.models.rounding import check_argmax_within_rounding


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


def delay_side_streams(monkeypatch) -> None:
    """Queue a sleep at the head of every side-stream block of the graphs captured from here
    on, so the current stream, reading a block's result without waiting for it, reads it
    unfinished. The sleep must outlast, at the fastest clock the test runs at, the longest
    stretch of current-stream work between a fork and a join of one of the model's blocks."""
    on = SideStreams.on

    @contextlib.contextmanager
    def delayed_on(self, i):
        with on(self, i) as ops:
            if self._mark is not None:
                torch.cuda._sleep(400_000)
            yield ops

    monkeypatch.setattr(SideStreams, "on", delayed_on)
