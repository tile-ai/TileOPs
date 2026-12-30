"""What the serving run asks of an inference engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# The two models a target serves: TileOPs' through the engine's plugin, and the engine's own.
IMPLS = ("tileops", "native")


@dataclass(frozen=True)
class Generation:
    """One finished request, timed at the client from the moment it was sent."""

    output_ids: list[int]
    output_text: str
    # (milliseconds, output tokens received so far) per event that brought tokens.
    arrivals: list[tuple[float, int]]
    prompt_tokens: int | None
    cached_tokens: int | None
    finish_reason: str


@dataclass(frozen=True)
class TokenScores:
    """The serving model's log-probability of each given token and of its own first choice."""

    logprobs: list[float]
    top1_ids: list[int]
    top1_logprobs: list[float]


@dataclass(frozen=True)
class Compile:
    """One TileOPs kernel compiled, timed to the second of the log's clock."""

    kernel: str
    seconds: float


@dataclass(frozen=True)
class Startup:
    """What the server's log says of its start; a fact it does not state is ``None``."""

    weights_load_s: float | None
    weights_gib: float | None
    kv_cache_gib: float | None


class Engine(Protocol):
    """An engine's command line, HTTP API and log."""

    name: str

    def version(self) -> str: ...

    def command(self, model_path: Path, port: int, args: Sequence[str]) -> list[str]: ...

    def environment(self, impl: str) -> dict[str, str]:
        """The variables that make the engine serve *impl*."""
        ...

    def is_ready(self, log: str) -> bool: ...

    def startup(self, log: str) -> Startup: ...

    def compiles(self, log: str) -> list[Compile]:
        """The TileOPs kernels whose compilation ends in *log*, in order."""
        ...

    def decode_used_graph(self, log: str) -> bool | None:
        """Whether every decode in *log* replayed a CUDA graph; ``None`` if it logs none."""
        ...

    def generate(
        self,
        port: int,
        ids: list[int],
        max_new_tokens: int,
        *,
        ignore_eos: bool,
        timeout_s: float,
    ) -> Generation:
        """The greedy continuation of *ids*, streamed. Raises unless it ran to its end, or when no
        data comes for *timeout_s*."""
        ...

    def score(self, port: int, ids: list[int], output: list[int], timeout_s: float) -> TokenScores:
        """Score *output* as the continuation of *ids*, from its first token."""
        ...
