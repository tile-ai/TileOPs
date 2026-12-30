"""The prompts of the serving run: timed scenarios and correctness cases, by id.

Long prompts carry this repository's own documents and sources, read at one fixed commit, so a
scenario version always names the same text.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# The commit long prompts are read at. Changing it changes the prompts: raise every version below.
CONTENT_COMMIT = "1cc25d7d16f683467be531cc2962e7ae38553749"

_AZURE = "Azure LLM inference trace 2023, conversation, 19366 requests"
_MOONCAKE = "Mooncake FAST'25 conversation trace, 12031 requests"
_COPILOT = "GitHub Copilot coding agent, June 2026 (Agentic Coding in the Wild, Figure 10)"


@dataclass(frozen=True)
class Prompt:
    """A prompt as the engine receives it, and the paths its long content was read from."""

    ids: list[int]
    text: str
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scenario:
    """A timed request: its prompt and output lengths in tokens and where they come from."""

    id: str
    version: int
    prompt_tokens: int
    output_tokens: int
    length_source: str
    paths: tuple[str, ...]
    before: str
    after: str
    build: Callable[[Scenario, Tokenizer], Prompt]


@dataclass(frozen=True)
class Case:
    """A correctness request. *expect* must appear in the answer; ``None`` leaves the verdict to
    the token scores."""

    id: str
    version: int
    kind: str
    max_new_tokens: int
    build: Callable[[Tokenizer], Prompt]
    ignore_eos: bool = False
    expect: str | None = None


class Tokenizer:
    """The checkpoint's tokenizer and chat template, thinking off so an answer fits its budget."""

    def __init__(self, model_path: Path, repo: Path) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._repo = repo

    def encode(self, text: str) -> list[int]:
        return self._tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids)

    def chat(self, messages: list[dict]) -> str:
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def content(self, paths: tuple[str, ...]) -> str:
        """The files at *paths* as of :data:`CONTENT_COMMIT`, each under its path."""
        texts = []
        for path in paths:
            show = ["git", "-C", str(self._repo), "show", f"{CONTENT_COMMIT}:{path}"]
            shown = subprocess.run(show, capture_output=True, text=True, check=True)
            texts.append(f"### {path}\n\n{shown.stdout}")
        return "\n\n".join(texts)


_BODY = "<<<BODY>>>"


def _fitted(
    tokenizer: Tokenizer, messages: list[dict], body: str, prompt_tokens: int
) -> tuple[list[int], str]:
    """*messages* with :data:`_BODY` replaced by as much of *body* as gives *prompt_tokens*."""
    before, after = tokenizer.chat(messages).split(_BODY)
    head, tail = tokenizer.encode(before), tokenizer.encode(after)
    room = prompt_tokens - len(head) - len(tail)
    ids = tokenizer.encode(body)
    if not 0 < room <= len(ids):
        raise ValueError(f"{prompt_tokens} prompt tokens need {room} of the body's {len(ids)}")
    ids = head + ids[:room] + tail
    return ids, tokenizer.decode(ids)


def _question(scenario: Scenario, tokenizer: Tokenizer) -> Prompt:
    """One user turn: the content between *before* and *after*."""
    messages = [{"role": "user", "content": f"{scenario.before}\n\n{_BODY}\n\n{scenario.after}"}]
    body = tokenizer.content(scenario.paths)
    return Prompt(*_fitted(tokenizer, messages, body, scenario.prompt_tokens), scenario.paths)


def _follow_up(scenario: Scenario, tokenizer: Tokenizer) -> Prompt:
    """A second turn: *before* was asked, the content was the answer, *after* is asked next."""
    messages = [
        {"role": "user", "content": scenario.before},
        {"role": "assistant", "content": _BODY},
        {"role": "user", "content": scenario.after},
    ]
    body = tokenizer.content(scenario.paths)
    return Prompt(*_fitted(tokenizer, messages, body, scenario.prompt_tokens), scenario.paths)


_DESIGN_DOCS = (
    "docs/design/ops-design.md",
    "docs/design/layer-boundaries.md",
    "docs/development.md",
    "README.md",
)
_SOURCES = (
    "src/tileops/_kernels/attention/gqa/paged.py",
    "tests/ops/test_gqa_paged.py",
    "src/tileops/_kernels/attention/gqa/paged_ws.py",
    "src/tileops/_kernels/gemm/dense.py",
)

_SCENARIOS = (
    Scenario(
        id="chat-short",
        version=1,
        prompt_tokens=1020,
        output_tokens=129,
        length_source=f"p50 of {_AZURE}",
        paths=_DESIGN_DOCS,
        before="How is this library designed?",
        after="Summarize that in three sentences for a new contributor.",
        build=_follow_up,
    ),
    Scenario(
        id="chat-long",
        version=1,
        prompt_tokens=6909,
        output_tokens=350,
        length_source=f"p50 of {_MOONCAKE}",
        paths=_DESIGN_DOCS,
        before="Read these documents.",
        after="Which rules do they set for adding a new operator? List them with one reason each.",
        build=_question,
    ),
    Scenario(
        id="chat-xlong",
        version=1,
        prompt_tokens=27367,
        output_tokens=597,
        length_source=f"p90 of {_MOONCAKE}",
        paths=_SOURCES,
        before="Read this source code.",
        after="Explain how a call is split over several blocks and how the parts are combined.",
        build=_question,
    ),
    Scenario(
        id="coding-agent",
        version=1,
        prompt_tokens=68000,
        output_tokens=247,
        length_source=f"p50 of {_COPILOT}, recomputed in full; 63K of them hit a cache there",
        paths=_SOURCES,
        before="You are a coding agent. These are the files your tools have returned so far.",
        after="Task: state which test covers the split path, and the next command you would run.",
        build=_question,
    ),
)


def _ask(text: str) -> Callable[[Tokenizer], Prompt]:
    def build(tokenizer: Tokenizer) -> Prompt:
        prompt = tokenizer.chat([{"role": "user", "content": text}])
        return Prompt(tokenizer.encode(prompt), prompt)

    return build


def _needle(tokenizer: Tokenizer) -> Prompt:
    """8192 tokens of documents with one unrelated sentence in the middle, and its question."""
    text = tokenizer.content(_DESIGN_DOCS)
    middle = text.index("\n\n", 12000)
    fact = "The access code of the archive room is 7391-KESTREL."
    text = f"{text[:middle]}\n\n{fact}{text[middle:]}"
    ask = "What is the access code of the archive room? Answer with the code only."
    messages = [{"role": "user", "content": f"{_BODY}\n\n{ask}"}]
    return Prompt(*_fitted(tokenizer, messages, text, 8192), _DESIGN_DOCS)


def _first_tokens(n: int) -> Callable[[Tokenizer], Prompt]:
    def build(tokenizer: Tokenizer) -> Prompt:
        ids = tokenizer.encode(tokenizer.content(_DESIGN_DOCS[:1]))[:n]
        return Prompt(ids, tokenizer.decode(ids), _DESIGN_DOCS[:1])

    return build


_CASES = (
    Case(
        id="capital",
        version=1,
        kind="readable",
        max_new_tokens=256,
        build=_ask("What is the capital of France? Answer in one sentence."),
        expect="Paris",
    ),
    Case(
        id="arithmetic",
        version=1,
        kind="readable",
        max_new_tokens=256,
        build=_ask("Compute 17 * 23. Show the steps briefly."),
        expect="391",
    ),
    Case(
        id="zh-sky",
        version=1,
        kind="readable",
        max_new_tokens=256,
        build=_ask("用两句话解释为什么天空是蓝色的。"),
        expect="散射",
    ),
    Case(
        id="code-fib",
        version=1,
        kind="readable",
        max_new_tokens=256,
        build=_ask(
            "Write a Python function that returns the n-th Fibonacci number iteratively. "
            "Give the code only."
        ),
        expect="def ",
    ),
    Case(
        id="needle-8k",
        version=1,
        kind="needle",
        max_new_tokens=64,
        build=_needle,
        expect="7391-KESTREL",
    ),
    # One token short of a 64-token KV page, a full page and one past it. 130 output tokens cross
    # two more page ends in decode.
    *(
        Case(
            id=f"page-{n}",
            version=1,
            kind="page_boundary",
            max_new_tokens=130,
            build=_first_tokens(n),
            ignore_eos=True,
        )
        for n in (63, 64, 65)
    ),
)

SCENARIOS = {s.id: s for s in _SCENARIOS}
CASES = {c.id: c for c in _CASES}
