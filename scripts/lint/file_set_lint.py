#!/usr/bin/env python3
"""Flag tracked files that record how a change was made rather than ship its result, and
adapted sources the third-party notices leave out.

- ``_REJECTED`` lists the path forms: research and translated notes, logs, SASS dumps, CUDA
  sources outside the ``csrc/`` of ``tileops.trace`` or a kernel package, scratch or staged
  tests, ``notes/``, agent scratch files and local run output.
- A source file whose header carries a ``Copyright`` or ``SPDX-FileCopyrightText`` line
  naming any holder other than Tile-AI must be listed by path in ``THIRD_PARTY_NOTICES``;
  the notice is what the license of adapted code asks for, and a moved or split file drops
  out of it silently.

Exempt from the path forms: a path ``ALLOWED`` lists with its reason, or a file carrying
``lint: file-set allow: <reason>`` after ``#``, ``//`` or ``<!--``, outside any Markdown
code fence. Default scan: every file git tracks; a run naming ``THIRD_PARTY_NOTICES``
checks every tracked source file against it.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from common import REPO_ROOT, allow_marker, report

_REJECTED = (
    ("research note", re.compile(r"^docs/(?:.*/)?[^/]*research[^/]*$", re.IGNORECASE)),
    ("translated working note", re.compile(r"^docs/(?:.*/)?[^/]*\.zh[^/]*\.md$")),
    ("note", re.compile(r"^notes/")),
    ("log", re.compile(r"\.log$")),
    ("SASS dump", re.compile(r"\.sass$")),
    (
        "CUDA source outside a package's csrc/",
        re.compile(r"^(?!(?:src/tileops/trace|targets/[^/]+/[^/]+/[^/]+)/csrc/).*\.cu$"),
    ),
    (
        "scratch or staged test",
        re.compile(r"^(?:targets/.*/)?tests/(?:.*/)?test_[^/]*(?:scratch|staged|phase|tmp)[^/]*$"),
    ),
    ("benchmark run output", re.compile(r"^benchmark_runs/")),
    ("agent scratch file", re.compile(r"^codex_file/")),
)

# A path a form matches that belongs anyway, with why. Adding one is a review decision.
ALLOWED = {
    "benchmarks/hardware/fma_saturation.cu": (
        "hand-written hardware probe that fma_throughput.py compiles and runs; not generated"
    ),
    "benchmarks/hardware/hbm_saturation.cu": (
        "hand-written hardware probe that hbm_bandwidth.py compiles and runs; not generated"
    ),
    "tests/ops/test_moe_staged.py": (
        "tests the staged MoE ops in tileops._ops.moe.staged; staged names the op, not a stage"
    ),
    "targets/nvidia/h200/tests/test_moe_staged.py": (
        "tests the H200 kernels of those ops; staged names the op, not a stage"
    ),
}

NOTICES = "THIRD_PARTY_NOTICES"
_SOURCE_SUFFIXES = frozenset({".py", ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp"})
# A copyright comment in the first lines of a file, and the holder that is TileOPs itself.
_HEADER_LINES = 20
_COPYRIGHT = re.compile(
    r"^\s*(?:#|//|/?\*)\s*(?:SPDX-FileCopyrightText:|Copyright\b)(.*)$", re.IGNORECASE
)
# What a copyright line carries besides its holders, and how it separates them.
_NOT_HOLDER = re.compile(
    r"\bcopyright\b|\(c\)|©|\ball rights reserved\b|\b\d{4}(?:\s*-\s*\d{4})?\b", re.IGNORECASE
)
_HOLDER_SEPARATOR = re.compile(r",|;|&|\band\b", re.IGNORECASE)
_OWN_HOLDER = re.compile(r"^(?:Tile-?AI|TileOPs)$", re.IGNORECASE)

# The marker counts only as a comment, so a log or a note that quotes it exempts nothing.
_MARKER = re.compile(r"(?:#|//|<!--)\s*" + allow_marker("file-set").pattern, re.IGNORECASE)
_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})")


def _unfenced(text: str) -> str:
    """The lines of Markdown *text* outside its fenced code blocks."""
    kept, fence = [], None
    for line in text.splitlines():
        match = _FENCE.match(line)
        if fence is None and match:
            fence = match.group(1)
        elif fence is not None:
            closes = match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence)
            if closes and not line[match.end() :].strip():
                fence = None
        else:
            kept.append(line)
    return "\n".join(kept)


def _marked(path: Path) -> bool:
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return False
    if path.suffix.lower() in {".md", ".markdown"}:
        text = _unfenced(text)
    return bool(_MARKER.search(text))


def findings(path: str, root: Path = REPO_ROOT) -> list[str]:
    """Why *path*, relative to *root*, may not be in the tree; empty when it may."""
    if path in ALLOWED:
        return []
    for label, form in _REJECTED:
        if form.search(path) and not _marked(root / path):
            return [
                f"{path}:1: {label} — keep it out of the repository, or allow it with a reason "
                'in file_set_lint.ALLOWED or a "lint: file-set allow: <reason>" comment in the '
                "file"
            ]
    return []


def _third_party_line(path: Path) -> int | None:
    """The line of a copyright header held by someone other than TileOPs, or None."""
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            head = [next(f, "") for _ in range(_HEADER_LINES)]
    except OSError:
        return None
    for n, line in enumerate(head, 1):
        match = _COPYRIGHT.match(line)
        if match and not _own(match.group(1)):
            return n
    return None


def _own(text: str) -> bool:
    """Whether every holder a copyright line names is TileOPs; a co-held line is not."""
    holders = [
        h.strip(" \t.*/")
        for h in _HOLDER_SEPARATOR.split(_NOT_HOLDER.sub(" ", text))
        if h.strip(" \t.*/")
    ]
    return bool(holders) and all(_OWN_HOLDER.match(h) for h in holders)


def notice_findings(path: str, root: Path = REPO_ROOT) -> list[str]:
    """Why *path*, a third-party source relative to *root*, is missing from the notices."""
    if Path(path).suffix not in _SOURCE_SUFFIXES:
        return []
    line = _third_party_line(root / path)
    if line is None:
        return []
    try:
        notices = (root / NOTICES).read_text()
        # The path is a whole token: ``a.py`` does not list ``a.py.bak`` or ``b/a.py``.
        listed = re.search(rf"(?<!\S){re.escape(path)}(?=\s|$)", notices, re.MULTILINE)
    except OSError:
        listed = None
    if listed:
        return []
    return [
        f"{path}:{line}: third-party copyright header — list this path in {NOTICES} "
        "under the license it carries"
    ]


def _tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True)
    return out.stdout.splitlines()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    args = parser.parse_args(argv)
    paths = [Path(p).as_posix() for p in args.files] or _tracked()
    # A change to the notices can unlist any file, so it checks them all.
    sources = _tracked() if NOTICES in paths else paths
    return report(
        [e for p in paths for e in findings(p)] + [e for p in sources for e in notice_findings(p)]
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
