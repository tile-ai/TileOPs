#!/usr/bin/env python3
"""Flag comments and docstrings that cite a code location; name the symbol instead.

A location is a file name followed by ``:<n>``, ``:L<n>``, ``#L<n>`` or ``line <n>``, or
``line(s) <n> of|in <file>``. A line number with no file passes.

Exempt: ``lint: code-ref allow: <reason>`` on the line. Default scan: ``src/tileops/``, ``targets/``,
``tests/``, ``benchmarks/``, ``workloads/``, ``scripts/``, ``integrations/``.
"""

import re
import sys
from pathlib import Path

from common import allowed_lines, lint_files, prose_lines, relative

SCANNED = ("src/tileops", "targets", "tests", "benchmarks", "workloads", "scripts", "integrations")

_FILE = r"[\w./-]*\w\.(?:py|pyi|cu|cuh|cc|cpp|cxx|c|h|hpp|inl|yaml|yml|toml|md|json|sh)"
_LOCATIONS = (
    # A source file name, then the line in it.
    re.compile(_FILE + r"(?::L?\d+|#L\d+|,?\s+lines?\s+\d+)", re.IGNORECASE),
    # A line, then the source file it is in.
    re.compile(r"\blines?\s+\d+(?:\s*[-–]\s*\d+)?,?\s+(?:of|in)\s+" + _FILE + r"\b", re.IGNORECASE),
)


def findings(path: Path) -> list[str]:
    """Every code-location citation in *path*'s comments and docstrings."""
    source = path.read_text(encoding="utf-8")
    allowed = allowed_lines(source, "code-ref")
    out = []
    for prose in prose_lines(source):
        if prose.line in allowed:
            continue
        for pattern in _LOCATIONS:
            match = pattern.search(prose.text)
            if match:
                out.append(
                    f"{relative(path)}:{prose.line}: {prose.kind} cites a code location "
                    f"({match.group(0)!r}) — name the symbol, and map invariants to "
                    'their enforcers in the pull request, or add "# lint: code-ref allow: '
                    '<reason>" on the line'
                )
                break
    return out


def main(argv: list[str]) -> int:
    return lint_files(argv, __doc__, SCANNED, (".py",), findings)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
