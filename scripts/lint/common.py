"""What the lints here share: the repository root, the files a run reads, the
allow-marker spelling, the comment and docstring lines, the report, and how a kernel class is
recognized.

A lint that takes files reads the ones named on its command line, or its default trees when
none is named. Each finding is one ``path:line: message`` line on stdout, and a run with any
finding exits 1. A lint that honours an allow marker spells it
``lint: <rule> allow: <reason>``; a marker without a reason exempts nothing.
"""

import argparse
import ast
import io
import re
import sys
import tokenize
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]


def kernel_packages(root: Path = REPO_ROOT) -> dict[str, Path]:
    """The kernel packages under ``targets/<vendor>/<device>/``, by import name."""
    return {
        init.parent.name: init.parent for init in sorted(root.glob("targets/*/*/*/__init__.py"))
    }


KERNEL_TESTS = tuple(
    str(tests.relative_to(REPO_ROOT)) for tests in sorted(REPO_ROOT.glob("targets/*/*/tests"))
)


def use_source_tree() -> None:
    """Import ``tileops`` from ``src/``: a hook runs where the package is not installed."""
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))


# A kernel class names a direct base ``Kernel``, ``<Name>Kernel`` or ``<Name>KernelBase``.
_KERNEL_BASE = re.compile(r"Kernel(?:Base)?$")


def is_kernel_class(cls: ast.ClassDef) -> bool:
    """Whether *cls* has a direct base named as a kernel or a kernel base class."""
    return any(_KERNEL_BASE.search(ast.unparse(b).rsplit(".", 1)[-1]) for b in cls.bases)


def allow_marker(rule: str) -> re.Pattern[str]:
    """The ``lint: <rule> allow: <reason>`` marker, with a reason, for *rule*."""
    return re.compile(rf"\blint:\s*{re.escape(rule)}\s+allow:\s*\w", re.IGNORECASE)


class ProseLine(NamedTuple):
    line: int
    text: str
    kind: str  # "comment" or "docstring"


def allowed_lines(source: str, rule: str) -> set[int]:
    """Lines carrying ``lint: <rule> allow: <reason>`` in their prose."""
    marker = allow_marker(rule)
    return {prose.line for prose in prose_lines(source) if marker.search(prose.text)}


def prose_lines(source: str) -> list[ProseLine]:
    """Every comment and docstring line of *source*, in line order.

    A comment is a ``#`` token. A docstring is the string that opens a module, class or
    function, every line it spans. Code is never returned.

    A source that does not tokenize or parse yields what was read before the error;
    ``check-ast`` reports the error itself.
    """
    out = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                out.append(ProseLine(token.start[0], token.string, "comment"))
    except (tokenize.TokenError, SyntaxError):
        pass
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return sorted(out)
    physical = source.splitlines()
    scopes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if not isinstance(node, scopes) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            for number in range(first.lineno, first.end_lineno + 1):
                out.append(ProseLine(number, physical[number - 1], "docstring"))
    return sorted(out)


def files(
    named: Iterable[Path | str], trees: Iterable[str], suffixes: Iterable[str] | None
) -> list[Path]:
    """The *named* files, or every file under *trees* when none is named.

    *trees* are relative to the repository root, and a tree may be a single file. Only files
    with one of *suffixes* are kept; None keeps every file.
    """

    def kept(path: Path) -> bool:
        return suffixes is None or path.suffix in suffixes

    named = [Path(p) for p in named]
    suffixes = None if suffixes is None else tuple(suffixes)
    if named:
        return [p for p in named if kept(p)]
    return sorted(
        p
        for tree in trees
        for p in _under(REPO_ROOT / tree)
        if kept(p) and p.is_file() and "__pycache__" not in p.parts
    )


def _under(tree: Path) -> Iterable[Path]:
    return [tree] if tree.is_file() else tree.rglob("*")


def relative(path: Path) -> str:
    """*path* relative to the repository root when it is under it, as git prints it."""
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return path.as_posix()


def report(findings: Iterable[str]) -> int:
    """Print each finding on its own line and return the exit code: 1 if any, else 0."""
    found = False
    for finding in findings:
        print(finding)
        found = True
    return 1 if found else 0


def lint_files(
    argv: list[str],
    description: str | None,
    trees: Iterable[str],
    suffixes: Iterable[str] | None,
    findings: Callable[[Path], Iterable[str]],
) -> int:
    """Run *findings* over the files *argv* names, or the files under *trees*, and report.

    *description* is the lint's ``--help`` text; *trees* and *suffixes* are as :func:`files`
    takes them.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", nargs="*", type=Path)
    paths = files(parser.parse_args(argv).files, trees, suffixes)
    return report(e for p in paths for e in findings(p))
