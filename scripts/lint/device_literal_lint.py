#!/usr/bin/env python3
"""Flag a CUDA device written into a test or workload outside CUDA-only scope.

Tensors go on ``tileops.validation.workloads.device.run_device()``. Flags ``"cuda"``, a string or f-string
starting ``cuda:``, and an argument-less ``.cuda()``, unless a function, class,
``pytest.param`` or module ``pytestmark`` carries ``pytest.mark.cuda_only`` or an
architecture mark (``pytest.mark.sm90`` and the like), which needs CUDA as well. Also flags
``torch.cuda.is_available()`` outside a ``conftest.py``; gate on
``tileops.validation.workloads.device.run_device_available()``.

Exempt: ``src/tileops/validation/workloads/device.py``, and a literal that places nothing, such as a device a stand-in
describes, with ``lint: device-literal allow: <reason>`` on its line. Default scan: ``tests/``,
the kernel packages' tests, ``src/tileops/validation/workloads/``.
"""

import ast
import re
import sys
from pathlib import Path

from common import KERNEL_TESTS, allow_marker, lint_files, relative

SCANNED = ("tests", *KERNEL_TESTS, "src/tileops/validation/workloads")
# An architecture mark names a CUDA compute capability, so it needs CUDA as cuda_only does.
_ARCH_MARK = re.compile(r"sm\d+")
EXEMPT = {"src/tileops/validation/workloads/device.py"}
_ALLOW = allow_marker("device-literal")


def _carries_mark(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Attribute) and (n.attr == "cuda_only" or _ARCH_MARK.fullmatch(n.attr))
        for n in ast.walk(node)
    )


def _literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value == "cuda" or node.value.startswith("cuda:")
    if isinstance(node, ast.JoinedStr) and node.values:
        head = node.values[0]
        return isinstance(head, ast.Constant) and str(head.value).startswith("cuda:")
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "cuda"
        and not node.args
        and not node.keywords
    )


def _cuda_availability(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "is_available"
        and ast.unparse(node.func.value) == "torch.cuda"
    )


def availability_findings(source: str) -> list[int]:
    """Line numbers of ``torch.cuda.is_available()`` calls."""
    return sorted({n.lineno for n in ast.walk(ast.parse(source)) if _cuda_availability(n)})


def _module_marked(tree: ast.Module) -> bool:
    return any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)
        and _carries_mark(n.value)
        for n in tree.body
    )


def literal_findings(source: str) -> list[int]:
    """Line numbers of CUDA device literals outside ``cuda_only`` scope."""
    tree = ast.parse(source)
    if _module_marked(tree):
        return []
    lines: list[int] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and any(
            _carries_mark(d) for d in node.decorator_list
        ):
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "param"
            and any(k.arg == "marks" and _carries_mark(k.value) for k in node.keywords)
        ):
            return
        if _literal(node):
            lines.append(node.lineno)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    source_lines = source.splitlines()
    return sorted({n for n in lines if not _ALLOW.search(source_lines[n - 1])})


def findings(path: Path) -> list[str]:
    """Both rules over the file at *path*; none outside the scanned trees or in an exempt file."""
    rel = relative(path)
    if not rel.startswith(tuple(f"{d}/" for d in SCANNED)) or rel in EXEMPT:
        return []
    source = path.read_text()
    out = [
        f"{rel}:{line}: CUDA device literal — use tileops.validation.workloads.device.run_device(), "
        'or mark the test pytest.mark.cuda_only("<reason>")'
        for line in literal_findings(source)
    ]
    if path.name != "conftest.py":
        out += [
            f"{rel}:{line}: torch.cuda.is_available() gate — "
            "use tileops.validation.workloads.device.run_device_available()"
            for line in availability_findings(source)
        ]
    return out


def main(argv: list[str]) -> int:
    return lint_files(argv, __doc__, SCANNED, (".py",), findings)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
