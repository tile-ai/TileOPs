#!/usr/bin/env python3
"""Flag a benchmark parametrize case without an id, and a workload class restating what it
inherits.

- In ``benchmarks/ops/``, a ``pytest.param(...)`` without ``id=`` anywhere and a bare tuple
  or list in a parametrize value list. pytest's positional id (``shape0-dtype0``) shifts
  when a case is inserted, and the perf history keyed by it starts over.
- In ``src/tileops/validation/workloads/``, a class-body ``gen_inputs = CallWorkload.gen_inputs``, annotated or not,
  in a class whose first base is ``CallWorkload``; the class inherits that method already.

Default scan: ``benchmarks/ops/``, ``src/tileops/validation/workloads/``.
"""

import ast
import sys
from pathlib import Path

from common import lint_files, relative

SCANNED = ("benchmarks/ops", "src/tileops/validation/workloads")


def _case_lists(tree: ast.Module):
    """The value lists pytest turns into cases: the second argument of a
    ``parametrize(...)`` call, and the ``("a, b", [...])`` entry a fixture base
    expands into one."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "parametrize"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.List)
        ):
            yield node.args[1]
        elif (
            isinstance(node, ast.Tuple)
            and len(node.elts) == 2
            and isinstance(node.elts[0], ast.Constant)
            and isinstance(node.elts[0].value, str)
            and isinstance(node.elts[1], ast.List)
        ):
            yield node.elts[1]


def unnamed_cases(source: str) -> list[int]:
    """Line numbers of cases with no id.

    A ``pytest.param(...)`` counts wherever it is written, so a helper that builds the
    list is read too; a bare tuple counts only inside a parametrize value list.
    """
    tree = ast.parse(source)
    lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "param"
        and not any(kw.arg == "id" for kw in node.keywords)
    ]
    for case_list in _case_lists(tree):
        lines += [e.lineno for e in case_list.elts if isinstance(e, (ast.Tuple, ast.List))]
    return sorted(lines)


def _assigned(node: ast.AST) -> tuple[str, str] | None:
    """(target, value) of a single-target assignment, annotated or not; None otherwise."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        return ast.unparse(node.targets[0]), ast.unparse(node.value)
    if isinstance(node, ast.AnnAssign) and node.value is not None:
        return ast.unparse(node.target), ast.unparse(node.value)
    return None


def restated_gen_inputs(source: str) -> list[int]:
    """Lines of ``gen_inputs = CallWorkload.gen_inputs`` in a class ``CallWorkload`` leads."""
    lines = []
    for cls in ast.walk(ast.parse(source)):
        if not (
            isinstance(cls, ast.ClassDef)
            and cls.bases
            and isinstance(cls.bases[0], ast.Name)
            and cls.bases[0].id == "CallWorkload"
        ):
            continue
        lines += [
            node.lineno
            for node in cls.body
            if _assigned(node) == ("gen_inputs", "CallWorkload.gen_inputs")
        ]
    return sorted(lines)


def findings(path: Path) -> list[str]:
    """Cases in ``benchmarks/ops/`` with no id, and restated ``gen_inputs`` in ``src/tileops/validation/workloads/``."""
    rel = relative(path)
    if rel.startswith("benchmarks/ops/"):
        return [
            f"{rel}:{line}: parametrize case has no id — give it one naming the scenario it "
            "stands for"
            for line in unnamed_cases(path.read_text(encoding="utf-8"))
        ]
    if rel.startswith("src/tileops/validation/workloads/"):
        return [
            f"{rel}:{line}: gen_inputs = CallWorkload.gen_inputs restates the inherited "
            "method — delete it"
            for line in restated_gen_inputs(path.read_text(encoding="utf-8"))
        ]
    return []


def main(argv: list[str]) -> int:
    return lint_files(argv, __doc__, SCANNED, (".py",), findings)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
