"""Structural gates for the validation code (docs/design/layer-boundaries.md §Test and
§Workloads layer)."""

import ast
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL_TESTS = tuple(str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.glob("targets/*/*/tests"))
CONSUMERS = ("tests/ops", *KERNEL_TESTS, "benchmarks/ops")
VALIDATION = "src/tileops/validation"


def _offenders(directories: Iterable[str], hits_of: Callable[[ast.AST], str | None]) -> dict:
    """Map each file under *directories* to the descriptions *hits_of* gives its nodes."""
    offenders = {}
    for directory in directories:
        paths = sorted((REPO_ROOT / directory).rglob("*.py"))
        assert paths, f"{directory} holds no file to check"
        for path in paths:
            if path.resolve() == Path(__file__).resolve():
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            hits = [hit for node in ast.walk(tree) if (hit := hits_of(node)) is not None]
            if hits:
                offenders[str(path.relative_to(REPO_ROOT))] = hits
    return offenders


def _methods_named(*names: str) -> Callable[[ast.AST], str | None]:
    """A node test matching a method of one of *names* that any class defines."""

    def hits_of(node: ast.AST) -> str | None:
        if isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, ast.FunctionDef) and m.name in names]
            if methods:
                return ", ".join(f"{node.name}.{m.name} (line {m.lineno})" for m in methods)
        return None

    return hits_of


def test_tests_do_not_author_gen_inputs() -> None:
    assert _offenders(["tests", *KERNEL_TESTS], _methods_named("gen_inputs")) == {}


def test_workloads_carry_no_consumer_execution() -> None:
    names = ("check", "calculate_flops", "calculate_memory")
    assert _offenders([f"{VALIDATION}/workloads"], _methods_named(*names)) == {}


def _imports_of(banned: Callable[[str], bool]) -> Callable[[ast.AST], str | None]:
    """A node test matching an import of a module or name *banned* accepts."""

    def hits_of(node: ast.AST) -> str | None:
        if isinstance(node, ast.ImportFrom):
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            return None
        return f"line {node.lineno}" if any(map(banned, names)) else None

    return hits_of


def test_validation_does_not_import_what_is_not_shipped() -> None:
    """Benchmarks and tests use the validation code; the dependency never runs back."""
    unshipped = _imports_of(lambda name: name.split(".")[0] in ("benchmarks", "tests"))
    assert _offenders([VALIDATION], unshipped) == {}


def test_model_references_do_not_import_the_benchmarks() -> None:
    benchmarks = _imports_of(lambda name: name.split(".")[0] == "benchmarks")
    assert _offenders(["tests/models/references"], benchmarks) == {}


def test_workloads_do_not_import_the_runner() -> None:
    """The runner, its timing and its reports consume the workloads."""
    runner = _imports_of(
        lambda name: (
            name.startswith("tileops.validation")
            and not name.startswith("tileops.validation.workloads")
        )
    )
    assert _offenders([f"{VALIDATION}/workloads"], runner) == {}


def test_workloads_do_not_seed_the_global_rng() -> None:
    """A workload that reseeds the global RNG moves every later draw in the session.

    The conftests seed it once per test; an input that must not move with the
    stream takes ``WorkloadBase.rng()`` instead. ``generator.manual_seed(...)``
    seeds a generator the workload owns, which is what the rule asks for.
    """

    def seeds_global_rng(node: ast.AST) -> str | None:
        if not isinstance(node, ast.Call):
            return None
        func = node.func
        seeds = (isinstance(func, ast.Name) and func.id == "manual_seed") or (
            isinstance(func, ast.Attribute)
            and func.attr == "manual_seed"
            and isinstance(func.value, ast.Name)
            and func.value.id == "torch"
        )
        return f"line {node.lineno}" if seeds else None

    trees = [f"{VALIDATION}/workloads", "tests/models/references"]
    assert _offenders(trees, seeds_global_rng) == {}


def test_consumers_do_not_override_workload_contract():
    assert _offenders(CONSUMERS, _methods_named("ref_program", "verification")) == {}

    def builds_evidence(node: ast.AST) -> str | None:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"Exact", "Partial", "Custom"}
        ):
            return f"line {node.lineno}"
        return None

    assert _offenders(CONSUMERS, builds_evidence) == {}


def test_consumers_do_not_define_private_numerical_comparators():
    def defines_comparator(node: ast.AST) -> str | None:
        if (
            isinstance(node, ast.FunctionDef)
            and not node.name.startswith("test_")
            and ("compare" in node.name or "tolerance" in node.name)
        ):
            return f"line {node.lineno} {node.name}"
        return None

    assert _offenders(CONSUMERS, defines_comparator) == {}
