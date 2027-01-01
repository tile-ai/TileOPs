#!/usr/bin/env python3
"""Flag an import that crosses a layer or package boundary.

- ``src/tileops/_kernels/`` imports ``tileops._ops``; kernels sit below ops. An import under
  ``if TYPE_CHECKING:`` is exempt: it is type-only and adds no runtime dependency. Kernels
  may import ``tileops.manifest``, which every layer depends on.
- a ``call_spec.py`` under ``src/tileops/_kernels/`` imports ``tilelang``, or a kernel module:
  an interface is implemented from its contract alone. It may import another ``call_spec``,
  ``constants`` and ``kernel_base``. An import under ``if TYPE_CHECKING:`` is exempt.
- ``benchmarks/``, ``workloads/``, ``src/tileops/models/`` or ``integrations/`` imports
  ``tileops._kernels`` or ``tileops._ops``; they reach ops through the public op interface.
- ``src/tileops/`` imports an inference engine (``sglang``, ``vllm``) or its TileOPs plugin
  (``tileops_sglang``, ``tileops_vllm``); engine code lives in ``integrations/<engine>/``.
- ``src/tileops/`` imports a single-underscore symbol from a module in another package
  directory; a helper shared across packages is public in its module. Importing a private
  module is allowed, and so is sharing a private symbol within one directory.

Every import is read, at any nesting depth; ``from tileops import _ops`` counts as an import
of ``tileops._ops``. Exempt: ``lint: import-boundary allow: <reason>`` on a line of the
import statement. Default scan: ``src/tileops/``, ``benchmarks/``, ``workloads/``,
``scripts/``, ``tests/``, ``integrations/``.
"""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

from common import REPO_ROOT, allow_marker, lint_files, relative

SCANNED = ("src/tileops", "benchmarks", "workloads", "scripts", "tests", "integrations")

_ALLOW = allow_marker("import-boundary")
_SRC = "src"

# (trees the rule applies to, module prefixes they must not import, why)
_LAYER_RULES = (
    (
        ("src/tileops/_kernels/",),
        ("tileops._ops",),
        "kernels sit below ops — move the shared name down into _kernels or the manifest",
    ),
    (
        ("benchmarks/", "workloads/", "src/tileops/models/", "integrations/"),
        ("tileops._kernels", "tileops._ops"),
        "use the public op interface — an internal import ties this to one implementation",
    ),
    (
        ("src/tileops/",),
        ("sglang", "vllm", "tileops_sglang", "tileops_vllm"),
        "tileops does not depend on an inference engine — put engine code in integrations/",
    ),
)

# What a call_spec.py may import from tileops._kernels, by the module's last name.
_CONTRACT_MODULES = {"call_spec", "constants", "kernel_base"}


def _within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _module_path(module: str, root: Path) -> Path | None:
    """The file or package directory under ``<root>/src`` that *module* names, or None."""
    base = root / _SRC / Path(*module.split("."))
    if (base / "__init__.py").is_file():
        return base
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    return None


def _package_dir(module: str, root: Path) -> Path | None:
    """The directory holding *module*'s code: the package itself, or a module's parent."""
    path = _module_path(module, root)
    if path is None:
        return None
    return path if path.is_dir() else path.parent


def _absolute(node: ast.ImportFrom, rel: str) -> str | None:
    """The absolute module a ``from ... import`` names; None for an unresolvable relative one."""
    if not node.level:
        return node.module
    parts = Path(rel).parts
    if parts[:1] != (_SRC,) or len(parts) <= node.level:
        return None
    package = list(parts[1 : len(parts) - node.level])
    return ".".join(package + ([node.module] if node.module else []))


def _type_checking_imports(tree: ast.Module) -> set[int]:
    """The ids of import nodes inside an ``if TYPE_CHECKING:`` body."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) in (
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
        ):
            out |= {
                id(n)
                for stmt in node.body
                for n in ast.walk(stmt)
                if isinstance(n, ast.Import | ast.ImportFrom)
            }
    return out


def _imports(tree: ast.Module, rel: str) -> Iterator[tuple[ast.AST, str, str | None]]:
    """Each imported name as (node, module, symbol).

    ``import a.b`` yields ``("a.b", None)``; ``from a import b`` yields ``("a", "b")``.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = _absolute(node, rel)
            if module is not None:
                for alias in node.names:
                    yield node, module, alias.name


def source_findings(source: str, rel: str, root: Path = REPO_ROOT) -> list[tuple[int, str]]:
    """(line, message) for each boundary-crossing import in *source*, read as file *rel*.

    *rel* is the path relative to *root*, which holds the ``src/`` tree that imports resolve
    against.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    type_only = _type_checking_imports(tree)
    out = []
    for node, module, symbol in _imports(tree, rel):
        marked = any(_ALLOW.search(lines[n - 1]) for n in range(node.lineno, node.end_lineno + 1))
        if marked:
            continue
        message = (
            _layer_message(rel, module, symbol, id(node) in type_only)
            or (id(node) not in type_only and _contract_message(rel, module, symbol))
            or _private_message(rel, module, symbol, root)
        )
        # One finding per statement and reason, however many names it imports.
        if message and (node.lineno, message) not in out:
            out.append((node.lineno, message))
    return out


def _layer_message(rel: str, module: str, symbol: str | None, type_only: bool) -> str | None:
    full = f"{module}.{symbol}" if symbol and symbol != "*" else module
    for trees, banned, why in _LAYER_RULES:
        if not rel.startswith(trees):
            continue
        if type_only and trees == ("src/tileops/_kernels/",):
            continue
        for prefix in banned:
            if _within(full, prefix) or _within(module, prefix):
                return f"imports {prefix} — {why}"
    return None


def _contract_message(rel: str, module: str, symbol: str | None) -> str | None:
    if not (rel.startswith("src/tileops/_kernels/") and rel.endswith("/call_spec.py")):
        return None
    if _within(module, "tilelang"):
        return (
            "imports tilelang — a call spec states the contract; keep build options in the kernels"
        )
    full = f"{module}.{symbol}" if symbol and symbol != "*" else module
    if not _within(full, "tileops._kernels"):
        return None
    if {module.rpartition(".")[2], symbol} & _CONTRACT_MODULES:
        return None
    return f"imports {full} — a call spec reads no kernel; move the shared name into the call spec"


def _private_message(rel: str, module: str, symbol: str | None, root: Path) -> str | None:
    if symbol is None or not _private(symbol) or not _within(module, "tileops"):
        return None
    if _module_path(f"{module}.{symbol}", root) is not None:
        return None  # a private module, not a symbol
    if not rel.startswith(f"{_SRC}/tileops/"):
        return None
    home = _package_dir(module, root)
    if home is not None and home != (root / rel).parent:
        return (
            f"imports private {symbol} from {module}, another package directory — make it "
            "public in its module, or move it next to its users"
        )
    return None


def findings(path: Path) -> list[str]:
    rel = relative(path)
    if not rel.startswith(SCANNED):
        return []
    source = path.read_text(encoding="utf-8")
    try:
        found = source_findings(source, rel)
    except SyntaxError:
        return []  # check-ast reports it
    return [f"{rel}:{line}: {message}" for line, message in found]


def main(argv: list[str]) -> int:
    return lint_files(argv, __doc__, SCANNED, (".py",), findings)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
