#!/usr/bin/env python3
"""Flag TileLang forms that compile but do the wrong thing.

- ``T.reinterpret`` with the dtype first; the signature is ``T.reinterpret(value, dtype)``.
- A numeric literal cast to a narrow float (``T.cast(1.0, "float16")``), which rounds at
  build time. A narrow integer cast passes.
- A ``@tilelang.jit`` builder closing over a value provably not a scalar; the autotuner's
  cache key takes only ``int``, ``float``, ``str``, ``bool`` and ``None``. A value this
  cannot classify passes.
- ``and`` / ``or`` with a non-bool constant operand in a ``@T.prim_func`` or ``@T.macro``
  body, where TIR yields a bool rather than the operand.
- A file-level ``# ruff: noqa`` or ``# flake8: noqa``.
- ``os.environ`` or ``os.getenv`` in ``src/tileops/``, ``targets/``, ``benchmarks/`` or
  ``tests/models/references/``, and ``monkeypatch.setenv`` in ``tests/`` or ``benchmarks/``;
  that code takes arguments.
- TileLang's ``autotune`` reached in the same four trees outside ``tileops._kernels.autotune``; its
  cache key leaves out the input supplier.
- A ``functools`` memo cache in ``src/tileops/_kernels/`` or ``targets/`` outside
  ``tileops._kernels.build_target`` without a documented device-independent exemption, and a JIT
  object made at module or class scope there that ``@target_cache`` does not wrap; a cached build
  is keyed by the target it was built for.
- A ``call_extern`` / ``call_pure_extern`` target that is neither ``tileops::...`` nor in
  ``_EXTERN_TARGETS``, or that does not resolve to strings bound in the same file. Call the
  ``T.*`` intrinsic that emits it; a function no intrinsic emits joins ``_EXTERN_TARGETS``
  with its reason.
- A ``tileops::<name>`` extern target whose name, up to its template arguments, no header
  under a package's ``csrc/`` declares; a name an f-string builds is checked up to its first
  field, as the start of a declared name.
- Outside ``tileops._kernels.build_target``, a list or tuple holding both
  ``*CUDA_COMPILE_FLAGS`` and ``"-DENABLE_BF16"``; that is ``CUDA_BF16_COMPILE_FLAGS``.
- ``self.dtype_to_str(self.dtype)`` in a kernel class of ``src/tileops/_kernels/`` or
  ``targets/`` other than ``Kernel``; that is ``self.dtype_str``.
- In the same trees, a class whose first base is ``Kernel`` overriding ``_compile``,
  ``entry_for`` or ``default_config`` with the kind (sync or async), decorators, parameter names
  and defaults, and body of ``Kernel``'s own, docstrings and annotations aside; the override
  changes nothing.

A ``csrc`` header among the named files runs the default scan.

Exempt: an extern call carrying ``lint: extern-target allow: <reason>`` on its first line.
``T.Buffer`` is ruff's ``TID251``. Default scan: ``src/tileops/``, ``targets/``, ``tests/``,
``benchmarks/``.
"""

import ast
import functools
import io
import re
import symtable
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

import csrc_names_lint
from common import KERNEL_TESTS, REPO_ROOT, allowed_lines, is_kernel_class, lint_files
from csrc_names_lint import code_text

SCANNED = ("src/tileops", "targets", "tests", "benchmarks")

# A literal cast to one of these rounds where it is written.
_NARROW_FLOAT = re.compile(r"^(float16|bfloat16|float8[a-z0-9_]*)$")

# Where the dtype sits: `T.reinterpret(value, dtype)` and `T.cast(value, dtype)`
# take it second, `T.Cast(dtype, value)` first. The value takes the other slot.
_DTYPE_POS = {"reinterpret": 1, "cast": 1, "Cast": 0}

# Trees configured by their arguments, and the trees whose tests set arguments.
_NO_ENV_READ_TREES = (
    ("src", "tileops"),
    ("targets",),
    ("benchmarks",),
    ("tests", "models", "references"),
)
_NO_SETENV_TREES = (("tests",), ("benchmarks",), *(tuple(Path(t).parts) for t in KERNEL_TESTS))
_ENV_READ = (
    "reads the environment — code here is configured by its arguments; "
    "the environment is invisible to cache keys and callers"
)
_SETENV = "monkeypatch.setenv configures code through the environment — pass the argument instead"

# Where tuning goes through tileops._kernels.autotune, and the one file that wraps TileLang's.
_TILEOPS_AUTOTUNE_TREES = _NO_ENV_READ_TREES
_AUTOTUNE_WRAPPER = ("src", "tileops", "_kernels", "autotune.py")
_TILELANG_AUTOTUNE = (
    "TileLang's autotune keeps a result tuned on inputs the supplier no longer feeds — "
    "tune through tileops._kernels.autotune.autotune"
)

_TARGET_KEYED_TREES = (("src", "tileops", "_kernels"), ("targets",))
_TARGET_CACHE_MODULE = ("src", "tileops", "_kernels", "build_target.py")
_FUNCTOOLS_CACHES = frozenset({"lru_cache", "cache"})
_UNKEYED_CACHE = (
    "functools memo cache in kernel code — its key leaves out the target the build is for; "
    "use target_cache, or document device independence with lint: target-cache allow: <reason>"
)
_UNKEYED_JIT = (
    "module- or class-level JIT object not wrapped by @target_cache — its own cache is keyed "
    "by the arguments alone, so another target reuses its programs"
)

_BUILD_TARGET_MODULE = _TARGET_CACHE_MODULE
_BF16_FLAGS = "*CUDA_COMPILE_FLAGS with -DENABLE_BF16 spells CUDA_BF16_COMPILE_FLAGS — use that"
_KERNEL_BASE = ("src", "tileops", "_kernels", "kernel_base.py")
_DTYPE_STR = "self.dtype_to_str(self.dtype) is self.dtype_str — use that"
# Kernel methods a subclass copies without changing anything.
_INHERITED = ("_compile", "entry_for", "default_config")

# The CUDA functions a kernel may name in T.call_extern: no T.* intrinsic emits them.
_EXTERN_TARGETS = {
    # div.approx.f32 with no range guard; T.ieee_fdiv rounds exactly.
    "__fdividef",
    # The high 32 bits of a 32x32-bit product.
    "__umulhi",
    # Two 16-bit lanes of a 32-bit word, compared or maxed at once.
    "__vcmpeq2",
    "__vcmpgeu2",
    "__vcmpgtu2",
    "__vmaxu2",
    # The bulk reduce-add store from a shared pointer; T.atomic_add(..., use_tma=True)
    # emits the tensor-map form instead, one box at a time, with its own commit and wait.
    "tl::tma_store_add",
    # The trace marker placeholder, which src/tileops/trace/_passes.py rewrites before codegen.
    "tl_trace_marker",
}
_EXTERN_CALLS = ("call_extern", "call_pure_extern")

# The headers a tileops:: target names into. A target names a device function or a constant
# declared where every enclosing brace is a namespace's; ``namespace <name> {`` opens one.
_CSRC = tuple(REPO_ROOT / tree for tree in csrc_names_lint.SCANNED)
_CSRC_HEADERS = (".h", ".cuh", ".hpp")
_CSRC_DECLARATION = re.compile(
    r"__device__\b[^;{}()]*?\b(\w+)\s*\(|\bconstexpr\b[^;{}()=]*?\b(\w+)\s*="
)
_CSRC_SCOPE = re.compile(r"\bnamespace\s+(\w+)\s*\{|\{|\}")

_FILE_LEVEL_NOQA = re.compile(r"^#\s*(ruff|flake8)\s*:\s*noqa")
_DTYPE_NAME = re.compile(r"^(u?int[0-9]+|b?float[0-9]+|float8[a-z0-9_]*|bool|handle)$")


_NONSCALAR_KINDS = {
    ast.List: "list",
    ast.ListComp: "list",
    ast.Dict: "dict",
    ast.DictComp: "dict",
    ast.Set: "set",
    ast.SetComp: "set",
    ast.Tuple: "tuple",
    ast.GeneratorExp: "generator",
    ast.Lambda: "function",
}
_SCOPE = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_Func = ast.FunctionDef | ast.AsyncFunctionDef
_SCALAR_ANNOTATIONS = frozenset({"int", "float", "str", "bool", "None", "NoneType"})


def _attr_path(node: ast.AST) -> str | None:
    """Dotted name of an attribute chain, e.g. ``T.reinterpret``; None otherwise."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _is_dtype_expr(node: ast.AST) -> bool:
    """Whether the node names a dtype rather than carrying a value.

    A bare string (``"int32"``) or a bare attribute (``T.uint16``) names one.
    ``T.uint64(0)`` is a call, so it is a value and not this.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(_DTYPE_NAME.match(node.value))
    path = _attr_path(node) if isinstance(node, ast.Attribute) else None
    return bool(path and _DTYPE_NAME.match(path.rsplit(".", 1)[-1]))


def _is_numeric_literal(node: ast.AST) -> bool:
    """Whether the node is a number written in place, sign included."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float))


def _narrow_float(node: ast.AST) -> str | None:
    """The narrow float this node names, or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if _NARROW_FLOAT.match(node.value) else None
    path = _attr_path(node) if isinstance(node, ast.Attribute) else None
    if path and _NARROW_FLOAT.match(tail := path.rsplit(".", 1)[-1]):
        return tail
    return None


def _tilelang_names(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
    """The aliases of `tilelang.language` (``T`` if none), and bare imported names by member.

    Binding is read file-wide; a name rebound inside a function is not tracked.
    """
    aliases, bare = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases |= {a.asname or a.name for a in node.names if a.name == "tilelang.language"}
        elif isinstance(node, ast.ImportFrom):
            if node.module == "tilelang":
                aliases |= {a.asname or a.name for a in node.names if a.name == "language"}
            elif node.module == "tilelang.language":
                bare |= {a.asname or a.name: a.name for a in node.names}
    return aliases or {"T"}, bare


def _file_level_noqa_lines(text: str) -> list[int]:
    """Lines whose only content is a file-level suppression comment.

    The text in a docstring, or trailing a statement, suppresses no file and passes.
    """
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        return [
            tok.start[0]
            for tok in tokens
            if tok.type == tokenize.COMMENT
            and tok.line.lstrip().startswith("#")
            and _FILE_LEVEL_NOQA.match(tok.string)
        ]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def _member(node: ast.AST, aliases: set[str], bare: dict[str, str]) -> str | None:
    """The `tilelang.language` member this expression names, or None."""
    if isinstance(node, ast.Name):
        return bare.get(node.id)
    path = _attr_path(node)
    if not path or "." not in path:
        return None
    base, _, attr = path.rpartition(".")
    return attr if base in aliases else None


def _arg(call: ast.Call, pos: int, name: str) -> ast.AST | None:
    """The argument at *pos*, or the one passed as *name*."""
    if len(call.args) > pos:
        return call.args[pos]
    return next((k.value for k in call.keywords if k.arg == name), None)


def _jit_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """What this file binds to ``tilelang.jit``: module aliases, then bare names.

    The package re-exports ``jit`` over its own submodule, so ``import tilelang.jit as
    tj`` binds the decorator and the same import unaliased binds the package.
    """
    aliases, bare = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "tilelang":
                    aliases.add(a.asname or a.name)
                elif a.name == "tilelang.jit":
                    bare.add(a.asname) if a.asname else aliases.add("tilelang")
        elif isinstance(node, ast.ImportFrom) and node.module == "tilelang":
            bare |= {a.asname or a.name for a in node.names if a.name == "jit"}
    return aliases, bare


def _is_jit_builder(func: _Func, aliases: set[str], bare: set[str]) -> bool:
    """Whether ``tilelang.jit`` decorates this function, called or bare."""
    for dec in func.decorator_list:
        node = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(node, ast.Name) and node.id in bare:
            return True
        path = _attr_path(node)
        if path:
            base, _, attr = path.rpartition(".")
            if attr == "jit" and base in aliases:
                return True
    return False


def _nested_functions(tree: ast.Module) -> list[tuple[_Func, tuple[_Func, ...]]]:
    """Each function defined inside another, with every function enclosing it.

    A cell comes from any enclosing scope, so the chain is ordered innermost first — the
    order in which a name resolves.
    """
    pairs, stack = [], [(tree, ())]
    while stack:
        node, outer = stack.pop()
        for child in ast.iter_child_nodes(node):
            nested = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            if nested and outer:
                pairs.append((child, outer))
            stack.append((child, (child, *outer) if nested else outer))
    return pairs


def _own_scope(func: _Func) -> Iterator[ast.AST]:
    """Nodes belonging to this function's own scope, not to one nested inside it."""
    stack: list[ast.AST] = list(func.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPE):
            stack.extend(ast.iter_child_nodes(node))


def _function_tables(top: symtable.SymbolTable) -> dict[tuple[str, int], symtable.SymbolTable]:
    """Every function scope in the file, keyed by its name and ``def`` line."""
    tables: dict[tuple[str, int], symtable.SymbolTable] = {}
    stack = [top]
    while stack:
        table = stack.pop()
        if table.get_type() == "function":
            tables.setdefault((table.get_name(), table.get_lineno()), table)
        stack.extend(table.get_children())
    return tables


def _string_annotation_kind(annotation: str) -> str | None:
    """Classify a quoted annotation."""
    try:
        return _annotation_kind(ast.parse(annotation, mode="eval").body)
    except SyntaxError:
        return None if annotation in _SCALAR_ANNOTATIONS else annotation


def _annotation_kind(annotation: ast.AST | None) -> str | None:
    """What non-scalar this annotation provably names, or None."""
    if annotation is None:
        return None
    if isinstance(annotation, ast.Constant):
        if not isinstance(annotation.value, str):
            return None
        return _string_annotation_kind(annotation.value)
    if isinstance(annotation, ast.Name):
        return None if annotation.id in _SCALAR_ANNOTATIONS else annotation.id
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        left = _annotation_kind(annotation.left)
        right = _annotation_kind(annotation.right)
        return left or right
    if isinstance(annotation, ast.Subscript):
        head = annotation.value
        name = head.id if isinstance(head, ast.Name) else getattr(head, "attr", "")
        if name in ("Optional", "Union"):
            arms = annotation.slice
            elts = arms.elts if isinstance(arms, ast.Tuple) else [arms]
            for arm in elts:
                kind = _annotation_kind(arm)
                if kind:
                    return kind
            return None
        if name == "Literal":
            values = annotation.slice
            elts = values.elts if isinstance(values, ast.Tuple) else [values]
            for elt in elts:
                if not isinstance(elt, ast.Constant) or not isinstance(
                    elt.value, (int, float, str, bool, type(None))
                ):
                    return ast.unparse(annotation)
            return None
        return ast.unparse(annotation)
    if isinstance(annotation, ast.Attribute):
        return _attr_path(annotation)
    return None


def _nonscalar_kind(value: ast.AST, classes: set[str]) -> str | None:
    """What kind of non-scalar this expression provably builds; None, and passing, if unsure."""
    for node_type, kind in _NONSCALAR_KINDS.items():
        if isinstance(value, node_type):
            return kind
    if isinstance(value, ast.Call):
        func = value.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name in classes:
            return f"{name} instance"
    return None


def _nonscalar_closures(path: Path, text: str, tree: ast.Module) -> list[str]:
    """Free variables of a jit builder that provably hold something other than a scalar."""
    try:
        tables = _function_tables(symtable.symtable(text, str(path), "exec"))
    except (SyntaxError, ValueError):
        return []

    aliases, bare = _jit_names(tree)
    classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    out = []

    for func, outers in _nested_functions(tree):
        table = tables.get((func.name, func.lineno))
        if table is None or not _is_jit_builder(func, aliases, bare):
            continue
        free = {sym.get_name() for sym in table.get_symbols() if sym.is_free()}
        # Search enclosing scopes from nearest to farthest; shadowed names stop there.
        for outer in outers:
            args = outer.args
            params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            params += [arg for arg in (args.vararg, args.kwarg) if arg is not None]
            last: dict[str, tuple[int, str | None]] = {
                arg.arg: (outer.lineno, _annotation_kind(arg.annotation))
                for arg in params
                if arg.arg in free
            }
            bound = set(last)
            # The final assignment in a scope determines the captured cell value.
            for node in _own_scope(outer):
                # A def or class statement binds its name to something never scalar.
                if isinstance(node, _SCOPE) and node.name in free:
                    bound.add(node.name)
                    if node.lineno >= last.get(node.name, (-1, None))[0]:
                        kind = "class" if isinstance(node, ast.ClassDef) else "function"
                        last[node.name] = (node.lineno, kind)
                    continue
                if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not isinstance(target, ast.Name) or target.id not in free:
                        continue
                    bound.add(target.id)
                    if node.lineno >= last.get(target.id, (-1, None))[0]:
                        last[target.id] = (node.lineno, _nonscalar_kind(node.value, classes))
            out += [
                f"{path}:{lineno}: {func.name} closes over `{name}` ({kind}) — a jit "
                "builder's free variables enter the autotune cache key, which takes "
                "only int, float, str, bool and None"
                for name, (lineno, kind) in last.items()
                if kind
            ]
            free -= bound
    return sorted(out)


def _value_selecting_boolops(path: Path, tree: ast.Module, aliases, bare) -> list[str]:
    """``and`` / ``or`` with a non-bool constant operand inside a kernel or macro body."""
    out = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decorators = (d.func if isinstance(d, ast.Call) else d for d in func.decorator_list)
        if not any(_member(d, aliases, bare) in ("prim_func", "macro") for d in decorators):
            continue
        for node in ast.walk(func):
            if isinstance(node, ast.BoolOp) and any(
                isinstance(v, ast.Constant) and not isinstance(v.value, bool) for v in node.values
            ):
                op = "or" if isinstance(node.op, ast.Or) else "and"
                out.append(
                    f"{path}:{node.lineno}: `{op}` inside a TileLang kernel or macro builds a "
                    "TIR logical op, not the operand Python would pick — select the value "
                    "before the kernel body"
                )
    return out


def _in_trees(path: Path, trees: tuple[tuple[str, ...], ...]) -> bool:
    """Whether *path*, read relative to the repository, sits under one of *trees*."""
    try:
        parts = path.resolve().relative_to(REPO_ROOT).parts
    except ValueError:
        parts = path.parts
    return any(parts[: len(tree)] == tree for tree in trees)


def _environment_uses(path: Path, tree: ast.Module) -> list[str]:
    """Environment reads, and ``monkeypatch.setenv`` calls, in the trees that refuse them."""
    reads = _in_trees(path, _NO_ENV_READ_TREES)
    setenv = _in_trees(path, _NO_SETENV_TREES)
    # Every name this file binds to the `os` module, so an alias reads as `os` does.
    modules = {"os"} | {
        a.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for a in node.names
        if a.name == "os" and a.asname
    }
    env_paths = {f"{m}.{attr}" for m in modules for attr in ("environ", "getenv")}
    out = []
    for node in ast.walk(tree):
        if reads and isinstance(node, ast.ImportFrom) and node.module == "os":
            if any(a.name in ("environ", "getenv") for a in node.names):
                out.append(f"{path}:{node.lineno}: {_ENV_READ}")
        elif reads and isinstance(node, ast.Attribute):
            if _attr_path(node) in env_paths:
                out.append(f"{path}:{node.lineno}: {_ENV_READ}")
        elif (
            setenv and isinstance(node, ast.Call) and _attr_path(node.func) == "monkeypatch.setenv"
        ):
            out.append(f"{path}:{node.lineno}: {_SETENV}")
    return out


def _resolved(path: str | None, aliases: dict[str, str]) -> str | None:
    """*path* with its first name replaced by the module that name aliases."""
    if path is None:
        return None
    head, dot, rest = path.partition(".")
    return aliases.get(head, head) + dot + rest


def _tilelang_autotune_uses(path: Path, tree: ast.Module) -> list[str]:
    """Imports of TileLang's ``autotune``, and ``tilelang.autotune(r.autotune)`` attributes,
    outside the TileOPs wrapper."""
    if not _in_trees(path, _TILEOPS_AUTOTUNE_TREES) or _in_trees(path, (_AUTOTUNE_WRAPPER,)):
        return []
    modules = ("tilelang", "tilelang.autotuner", "tilelang.autotuner.tuner")
    # Every name this file binds to one of those modules, so `tl.autotune` reads as
    # `tilelang.autotune`.
    aliases = {
        a.asname: a.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for a in node.names
        if a.asname and a.name in modules
    }
    aliases.update(
        {
            a.asname or a.name: f"{node.module}.{a.name}"
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module in modules
            for a in node.names
            if f"{node.module}.{a.name}" in modules
        }
    )
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            if any(a.name == "autotune" for a in node.names):
                out.append(f"{path}:{node.lineno}: {_TILELANG_AUTOTUNE}")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "autotune"
            and _resolved(_attr_path(node.value), aliases) in modules
        ):
            out.append(f"{path}:{node.lineno}: {_TILELANG_AUTOTUNE}")
    return out


def _unkeyed_caches(path: Path, tree: ast.Module, text: str) -> list[str]:
    """Find kernel caches that omit the build target."""
    if not _in_trees(path, _TARGET_KEYED_TREES) or _in_trees(path, (_TARGET_CACHE_MODULE,)):
        return []
    out = []
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(
                {
                    a.asname or a.name: a.name
                    for a in node.names
                    if a.name in {"tilelang", "functools"}
                }
            )
        elif isinstance(node, ast.ImportFrom) and node.module in {"tilelang", "functools"}:
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
    allowed = allowed_lines(text, "target-cache")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)) and (
            _resolved(_attr_path(node), aliases)
            in {f"functools.{name}" for name in _FUNCTOOLS_CACHES}
            and node.lineno not in allowed
        ):
            out.append(f"{path}:{node.lineno}: {_UNKEYED_CACHE}")
    scopes = [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]
    for scope in scopes:
        for node in scope.body:
            if isinstance(node, ast.ClassDef):
                continue
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # A JIT object made here, such as one held in a registry, outlives every call.
                out.extend(
                    f"{path}:{call.lineno}: {_UNKEYED_JIT}"
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call)
                    and _resolved(_attr_path(call.func), aliases) == "tilelang.jit"
                )
                continue
            # Direct wrapping is required to bypass the JIT object's argument-only cache.
            names = [
                _resolved(_attr_path(d.func if isinstance(d, ast.Call) else d), aliases)
                for d in node.decorator_list
            ]
            jit = names.index("tilelang.jit") if "tilelang.jit" in names else None
            if jit is not None and names[jit - 1 : jit] != ["target_cache"]:
                out.append(f"{path}:{node.lineno}: {_UNKEYED_JIT}")
    return out


def _strings(node: ast.AST, assigned: dict[str, list[str] | None]) -> list[str] | None:
    """The strings *node* can evaluate to, an f-string's fields read as ``{}``; None if unknown."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return ["".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _strings(node.left, assigned), _strings(node.right, assigned)
        return None if left is None or right is None else [a + b for a in left for b in right]
    if isinstance(node, ast.IfExp):
        body, orelse = _strings(node.body, assigned), _strings(node.orelse, assigned)
        return None if body is None or orelse is None else body + orelse
    if isinstance(node, ast.Name):
        return assigned.get(node.id)
    return None


def _string_bindings(tree: ast.Module) -> dict[str, list[str] | None]:
    """Each name the file binds, mapped to the strings it can hold; None where one is unknown.

    Bindings from every scope merge. Any binding but an assignment of a string expression
    (an import, a parameter, a loop target, an unpacking, ...) makes the name unknown.
    """
    out: dict[str, list[str] | None] = {}
    # The Name nodes an Assign below records itself, so the Store pass skips exactly those.
    recorded: set[int] = set()

    def bind(name: str, values: list[str] | None) -> None:
        known = out.get(name, [])
        out[name] = None if values is None or known is None else known + values

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bind(alias.asname or alias.name, None)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bind(alias.asname or alias.name.split(".", 1)[0], None)
        elif isinstance(node, ast.arg):
            bind(node.arg, None)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            or isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and node.name
        ):
            bind(node.name, None)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bind(node.rest, None)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    bind(target.id, _strings(node.value, {}))
                    recorded.add(id(target))
                else:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            bind(name.id, None)
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and id(node) not in recorded
        ):
            # Loop, with, comprehension, walrus and augmented targets.
            bind(node.id, None)
    return out


@functools.cache
def _csrc_names() -> frozenset[str]:
    """The functions and constants the headers under each ``csrc`` declare at namespace
    scope, each qualified by its namespaces below ``tileops`` (``ns::name``, or ``name``)."""
    names = set()
    for header in sorted(path for tree in _CSRC for path in tree.rglob("*")):
        if header.suffix not in _CSRC_HEADERS:
            continue
        code = code_text(header.read_text(encoding="utf-8"))
        # Each open brace's namespace name, None for any other scope.
        scopes: list[str | None] = []
        events = sorted(
            [(m.start(), 0, m) for m in _CSRC_DECLARATION.finditer(code)]
            + [(m.end() - 1, 1, m) for m in _CSRC_SCOPE.finditer(code)]
        )
        for _, kind, match in events:
            if kind == 1:
                if match.group() == "}":
                    if scopes:
                        scopes.pop()
                else:
                    scopes.append(match.group(1))
            elif scopes and None not in scopes:
                name = next(group for group in match.groups() if group)
                names.add("::".join([*scopes[1:], name]))  # below the outer tileops
    return frozenset(names)


def _declared(function: str) -> bool:
    """Whether a csrc header declares the ``tileops::`` *function*, its template arguments cut,
    under the same namespace path.

    An f-string's field, read as ``{}``, ends the literal part, which then has to start a
    declared name.
    """
    literal = function.removeprefix("tileops::").split("{", 1)[0]
    if "{" in function:
        return any(name.startswith(literal) for name in _csrc_names())
    return literal in _csrc_names()


def _extern_targets(path: Path, text: str, tree: ast.Module) -> list[str]:
    """Extern calls whose target is outside ``tileops::`` and ``_EXTERN_TARGETS``, or names a
    ``tileops::`` function no csrc header declares."""
    assigned = _string_bindings(tree)
    allowed = allowed_lines(text, "extern-target")
    allow = 'or add "# lint: extern-target allow: <reason>" on the line'
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.lineno in allowed:
            continue
        func = node.func
        member = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if member not in _EXTERN_CALLS:
            continue
        target = _arg(node, 1, "func_name")
        names = None if target is None else _strings(target, assigned)
        if names is None:
            out.append(
                f"{path}:{node.lineno}: {member} target does not resolve to a string bound in "
                f"this file — name the function with a string literal, {allow}"
            )
            continue
        for name in names:
            function = name.split("<", 1)[0]
            if function.startswith("tileops::"):
                if not _declared(function):
                    out.append(
                        f"{path}:{node.lineno}: {member}({function!r}) — no header under "
                        f"a package's csrc/ declares it, {allow}"
                    )
            elif function not in _EXTERN_TARGETS:
                out.append(
                    f"{path}:{node.lineno}: {member}({function!r}) — call the T.* intrinsic "
                    "that emits it; a function no intrinsic emits joins _EXTERN_TARGETS"
                )
    return out


def _bf16_flag_lists(path: Path, tree: ast.Module) -> list[str]:
    """Lists and tuples extending ``CUDA_COMPILE_FLAGS`` with the BF16 define by hand."""
    if _in_trees(path, (_BUILD_TARGET_MODULE,)):
        return []
    # Every name this file binds to CUDA_COMPILE_FLAGS, so an alias reads as the constant.
    names = {"CUDA_COMPILE_FLAGS"} | {
        a.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for a in node.names
        if a.name == "CUDA_COMPILE_FLAGS" and a.asname
    }

    def standard(elt: ast.AST) -> bool:
        if not isinstance(elt, ast.Starred):
            return False
        value = elt.value
        return (isinstance(value, ast.Name) and value.id in names) or (
            isinstance(value, ast.Attribute) and value.attr == "CUDA_COMPILE_FLAGS"
        )

    return [
        f"{path}:{node.lineno}: {_BF16_FLAGS}"
        for node in ast.walk(tree)
        if isinstance(node, (ast.List, ast.Tuple))
        and any(standard(e) for e in node.elts)
        and any(isinstance(e, ast.Constant) and e.value == "-DENABLE_BF16" for e in node.elts)
    ]


def _dtype_str_spellings(path: Path, tree: ast.Module) -> list[str]:
    """``self.dtype_to_str(self.dtype)`` calls in kernel classes other than ``Kernel``."""
    if not _in_trees(path, _TARGET_KEYED_TREES) or _in_trees(path, (_KERNEL_BASE,)):
        return []
    lines = {
        node.lineno
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef) and is_kernel_class(cls)
        for node in ast.walk(cls)
        if isinstance(node, ast.Call) and ast.unparse(node) == "self.dtype_to_str(self.dtype)"
    }
    return [f"{path}:{line}: {_DTYPE_STR}" for line in sorted(lines)]


def _method_shape(func: _Func) -> str:
    """*func*'s kind, decorators, signature and body, without its docstring or annotations."""
    body = func.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    args = func.args
    signature = [
        [p.arg for p in args.posonlyargs],
        [p.arg for p in args.args],
        args.vararg and args.vararg.arg,
        [p.arg for p in args.kwonlyargs],
        args.kwarg and args.kwarg.arg,
        [ast.dump(d) if d else None for d in (*args.defaults, *args.kw_defaults)],
    ]
    return repr(
        (
            type(func).__name__,
            [ast.dump(d) for d in func.decorator_list],
            signature,
            [ast.dump(stmt) for stmt in body],
        )
    )


@functools.cache
def _kernel_base_shapes() -> dict[str, str]:
    """The shape of each method in ``_INHERITED`` as ``Kernel`` defines it."""
    tree = ast.parse((REPO_ROOT / Path(*_KERNEL_BASE)).read_text(encoding="utf-8"))
    kernel = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Kernel")
    return {
        node.name: _method_shape(node)
        for node in kernel.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _INHERITED
    }


def _unchanged_overrides(path: Path, tree: ast.Module) -> list[str]:
    """Methods of a direct ``Kernel`` subclass that repeat ``Kernel``'s own definition."""
    if not _in_trees(path, _TARGET_KEYED_TREES) or _in_trees(path, (_KERNEL_BASE,)):
        return []
    out = []
    for cls in ast.walk(tree):
        if not (
            isinstance(cls, ast.ClassDef)
            and cls.bases
            and isinstance(cls.bases[0], ast.Name)
            and cls.bases[0].id == "Kernel"
        ):
            continue
        for node in cls.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in _INHERITED
                and _method_shape(node) == _kernel_base_shapes().get(node.name)
            ):
                out.append(
                    f"{path}:{node.lineno}: {cls.name}.{node.name} repeats Kernel.{node.name} "
                    "— delete the override"
                )
    return out


def findings(path: Path) -> list[str]:
    """Violations in one file, each rendered as ``path:line: message``."""
    if not path.is_file():
        return []
    raw = path.read_bytes()
    try:
        # Decode as Python does, honouring a BOM and a `coding:` line.
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        text = raw.decode(encoding)
    except (SyntaxError, UnicodeDecodeError) as exc:
        return [f"{path}:1: source could not be decoded ({exc}) — nothing here could read it"]
    out = []

    for line in _file_level_noqa_lines(text):
        out.append(f"{path}:{line}: file-level lint suppression — waive the one finding inline")

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return out  # check-ast reports it; nothing here to add

    out += _nonscalar_closures(path, text, tree)
    out += _environment_uses(path, tree)
    out += _tilelang_autotune_uses(path, tree)
    out += _unkeyed_caches(path, tree, text)
    out += _bf16_flag_lists(path, tree)
    out += _dtype_str_spellings(path, tree)
    out += _unchanged_overrides(path, tree)

    aliases, bare = _tilelang_names(tree)
    out += _value_selecting_boolops(path, tree, aliases, bare)
    out += _extern_targets(path, text, tree)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        member = _member(node.func, aliases, bare)
        if member not in _DTYPE_POS:
            continue

        dtype_pos = _DTYPE_POS[member]
        dtype = _arg(node, dtype_pos, "dtype")
        value = _arg(node, 1 - dtype_pos, "value")

        # A dtype sitting in the value slot is the swapped call.
        if member == "reinterpret" and value is not None and _is_dtype_expr(value):
            out.append(f"{path}:{node.lineno}: T.reinterpret takes the value first, then the dtype")
            continue

        if (
            dtype is not None
            and value is not None
            and _is_numeric_literal(value)
            and (dt := _narrow_float(dtype))
        ):
            out.append(
                f"{path}:{node.lineno}: literal cast to {dt} rounds at build time — "
                "reference x.dtype, or compute wider and cast at the boundary"
            )

    return out


def main(argv: list[str]) -> int:
    # A csrc header edit can break any extern target, so a named header scans every consumer.
    if any(Path(arg).suffix in _CSRC_HEADERS for arg in argv):
        argv = [arg for arg in argv if arg.startswith("-")]
    return lint_files(argv, __doc__, SCANNED, (".py",), findings)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
