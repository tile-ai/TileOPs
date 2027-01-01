#!/usr/bin/env python3
"""Flag code that loses the device a call runs on.

- A ``torch.cuda`` or ``torch._C._cuda_*`` call in the files ``SCANNED`` lists. The op layer,
  the backend protocol and the benchmark harness serve CUDA and every other device alike, so
  they reach the call's device through ``tileops._utils.device`` and ``torch.accelerator``. A
  ``torch.cuda`` or ``torch._C._cuda_*`` call there makes the path CUDA's again.
- In ``src/tileops/_kernels/`` and ``targets/``, a zero-argument ``super().__init__()`` in the ``__init__`` of
  a kernel class (a direct base named ``Kernel``, ``<Name>Kernel`` or ``<Name>KernelBase``)
  that takes a parameter named ``call``. The kernel then builds for the current device
  instead of the call's; forward ``device_index=call.device_index``.

Exempt: ``# lint: device-api allow: <reason>`` on the line, for code that runs on CUDA only,
such as CUPTI timing. Default scan: the files and trees in ``SCANNED``, and ``KERNELS``.
"""

import ast
import sys
from pathlib import Path

from common import allow_marker, is_kernel_class, lint_files, relative

SCANNED = (
    "src/tileops/backend",
    "src/tileops/_kernels/build_target.py",
    "src/tileops/_kernels/call_spec.py",
    "src/tileops/_kernels/kernel_base.py",
    "src/tileops/_ops/_signature_codegen.py",
    "src/tileops/_ops/compile_boundary.py",
    "src/tileops/_ops/op_base.py",
    "src/tileops/_utils/device.py",
    "benchmarks/api.py",
    "benchmarks/baselines.py",
    "benchmarks/conftest.py",
    "benchmarks/report.py",
    "benchmarks/timing.py",
)

# Where a call-based kernel constructor forwards the call's device.
KERNELS = ("src/tileops/_kernels", "targets")

_ALLOW = allow_marker("device-api")


def _c_ext_aliases(tree: ast.AST) -> set[str]:
    """Local names bound to ``torch._C`` via ``import torch._C as ...`` or ``from torch import _C``."""
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch._C" and alias.asname:
                    aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.module == "torch":
            for alias in node.names:
                if alias.name == "_C":
                    aliases.add(alias.asname or "_C")
    return aliases


def _names_cuda(node: ast.AST, c_aliases: set[str]) -> bool:
    """Whether *node* reaches ``torch.cuda`` or ``torch._C._cuda_*``."""
    if isinstance(node, ast.Attribute):
        owner = ast.unparse(node.value)
        return owner == "torch.cuda" or (
            (owner == "torch._C" or owner in c_aliases) and node.attr.startswith("_cuda_")
        )
    if isinstance(node, ast.Import):
        return any(a.name == "torch.cuda" or a.name.startswith("torch.cuda.") for a in node.names)
    if isinstance(node, ast.ImportFrom) and node.module:
        return (
            node.module == "torch.cuda"
            or node.module.startswith("torch.cuda.")
            or (node.module == "torch" and any(a.name == "cuda" for a in node.names))
            or (node.module == "torch._C" and any(a.name.startswith("_cuda_") for a in node.names))
        )
    return False


def source_findings(source: str) -> list[int]:
    """Lines reaching ``torch.cuda`` or ``torch._C._cuda_*`` in *source* with no allow marker.

    An import of it is flagged as well as an attribute access, so an alias cannot hide one.
    """
    lines = source.splitlines()
    tree = ast.parse(source)
    c_aliases = _c_ext_aliases(tree)
    used = {node.lineno for node in ast.walk(tree) if _names_cuda(node, c_aliases)}
    return sorted(n for n in used if not _ALLOW.search(lines[n - 1]))


def _is_bare_super_init(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and not node.args
        and not node.keywords
        and ast.unparse(node.func) == "super().__init__"
    )


def dropped_device_lines(source: str) -> list[int]:
    """Lines of a zero-argument ``super().__init__()`` in a kernel ``__init__`` taking ``call``."""
    lines = source.splitlines()
    out = []
    for cls in ast.walk(ast.parse(source)):
        if not (isinstance(cls, ast.ClassDef) and is_kernel_class(cls)):
            continue
        for init in cls.body:
            if not (isinstance(init, ast.FunctionDef) and init.name == "__init__"):
                continue
            args = init.args
            params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            if not any(p.arg == "call" for p in params):
                continue
            out += [
                node.lineno
                for node in ast.walk(init)
                if _is_bare_super_init(node) and not _ALLOW.search(lines[node.lineno - 1])
            ]
    return sorted(out)


def _under(rel: str, tree: str) -> bool:
    return rel == tree or rel.startswith(f"{tree}/")


def findings(path: Path) -> list[str]:
    rel = relative(path)
    out = []
    if any(_under(rel, s) for s in SCANNED):
        out += [
            f"{rel}:{line}: torch.cuda or torch._C._cuda_* in a path every device runs through — "
            "use tileops._utils.device or torch.accelerator, or mark CUDA-only code "
            "'# lint: device-api allow: <reason>'"
            for line in source_findings(path.read_text())
        ]
    if any(_under(rel, tree) for tree in KERNELS):
        out += [
            f"{rel}:{line}: super().__init__() drops the call's device — pass "
            "device_index=call.device_index"
            for line in dropped_device_lines(path.read_text())
        ]
    return out


def main(argv: list[str]) -> int:
    return lint_files(argv, __doc__, (*SCANNED, *KERNELS), (".py",), findings)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
