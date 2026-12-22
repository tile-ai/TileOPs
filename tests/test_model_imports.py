"""The import directions between the ops, the models in ``tileops.models`` and the repo.

The ops in ``src/tileops`` depend on no model and no checkpoint package; ``tileops.models``
reaches no private ``tileops`` module outside itself and reads checkpoints only through
``safetensors``; a model's reference imports no ``tileops``; references, op tests and benchmarks
do not depend on a model. A model package, its reference and its tests import no other model's
code, only the shared modules, so each model can be released alone. Whether a model computes only
through ops is a review question, not an import one.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

pytestmark = [pytest.mark.smoke, pytest.mark.structural]

_ROOT = Path(__file__).resolve().parents[1]
_MODELS = "tileops.models"
_MODELS_DIR = Path("src/tileops/models")
_REPO_ONLY = ("workloads", "tests", "benchmarks")
_CHECKPOINT = ("safetensors", "transformers", "huggingface_hub")
# The checkpoint package the models read shards with, the ``tileops[models]`` extra.
_MODEL_CHECKPOINT = ("safetensors",)
# The modules under ``tileops.models`` and ``workloads.models`` every model may import.
_MODEL_SHARED = ("_components", "_causal_lm", "_loader", "_hf_config")
_REFERENCE_SHARED = ("checkpoint", "reference_request", "rounding", "torch_paths")


def _dotted(node: ast.AST) -> str | None:
    """``a.b.c`` for an attribute chain rooted at a name, else None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _imports(root: Path, skip: Path | None = None) -> list[tuple[str, str]]:
    """``(location, module)`` for every import in the Python files under ``root``, a relative one
    with its leading dots, and for every ``tileops.<...>`` attribute chain, which reaches a module
    as an import does. Files under ``skip`` are left out."""
    found = []
    for path in sorted(root.rglob("*.py")):
        if skip is not None and path.is_relative_to(skip):
            continue
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level:
                names = ["." * node.level + (node.module or "")]
            elif isinstance(node, ast.Attribute) and (chain := _dotted(node)):
                names = [chain] if chain.startswith("tileops.") else []
            else:
                continue
            found += [(f"{path.relative_to(root)}:{node.lineno}", name) for name in names]
    return found


def _is_models(name: str) -> bool:
    return name == _MODELS or name.startswith(f"{_MODELS}.")


def _package_violations(root: Path) -> list[str]:
    """Imports under ``root`` (the package), its models left out, of a repo-only tree, a checkpoint
    package or a model."""
    banned = (*_REPO_ONLY, *_CHECKPOINT)
    return [
        f"{at}: {name}"
        for at, name in _imports(root, skip=root / "models")
        if name.split(".")[0] in banned or _is_models(name)
    ]


def _model_violations(root: Path) -> list[str]:
    """Imports under ``root`` (the models) of a private ``tileops`` module outside the models, of a
    checkpoint package other than the one the models read, or of the trees that test them: a model
    that reached its reference would be checked against itself."""
    found = []
    for at, name in _imports(root):
        top, *rest = name.split(".")
        private = top == "tileops" and not _is_models(name) and any(p.startswith("_") for p in rest)
        checkpoint = top in _CHECKPOINT and top not in _MODEL_CHECKPOINT
        if private or checkpoint or top in _REPO_ONLY:
            found.append(f"{at}: {name}")
    return found


def _sibling_violations(root: Path, owner: Callable[[Path], str | None]) -> list[str]:
    """Imports under ``root`` of a relative module, or of ``tileops.models.<name>``,
    ``workloads.models.<name>`` or a test module ``tests.models.<name>`` whose model is neither
    shared nor ``owner`` of the importing file's path relative to ``root``."""
    found = []
    for at, name in _imports(root):
        parts = name.split(".")
        if parts[:2] == ["tileops", "models"] and len(parts) > 2:
            unit, shared = parts[2], _MODEL_SHARED
        elif parts[:2] == ["workloads", "models"] and len(parts) > 2:
            unit, shared = parts[2], _REFERENCE_SHARED
        elif parts[:2] == ["tests", "models"] and len(parts) > 2:
            unit, shared = _test_owner(parts[2]), (None,)
        elif name.startswith("."):
            unit, shared = name, ()
        else:
            continue
        if unit not in shared and unit != owner(Path(at.rsplit(":", 1)[0])):
            found.append(f"{at}: {name}")
    return found


def _model_packages() -> list[str]:
    """The model packages under ``tileops.models``."""
    return [
        p.name
        for p in (_ROOT / _MODELS_DIR).iterdir()
        if (p / "__init__.py").is_file() and p.name not in _MODEL_SHARED
    ]


def _package_sibling_violations(root: Path) -> list[str]:
    """Imports under ``root`` (a model tree) of a model package other than the importing one's."""
    return _sibling_violations(
        root, lambda f: f.parts[0] if len(f.parts) > 1 and f.parts[0] not in _MODEL_SHARED else None
    )


def _reference_sibling_violations(root: Path) -> list[str]:
    """Imports under ``root`` (model references) of another model's reference or package."""
    return _sibling_violations(root, lambda f: f.stem)


def _test_owner(stem: str) -> str | None:
    """The model package a ``test_<package>*`` module tests, the longest such package; None for
    a module shared by the model tests."""
    named = [p for p in _model_packages() if stem == f"test_{p}" or stem.startswith(f"test_{p}_")]
    return max(named, key=len, default=None)


def _test_sibling_violations(root: Path) -> list[str]:
    """Imports under ``root`` (model tests) of a model, reference or test module other than
    the importing test module's model's."""
    return _sibling_violations(root, lambda f: _test_owner(f.stem))


def _reference_violations(root: Path) -> list[str]:
    """Imports under ``root`` (model references) of ``tileops``: a reference that ran a TileOPs
    kernel would check the model against the code under test."""
    return [f"{at}: {name}" for at, name in _imports(root) if name.split(".")[0] == "tileops"]


def _consumer_violations(root: Path) -> list[str]:
    """Imports under ``root`` (references, op tests or benchmarks) of a model."""
    return [f"{at}: {name}" for at, name in _imports(root) if _is_models(name)]


@pytest.mark.parametrize(
    ("check", "tree"),
    [
        pytest.param(_package_violations, "src/tileops", id="package"),
        pytest.param(_model_violations, str(_MODELS_DIR), id="models"),
        pytest.param(_reference_violations, "workloads/models", id="model-references"),
        pytest.param(_consumer_violations, "workloads", id="workloads"),
        pytest.param(_consumer_violations, "tests/ops", id="op-tests"),
        pytest.param(_consumer_violations, "benchmarks", id="benchmarks"),
        pytest.param(_package_sibling_violations, str(_MODELS_DIR), id="model-siblings"),
        pytest.param(_reference_sibling_violations, "workloads/models", id="reference-siblings"),
        pytest.param(_test_sibling_violations, "tests/models", id="model-test-siblings"),
    ],
)
def test_the_repository_keeps_the_import_directions(check, tree):
    assert (_ROOT / tree).is_dir(), f"{tree} is not a directory; the check would pass on nothing"
    assert check(_ROOT / tree) == []


@pytest.mark.parametrize(
    ("check", "source"),
    [
        pytest.param(
            _package_violations, "from tileops.models.qwen3_8 import config", id="package-model"
        ),
        pytest.param(
            _package_violations,
            "import tileops\ntileops.models.qwen3_8",
            id="package-model-attribute",
        ),
        pytest.param(_package_violations, "import safetensors", id="package-checkpoint"),
        pytest.param(_model_violations, "from tileops._ops.gemm import G", id="model-private-op"),
        pytest.param(_model_violations, "from workloads.models import ref", id="model-reference"),
        pytest.param(_model_violations, "import tileops\ntileops._ops.G()", id="model-attribute"),
        pytest.param(_model_violations, "import transformers", id="model-transformers"),
        pytest.param(
            _consumer_violations, "import tileops.models.deepseek_v4_flash", id="consumer-model"
        ),
        pytest.param(_reference_violations, "from tileops.norm import N", id="reference-tileops"),
        pytest.param(
            _package_sibling_violations, "from tileops.models.glm5_next import x", id="sibling"
        ),
        pytest.param(_package_sibling_violations, "from .layers import x", id="relative"),
        pytest.param(
            _reference_sibling_violations,
            "from workloads.models.qwen3_8 import R",
            id="ref-sibling",
        ),
        pytest.param(
            _test_sibling_violations, "from tests.models.test_qwen3_8 import x", id="test-module"
        ),
    ],
)
def test_a_forbidden_import_is_reported(tmp_path, check, source):
    (tmp_path / "m.py").write_text(source + "\n")
    assert check(tmp_path) != []


@pytest.mark.parametrize(
    ("check", "source"),
    [
        pytest.param(_package_violations, "from tileops.gemm import GEMMFwdOp", id="package"),
        pytest.param(_model_violations, "from tileops.gemm import GEMMFwdOp", id="model"),
        pytest.param(_model_violations, "from tileops.models._loader import x", id="model-shared"),
        pytest.param(
            _model_violations, "from safetensors import safe_open", id="model-safetensors"
        ),
        pytest.param(_consumer_violations, "from workloads.device import x", id="consumer"),
        pytest.param(_reference_violations, "import torch", id="reference"),
        pytest.param(
            _package_sibling_violations, "from tileops.models._components import moe", id="shared"
        ),
        pytest.param(
            _reference_sibling_violations,
            "from workloads.models.checkpoint import x",
            id="ref-shared",
        ),
    ],
)
def test_an_allowed_import_is_not_reported(tmp_path, check, source):
    (tmp_path / "m.py").write_text(source + "\n")
    assert check(tmp_path) == []
