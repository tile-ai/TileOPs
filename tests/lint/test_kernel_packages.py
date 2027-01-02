"""The lints and hooks reach the kernel packages under ``targets/``."""

import importlib
import re
from pathlib import Path

import pytest
import yaml
from common import REPO_ROOT, kernel_packages

pytestmark = pytest.mark.smoke

HOOKS = {
    hook["id"]: hook
    for repo in yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())["repos"]
    for hook in repo["hooks"]
}

# The lints that read kernel code, by hook, and the constants that name the trees each scans.
LINTS = {
    "comment-code-ref-lint": ("SCANNED",),
    "comment-narration-lint": ("SCANNED",),
    "csrc-names-lint": ("SCANNED",),
    "device-api-lint": ("SCANNED", "KERNELS"),
    "import-boundary-lint": ("SCANNED",),
    "interface-names-lint": ("SCANNED",),
    "module-constant-lint": ("SCANNED",),
    "op-naming-lint": ("CLASS_ROOTS",),
    "shipped-refs-lint": ("SCANNED",),
    "tilelang-idioms-lint": ("SCANNED",),
}


@pytest.mark.parametrize("hook", LINTS)
def test_a_lint_and_its_hook_cover_the_kernel_packages(hook: str) -> None:
    """pre-commit hands a hook the files its pattern matches, so a scanned tree the pattern
    misses is never checked."""
    lint = importlib.import_module(hook.replace("-", "_"))
    trees = [REPO_ROOT / tree for name in LINTS[hook] for tree in getattr(lint, name)]
    pattern = re.compile(HOOKS[hook]["files"])
    for package in kernel_packages().values():
        assert any(
            tree.is_relative_to(package) or package.is_relative_to(tree) for tree in trees
        ), f"{hook} scans {trees}, without {package}"
    for tree in trees:
        suffix = ".h" if tree.name == "csrc" else ".py"
        files = [tree] if tree.is_file() else sorted(tree.rglob(f"*{suffix}"))
        missed = [f for f in files if not pattern.search(f.relative_to(REPO_ROOT).as_posix())]
        assert missed == [], hook


@pytest.mark.parametrize(
    ("hook", "where", "found"),
    [
        ("native-sources-in-csrc", "gemm/x.h", True),
        ("native-sources-in-csrc", "csrc/x.h", False),
        ("csrc-include-with-content-hash", "gemm/general.py", True),
        ("csrc-include-with-content-hash", "_csrc.py", False),
        ("native-source-strings-in-csrc", "gemm/general.py", True),
        ("clang-format", "csrc/x.h", True),
    ],
)
def test_a_pattern_hook_covers_the_kernel_packages(hook: str, where: str, found: bool) -> None:
    for package in kernel_packages().values():
        path = (package.relative_to(REPO_ROOT) / where).as_posix()
        config = HOOKS[hook]
        skipped = "exclude" in config and re.search(config["exclude"], path)
        assert bool(re.search(config["files"], path) and not skipped) is found


def test_a_second_package_is_found_by_its_directory(tmp_path: Path) -> None:
    """A package is the directory with an ``__init__.py`` inside its project, whatever its name."""
    package = tmp_path / "targets" / "acme" / "one" / "tileops_acme_one"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    assert kernel_packages(tmp_path) == {"tileops_acme_one": package}
