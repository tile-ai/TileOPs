#!/usr/bin/env python3
"""Assert the built sdist and wheel of each package ship exactly the files it needs.

The packages are ``tileops`` and the kernel packages under ``targets/``.

Nothing missing. Every tracked file under the package's directory — modules, kernel
headers, YAML data — must be in the wheel. The build drops a file without error
when a ``MANIFEST.in`` prune, a ``packages.find`` setting or the package-data
patterns miss it. The expected set comes from ``git ls-files`` at run time, so
a file added later is covered when it lands.

Nothing extra. The top level of each artifact is checked against a whitelist:
the wheel may contain only the package and its ``.dist-info``; the sdist may
contain only the package's tree plus root files. A whitelist is what makes a
newly added top-level directory an error; a blacklist only catches the trees
someone remembered to name.

Run ``python scripts/ci/check_dist_contents.py`` after ``python -m build`` of each project into one directory.
"""

import argparse
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import NamedTuple


class Package(NamedTuple):
    """One distribution this repository builds."""

    name: str  # the import name, and the prefix of its archives
    project: str  # the directory of its pyproject.toml, relative to the repository
    tree: str  # the package's directory inside the project

    @property
    def source(self) -> str:
        """The package's directory, relative to the repository."""
        return (Path(self.project) / self.tree).as_posix()


def packages(repo_root: Path) -> list[Package]:
    """``tileops`` and every kernel package under ``targets/<vendor>/<device>/``."""
    return [
        Package("tileops", ".", "src/tileops"),
        *(
            Package(
                init.parent.name,
                init.parents[1].relative_to(repo_root).as_posix(),
                init.parent.name,
            )
            for init in sorted(repo_root.glob("targets/*/*/*/__init__.py"))
        ),
    ]


# The `license-files` of pyproject.toml: the sdist root and the wheel's `.dist-info/licenses/` carry each.
LICENSE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES")
SDIST_EXTRA_REQUIRED = (*LICENSE_FILES, "README.md")
# `PKG-INFO` and `setup.cfg` are written by the build; the rest a build reads.
SDIST_ALLOWED_FILES = frozenset(
    {
        "LICENSE",
        "THIRD_PARTY_NOTICES",
        "README.md",
        "CONTRIBUTING.md",
        "MANIFEST.in",
        "pyproject.toml",
        "setup.py",
        "PKG-INFO",
        "setup.cfg",
    }
)
# Build residue that lives beside the sources but is not a shipped file.
_IGNORED_DIRS = frozenset({"__pycache__", ".egg-info"})
_IGNORED_SUFFIXES = frozenset({".pyc"})


def _tracked_files_from_git(repo_root: Path, source: str) -> list[str] | None:
    """Return tracked paths under the package, or None without git."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--", source],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    paths = [line for line in completed.stdout.splitlines() if line]
    return sorted(paths) if paths else None


def _files_from_source_tree(repo_root: Path, source: str) -> list[str]:
    """Return paths under the package by walking the source tree."""
    package = repo_root / source
    paths = []
    for path in package.rglob("*"):
        if not path.is_file() or path.suffix in _IGNORED_SUFFIXES:
            continue
        rel = path.relative_to(repo_root)
        if any(part in _IGNORED_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        paths.append(rel.as_posix())
    return sorted(paths)


def expected_files(repo_root: Path, package: Package) -> tuple[list[str], str]:
    """Return the files the package's archives must ship, relative to its project, and the
    source they came from."""
    found = _tracked_files_from_git(repo_root, package.source)
    came_from = "git ls-files"
    if found is None:
        found = _files_from_source_tree(repo_root, package.source)
        came_from = "source-tree walk (git unavailable)"
    return [Path(f).relative_to(package.project).as_posix() for f in found], came_from


def check_wheel(wheel_path: Path, package: Package, required: list[str]) -> list[str]:
    """Return errors for files missing from, or extra trees present in, the wheel."""
    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
    # A wheel is unpacked into site-packages, so its paths carry no `src/`.
    src_prefix = package.tree.removesuffix(package.name)
    errors = [
        f"wheel {wheel_path.name}: missing {wheel_entry}"
        for wheel_entry in (entry.removeprefix(src_prefix) for entry in required)
        if wheel_entry not in names
    ]
    tops = {name.split("/", 1)[0] for name in names if name}
    # Not any `.dist-info`: a second one is another distribution's metadata.
    own_dist_info = f"{package.name}-"
    extra = sorted(
        t
        for t in tops
        if t != package.name and not (t.startswith(own_dist_info) and t.endswith(".dist-info"))
    )
    if extra:
        errors.append(
            f"wheel {wheel_path.name}: unexpected top-level {', '.join(extra)} "
            f"(only {package.name}/ and the .dist-info may ship)"
        )
    # PEP 639 puts each `license-files` entry under `.dist-info/licenses/`.
    for license_file in LICENSE_FILES:
        suffix = f".dist-info/licenses/{license_file}"
        if not any(n.startswith(own_dist_info) and n.endswith(suffix) for n in names):
            errors.append(f"wheel {wheel_path.name}: missing {suffix}")
    return errors


def check_sdist(sdist_path: Path, package: Package, required: list[str]) -> list[str]:
    """Return errors for required files missing from, or extra trees present in, the sdist."""
    with tarfile.open(sdist_path) as tf:
        # Strip the `<name>-<version>/` top-level directory from every member.
        members = {name.split("/", 1)[1] for name in tf.getnames() if "/" in name}
    errors = [
        f"sdist {sdist_path.name}: missing {entry}" for entry in required if entry not in members
    ]
    dirs = {m.split("/", 1)[0] for m in members if "/" in m}
    # A directory is also a member in its own right; keep it out of the files.
    files = {m for m in members if "/" not in m} - dirs
    # The build writes the `.egg-info` beside the package.
    allowed_dirs = {package.tree.split("/", 1)[0], f"{package.name}.egg-info"}
    extra = sorted((dirs - allowed_dirs) | (files - SDIST_ALLOWED_FILES))
    if extra:
        errors.append(
            f"sdist {sdist_path.name}: unexpected top-level {', '.join(extra)} "
            f"(prune it in MANIFEST.in, or add it to the sdist whitelist)"
        )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    errors: list[str] = []
    checked: list[str] = []
    for package in packages(args.repo_root):
        # An archive is named `<name>-<version>`, and no name here holds a dash.
        wheels = sorted(args.dist_dir.glob(f"{package.name}-*.whl"))
        sdists = sorted(args.dist_dir.glob(f"{package.name}-*.tar.gz"))
        if not wheels:
            errors.append(f"no wheel of {package.name} found in {args.dist_dir}")
        if not sdists:
            errors.append(f"no sdist of {package.name} found in {args.dist_dir}")

        shipped, came_from = expected_files(args.repo_root, package)
        print(f"expected {len(shipped)} shipped files under {package.source}/ (from {came_from})")
        if not shipped:
            errors.append(f"no files found under {args.repo_root}/{package.source}")
        for wheel in wheels:
            errors.extend(check_wheel(wheel, package, shipped))
        for sdist in sdists:
            errors.extend(check_sdist(sdist, package, [*shipped, *SDIST_EXTRA_REQUIRED]))
        checked += [p.name for p in wheels + sdists]
    unknown = {p.name for p in args.dist_dir.glob("*") if p.is_file()} - set(checked)
    errors += [f"{name} belongs to no package of this repository" for name in sorted(unknown)]

    for error in errors:
        print(error)
    if errors:
        print(f"{len(errors)} problem(s) found")
        return 1
    print(f"dist contents OK: {', '.join(checked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
