#!/usr/bin/env bash
# Install tileops and its kernel packages with --no-deps, so pip never re-resolves tilelang.
# tilelang must already be present, from the runner image or the developer's own install.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONSTRAINTS="${REPO_ROOT}/constraints.txt"

if ! python3 -c "import tilelang" >/dev/null 2>&1; then
  {
    echo "::error::tilelang is not importable. Provision it first, then re-run:"
    echo "  release:  python3 -m pip install --no-deps -c \"${CONSTRAINTS}\" tilelang==<version>"
    echo "  main:     python3 -m pip install --no-deps <prebuilt main-commit tilelang wheel>"
    echo "(the CI runner image bakes tilelang; this script never installs it)"
  } >&2
  exit 1
fi

if ! python3 -c "import setuptools_scm" >/dev/null 2>&1; then
  {
    echo "::error::setuptools-scm is missing; the install below skips build isolation."
    echo "  The runner image bakes it. Repoint the runner at a newer tag."
  } >&2
  exit 1
fi

# --no-build-isolation: an isolated build fetches the build backend from PyPI per run.
projects=(-e "${REPO_ROOT}")
for project in "${REPO_ROOT}"/targets/*/*/; do projects+=(-e "${project}"); done
python3 -m pip install "${projects[@]}" --no-deps --no-build-isolation -c "${CONSTRAINTS}"

python3 -c "import tileops, tileops_nvidia_h200, tilelang; print('install_tileops: tileops, its kernels and tilelang import OK')"
