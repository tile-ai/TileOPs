#!/usr/bin/env bash
# Install the built wheels, tileops and its kernel packages, into a new venv and test them there,
# outside the checkout.
#
#   scripts/ci/verify_installed_wheel.sh --dist-dir <dir> --deps image|pypi \
#       [--python <interpreter>] [--work-dir <dir>]
#
# --deps image  the venv sees the system site-packages and the wheels go in with --no-deps,
#               so torch and tilelang are the ones the runner image bakes. No `pip check`: the
#               image overrides vllm's tilelang and transformers pins and installs flag_gems
#               --no-deps.
# --deps pypi   the venv sees nothing else, tileops alone is named, and `pip check` must pass, so
#               the wheels' declared dependencies are what a user would resolve.
#
# The validation extra follows, which the packaging cases import, then an example kernel package,
# validated from an empty directory as its author would do it.
#
# A skipped packaging case fails the run: its family would go untested while the run reads
# green. The work dir holds freeze.txt, env.json and packaging.xml.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONSTRAINTS="${REPO_ROOT}/constraints.txt"
PYPI_INDEX="https://pypi.org/simple"
# The device and toolkit README.md names as the verified combination.
REQUIRED_CAPABILITY="9.0"
REQUIRED_CUDA_TOOLKIT="13.2"

DIST_DIR=""
DEPS=""
PYTHON="python3"
WORK_DIR=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dist-dir) DIST_DIR="$2"; shift 2 ;;
    --deps) DEPS="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

shopt -s nullglob
WHEELS=("${DIST_DIR:-.}"/tileops-*.whl)
KERNEL_WHEELS=("${DIST_DIR:-.}"/tileops_*.whl)
if [ -z "${DIST_DIR}" ] || [ "${#WHEELS[@]}" -ne 1 ] || [ "${#KERNEL_WHEELS[@]}" -eq 0 ]; then
  echo "--dist-dir must hold one tileops wheel and the wheels of its kernel packages" >&2
  exit 2
fi
case "${DEPS}" in
  image|pypi) ;;
  *) echo "--deps must be image or pypi" >&2; exit 2 ;;
esac
DIST_DIR="$(cd "${DIST_DIR}" && pwd)"
WHEEL="${DIST_DIR}/$(basename "${WHEELS[0]}")"
if [ -z "${WORK_DIR}" ]; then
  WORK_DIR="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/verify-wheel.XXXXXX")"
fi
mkdir -p "${WORK_DIR}"
WORK_DIR="$(cd "${WORK_DIR}" && pwd)"
VENV="${WORK_DIR}/venv"

# The runner image points PIP_CONSTRAINT at its own lock, which would override the wheel's
# declared dependencies.
unset PYTHONPATH PIP_CONSTRAINT PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_REQUIRE_VIRTUALENV

# Each verification starts with empty compiler caches, including repeated runs in WORK_DIR.
CACHE_DIR="$(mktemp -d "${WORK_DIR}/compiler-cache.XXXXXX")"
export TILELANG_CACHE_DIR="${CACHE_DIR}/tilelang"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/inductor"
export CUDA_CACHE_PATH="${CACHE_DIR}/cuda"
echo "Compiler caches: ${CACHE_DIR}"

echo "=== Create venv (${DEPS}) with ${PYTHON} ==="
venv_args=()
if [ "${DEPS}" = "image" ]; then
  venv_args+=(--system-site-packages)
fi
rm -rf "${VENV}"
"${PYTHON}" -m venv "${venv_args[@]}" "${VENV}"
VPY="${VENV}/bin/python"
pip_install=("${VPY}" -m pip install --disable-pip-version-check --index-url "${PYPI_INDEX}")

echo "=== Install test tools ==="
# Explicit, so the venv never runs a pytest it inherited.
"${pip_install[@]}" -c "${CONSTRAINTS}" pytest pytest-timeout packaging

echo "=== Install $(basename "${WHEEL}") ==="
if [ "${DEPS}" = "image" ]; then
  "${pip_install[@]}" --no-deps "${DIST_DIR}"/*.whl
else
  "${pip_install[@]}" --find-links "${DIST_DIR}" "${WHEEL}"
fi

if [ "${DEPS}" = "pypi" ]; then
  echo "=== pip check ==="
  "${VPY}" -m pip check
fi

"${VPY}" -m pip freeze --all > "${WORK_DIR}/freeze.txt"
echo "=== Resolved environment ==="
cat "${WORK_DIR}/freeze.txt"

# Run from an empty directory, so no checkout is on sys.path.
PROBE_DIR="${WORK_DIR}/probe"
mkdir -p "${PROBE_DIR}"
cd "${PROBE_DIR}"

echo "=== Version and import cost ==="
"${VPY}" - "${WHEEL}" <<'PY'
import importlib.metadata
import sys
import zipfile
from email import message_from_bytes

import tileops

with zipfile.ZipFile(sys.argv[1]) as zf:
    meta = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
    wheel_version = message_from_bytes(zf.read(meta))["Version"]
assert tileops.__version__ == importlib.metadata.version("tileops") == wheel_version, (
    tileops.__version__,
    importlib.metadata.version("tileops"),
    wheel_version,
)
assert "torch" not in sys.modules, "reading tileops.__version__ imported torch"
print(f"tileops {tileops.__version__}")
PY

echo "=== Machine, installed paths, resources and family imports ==="
"${VPY}" - "${VENV}" "${WORK_DIR}/env.json" "${WHEEL}" \
  "${REQUIRED_CAPABILITY}" "${REQUIRED_CUDA_TOOLKIT}" <<'PY'
import importlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import zipfile
from email import message_from_bytes
from importlib import resources
from pathlib import Path

from packaging.specifiers import SpecifierSet

venv, report = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
wheel, want_capability, want_toolkit = Path(sys.argv[3]), sys.argv[4], sys.argv[5]

with zipfile.ZipFile(wheel) as zf:
    name = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
    requires_python = message_from_bytes(zf.read(name))["Requires-Python"]
assert platform.python_version() in SpecifierSet(requires_python), (
    f"interpreter {platform.python_version()} is outside Requires-Python {requires_python}"
)
nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True).stdout
toolkit = re.search(r"release (\d+\.\d+)", nvcc)
assert toolkit and toolkit.group(1) == want_toolkit, f"CUDA toolkit {nvcc}, not {want_toolkit}"

site = Path(sysconfig.get_paths()["purelib"]).resolve()
assert site.is_relative_to(venv), f"purelib {site} is not inside {venv}"

import tileops
import tileops_nvidia_h200
from tileops_nvidia_h200._csrc import csrc_path
from tileops.manifest import load_manifest

package = Path(tileops.__file__).resolve().parent
spec = Path(str(resources.files("tileops.manifest") / "spec")).resolve()
kernels = Path(tileops_nvidia_h200.__file__).resolve().parent
headers = sorted((kernels / "csrc").glob("*.h"))
assert headers, f"no csrc headers under {kernels / 'csrc'}"
header = Path(csrc_path(headers[0].name)).resolve()
for what, path in (
    ("package", package),
    ("kernel package", kernels),
    ("manifest spec", spec),
    ("csrc header", header),
):
    assert path.exists(), f"{what} {path} does not exist"
    assert path.is_relative_to(site), f"{what} {path} is outside the venv's {site}"
assert load_manifest(), "the manifest spec directory holds no ops"
assert importlib.metadata.version("tileops-nvidia-h200") == tileops.__version__

for family in tileops._FAMILIES:
    importlib.import_module(f"tileops.{family}")

import tilelang
import torch

assert torch.cuda.is_available(), "no CUDA device"
capability = "{}.{}".format(*torch.cuda.get_device_capability(0))
assert capability == want_capability, f"device capability {capability}, not {want_capability}"

env = {
    "python": platform.python_version(),
    "tileops": tileops.__version__,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "tilelang": tilelang.__version__,
    "pyyaml": importlib.metadata.version("pyyaml"),
    "device": torch.cuda.get_device_name(0),
    "device_capability": capability,
    "cuda_toolkit": toolkit.group(1),
    "compiler_caches": {
        name: os.environ[name]
        for name in (
            "TILELANG_CACHE_DIR", "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH",
        )
    },
}
report.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
print(json.dumps(env, indent=2, sort_keys=True))
PY

if [ "${DEPS}" = "pypi" ]; then
  echo "=== Install the validation extra ==="
  "${pip_install[@]}" --find-links "${DIST_DIR}" "${WHEEL}[validation]"
  # --no-deps: its dependencies would replace the CUDA bindings torch resolved.
  "${pip_install[@]}" --no-deps -c "${CONSTRAINTS}" cupti-python
fi

echo "=== pytest -m packaging ==="
TEST_DIR="${WORK_DIR}/tests-copy"
rm -rf "${TEST_DIR}"
mkdir -p "${TEST_DIR}"
cp -r "${REPO_ROOT}/tests" "${TEST_DIR}/"
cp "${REPO_ROOT}/pyproject.toml" "${REPO_ROOT}/conftest.py" "${TEST_DIR}/"
cd "${TEST_DIR}"
REPORT="${WORK_DIR}/packaging.xml"
"${VPY}" -m pytest -q tests/ops tests/test_installed_surface.py -m packaging -p no:cacheprovider \
  --timeout=900 --timeout-method=thread --junit-xml="${REPORT}"

"${VPY}" - "${REPORT}" <<'PY'
import sys
from xml.etree import ElementTree

report = ElementTree.parse(sys.argv[1])
skipped = [
    f"{case.get('classname')}::{case.get('name')}"
    for case in report.iter("testcase")
    if case.find("skipped") is not None
]
if skipped:
    sys.exit("packaging cases skipped, so their family went untested:\n  " + "\n  ".join(skipped))
cases = len(list(report.iter("testcase")))
print(f"{cases} packaging cases ran, none skipped")
PY

echo "=== Validate a kernel package from outside the repository ==="
EXAMPLE_DIR="${WORK_DIR}/example-package"
rm -rf "${EXAMPLE_DIR}"
cp -r "${REPO_ROOT}/tests/example_kernel_package" "${EXAMPLE_DIR}"
"${pip_install[@]}" --no-deps "${EXAMPLE_DIR}"
mkdir -p "${WORK_DIR}/empty"
cd "${WORK_DIR}/empty"
"${VPY}" -m tileops.validation --target acme-cuda --junit-xml="${WORK_DIR}/validation.xml"
