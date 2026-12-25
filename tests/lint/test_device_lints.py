"""The device lints: no CUDA literal or availability gate, no torch.cuda on the shared path, and
no kernel constructor dropping the call's device."""

import re

import device_api_lint
import device_literal_lint
import pytest
import yaml
from common import REPO_ROOT

pytestmark = pytest.mark.smoke


def test_a_cuda_availability_gate_is_flagged() -> None:
    source = "import torch\n\nif torch.cuda.is_available():\n    pass\n"
    assert device_literal_lint.availability_findings(source) == [3]


def test_the_run_device_gate_passes() -> None:
    source = "from workloads.device import run_device_available\n\nok = run_device_available()\n"
    assert device_literal_lint.availability_findings(source) == []


def test_an_architecture_mark_scopes_a_cuda_literal_as_cuda_only_does() -> None:
    source = (
        "import pytest\nimport torch\n\n\n@pytest.mark.sm90\ndef test_x():\n"
        '    torch.empty(1, device="cuda")\n'
    )
    assert device_literal_lint.literal_findings(source) == []


def test_an_allowance_with_a_reason_exempts_a_literal_that_places_nothing() -> None:
    source = (
        'device = SimpleNamespace(type="cuda", index=0)  # lint: device-literal allow: no tensor\n'
    )
    assert device_literal_lint.literal_findings(source) == []


def test_a_torch_cuda_call_is_flagged() -> None:
    source = "import torch\n\ntorch.cuda.synchronize()\n"
    assert device_api_lint.source_findings(source) == [3]


def test_cuda_only_code_with_a_reason_and_the_accelerator_api_pass() -> None:
    source = (
        "import torch\n\n"
        "torch.cuda.synchronize()  # lint: device-api allow: CUPTI runs on CUDA only\n"
        "torch.accelerator.synchronize()\n"
    )
    assert device_api_lint.source_findings(source) == []


def test_a_marker_without_a_reason_exempts_nothing() -> None:
    assert device_api_lint.source_findings(
        "torch.cuda.synchronize()  # lint: device-api allow:\n"
    ) == [1]


def test_only_the_shared_path_is_scanned(tmp_path) -> None:
    kernel = tmp_path / "kernel.py"
    kernel.write_text("torch.cuda.synchronize()\n")
    assert device_api_lint.findings(kernel) == []


DROPPED_DEVICE = [
    pytest.param(
        "class K(Kernel):\n    def __init__(self, call):\n        super().__init__()\n",
        id="call-positional",
    ),
    pytest.param(
        "class K(_SoftmaxKernelBase):\n    def __init__(self, call):\n        super().__init__()\n",
        id="kernel-base-class",
    ),
]

KEPT_DEVICE = [
    pytest.param(
        "class K(Kernel):\n    def __init__(self, call):\n"
        "        super().__init__(device_index=call.device_index)\n",
        id="forwarded",
    ),
    # A constructor without a call record has no call device to forward.
    pytest.param(
        "class K(Kernel):\n    def __init__(self, m, n):\n        super().__init__()\n",
        id="no-call",
    ),
    # An exception that carries a call is not a kernel.
    pytest.param(
        "class CallError(ValueError):\n    def __init__(self, call):\n        super().__init__()\n",
        id="not-a-kernel",
    ),
    pytest.param(
        "class K(Kernel):\n    def build(self, call):\n        super().__init__()\n",
        id="not-init",
    ),
    pytest.param(
        "class K(Kernel):\n    def __init__(self, call):\n"
        "        super().__init__()  # lint: device-api allow: host-only kernel\n",
        id="marked",
    ),
]


@pytest.mark.parametrize("source", DROPPED_DEVICE)
def test_a_call_constructor_dropping_the_device_is_flagged(source: str) -> None:
    assert len(device_api_lint.dropped_device_lines(source)) == 1


@pytest.mark.parametrize("source", KEPT_DEVICE)
def test_a_forwarded_or_callless_constructor_passes(source: str) -> None:
    assert device_api_lint.dropped_device_lines(source) == []


def test_the_dropped_device_rule_reads_kernels_only(tmp_path, monkeypatch) -> None:
    source = DROPPED_DEVICE[0].values[0]
    for rel in ("src/tileops/_kernels/k.py", "src/tileops/_ops/o.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    monkeypatch.setattr(device_api_lint, "relative", lambda p: p.relative_to(tmp_path).as_posix())

    (found,) = device_api_lint.findings(tmp_path / "src/tileops/_kernels/k.py")
    assert found.startswith("src/tileops/_kernels/k.py:3: ")
    assert device_api_lint.findings(tmp_path / "src/tileops/_ops/o.py") == []


@pytest.mark.parametrize(
    "source",
    [
        "from torch.cuda import synchronize\n",
        "from torch import cuda\n",
        "import torch.cuda\n",
        "from torch._C import _cuda_getDevice\n",
    ],
    ids=["from-module", "from-torch", "import-module", "from-c-ext"],
)
def test_an_import_of_torch_cuda_is_flagged(source: str) -> None:
    assert device_api_lint.source_findings(source) == [1]


@pytest.mark.parametrize(
    "source",
    [
        "import torch\ntorch._C._cuda_getDevice()\n",
        "from torch import _C\n_C._cuda_getDevice()\n",
        "import torch._C as c_ext\nc_ext._cuda_getDevice()\n",
    ],
    ids=["direct-attr", "from-import-c", "aliased-import-c"],
)
def test_a_torch_c_cuda_call_is_flagged(source: str) -> None:
    assert device_api_lint.source_findings(source) == [2]


def test_non_cuda_torch_c_symbols_are_not_flagged() -> None:
    source = (
        "import torch\n"
        "from torch import _C\n"
        "from torch._C import _get_tracing_state\n"
        "torch._C._get_tracing_state()\n"
        "_C._get_tracing_state()\n"
    )
    assert device_api_lint.source_findings(source) == []


def test_the_hook_runs_on_every_scanned_file() -> None:
    """pre-commit hands the hook the files its pattern matches, so a scanned file the pattern
    misses is never checked."""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    (hook,) = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "device-api-lint"
    ]
    pattern = re.compile(hook["files"])
    trees = (*device_api_lint.SCANNED, device_api_lint.KERNELS)
    scanned = [p for path in trees for p in _files(REPO_ROOT / path)]
    assert scanned and [p for p in scanned if not pattern.search(p)] == []


def _files(path):
    """The repository-relative Python files at *path*, a file or a tree."""
    found = sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return [p.relative_to(REPO_ROOT).as_posix() for p in found]
