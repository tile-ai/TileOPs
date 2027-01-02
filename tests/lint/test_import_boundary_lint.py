"""The import boundary lint: layer direction, and private names across package directories."""

from pathlib import Path

import import_boundary_lint as lint
import pytest

pytestmark = pytest.mark.smoke

# Concatenated so this file does not carry the marker it tests.
ALLOW = "lint: import-boundary" + " allow:"


@pytest.fixture
def src(tmp_path: Path) -> Path:
    """A root with core modules under ``src/tileops`` and a kernel package under ``targets/``."""
    pkg = tmp_path / "src" / "tileops"
    for directory in ("_kernels/elementwise", "_kernels/gemm", "manifest", "trace"):
        (pkg / directory).mkdir(parents=True)
        (pkg / directory / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "_kernels" / "__init__.py").write_text("")
    (pkg / "_kernels" / "elementwise" / "activations.py").write_text("")
    (pkg / "trace" / "_passes.py").write_text("")
    kernels = tmp_path / "targets" / "nvidia" / "h200" / "tileops_nvidia_h200" / "gemm"
    kernels.mkdir(parents=True)
    (kernels.parent / "__init__.py").write_text("")
    (kernels / "general.py").write_text("")
    return tmp_path


def _messages(source: str, rel: str, root: Path) -> list[str]:
    return [message for _, message in lint.source_findings(source, rel, root)]


_KERNEL = "targets/nvidia/h200/tileops_nvidia_h200/pool.py"

REJECTED = [
    pytest.param(
        _KERNEL, "from tileops._ops.moe import X\n", "imports tileops._ops", id="package-imports-op"
    ),
    pytest.param(
        _KERNEL,
        "from tileops.models.qwen3_8 import X\n",
        "reads the core through",
        id="package-imports-outside-the-core",
    ),
    pytest.param(_KERNEL, "import vllm\n", "inference engine", id="package-imports-engine"),
    pytest.param(
        _KERNEL,
        "from tileops_nvidia_h200.gemm.general import _tile\n",
        "another package directory",
        id="package-private-symbol-across-directories",
    ),
    *(
        pytest.param(
            rel,
            "from tileops_nvidia_h200.pool import X\n",
            "imports tileops_nvidia_h200",
            id=f"{rel.split('/')[-1][:-3]}-imports-kernel-package",
        )
        for rel in (
            "src/tileops/_ops/op.py",
            "src/tileops/models/model.py",
            "benchmarks/ops/bench_x.py",
            "src/tileops/validation/workloads/workload.py",
            "integrations/sglang/src/tileops_sglang/plugin.py",
        )
    ),
    pytest.param(
        "src/tileops/_kernels/k.py",
        "from tileops._ops.moe import X\n",
        "imports tileops._ops",
        id="kernel-imports-op",
    ),
    pytest.param(
        "src/tileops/_kernels/k.py",
        "from tileops import _ops\n",
        "imports tileops._ops",
        id="kernel-imports-op-package",
    ),
    pytest.param(
        "src/tileops/_kernels/k.py",
        "from tileops._ops.moe import X, Y\n",
        "imports tileops._ops",
        id="one-finding-per-statement",
    ),
    pytest.param(
        "src/tileops/_kernels/k.py",
        "def f():\n    import tileops._ops.moe\n",
        "imports tileops._ops",
        id="kernel-imports-op-nested",
    ),
    pytest.param(
        "src/tileops/contracts/gemm.py",
        "def f():\n    from tileops._kernels.gemm.dense import N\n",
        "a contract reads no kernel",
        id="call-spec-imports-kernel",
    ),
    pytest.param(
        "src/tileops/contracts/gemm.py",
        "from tileops import _kernels\n",
        "a contract reads no kernel",
        id="call-spec-imports-kernels-package",
    ),
    pytest.param(
        "src/tileops/contracts/gemm.py",
        "from .. import _kernels\n",
        "a contract reads no kernel",
        id="call-spec-imports-kernels-package-relatively",
    ),
    pytest.param(
        "src/tileops/contracts/gemm.py",
        "import tilelang\n",
        "imports tilelang",
        id="call-spec-imports-tilelang",
    ),
    pytest.param(
        "benchmarks/ops/bench_x.py",
        "from tileops._kernels.constants import N\n",
        "public op interface",
        id="benchmark-imports-kernel",
    ),
    pytest.param(
        "src/tileops/validation/workloads/x.py",
        "from tileops._ops._spatial import f\n",
        "public op interface",
        id="workload-imports-op",
    ),
    pytest.param(
        "tests/models/references/x.py",
        "import tileops_nvidia_h200.norm\n",
        "public op interface",
        id="model-reference-imports-kernel-package",
    ),
    pytest.param(
        "tests/ops/test_x.py",
        "from tileops_nvidia_h200.norm import X\n",
        "package's own tests/",
        id="core-test-imports-kernel-package",
    ),
    pytest.param(
        "src/tileops/_ops/x.py",
        "from tileops import validation\n",
        "imports tileops.validation",
        id="op-imports-validation",
    ),
    pytest.param(
        "src/tileops/models/m.py",
        "import tileops._kernels\n",
        "public op interface",
        id="model-imports-kernel",
    ),
    pytest.param(
        "integrations/sglang/src/tileops_sglang/batch.py",
        "from tileops._ops.gemm import GEMMFwdOp\n",
        "public op interface",
        id="integration-imports-op",
    ),
    pytest.param(
        "src/tileops/models/m.py",
        "from sglang.srt.layers.logits_processor import LogitsProcessor\n",
        "inference engine",
        id="tileops-imports-engine",
    ),
    pytest.param(
        "src/tileops/models/m.py",
        "from tileops_vllm.batch import hybrid_step\n",
        "inference engine",
        id="tileops-imports-vllm-plugin",
    ),
    pytest.param(
        "src/tileops/_kernels/gemm/template.py",
        "from tileops._kernels.elementwise.activations import _silu\n",
        "another package directory",
        id="private-symbol-across-directories",
    ),
    pytest.param(
        "src/tileops/_ops/o.py",
        f"from tileops.manifest import _load_yaml  # {ALLOW}\n",
        "another package directory",
        id="marker-without-a-reason",
    ),
]


@pytest.mark.parametrize("rel, source, expected", REJECTED)
def test_a_boundary_crossing_import_is_reported(src, rel, source, expected) -> None:
    (message,) = _messages(source, rel, src)
    assert expected in message


ACCEPTED = [
    pytest.param(
        _KERNEL,
        "from tileops._kernels.kernel_base import Kernel\nfrom tileops.contracts.pool import X\n",
        id="package-imports-the-core",
    ),
    pytest.param(
        "targets/nvidia/h200/tests/test_x.py",
        "from tileops_nvidia_h200.gemm.general import _tile\nfrom tileops._ops.gemm import X\n",
        id="package-tests-reach-kernels-and-ops",
    ),
    pytest.param(
        "src/tileops/_kernels/k.py",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from tileops._ops.moe import X\n",
        id="kernel-type-only-import",
    ),
    pytest.param(
        "src/tileops/contracts/gemm.py",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
        "    from tileops._kernels.gemm.dense import X\n",
        id="call-spec-type-only-import",
    ),
    pytest.param(
        "src/tileops/contracts/gemm.py",
        "from tileops._kernels import constants\n",
        id="call-spec-imports-constants-module",
    ),
    pytest.param(
        "src/tileops/_kernels/k.py",
        "from tileops.manifest.primitives import f\n",
        id="kernel-imports-manifest",
    ),
    pytest.param("benchmarks/ops/bench_x.py", "from tileops.pool import Op\n", id="public-op"),
    pytest.param(
        "benchmarks/hardware/x.py",
        f"from tileops._kernels.autotune import (  # {ALLOW} times as the tuner times\n"
        "    candidate_busy_ms,\n)\n",
        id="marked-with-a-reason",
    ),
    pytest.param(
        "src/tileops/_kernels/elementwise/fused.py",
        "from tileops._kernels.elementwise.activations import _silu\n",
        id="private-symbol-within-a-directory",
    ),
    pytest.param(
        "src/tileops/_kernels/gemm/template.py",
        "from tileops._kernels.elementwise.activations import silu\n",
        id="public-symbol-across-directories",
    ),
    pytest.param(
        "src/tileops/_ops/o.py", "from tileops.trace import _passes\n", id="private-module"
    ),
    pytest.param("tests/test_x.py", "from tileops._ops.op_base import Op\n", id="tests-reach-ops"),
    pytest.param(
        "integrations/sglang/src/tileops_sglang/batch.py",
        "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n",
        id="integration-imports-its-engine",
    ),
    pytest.param(
        "src/tileops/_ops/o.py", "from tileops._kernels import __all__\n", id="dunder-name"
    ),
]


@pytest.mark.parametrize("rel, source", ACCEPTED)
def test_an_import_within_its_boundary_is_left_alone(src, rel, source) -> None:
    assert _messages(source, rel, src) == []
