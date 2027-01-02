"""``python -m tileops.validation``: what passes, and what is reported as not validated."""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest
import torch

from tests.workload_test_base import add_kernel
from tileops._kernels.kernel_base import Kernel
from tileops._ops.norm.rms_norm import RMSNormFwdOp
from tileops.backend import register_kernels
from tileops.contracts.norm import RMSNormFwdInterface
from tileops.validation import api, suite
from tileops.validation.workloads.device import run_device, set_run_device
from tileops.validation.workloads.numerics import CheckResult

pytestmark = [pytest.mark.smoke, pytest.mark.structural]

# ReLU is right and GELU is wrong; SiLU refuses every call, and nothing else serves the CPU.
_PACKAGE = """
import torch
from tileops.backend import register_kernels

def kernel(function, refuses=None):
    from tileops.authoring import Kernel
    from tileops.contracts.elementwise import UnaryElementwiseFwdInterface

    class Apply(Kernel, UnaryElementwiseFwdInterface):
        devices = frozenset({"cpu"})
        refusal = classmethod(lambda cls, call: refuses)
        entry_for = classmethod(lambda cls, call: (cls, cls))

        def forward(self, input):
            return function(input)

    return lambda: {"apply": Apply}

register_kernels(op="ReLUFwdOp", package="acme", load=lambda: kernel(torch.relu)())
register_kernels(op="GELUFwdOp", package="acme", load=lambda: kernel(torch.zeros_like)())
register_kernels(op="SiLUFwdOp", package="acme", load=lambda: kernel(torch.relu, "serves nothing")())
"""


@pytest.fixture(scope="module")
def validate(tmp_path_factory):
    """Run the command on the CPU with the package installed, from an empty directory."""
    site, empty = tmp_path_factory.mktemp("site"), tmp_path_factory.mktemp("empty")
    (site / "acme_tileops.py").write_text(_PACKAGE)
    info = site / "acme_tileops-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme-tileops\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[tileops.backends]\nacme = acme_tileops\n")
    path = os.pathsep.join([str(site), *filter(None, sys.path)])

    def run(*options: str) -> subprocess.CompletedProcess:
        command = [sys.executable, "-m", "tileops.validation", "--target=acme", *options]
        env = {**os.environ, "PYTHONPATH": path}
        done = subprocess.run(command, cwd=empty, env=env, capture_output=True, text=True)
        assert list(empty.iterdir()) == [], "the run wrote into its directory"
        return done

    return run


def test_a_case_passes_only_on_a_right_result_of_the_package(validate, tmp_path) -> None:
    report = tmp_path / "report.xml"
    done = validate("--device=cpu", "--verify-only", f"--junit-xml={report}")
    assert done.returncode == 1, done.stdout + done.stderr
    results = {}
    for case in ET.parse(report).iter("testcase"):
        op = case.get("name").partition("[")[2].partition("-")[0]
        failure = case.find("failure")
        results.setdefault(op, set()).add("" if failure is None else failure.get("message"))
    assert results.keys() == {"ReLUFwdOp", "GELUFwdOp", "SiLUFwdOp"}
    assert results["ReLUFwdOp"] == {""}
    assert all("AssertionError" in message for message in results["GELUFwdOp"])
    assert all("not validated" in message for message in results["SiLUFwdOp"])
    table = done.stdout.partition(" validation ")[2]
    assert all(op in table for op in results)


@pytest.mark.parametrize(
    "options, reason",
    [
        pytest.param(("-k", "no_such_case"), "deselected", id="no-case-selected"),
        pytest.param(("--op=NoSuchFwdOp",), "not in the manifest", id="unknown-op"),
        pytest.param(("--target=detect",), "name one kernel package", id="no-one-target"),
        pytest.param(("--target=nobody",), "no backend registered", id="unknown-target"),
    ],
)
def test_a_run_that_validates_nothing_fails(validate, options, reason) -> None:
    done = validate("--device=cpu", "--verify-only", *options)
    assert done.returncode != 0
    assert reason in done.stdout + done.stderr


def test_a_device_that_cannot_be_timed_is_refused(validate) -> None:
    done = validate("--device=meta")
    assert done.returncode != 0
    assert "--verify-only" in done.stdout + done.stderr


@pytest.fixture
def on_the_cpu():
    """Cases and their references on the CPU."""
    outer = run_device()
    set_run_device("cpu")
    yield
    set_run_device(outer)


def _rms_norm(refuses: str | None = None) -> type[Kernel]:
    """A right CPU kernel of RMSNorm without a weight; it serves no call where *refuses* says why."""

    class Norm(Kernel, RMSNormFwdInterface):
        devices = frozenset({"cpu"})

        @classmethod
        def refusal(cls, call):
            return refuses

        @classmethod
        def entry_for(cls, call):
            return call, lambda: cls(call)

        def __init__(self, call):
            super().__init__()
            self.call = call

        def forward(self, x, weight):
            return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), eps=self.call.eps).to(x)

    return Norm


@pytest.fixture
def run_case(monkeypatch, isolated_registry, on_the_cpu):
    """Run one RMSNorm case on the package's kernel, a right default kernel standing behind it."""

    def run(kernel: type[Kernel]) -> None:
        add_kernel(monkeypatch, RMSNormFwdOp, "norm", _rms_norm())
        register_kernels(op="RMSNormFwdOp", package="acme", load=lambda: {"norm": kernel})
        monkeypatch.setattr(api, "verify_only", True)
        monkeypatch.setattr("tileops.backend._registry.default_target", "acme")
        (case, *_) = (c for c in api.cases(RMSNormFwdOp) if c.id.startswith("qk-norm-head"))
        request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: "acme"))
        suite.test_workload(case, request, lambda *a: None)

    return run


def test_a_right_result_of_the_package_s_kernel_is_validated(run_case) -> None:
    run_case(_rms_norm())


def test_a_right_result_of_the_default_package_is_not_validated(run_case) -> None:
    with pytest.raises(pytest.fail.Exception, match="not validated: the kernels of nvidia-h200"):
        run_case(_rms_norm("serves nothing"))


def test_a_result_no_reference_checked_is_not_validated(run_case, monkeypatch) -> None:
    unchecked = CheckResult(0, None, None, "reference ran out of memory")
    monkeypatch.setattr(api, "verify", lambda *a, **k: {api.TILEOPS: unchecked})
    with pytest.raises(pytest.fail.Exception, match="not validated: reference ran out of memory"):
        run_case(_rms_norm())
