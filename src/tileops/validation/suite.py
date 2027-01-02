"""Every workload of every op a target serves, checked against its reference and timed.

``python -m tileops.validation`` runs this file; no test run collects it by its name.
"""

import pytest
import torch

from tileops.backend import OpNotAvailableError
from tileops.backend._registry import (
    DEFAULT_KERNEL_PACKAGE,
    kernel_packages,
    known_targets,
    served_ops,
)
from tileops.manifest import load_manifest, op_class
from tileops.validation import api
from tileops.validation.timing import refuse_untimed
from tileops.validation.workloads.numerics import CheckResult


def _package(config: pytest.Config) -> str:
    """The kernel package or target under validation."""
    target = config.getoption("--tileops-target")
    if target == "builtin":
        return DEFAULT_KERNEL_PACKAGE
    if target not in known_targets() | kernel_packages():
        raise pytest.UsageError(f"--target: name one kernel package or target, not {target!r}")
    return target


def _ops(package: str, named: list[str]) -> list[str]:
    """The ops to validate, in manifest order: those *named*, else those *package* serves."""
    manifest = load_manifest()
    unknown = sorted(set(named) - set(manifest))
    if unknown:
        raise pytest.UsageError(f"--op: not in the manifest: {', '.join(unknown)}")
    chosen = set(named) or served_ops(package)
    return [name for name in manifest if name in chosen]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One test a case of the chosen ops."""
    config = metafunc.config
    package = _package(config)
    if not api.verify_only:
        try:
            refuse_untimed(torch.device(config.getoption("--tileops-device")))
        except ValueError as exc:
            raise pytest.UsageError(f"{exc}; --verify-only checks the results there") from None
    ops = _ops(package, config.getoption("--tileops-op"))
    cases = [case for name in ops for case in api.cases(name)]
    if not cases:
        raise pytest.UsageError(f"{package!r} serves no op")
    metafunc.parametrize("case", cases, ids=[f"{case.op}-{case.id}" for case in cases])


def test_workload(case: api.Case, request: pytest.FixtureRequest, record_property) -> None:
    """The package's own kernels run the case, and an output matches its reference."""
    package = _package(request.config)
    torch.manual_seed(1235)
    # A new op a case: what it built is what this case ran.
    op = op_class(case.op, load_manifest()[case.op])(**case.arguments)
    runner = api.Runner(op, case)
    try:
        runner.compare({})
    except OpNotAvailableError as exc:
        pytest.fail(f"not validated: {exc}", pytrace=False)
    finally:
        # Reported of a failed case too, such as one that could not be timed.
        served = sorted(op.serving_packages())
        record_property("served_by", ", ".join(served) or "none")
        record_property("checked", _checked(runner.check))
    if not runner.check.checked_outputs:
        pytest.fail(f"not validated: {runner.check.unchecked_reason}", pytrace=False)
    if served != [package]:
        ran = ", ".join(served) or "no package"
        pytest.fail(f"not validated: the kernels of {ran} ran, not only {package}'s", pytrace=False)


def _checked(check: CheckResult | None) -> str:
    """How much of a case's result was compared with the reference; None where it did not match."""
    if check is None:
        return "no"
    if check.unchecked_reason is None:
        return "yes"
    return f"{'partly' if check.checked_outputs else 'no'}: {check.unchecked_reason}"
