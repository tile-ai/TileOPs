import pytest
import torch

# Imported for its side effect: arming the guard that keeps flag_gems from
# reaching torch's op registry before vllm. See benchmarks.baselines.
import benchmarks.baselines  # noqa: F401
from tileops.backend import OpNotAvailableError
from tileops.validation import api, timing
from tileops.validation.outcomes import UNAVAILABLE_PROPERTY
from tileops.validation.report import BenchmarkReport


def pytest_make_parametrize_id(config, val, argname):
    """Render the values pytest would otherwise collect as `shape0`, `dtype0`.

    A case id is the workload's name everywhere it is read later — the nightly
    report, the published page, the perf history key. This covers the values
    with no readable repr; it does not invent a name for the case, which is the
    author's job (see docs/design/manifest.md § Rows). A :class:`api.Case` is
    rendered as its case id.
    """
    if isinstance(val, api.Case):
        return val.id
    if isinstance(val, torch.dtype):
        return str(val).removeprefix("torch.")
    if isinstance(val, tuple) and val and all(isinstance(v, int) for v in val):
        return "x".join(str(v) for v in val)
    if isinstance(val, bool):
        name = argname
        for prefix in ("has_", "is_", "use_", "with_", "num_", "n_"):
            name = name.removeprefix(prefix)
        name = name.replace("_", "")
        return name if val else f"no{name}"
    return None


@pytest.fixture(autouse=True)
def setup() -> None:
    # Seeds every device's generator, CUDA's and a backend's alike.
    torch.manual_seed(1235)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the option of the nightly sweep."""
    parser.addoption(
        "--tileops-nightly",
        action="store_true",
        help="Run the manifest calls the nightly sweep times, and time a reference ten "
        "times slower than a baseline once.",
    )


# The setting in force before configure, put back at unconfigure.
_OUTER_NIGHTLY = pytest.StashKey[bool]()


def pytest_configure(config):
    """Refuse a run device that cannot be timed, and pin the sweep."""
    try:
        timing.refuse_untimed(torch.device(config.getoption("--tileops-device")))
    except ValueError as exc:
        raise pytest.UsageError(f"--tileops-device: {exc}") from None
    config.stash[_OUTER_NIGHTLY] = api.nightly_sweep
    api.nightly_sweep = config.getoption("--tileops-nightly")


def pytest_unconfigure(config):
    """Put back the setting this file replaced."""
    if _OUTER_NIGHTLY in config.stash:
        api.nightly_sweep = config.stash[_OUTER_NIGHTLY]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Report a row whose op raised ``OpNotAvailableError`` as skipped and unavailable.

    A manifest row may declare a call no implementation serves yet. It is neither a failure
    nor a coverage gap: the skip carries a fixed reason and the ``unavailable`` property, with
    the op it names. Every other exception stays a failure.
    """
    outcome = yield
    report = outcome.get_result()
    if call.when != "call" or call.excinfo is None:
        return
    if not isinstance(call.excinfo.value, OpNotAvailableError):
        return
    reason = str(call.excinfo.value)
    report.outcome = "skipped"
    report.longrepr = (str(item.path), item.location[1] + 1, f"unavailable: {reason}")
    # The JUnit report writes the item's properties with its teardown report.
    item.user_properties.append((UNAVAILABLE_PROPERTY, reason))
    cases = getattr(getattr(item, "callspec", None), "params", {}).values()
    ops = sorted({c._call.signature.name for c in cases if isinstance(c, api.Case)})
    if ops:
        item.user_properties.append(("ops", ",".join(ops)))


def pytest_sessionstart(session):
    BenchmarkReport.clear()


def pytest_sessionfinish(session, exitstatus):
    BenchmarkReport.dump("profile_run.log")
