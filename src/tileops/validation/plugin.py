"""The pytest plugin of a validation or benchmark run: its options and what it reports.

Load it with ``-p tileops.validation.plugin``; the installation registers no pytest plugin.
Tests that take no :class:`~tileops.validation.api.Case` run as they would without it.
"""

import gc
import json

import pytest

from tileops._utils.device import current_accelerator_type
from tileops.backend import BUILTIN, UnknownTargetError, set_default_target
from tileops.backend import _registry as registry
from tileops.validation import api, timing
from tileops.validation.report import _bench_results
from tileops.validation.workloads.device import run_device, set_run_device


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the target, the device and how a case runs."""
    parser.addoption(
        "--tileops-target",
        default="builtin",
        help="Which kernels serve the ops: 'builtin' (default) for the in-tree kernels, "
        "'detect' to let installed backends claim their devices, or a target name.",
    )
    parser.addoption(
        "--tileops-device",
        default="cuda",
        help="The device the run places its tensors on (default 'cuda'). A test run on "
        "another device deselects the tests marked cuda_only; a benchmark run refuses it.",
    )
    parser.addoption(
        "--tileops-op",
        action="append",
        default=[],
        help="An op the validation suite runs, instead of all the target serves; may repeat.",
    )
    parser.addoption(
        "--tileops-verify",
        action="store_true",
        help="Check the results and omit timing. A timed run checks them before sampling.",
    )
    parser.addoption(
        "--tileops-allow-events-fallback",
        action="store_true",
        help="Time a case with device events when hardware profiling (CUPTI or Ascend msprof) "
        "cannot attribute it, instead of failing it. Off by default: the report would mix two "
        "timing methods.",
    )


# The settings in force before configure, put back at unconfigure.
_OUTER_DEFAULT_TARGET = pytest.StashKey[object]()
_OUTER_RUN_DEVICE = pytest.StashKey[object]()
_OUTER_VERIFYING = pytest.StashKey[bool]()
_OUTER_EVENTS_FALLBACK = pytest.StashKey[bool]()


def pytest_configure(config: pytest.Config) -> None:
    """Pin the target and the device before collection.

    Settled here, so no fixture of any scope and no collected module calls an op before it.
    """
    config.stash[_OUTER_DEFAULT_TARGET] = registry.default_target
    pin_default_target(config.getoption("--tileops-target"))
    config.stash[_OUTER_RUN_DEVICE] = run_device()
    set_run_device(config.getoption("--tileops-device"))
    config.stash[_OUTER_VERIFYING] = api.verify_only
    api.verify_only = config.getoption("--tileops-verify")
    config.stash[_OUTER_EVENTS_FALLBACK] = timing.events_fallback_allowed
    timing.events_fallback_allowed = config.getoption("--tileops-allow-events-fallback")


def pin_default_target(choice: str) -> None:
    """Make the default kernels serve the run, unless it names another target.

    Tests and benchmarks measure the default implementation, so a backend installed in the
    environment must not claim its devices. ``set_default_target`` loads the installed
    backends before it sets the default, so one that sets its own while being imported
    cannot replace this one later. A test of target dispatch isolates the registry or names
    its target, and either overrides this.
    """
    target = {"builtin": BUILTIN, "detect": None}.get(choice, choice)
    try:
        set_default_target(target)
    except UnknownTargetError as exc:
        raise pytest.UsageError(f"--tileops-target: {exc}") from None


def pytest_unconfigure(config: pytest.Config) -> None:
    """Put back the settings this plugin replaced."""
    if _OUTER_DEFAULT_TARGET in config.stash:
        registry.default_target = config.stash[_OUTER_DEFAULT_TARGET]
    if _OUTER_RUN_DEVICE in config.stash:
        set_run_device(config.stash[_OUTER_RUN_DEVICE])
    if _OUTER_VERIFYING in config.stash:
        api.verify_only = config.stash[_OUTER_VERIFYING]
    if _OUTER_EVENTS_FALLBACK in config.stash:
        timing.events_fallback_allowed = config.stash[_OUTER_EVENTS_FALLBACK]


def _prop(value) -> str:
    """Format one measurement for the XML.

    Significant digits rather than fixed decimals: rates across the suite span
    six orders of magnitude, and a sub-microsecond kernel loses several percent
    to four decimal places.
    """
    if isinstance(value, (bool, int)):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.6g}"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _emit(item, tag: str, entry: dict) -> None:
    """Publish every measurement an implementation recorded.

    Generic over the keys: a measurement added to the benchmark layer reaches
    the XML, and the consumers that parse `<tag>_<metric>`, without a change
    here.
    """
    # What a row carries besides its measurements.
    not_a_measurement = {"tag", "op", "op_module", "ops", "params", "kernel_config", "result"}
    measurements = {
        **entry["result"],
        "unverified": entry["params"].get("unverified"),
        "no_ratio": entry["params"].get("no_ratio"),
    }
    for key, value in measurements.items():
        if key in not_a_measurement or value is None:
            continue
        item.user_properties.append((f"{tag}_{key}", _prop(value)))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Attach what a test measured to its properties; a test of no case is left alone."""
    values = getattr(getattr(item, "callspec", None), "params", {}).values()
    cases = [value for value in values if isinstance(value, api.Case)]
    if not cases:
        yield
        return
    _bench_results.entries = []
    try:
        yield
        entries = getattr(_bench_results, "entries", [])
        if not entries:
            return

        # Every Runner records one tileops row; the row properties describe the first.
        tileops_entries = [e for e in entries if e["tag"] == api.TILEOPS]
        baseline_entries = [e for e in entries if e["tag"] != api.TILEOPS]
        tileops_entry = tileops_entries[0]
        item.user_properties.append(("op", tileops_entry["op"]))
        # Every op this case benchmarked, for the coverage gate.
        benchmarked = sorted({e["op"] for e in tileops_entries})
        item.user_properties.append(("ops", ",".join(benchmarked)))
        item.user_properties.append(("op_module", tileops_entry["op_module"]))
        _emit(item, api.TILEOPS, tileops_entry)

        # Every baseline is written under its own tag. The first also uses the
        # unprefixed names that scripts/nightly_report.py reads.
        for idx, be in enumerate(baseline_entries):
            tag = be["tag"]
            _emit(item, tag, be)
            if idx == 0:
                item.user_properties.append(("baseline_tag", tag))
                _emit(item, "baseline", be)
            # A ratio compares two implementations of one function; a no_ratio side has none.
            if be["params"].get("no_ratio") or tileops_entry["params"].get("no_ratio"):
                continue
            # Ratios compare device_busy_ms: two implementations need not have
            # the same number of gaps between kernels.
            tl = tileops_entry["result"].get("device_busy_ms", 0)
            bl = be["result"].get("device_busy_ms", 0)
            if tl > 0 and bl > 0:
                item.user_properties.append((f"{tag}_ratio", f"{bl / tl:.4f}"))
                if idx == 0:
                    item.user_properties.append(("baseline_ratio", f"{bl / tl:.4f}"))
    finally:
        _bench_results.entries = []
        for case in cases:
            case._release()
        # Drop per-case Python references and the device's cached blocks between benchmarks.
        gc.collect()
        if current_accelerator_type() is not None:
            timing.release_cached_blocks(timing.bench_device())


def pytest_terminal_summary(terminalreporter) -> None:
    """List what the validation suite found of each case: checked, whose kernels, device time."""
    rows = []
    for outcome in ("passed", "failed"):
        for report in terminalreporter.getreports(outcome):
            found = dict(report.user_properties)
            if report.when == "call" and "served_by" in found:
                name = report.nodeid.partition("[")[2].removesuffix("]")
                time = found.get(f"{api.TILEOPS}_device_busy_ms", "not timed")
                rows.append((name, outcome, found["checked"], found["served_by"], time))
    if not rows:
        return
    rows.insert(0, ("case", "result", "checked", "built by", "device ms"))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    terminalreporter.section("validation")
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=False)]
        terminalreporter.write_line("  ".join([*cells, row[4]]))
