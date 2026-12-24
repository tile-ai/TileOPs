"""Tests for scripts/nightly_report.py.

Covers the verdict rules a wrong comparison can mislead: workload identity,
baseline choice, the noise gate, rename recovery, and the previous-run lens.
"""

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pytest

from scripts.nightly.badge import badge_rows, badge_standing, baseline_badge, detect_baseline_alerts
from scripts.nightly.history import (
    _unverified_count,
    baseline_standing,
    detect_improvements,
    detect_new_ops,
    detect_previous_run_shifts,
    detect_regressions,
    history_window,
)
from scripts.nightly.parse import (
    _coverage_signals,
    _data_terms,
    aggregate_bench_results,
    aggregate_model_results,
    aggregate_test_results,
    collect_bench_failures,
    count_bench_outcome,
    parse_bench_xml,
    parse_coverage_xml,
    parse_test_xml,
)
from scripts.nightly.render import _FAIL, generate_report
from scripts.nightly.sol import _compute_sol, annotate_sol
from scripts.nightly.window import _ops_verified, _window_caption, build_history_entry

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_SCRIPT = REPO_ROOT / "scripts" / "nightly_report.py"

_OP = "FooFwdOp"
_CONFIG = "test_foo_bench[row-bfloat16]"
# History keys a row by its case id, the bracketed part of the testcase name.
_KEY = "row-bfloat16"
_RUN = {"date": "2026-09-16", "commit": "abc1234", "gpu": "NVIDIA H200", "run_id": "42"}


def _history_run(busy_ms, name=_KEY, p10=None, p90=None, **counts):
    tileops = {"device_busy_ms": busy_ms, **counts}
    if p10 is not None:
        tileops["device_busy_p10_ms"] = p10
        tileops["device_busy_p90_ms"] = p90
    return {"ops": {_OP: {name: {"tileops": tileops}}}}


def _row_xml(**properties: str) -> str:
    """A benchmark report holding the FooFwdOp row read at 0.1 ms, with *properties* added."""
    props = {"op": _OP, "tileops_device_busy_ms": "0.1", **properties}
    rendered = "".join(
        f"<property name={quoteattr(k)} value={quoteattr(v)}/>" for k, v in props.items()
    )
    return (
        '<testsuites><testsuite name="bench"><testcase classname="benchmarks.test_foo"'
        f' name="{_CONFIG}"><properties>{rendered}</properties></testcase></testsuite></testsuites>'
    )


def _history_reading(tmp_path, **properties: str) -> dict:
    """The history entry's tileops reading of the row ``_row_xml`` writes."""
    xml = tmp_path / "bench.xml"
    xml.write_text(_row_xml(**properties))
    ops = aggregate_bench_results(parse_bench_xml(str(xml)))
    return build_history_entry(ops, _RUN)["ops"][_OP][_KEY]["tileops"]


def _bench_ops(busy_ms, p10=None, p90=None, **counts):
    config = {"name": _CONFIG, "tileops_device_busy_ms": busy_ms}
    if p10 is not None:
        config["tileops_device_busy_p10_ms"] = p10
        config["tileops_device_busy_p90_ms"] = p90
    config.update({f"tileops_{k}": v for k, v in counts.items()})
    return {_OP: {"configs": [config]}}


def test_history_reading_at_another_work_size_is_not_a_baseline():
    """A run whose FLOP count differs is a different workload, not a faster one."""
    runs = [_history_run(0.1, flops=5e9, bytes=1e6)]
    assert detect_regressions(_bench_ops(0.4, flops=2e10, bytes=4e6), runs) == []


def test_history_reading_at_the_same_work_size_still_compares():
    """The same counts keep their history: this is where a regression shows."""
    runs = [_history_run(0.1, flops=5e9, bytes=1e6)]
    (found,) = detect_regressions(_bench_ops(0.4, flops=5e9, bytes=1e6), runs)
    assert found["base_ms"] == 0.1


def test_history_reading_of_another_dtype_at_equal_flops_is_not_a_baseline():
    """Half the bytes at the same FLOP count is a different row under one name."""
    runs = [_history_run(0.1, flops=5e9, bytes=1e6)]
    assert detect_regressions(_bench_ops(0.4, flops=5e9, bytes=5e5), runs) == []


@pytest.mark.parametrize("history_flush, compares", [("zero-2x-l2", False), ("read-2x-l2", True)])
def test_history_reading_after_another_l2_flush_is_not_a_baseline(history_flush, compares):
    """Another cache preparation is another starting state, not a slower op."""
    runs = [_history_run(0.1, l2_flush=history_flush)]
    found = detect_regressions(_bench_ops(0.4, l2_flush="read-2x-l2"), runs)
    assert len(found) == compares


def test_the_l2_flush_of_a_reading_reaches_the_history_entry(tmp_path):
    """The next night's comparison needs to know how this one was prepared."""
    tileops = _history_reading(tmp_path, tileops_l2_flush="read-2x-l2")
    assert tileops["l2_flush"] == "read-2x-l2"


def test_sub_floor_change_with_percentiles_is_reported():
    """Once a spread is recorded, the noise gate replaces the fixed floor."""
    runs = [_history_run(0.010, p10=0.0099, p90=0.0101)]
    (found,) = detect_improvements(_bench_ops(0.005, p10=0.0049, p90=0.0051), runs)
    assert found["base_ms"] == 0.010


def test_change_within_noise_spread_is_not_reported():
    """A 20% move inside 2.5x the row's p90-p10 spread is noise."""
    runs = [_history_run(0.0010, p10=0.0009, p90=0.0011)]
    assert detect_regressions(_bench_ops(0.0012), runs) == []


def test_row_without_percentiles_keeps_the_absolute_floor():
    """Rows with no spread on either side gate on the fixed floor."""
    runs = [_history_run(0.010)]
    assert detect_regressions(_bench_ops(0.015), runs) == []


def test_regression_baseline_is_the_median_not_the_minimum():
    """One lucky fast night must not alarm every later night."""
    runs = [_history_run(0.10), _history_run(0.20), _history_run(0.21)]
    assert detect_regressions(_bench_ops(0.21), runs) == []


def test_improvement_baseline_stays_the_minimum():
    """An improvement is a new record, not a move against the typical night."""
    runs = [_history_run(0.10), _history_run(0.20), _history_run(0.21)]
    assert detect_improvements(_bench_ops(0.15), runs) == []
    (found,) = detect_improvements(_bench_ops(0.05), runs)
    assert found["base_ms"] == 0.10


def test_restored_row_shows_as_moved_since_previous_run():
    """A fix back to the old level is no new record; the previous-run lens reports it."""
    runs = [_history_run(0.066), _history_run(0.082)]
    assert detect_improvements(_bench_ops(0.066), runs) == []
    (found,) = detect_previous_run_shifts(_bench_ops(0.066), runs)
    assert found["base_ms"] == 0.082


def test_non_positive_reading_is_not_a_measurement():
    """A zero on either side is rejected, not reported as a 100% move."""
    assert detect_improvements(_bench_ops(0.0), [_history_run(0.10)]) == []
    assert detect_regressions(_bench_ops(0.4), [_history_run(0.0)]) == []


def test_renamed_row_keeps_its_history():
    """History under the row's prior display name still baselines it."""
    runs = [_history_run(0.1, name="test_foo_bench[old-bfloat16]", flops=5e9, bytes=1e6)]
    (found,) = detect_regressions(_bench_ops(0.4, flops=5e9, bytes=1e6), runs)
    assert found["base_ms"] == 0.1


def test_prior_name_of_another_dtype_is_not_a_rename():
    """fp16 and bf16 rows of one shape have equal counts; only the case id tells them apart."""
    runs = [_history_run(0.1, name="old-float16", flops=5e9, bytes=1e6)]
    assert detect_regressions(_bench_ops(0.4, flops=5e9, bytes=1e6), runs) == []


def test_name_that_ever_shared_a_run_with_the_current_name_is_not_a_rename():
    """Co-occurrence disqualifies a prior name even when its counts differ there."""
    shared_run = {
        "ops": {
            _OP: {
                _KEY: {"tileops": {"device_busy_ms": 0.39, "flops": 5e9, "bytes": 1e6}},
                "test_foo_bench[other]": {
                    "tileops": {"device_busy_ms": 0.20, "flops": 9e9, "bytes": 9e6}
                },
            }
        }
    }
    runs = [_history_run(0.10, name="test_foo_bench[other]", flops=5e9, bytes=1e6), shared_run]
    assert detect_regressions(_bench_ops(0.40, flops=5e9, bytes=1e6), runs) == []


def test_variant_added_beside_its_sibling_is_not_a_rename():
    """A row new in this run does not inherit a sibling that is still running.

    The sibling is absent from no historical run, so only the current run's own row
    set tells the two apart, and a new row with no history of its own has no verdict.
    """
    sibling = "test_foo_bench[sibling-bfloat16]"
    runs = [_history_run(0.1, name="sibling-bfloat16", flops=5e9, bytes=1e6)]
    bench_ops = _bench_ops(0.4, flops=5e9, bytes=1e6)
    bench_ops[_OP]["configs"].append(
        {"name": sibling, "tileops_device_busy_ms": 0.1, "tileops_flops": 5e9, "tileops_bytes": 1e6}
    )
    assert [r["config"] for r in detect_regressions(bench_ops, runs)] == []


def _named_ops(*ops):
    """bench_ops of ``(op, [case ids])`` pairs, every row read at 0.1 ms."""
    return {
        op: {
            "configs": [
                {"name": f"test_x_bench[{c}]", "tileops_device_busy_ms": 0.1} for c in cases
            ]
        }
        for op, cases in ops
    }


def _named_run(*ops):
    return {
        "ops": {op: {c: {"tileops": {"device_busy_ms": 0.1}} for c in cases} for op, cases in ops}
    }


def test_an_op_the_window_never_measured_lists_every_row():
    """Unmeasured to measured is progress, with no 14-day best to beat."""
    bench = _named_ops(("OldOp", ["a"]), ("NewOp", ["x", "y"]))
    found = detect_new_ops(bench, [_named_run(("OldOp", ["a"]))])
    assert [(r["op"], r["config"]) for r in found] == [
        ("NewOp", "test_x_bench[x]"),
        ("NewOp", "test_x_bench[y]"),
    ]


def test_a_new_row_of_a_measured_op_is_not_a_new_op():
    bench = _named_ops(("OldOp", ["a", "b"]))
    assert detect_new_ops(bench, [_named_run(("OldOp", ["a"]))]) == []


def test_a_renamed_op_reads_as_new():
    """Renames are not detected; the op reads as new for the night of its rename."""
    bench = _named_ops(("GLAFwdOp", ["a"]))
    runs = [_named_run(("GLAInferenceFwdOp", ["a"]))]
    assert [r["op"] for r in detect_new_ops(bench, runs)] == ["GLAFwdOp"]


def test_an_op_history_holds_only_without_a_positive_reading_is_new():
    """A zero or a baseline-only entry is not a measurement of the op."""
    zero = {"ops": {"OldOp": {"x": {"tileops": {"device_busy_ms": 0.0}}}}}
    baseline_only = {"ops": {"OldOp": {"x": {"tileops": {}, "baselines": {"torch": 0.1}}}}}
    bench = _named_ops(("OldOp", ["x"]))
    assert [r["op"] for r in detect_new_ops(bench, [zero, baseline_only])] == ["OldOp"]


def test_without_history_no_op_is_new():
    """With nothing to compare against, every op would read as new."""
    assert detect_new_ops(_named_ops(("NewOp", ["x"])), []) == []


def test_a_new_op_row_without_a_positive_reading_is_not_listed():
    bench = _named_ops(("NewOp", ["x"]))
    bench["NewOp"]["configs"][0]["tileops_device_busy_ms"] = 0.0
    assert detect_new_ops(bench, [_named_run(("OldOp", ["a"]))]) == []


def test_history_is_keyed_by_case_id():
    """A renamed test function keeps its history key."""
    row = {
        "name": "test_foo_bench[row-bfloat16]",
        "op": _OP,
        "outcome": "passed",
        "tileops_device_busy_ms": 0.1,
    }
    ops = aggregate_bench_results([row])
    assert set(build_history_entry(ops, _RUN)["ops"][_OP]) == {"row-bfloat16"}


def test_every_unchecked_tag_is_counted():
    """A case timing three implementations without a ratio publishes three rows.

    The first baseline is written twice, under its own tag and under the unprefixed alias
    the perf keys read; counting both would double it.
    """
    row = {
        "name": "test_foo_bench[row-bfloat16]",
        "op": _OP,
        "outcome": "passed",
        "tileops_device_busy_ms": 0.1,
        "tileops_no_ratio": "True",
        "tileops_unverified": "unestablished: the workload carries no reference",
        "baseline_tag": "torch",
        "baseline_no_ratio": "True",
        "torch_no_ratio": "True",
        "torch-compile_no_ratio": "True",
    }
    ops = aggregate_bench_results([row])
    assert _unverified_count(ops) == 3


def test_history_entry_records_the_percentiles():
    """The noise gate needs each run's spread persisted with its reading."""
    entry = build_history_entry(_bench_ops(0.010, p10=0.0099, p90=0.0101), _RUN)
    tileops = entry["ops"][_OP][_KEY]["tileops"]
    assert tileops["device_busy_p10_ms"] == 0.0099
    assert tileops["device_busy_p90_ms"] == 0.0101


def test_roofline_data_terms_reach_the_history_entry(tmp_path):
    """What decided a reading's bytes is kept with the reading, as a mapping."""
    terms = '{"active_experts": 12}'
    tileops = _history_reading(tmp_path, tileops_roofline_data_terms=terms)
    assert tileops["roofline_data_terms"] == {"active_experts": 12}


def test_unreadable_data_terms_drop_the_terms_not_the_row():
    assert _data_terms("{'active_experts': 12}") == {}
    assert _data_terms("12") == {}


# ---------------------------------------------------------------------------
# Speed-of-Light
# ---------------------------------------------------------------------------


@pytest.fixture
def profile():
    """Each test owns a synthetic profile whose expected efficiencies are exact."""
    return {
        "gpu": "TestGPU",
        "hbm": {"theoretical": 5e12, "effective": 4e12},
        "cuda_core": {"fp32": {"theoretical": 6e13, "effective": 5e13}},
        "tensor_core": {"bf16": {"theoretical": 1e15, "effective": 7e14}},
    }


def _sol_row(**overrides):
    row = {
        "name": _CONFIG,
        "tileops_flops": 2e9,
        "tileops_bytes": 4e9,  # 1 ms at effective HBM
        "tileops_device_busy_ms": 1.0,
        "tileops_roof_key": "cuda_core.fp32",
        "tileops_timing": "cupti",
    }
    row.update(overrides)
    return row


def test_sol_efficiency_is_one_at_the_effective_ceiling(profile):
    sol = _compute_sol(_sol_row(), profile)
    assert sol["bound"] == "memory"
    assert sol["efficiency"] == pytest.approx(1.0)
    assert not sol["impossible"] and not sol["latency_bound"]


def test_sol_compute_bound_uses_the_declared_roof(profile):
    # 7e11 FLOPs on the bf16 tensor-core roof: sol_time = 1 ms; measured 2 ms.
    sol = _compute_sol(
        _sol_row(
            tileops_flops=7e11,
            tileops_bytes=1e6,
            tileops_device_busy_ms=2.0,
            tileops_roof_key="tensor_core.bf16",
        ),
        profile,
    )
    assert sol["bound"] == "compute"
    assert sol["efficiency"] == pytest.approx(0.5)


def test_sol_rate_above_theoretical_is_impossible_not_fast(profile):
    sol = _compute_sol(_sol_row(tileops_device_busy_ms=0.5), profile)
    assert sol["impossible"] == ["bytes/s over HBM theoretical"]


def test_sol_uncounted_copies_enter_the_denominator(profile):
    sol = _compute_sol(_sol_row(tileops_uncounted_copy_ms=1.0), profile)
    assert sol["efficiency"] == pytest.approx(0.5)


def test_sol_skips_rows_the_model_cannot_judge(profile):
    assert _compute_sol(_sol_row(tileops_timing="cuda-events"), profile) is None
    no_timing = _sol_row()
    del no_timing["tileops_timing"]
    assert _compute_sol(no_timing, profile) is None
    assert _compute_sol(_sol_row(tileops_bytes=0), profile) is None
    assert _compute_sol(_sol_row(tileops_roof_key="tensor_core.fp8"), profile) is None


def test_sol_latency_bound_needs_both_floors(profile):
    tiny = _sol_row(tileops_flops=1e3, tileops_bytes=1e3, tileops_device_busy_ms=0.004)
    assert _compute_sol(tiny, profile)["latency_bound"]
    # A tiny lower bound with a large measured time is a slow kernel, not noise.
    slow = _sol_row(tileops_flops=1e3, tileops_bytes=1e3, tileops_device_busy_ms=0.5)
    assert not _compute_sol(slow, profile)["latency_bound"]


def test_annotate_sol_reports_anomalies_and_tags_rows(profile):
    bench_ops = {
        _OP: {
            "module": "m",
            "configs": [_sol_row(), _sol_row(name="impossible", tileops_device_busy_ms=0.5)],
        }
    }
    anomalies = annotate_sol(bench_ops, profile)
    assert [a["level"] for a in anomalies] == ["FAIL"]
    assert bench_ops[_OP]["configs"][0]["sol"]["efficiency"] == pytest.approx(1.0)


def test_history_entry_records_the_sol_reading(profile):
    bench_ops = {_OP: {"module": "m", "configs": [_sol_row()]}}
    annotate_sol(bench_ops, profile)
    entry = build_history_entry(bench_ops, _RUN)
    tileops = entry["ops"][_OP][_KEY]["tileops"]
    assert tileops["roof_key"] == "cuda_core.fp32"
    assert tileops["sol"] == {"efficiency": 1.0, "bound": "memory", "latency_bound": False}


# The window is rebuilt from the snapshot repository on every run, so what a
# snapshot cannot supply must not be taken from the machine doing the rebuild.

BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_perf_history.py"

_BENCH_XML = _row_xml()


_COVERAGE_XML = (
    "<coverage><packages><package><classes>"
    '<class filename="src/tileops/_ops/foo.py"><lines>'
    '<line number="1" hits="1"/><line number="2" hits="0"/>'
    "</lines></class></classes></package></packages></coverage>"
)


def _snapshot_repo(tmp_path, runs, coverage=None):
    """A clone-shaped repository with one commit per run, oldest first."""
    repo = tmp_path / "snapshots"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "snapshots"], check=True)
    subprocess.run([*git, "config", "user.email", "t@t"], check=True)
    subprocess.run([*git, "config", "user.name", "t"], check=True)
    for meta, bench in runs:
        (repo / "meta.json").write_text(json.dumps(meta))
        (repo / "bench_results.xml").write_text(bench)
        if coverage is not None:
            (repo / "coverage.xml").write_text(coverage)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", meta["run_id"]], check=True)
    return repo


def _build_window(tmp_path, repo, *more):
    out = tmp_path / "perf_history.json"
    result = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--repo", str(repo), "--out", str(out), *more],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(out.read_text())["runs"]


def _days_ago(n):
    """A date the retention cutoff still admits, whenever the suite runs."""
    return (date.today() - timedelta(days=n)).isoformat()


def _meta(day_offset, run_id):
    return {
        "date": _days_ago(day_offset),
        "commit": f"c{run_id}",
        "gpu": "NVIDIA H200",
        "run_id": run_id,
    }


def test_window_entries_carry_the_snapshot_provenance(tmp_path):
    """Reading the local checkout instead would label every run with today."""
    repo = _snapshot_repo(tmp_path, [(_meta(3, "1001"), _BENCH_XML)], coverage=_COVERAGE_XML)
    runs = _build_window(tmp_path, repo)
    assert [(r["date"], r["commit"], r["run_id"]) for r in runs] == [
        (_meta(3, "1001")["date"], "c1001", "1001")
    ]
    assert runs[0]["coverage"] == {
        "never_built": 0,
        "roofline_untested": 0,
        "op_untested": 1,
        "op_branches_hit": 0,
        "op_branches": 0,
    }


def test_a_rerun_leaves_its_own_snapshot_out_of_the_window(tmp_path):
    """A rerun after its snapshot was published must not judge tonight against itself."""
    runs = [(_meta(2, "1001"), _BENCH_XML), (_meta(0, "1002"), _BENCH_XML)]
    repo = _snapshot_repo(tmp_path, runs)
    window = _build_window(tmp_path, repo, "--exclude-run-id", "1002")
    assert [r["run_id"] for r in window] == ["1001"]


def test_the_window_is_the_period_and_one_run_per_date(tmp_path):
    """A count alone decides neither end, and a twice-run day must not weigh twice."""
    repo = _snapshot_repo(
        tmp_path,
        [
            (_meta(40, "900"), _BENCH_XML),
            (_meta(2, "901"), _BENCH_XML),
            (_meta(1, "902"), _BENCH_XML),
            (_meta(1, "903"), _BENCH_XML),
        ],
    )
    assert [r["run_id"] for r in _build_window(tmp_path, repo)] == ["901", "903"]


def test_a_snapshot_without_benchmark_readings_is_skipped(tmp_path):
    """A run that published no numbers must not end the window early."""
    repo = _snapshot_repo(
        tmp_path,
        [
            (_meta(2, "910"), _BENCH_XML),
            (_meta(1, "911"), "<testsuites/>"),
        ],
    )
    assert [r["run_id"] for r in _build_window(tmp_path, repo)] == ["910"]


def test_the_window_is_ordered_by_date_whatever_the_file_order():
    """Newest-first input would make the previous-run comparison the oldest one."""
    newest_first = [
        {"date": _days_ago(1), "run_id": "3"},
        {"date": _days_ago(2), "run_id": "2"},
    ]
    assert [r["run_id"] for r in history_window(newest_first)] == ["2", "3"]


def test_an_unread_window_does_not_read_as_an_empty_one():
    """A failed rebuild leaves every verdict unmade; an empty window does not."""
    assert _window_caption([], read=False) == "not read"
    assert _window_caption([], read=True) == "empty"
    assert _window_caption([{"date": "2026-09-05"}, {"date": "2026-09-18"}], read=True) == (
        "2 runs, 2026-09-05 to 2026-09-18"
    )


def _run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPORT_SCRIPT), *args], capture_output=True, text=True
    )


def test_a_named_history_that_does_not_exist_is_refused(tmp_path):
    """A window the builder failed to write must not read as no history."""
    result = _run_script(
        "--output", str(tmp_path / "report.md"), "--history", str(tmp_path / "absent.json")
    )
    assert result.returncode != 0
    assert "--history file does not exist" in result.stderr


def _report(**overrides):
    """The whole report over one passing FooFwdOp test, with *overrides* to its arguments."""
    args = {
        "test_ops": {_OP: {"module": "m", "failed": 0, "passed": 1, "skipped": 0, "tests": []}},
        "bench_ops": None,
        "bench_failures": [],
        "regressions": [],
        "improvements": [],
        "baseline_alerts": [],
    }
    return generate_report(**{**args, **overrides})


def _summary_report(scale):
    return _report(scale=scale, bench_ops=_bench_ops(1.0))


def test_the_summary_names_the_scale_rows_verbatim():
    """The Lark card looks these rows up by key, from another repository.

    Renaming either key drops a column from the card and breaks nothing here,
    so the names are pinned rather than left to the renderer.
    """
    md = _summary_report({"operators": 186, "kernels": 272, "specs": 19, "workloads": 1135})
    assert "| **Operators** | 186 |" in md
    assert "| **Kernels** | 272 |" in md
    assert "| **Specs** | 19 |" in md
    assert "| **Workloads** | 1135 |" in md


def test_the_new_ops_section_and_summary_row_are_named_verbatim():
    """The Lark card parses this heading and table from another repository."""
    new_ops = [
        {"op": "NewOp", "config": "test_x_bench[x]", "curr_ms": 0.0123, "tflops": 1.5},
        {"op": "NewOp", "config": "test_x_bench[y]", "curr_ms": 0.5, "tflops": None},
    ]
    md = _report(test_ops=None, bench_ops=_bench_ops(1.0), new_ops=new_ops)
    assert "| **New ops** (no 14-day history) | \U0001f195 1 ops · 2 rows |" in md
    section = md[md.index("## \U0001f195 New Ops (no 14-day history)") :]
    assert "| Op | Config | Current (ms) | TFLOPS |" in section
    assert "| **NewOp** | test_x_bench[x] | 0.0123 | 1.50 |" in section
    assert "| **NewOp** | test_x_bench[y] | 0.5000 | - |" in section


def test_no_new_op_adds_neither_section_nor_row():
    md = _summary_report(None)
    assert "New Ops" not in md and "New ops" not in md


def test_a_manifest_that_will_not_load_drops_the_rows_not_the_report():
    """Benchmark data stands on its own; an unreadable manifest costs the four scale rows."""
    md = _summary_report(None)
    assert "**Operators**" not in md
    assert "**Kernels**" not in md
    assert "**Specs**" not in md
    assert "**Workloads**" not in md
    assert "| **Correctness** |" in md


def _result(outcome, op, name="test_x", compared=True):
    """One parse_test_xml row, with the fields that function always fills."""
    return {
        "outcome": outcome,
        "op": op,
        "op_module": None,
        "nodeid": f"tests/ops/test_f.py::{name}",
        "name": name,
        "compared": compared,
        "failure_message": "boom" if outcome == "failed" else None,
    }


def test_a_benchmark_failure_message_stays_one_table_row():
    """A multi-line message with pipes would otherwise end the row and split its cells."""
    failures = [{"name": "t[a]", "failure_message": "AssertionError: x | y\n  where z"}]
    md = _report(bench_failures=failures)
    assert "| t[a] | AssertionError: x \\| y where z |" in md


def test_a_long_failure_message_is_cut_to_160_characters():
    failures = [{"name": "t[a]", "failure_message": "x" * 200}]
    md = _report(bench_failures=failures)
    assert f"| t[a] | {'x' * 157}... |" in md


def test_unattributed_passes_and_failures_are_counted_and_failures_named():
    """A test with no op property fails the job, so the report must not lose it.

    Counting it and leaving it out of the failure table reports a number with
    nothing behind it: the reader sees N failed and a table holding fewer rows.
    """
    row = _result("failed", None, "test_sum")
    md = _report(test_results=[_result("passed", _OP), _result("passed", None), row])

    assert "(2/3 tests)" in md
    assert _FAIL in md
    assert row["nodeid"] in md


def test_ops_verified_unions_both_verifiers():
    """Unit tests and benchmark rows verify different ops; neither alone is coverage."""
    implemented = {"A", "B"}

    tested = {"A": {"passed": 1, "failed": 0, "compared": 1}}
    benched = {"B": {"configs": [{"baseline_ratio": 0.9}]}}

    assert _ops_verified(tested, benched, implemented) == (2, 2)
    assert _ops_verified(tested, None, implemented) == (1, 2)
    assert _ops_verified(tested, {"C": {"configs": [{"baseline_ratio": 0.9}]}}, implemented) == (
        1,
        2,
    )
    # A name alone is not evidence: every test for this op failed.
    assert _ops_verified({"A": {"passed": 0, "failed": 3, "compared": 0}}, None, implemented) == (
        0,
        2,
    )
    # Nor is a passing test that compared nothing, such as a constructor-rejection test.
    rejection_only = {"A": {"passed": 4, "failed": 0, "compared": 0}}
    assert _ops_verified(rejection_only, None, implemented) == (0, 2)
    # Nor is a benchmark row with no baseline to compare against.
    assert _ops_verified(None, {"B": {"configs": [{}]}}, implemented) == (0, 2)
    # A timed but noncomparable baseline leaves a populated dict and no ratio:
    # the conftest writes timing before deciding whether a tag may publish one.
    noncomparable = {"B": {"configs": [{"baselines": {"torch": {"latency_ms": 1.0}}}]}}
    assert _ops_verified(None, noncomparable, implemented) == (0, 2)
    rated = {"B": {"configs": [{"baselines": {"torch": {"ratio": 0.9}}}]}}
    assert _ops_verified(None, rated, implemented) == (1, 2)


def test_a_case_that_compared_nothing_is_not_evidence():
    """A rejection or dispatch test owns the op and establishes none of its values."""
    results = [
        _result("passed", _OP, "compares"),
        _result("passed", _OP, "rejects", compared=False),
        _result("failed", _OP, "breaks"),
    ]
    aggregated = aggregate_test_results(results)

    assert aggregated[_OP]["passed"] == 2
    assert aggregated[_OP]["compared"] == 1


def test_an_exclusion_reason_is_not_a_ratio(tmp_path):
    """`<tag>_no_ratio` says why a tag published none; it is not a comparison."""
    xml = tmp_path / "bench.xml"
    xml.write_text(
        '<testsuite><testcase classname="b" name="t"><properties>'
        '<property name="op" value="AddFwdOp"/>'
        '<property name="tileops_no_ratio" value="no reference"/>'
        '<property name="tileops_unverified" value="no reference"/>'
        "</properties></testcase></testsuite>",
        encoding="utf-8",
    )
    rows = parse_bench_xml(str(xml))
    bench_ops = aggregate_bench_results(rows)

    assert "tileops_no" not in (rows[0].get("baselines") or {})
    assert baseline_standing(bench_ops) == (0, 0)


@pytest.mark.parametrize("count, expected", [("0", False), ("1", True)])
def test_junit_uses_explicit_coverage_even_for_zero_error(tmp_path, count, expected):
    xml = tmp_path / "results.xml"
    xml.write_text(f"""<testsuites><testsuite><testcase name="exact" classname="tests.ops.test_x">
      <properties><property name="max_abs_err" value="0"/>
      <property name="checked_outputs" value="{count}"/></properties>
    </testcase></testsuite></testsuites>""")
    assert parse_test_xml(str(xml))[0]["compared"] is expected


def test_a_row_from_0_99_is_level_and_below_it_is_behind():
    """The standing split and the alerts draw the same line: 0.99 of the fastest baseline."""
    row = {"baseline_tag": "torch", "baseline_device_busy_ms": 1.0, "tileops_device_busy_ms": 1.0}
    bench_ops = {
        "AddFwdOp": {
            "configs": [
                {**row, "name": "level", "baseline_ratio": 0.995},
                {**row, "name": "behind", "baseline_ratio": 0.985},
            ]
        }
    }

    assert baseline_standing(bench_ops) == (1, 1)
    assert [a["config"] for a in detect_baseline_alerts(bench_ops)] == ["behind"]


@pytest.mark.parametrize(
    "ahead, behind, message, color",
    [
        pytest.param(9999, 1, "99.9% ahead", "green", id="rounds-down-below-full"),
        pytest.param(10, 0, "100% ahead", "brightgreen", id="none-behind"),
        pytest.param(90, 10, "90% ahead", "yellow", id="below-green-share"),
    ],
)
def test_badge_share_and_color(ahead, behind, message, color):
    """The share rounds down, so a row behind never reads full."""
    badge = baseline_badge(ahead, behind)
    assert (badge["message"], badge["color"]) == (message, color)


def _bench_xml(tmp_path, name, cases, extra=None):
    """Write a benchmark JUnit XML; each case is ``(test, tileops_ms, {tag: ms})``."""
    body = ""
    for test, tileops_ms, comparators in cases:
        props = {"op": "XOp", "tileops_device_busy_ms": tileops_ms}
        props.update({f"{tag}_device_busy_ms": ms for tag, ms in comparators.items()})
        props.update(extra or {})
        rendered = "".join(f'<property name="{k}" value="{v}"/>' for k, v in props.items())
        body += (
            f'<testcase classname="b" name="{test}"><properties>{rendered}</properties></testcase>'
        )
    path = tmp_path / name
    path.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    return str(path)


@pytest.mark.parametrize(
    "tileops_ms, comparators, expected",
    [
        # A no_ratio comparator still counts, and a large row is behind on its first night.
        pytest.param(1.0, {"torch": 2.0, "vllm": 0.9}, (0, 1), id="1.0-comparators0-expected0"),
        # No comparator: judged nowhere.
        pytest.param(1.0, {}, (0, 0), id="1.0-comparators2-expected2"),
        # No TileOPs time: judged nowhere.
        pytest.param(0, {"torch": 1.0}, (0, 0), id="0-comparators3-expected3"),
    ],
)
def test_badge_judges_a_row_against_every_timed_comparator(
    tmp_path, tileops_ms, comparators, expected
):
    rows = badge_rows(_bench_xml(tmp_path, "now.xml", [("t[a]", tileops_ms, comparators)]))
    assert badge_standing(rows, None) == expected


@pytest.mark.parametrize(
    "unverified, expected",
    [
        pytest.param("noncomparable: FP8 weights", (1, 0), id="declared-noncomparable"),
        pytest.param("no reference", (0, 1), id="unestablished"),
    ],
)
def test_badge_skips_only_a_comparator_the_benchmark_declares_noncomparable(
    tmp_path, unverified, expected
):
    extra = {"fp8_unverified": unverified, "fp8_no_ratio": "True"}
    xml = _bench_xml(tmp_path, "now.xml", [("t[a]", 1.0, {"torch": 2.0, "fp8": 0.5})], extra)
    assert badge_standing(badge_rows(xml), None) == expected


def test_badge_counts_a_small_row_behind_only_when_it_was_behind_before(tmp_path):
    now = [("t[a]", 0.005, {"torch": 0.0049}), ("t[b]", 0.005, {"torch": 0.0049})]
    before = [("t[a]", 0.005, {"torch": 0.0049}), ("t[b]", 0.005, {"torch": 0.0051})]
    rows = badge_rows(_bench_xml(tmp_path, "now.xml", now))
    previous = badge_rows(_bench_xml(tmp_path, "before.xml", before))
    assert badge_standing(rows, previous) == (1, 1)
    assert badge_standing(rows, None) == (2, 0)


@pytest.mark.parametrize(
    "extra, outcome",
    [("", "unavailable"), ('<error message="teardown"/>', "failed")],
)
def test_an_unavailable_row_is_neither_a_skip_nor_a_failure(tmp_path, extra, outcome):
    """A row no implementation serves is its own outcome; an error after the skip outranks it."""
    xml = tmp_path / "bench.xml"
    xml.write_text(
        '<testsuite><testcase classname="b" name="t[row-bfloat16]">'
        '<skipped message="unavailable: no implementation serves this call"/>'
        f"{extra}<properties>"
        '<property name="unavailable" value="no implementation serves this call"/>'
        '<property name="ops" value="AddFwdOp"/>'
        "</properties></testcase></testsuite>",
        encoding="utf-8",
    )
    rows = parse_bench_xml(str(xml))

    assert rows[0]["outcome"] == outcome
    assert count_bench_outcome(rows, "skipped") == 0
    assert count_bench_outcome(rows, "unavailable") == (outcome == "unavailable")
    assert len(collect_bench_failures(rows)) == (outcome == "failed")


def _model_case(model: str, name: str, outcome: str) -> dict:
    return {"nodeid": f"tests.models.test_{model}::{name}", "name": name, "outcome": outcome}


def test_model_results_group_by_model_file():
    models = aggregate_model_results(
        [
            _model_case("qwen3_8", "test_a", "passed"),
            _model_case("qwen3_8", "test_b", "failed"),
            _model_case("deepseek_v4", "test_c", "skipped"),
        ]
    )
    assert models["qwen3_8"] == {
        "passed": 1,
        "failed": 1,
        "skipped": 0,
        "failing_tests": ["test_b"],
    }
    assert models["deepseek_v4"]["skipped"] == 1


@pytest.mark.parametrize(
    ("nodeid", "name"),
    [
        pytest.param("tests.models.test_qwen3_8.TestLoad::test_a", "test_a", id="class-test"),
        pytest.param("::tests.models.test_qwen3_8", "tests.models.test_qwen3_8", id="collection"),
    ],
)
def test_a_model_is_named_by_its_test_module(nodeid, name):
    """A class test's classname ends in its class, and a collection error leaves the classname
    empty and puts the module in the name; both still name the model."""
    case = {"nodeid": nodeid, "name": name, "outcome": "failed"}
    assert list(aggregate_model_results([case])) == ["qwen3_8"]


def test_models_are_their_own_summary_row_and_section():
    md = _report(models={"qwen3_8": {"passed": 30, "failed": 0, "skipped": 0, "failing_tests": []}})
    assert "| **Models** | ✅ &ensp; (1 models, 30/30 tests) |" in md
    assert "| ✅ **qwen3_8** | 30 | 0 | 0 |  |" in md[md.index("## Models") :]
    assert md.startswith("# ✅")


def test_a_failing_model_test_fails_the_report():
    md = _report(
        models={"qwen3_8": {"passed": 29, "failed": 1, "skipped": 0, "failing_tests": ["test_x"]}},
    )
    assert md.startswith("# ❌")
    assert "| **Models** | ❌ 1 failed" in md
    assert "| ❌ **qwen3_8** | 29 | 1 | 0 | test_x |" in md


def test_a_run_without_model_results_has_no_models_row():
    assert "**Models**" not in _report()


def test_a_missing_model_results_file_fails_the_report(tmp_path):
    """A model run killed before pytest writes its JUnit file reports no results, not a pass."""
    out = tmp_path / "report.md"
    missing = tmp_path / "model_test_results.xml"
    _run_script("--model-test-xml", str(missing), "--output", str(out)).check_returncode()
    md = out.read_text()
    assert md.startswith("# ❌")
    assert "| **Models** | ❌ no results" in md


_THROUGHPUT = {
    "deepseek_v4_flash": {
        "run": "layer by layer",
        "prefill_tokens_per_s": {"512": 3000.4, "4096": 13299.2},
        "decode_tokens_per_s": {"4096": 7.019},
    },
    "qwen3_8": {
        "run": "whole model",
        "prefill_tokens_per_s": {"512": 10331.0, "4096": 11679.0},
        "decode_tokens_per_s": {"512": 25.51, "4096": 25.46},
    },
    "broken": {"error": "RuntimeError: no kernel\n  for | this shape"},
}
_PASSED = {"passed": 1, "failed": 0, "skipped": 0, "failing_tests": []}


def test_model_throughput_is_a_table_of_tokens_per_second():
    """Each length a model reports is a column and one it does not report a dash; a model's
    error, on one line with its pipes escaped, takes the place of its numbers."""
    md = _report(throughput=_THROUGHPUT)
    section = md[md.index("## Model Throughput") :]
    header = "| Model | Run | Prefill 512 | Prefill 4096 | Decode ctx 512 | Decode ctx 4096 |"
    assert header in section
    assert "| **deepseek_v4_flash** | layer by layer | 3,000 | 13,299 | — | 7.02 |" in section
    assert "| **qwen3_8** | whole model | 10,331 | 11,679 | 25.51 | 25.46 |" in section
    assert (
        "| ❌ **broken** | RuntimeError: no kernel for \\| this shape | — | — | — | — |" in section
    )


def test_image_tokens_per_second_follow_the_decode_columns():
    """A vision encoder's row adds an image column per size after the decode columns, which the
    note above the table explains; a row without them shows dashes there."""
    vision = {
        "run": "component (whole encoder)",
        "test_suite": "glm5_next",
        "image_tokens_per_s": {"256": 9000.2, "4096": 15000.7},
    }
    throughput = {"glm5_next/vision": vision, "qwen3_8": _THROUGHPUT["qwen3_8"]}
    md = _report(throughput=throughput)
    section = md[md.index("## Model Throughput") :]
    assert "Image *n* is a vision encoder on one image of *n* tokens." in section
    assert "| Decode ctx 512 | Decode ctx 4096 | Image 256 | Image 4096 |" in section
    assert (
        "| **glm5_next/vision** | component (whole encoder) | — | — | — | — | 9,000 | 15,001 |"
        in section
    )
    assert "| **qwen3_8** | whole model | 10,331 | 11,679 | 25.51 | 25.46 | — | — |" in section


def test_a_throughput_run_without_numbers_is_still_a_table():
    """A run killed during its first model leaves only errors and no length column; the header
    then has the delimiter row's two cells, so the errors still render as a table."""
    unfinished = {"error": "the run did not finish"}
    md = _report(throughput={"deepseek_v4_flash": unfinished, "qwen3_8": unfinished})
    section = md[md.index("## Model Throughput") :]
    assert "| Model | Run |\n|:------|:----|\n" in section
    assert "| ❌ **qwen3_8** | the run did not finish |" in section


def test_a_model_whose_tests_did_not_pass_has_its_throughput_withheld():
    """Numbers follow a passing correctness run: a model with a failed test, or with no test
    results, shows no tokens/s. The section follows the Models table."""
    models = {
        "deepseek_v4_flash": _PASSED,
        "qwen3_8": {**_PASSED, "failed": 1, "failing_tests": ["test_x"]},
    }
    throughput = {**_THROUGHPUT, "untested": _THROUGHPUT["deepseek_v4_flash"]}
    md = _report(models=models, throughput=throughput)
    section = md[md.index("## Model Throughput") :]
    assert md.index("## Models") < md.index("## Model Throughput")
    assert "| **deepseek_v4_flash** | layer by layer | 3,000 |" in section
    assert "| ❌ **qwen3_8** | withheld: its model tests did not pass | — |" in section
    assert "| ❌ **untested** | withheld: its model tests did not pass | — |" in section


def test_a_run_without_throughput_has_no_throughput_section():
    assert "## Model Throughput" not in _report()


def _component_throughput_section(models):
    result = {
        **_THROUGHPUT["qwen3_8"],
        "run": "component (eager)",
        "test_suite": "qwen3_8_flash_next_components",
    }
    md = _report(models=models, throughput={"qwen3_8_flash_next/qwen_atten": result})
    return md[md.index("## Model Throughput") :]


def test_component_timings_are_shown_when_the_shared_suite_passes():
    section = _component_throughput_section({"qwen3_8_flash_next_components": _PASSED})
    assert "Component rows measure only the named component" in section
    assert "**qwen3_8_flash_next/qwen_atten** | component (eager) | 10,331" in section


def test_component_timings_are_withheld_when_the_shared_suite_fails():
    models = {"qwen3_8_flash_next_components": {**_PASSED, "failed": 1}}
    section = _component_throughput_section(models)
    assert "**qwen3_8_flash_next/qwen_atten** | withheld: its model tests did not pass" in section
    assert "10,331" not in section


def test_a_missing_throughput_file_reports_no_results(tmp_path):
    """A timing run killed before it writes its JSON reports that, not an empty table."""
    out = tmp_path / "report.md"
    missing = tmp_path / "model_throughput.json"
    _run_script("--model-throughput-json", str(missing), "--output", str(out)).check_returncode()
    assert "❌ The timing run wrote no results." in out.read_text()


def test_regressions_output_holds_the_regressed_rows_only_with_history(tmp_path):
    """The board's regressions file lists the rows slower than their 14-day median, and is
    not written without history, where no row can be judged."""
    bench = tmp_path / "bench.xml"
    bench.write_text(_row_xml())
    today = date.today().isoformat()
    history = tmp_path / "history.json"
    history.write_text(json.dumps({"runs": [{**_history_run(0.05), "date": today}]}))
    out = tmp_path / "regressions.json"
    common = ["--bench-xml", str(bench), "--output", str(tmp_path / "report.md")]
    _run_script(*common, "--regressions-output", str(out)).check_returncode()
    assert not out.exists()
    _run_script(
        *common, "--history", str(history), "--regressions-output", str(out)
    ).check_returncode()
    assert [(r["op"], r["config"], r["delta_pct"]) for r in json.loads(out.read_text())] == [
        (_OP, _CONFIG, pytest.approx(100.0))
    ]


def test_coverage_signals_classify_private_package_directories(tmp_path):
    """Coverage signals bucket ``_kernels/``, ``_ops/``, and ``_perf/`` separately."""
    cov_xml = tmp_path / "coverage.xml"
    kernel_lines = "".join(
        f'<line number="{i}" hits="{1 if i <= 2 else 0}"/>' for i in range(1, 25)
    )
    perf_lines = "".join(f'<line number="{i}" hits="{1 if i <= 15 else 0}"/>' for i in range(1, 21))
    cov_xml.write_text(
        "<coverage><packages><package><classes>"
        f'<class filename="src/tileops/_kernels/unbuilt.py"><lines>{kernel_lines}</lines></class>'
        '<class filename="src/tileops/_ops/foo.py"><lines>'
        '<line number="1" hits="1" branch="true" condition-coverage="50% (1/2)"/>'
        '<line number="2" hits="0"/>'
        "</lines></class>"
        f'<class filename="src/tileops/_perf/formulas/bar.py"><lines>{perf_lines}</lines></class>'
        '<class filename="src/tileops/_utils/helper.py"><lines>'
        '<line number="1" hits="1"/><line number="2" hits="0"/><line number="3" hits="0"/>'
        "</lines></class>"
        "</classes></package></packages></coverage>"
    )

    files = parse_coverage_xml(str(cov_xml))
    assert files is not None
    sig = _coverage_signals(files)

    assert [f["path"] for f in sig["never_built"]] == ["_kernels/unbuilt.py"]
    assert sig["roofline_untested"] == 5
    assert sig["roofline_worst"]["path"] == "_perf/formulas/bar.py"
    assert sig["op_untested"] == 1
    assert sig["op_branches_hit"] == 1
    assert sig["op_branches"] == 2
    assert sig["untested_lines"] == 8
    assert all(not f["path"].startswith("_kernels/") for f in sig["untested"])


def test_coverage_report_renders_private_directory_signals(tmp_path):
    """Rendered nightly reports surface never-built kernels, roofline, and op branch gaps."""
    cov_xml = tmp_path / "coverage.xml"
    kernel_lines = "".join(f'<line number="{i}" hits="0"/>' for i in range(1, 22))
    cov_xml.write_text(
        "<coverage><packages><package><classes>"
        f'<class filename="src/tileops/_kernels/dead.py"><lines>{kernel_lines}</lines></class>'
        '<class filename="src/tileops/_ops/dispatch.py"><lines>'
        '<line number="1" hits="1" branch="true" condition-coverage="50% (1/2)"/>'
        '<line number="2" hits="0"/>'
        "</lines></class>"
        '<class filename="src/tileops/_perf/cost.py"><lines>'
        '<line number="1" hits="0"/><line number="2" hits="0"/>'
        "</lines></class>"
        "</classes></package></packages></coverage>"
    )
    md = _report(coverage=parse_coverage_xml(str(cov_xml)))
    assert "| **Never-built kernels** | ⚠️ 1 files" in md
    assert "`_kernels/dead.py` at 0.0%" in md
    assert "| **Untested roofline math** | 2 lines in `_perf/` |" in md
    assert "| **Untested op logic** | 1 lines in `_ops/`" in md
    assert "50.0% of branches taken" in md
    coverage_section = md[md.index("## Coverage") :]
    assert "| Untested roofline math | 2 lines in `_perf/` |" in coverage_section
    assert "| Untested op logic | 1 lines in `_ops/`, 50.0% of branches |" in coverage_section
    assert "Everything outside `_kernels/` accounts for 3 untested lines" in coverage_section
    untested_section = md[md.index("Untested pure Python") :]
    assert "`_kernels/dead.py`" not in untested_section


def test_coverage_snapshot_tracks_private_directory_counts(tmp_path):
    """History snapshots record non-zero counts from ``_kernels/``, ``_ops/``, and ``_perf/``."""
    kernel_lines = "".join(f'<line number="{i}" hits="0"/>' for i in range(1, 21))
    cov = (
        "<coverage><packages><package><classes>"
        f'<class filename="src/tileops/_kernels/k.py"><lines>{kernel_lines}</lines></class>'
        '<class filename="src/tileops/_ops/o.py"><lines>'
        '<line number="1" hits="1" branch="true" condition-coverage="100% (2/2)"/>'
        '<line number="2" hits="0"/>'
        "</lines></class>"
        '<class filename="src/tileops/_perf/p.py"><lines>'
        '<line number="1" hits="0"/>'
        "</lines></class>"
        "</classes></package></packages></coverage>"
    )
    repo = _snapshot_repo(tmp_path, [(_meta(1, "2001"), _BENCH_XML)], coverage=cov)
    runs = _build_window(tmp_path, repo)
    assert runs[0]["coverage"] == {
        "never_built": 1,
        "roofline_untested": 1,
        "op_untested": 1,
        "op_branches_hit": 2,
        "op_branches": 2,
    }
