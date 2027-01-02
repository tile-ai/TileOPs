#!/usr/bin/env python3
"""Generate an Op-level nightly report from pytest JUnit XML outputs.

Usage:
    python scripts/nightly_report.py \
        --test-xml test_results.xml \
        --bench-xml bench_results.xml \
        [--history perf_history.json] \
        --output nightly_report.md
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.nightly.badge import (
    badge_rows,
    badge_standing,
    baseline_badge,
    detect_baseline_alerts,
)
from scripts.nightly.history import (
    detect_improvements,
    detect_new_ops,
    detect_previous_run_shifts,
    detect_regressions,
    history_window,
    load_history,
)
from scripts.nightly.parse import (
    aggregate_bench_results,
    aggregate_model_results,
    aggregate_test_results,
    collect_bench_failures,
    count_bench_outcome,
    parse_bench_xml,
    parse_coverage_xml,
    parse_test_xml,
)
from scripts.nightly.render import generate_report
from scripts.nightly.sol import annotate_sol, load_gpu_profile
from scripts.nightly.window import (
    _get_gpu_name,
    _library_scale,
    _load_manifest,
    _previous_coverage,
    _window_caption,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate TileOPs nightly Op-level report")
    parser.add_argument("--test-xml", help="Path to correctness test JUnit XML")
    parser.add_argument("--model-test-xml", help="Path to the model tests' JUnit XML")
    parser.add_argument(
        "--model-throughput-json",
        help="Path to the model tokens/s JSON scripts/model_throughput.py writes",
    )
    parser.add_argument("--bench-xml", help="Path to benchmark JUnit XML")
    parser.add_argument("--history", help="Path to perf_history.json (input)")
    parser.add_argument("--output", required=True, help="Output markdown report path")
    parser.add_argument("--coverage-xml", help="Path to coverage.py XML report")
    parser.add_argument(
        "--badge-output",
        help="Path to write the vs-baseline badge JSON (shields.io endpoint) to",
    )
    parser.add_argument(
        "--previous-bench-xml",
        help="The previous nightly's benchmark JUnit XML, for the badge's noise rule",
    )
    parser.add_argument(
        "--regressions-output",
        help="Path to write the regressed rows to as JSON; not written without history",
    )
    args = parser.parse_args(argv)

    if args.history and not Path(args.history).exists():
        parser.error(f"--history file does not exist: {args.history}")

    test_ops = None
    test_results = None
    if args.test_xml and Path(args.test_xml).exists():
        test_results = parse_test_xml(args.test_xml)
        test_ops = aggregate_test_results(test_results)

    # Given but absent, the model run died before pytest wrote it: no results, not a pass.
    models = None
    if args.model_test_xml:
        path = Path(args.model_test_xml)
        models = aggregate_model_results(parse_test_xml(str(path))) if path.exists() else {}

    throughput = None
    if args.model_throughput_json:
        path = Path(args.model_throughput_json)
        throughput = json.loads(path.read_text()) if path.exists() else {}

    bench_ops = None
    bench_failures = []
    bench_skips = bench_unavailable = 0
    if args.bench_xml and Path(args.bench_xml).exists():
        bench_results = parse_bench_xml(args.bench_xml)
        bench_ops = aggregate_bench_results(bench_results)
        bench_failures = collect_bench_failures(bench_results)
        bench_skips = count_bench_outcome(bench_results, "skipped")
        bench_unavailable = count_bench_outcome(bench_results, "unavailable")

    # The rebuild can reach past the period when a run gap exceeds it, and the
    # verdicts below are labelled with the 14-day window.
    gpu_profile = load_gpu_profile(_get_gpu_name())
    sol_anomalies = annotate_sol(bench_ops, gpu_profile) if bench_ops else []

    history_runs = history_window(load_history(args.history))
    regressions = detect_regressions(bench_ops, history_runs) if bench_ops else []
    improvements = detect_improvements(bench_ops, history_runs) if bench_ops else []
    previous_run_shifts = detect_previous_run_shifts(bench_ops, history_runs) if bench_ops else []
    new_ops = detect_new_ops(bench_ops, history_runs) if bench_ops else []
    baseline_alerts = detect_baseline_alerts(bench_ops) if bench_ops else []

    coverage = None
    if args.coverage_xml and Path(args.coverage_xml).exists():
        coverage = parse_coverage_xml(args.coverage_xml)
    # Read before this run is appended, so the comparison is against a prior run.
    coverage_prev = _previous_coverage(history_runs)
    manifest = _load_manifest()
    implemented = (
        None
        if manifest is None
        else {name for name, op in manifest.items() if op.get("status") == "implemented"}
    )

    report = generate_report(
        test_ops=test_ops,
        bench_ops=bench_ops,
        bench_failures=bench_failures,
        regressions=regressions,
        improvements=improvements,
        baseline_alerts=baseline_alerts,
        coverage=coverage,
        coverage_prev=coverage_prev,
        bench_skips=bench_skips,
        bench_unavailable=bench_unavailable,
        previous_run_shifts=previous_run_shifts,
        sol_anomalies=sol_anomalies,
        have_gpu_profile=gpu_profile is not None,
        history_window=_window_caption(history_runs, bool(args.history)),
        test_results=test_results,
        scale=_library_scale(manifest),
        implemented=implemented,
        new_ops=new_ops,
        models=models,
        throughput=throughput,
    )
    Path(args.output).write_text(report)
    print(f"Report written to {args.output}")

    if args.regressions_output and bench_ops and history_runs:
        Path(args.regressions_output).write_text(json.dumps(regressions, indent=2) + "\n")
        print(f"{len(regressions)} regressed rows written to {args.regressions_output}")

    if args.badge_output and args.bench_xml and Path(args.bench_xml).exists():
        previous = None
        if args.previous_bench_xml and Path(args.previous_bench_xml).exists():
            previous = badge_rows(args.previous_bench_xml)
        ahead_or_level, behind = badge_standing(badge_rows(args.bench_xml), previous)
        if ahead_or_level + behind:
            badge = baseline_badge(ahead_or_level, behind)
            Path(args.badge_output).write_text(json.dumps(badge, indent=2) + "\n")
            print(f"Badge written to {args.badge_output}: {badge['message']}")


if __name__ == "__main__":
    main()
