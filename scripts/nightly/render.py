"""The nightly report's markdown."""

from datetime import datetime

from scripts.nightly.history import BASELINE_RATIO_ALERT, _unverified_rows, baseline_standing
from scripts.nightly.parse import _coverage_signals
from scripts.nightly.window import _delta, _get_gpu_name, _ops_verified, git_commit

BASELINE_ALERT_WORST_N = 10  # alerts shown open; the rest collapse

# ── Emoji constants ───────────────────────────────────────────────────────
_PASS = "\u2705"  # ✅
_FAIL = "\u274c"  # ❌
_WARN = "\u26a0\ufe0f"  # ⚠️
_PARTY = "\U0001f389"  # 🎉
_RED = "\U0001f534"  # 🔴
_YELLOW = "\U0001f7e1"  # 🟡
_BLUE = "\U0001f535"  # 🔵
_NEW = "\U0001f195"  # 🆕
_GREEN = "\U0001f7e2"  # 🟢
_UP = "\u2191"  # ↑
_DOWN = "\u2193"  # ↓

# Unattributed failures listed before the table says how many it left out. The
# attributed table above caps its per-op test names at three for the same reason.
_UNATTRIBUTED_SHOWN = 10

_COVERAGE_WORST_N = 15  # rows in the least-covered file list


def _table_cell(text: str) -> str:
    """``text`` as one markdown table cell: whitespace runs, newlines among them, become one
    space, text past 160 characters is cut to end in "...", and pipes are escaped."""
    text = " ".join(text.split())
    if len(text) > 160:
        text = text[:157] + "..."
    return text.replace("|", "\\|")


def _throughput_section(throughput: dict[str, dict], models: dict[str, dict] | None) -> list[str]:
    """The ``## Model Throughput`` section: per model, the tokens/s ``scripts/model_throughput.py``
    wrote for each prefill length, decode context and image size, or the error its run ended
    with. A model whose tests did not all pass, given ``models``, has its numbers withheld."""
    # The tokens/s the script writes per length, in column order, and each column's header.
    column_heads = {
        "prefill_tokens_per_s": "Prefill {n}",
        "decode_tokens_per_s": "Decode ctx {n}",
        "image_tokens_per_s": "Image {n}",
    }
    note = [
        "Batch 1 on one GPU with random weights, in tokens/s.",
        "Component rows measure only the named component, not the complete model.",
    ]
    if not throughput:
        return [
            "## Model Throughput",
            "",
            *note,
            "",
            f"{_FAIL} The timing run wrote no results.",
            "",
        ]
    columns = [
        (key, n)
        for key in column_heads
        for n in sorted({int(n) for d in throughput.values() for n in d.get(key, {})})
    ]
    if any(key == "image_tokens_per_s" for key, _ in columns):
        note.append("Image *n* is a vision encoder on one image of *n* tokens.")
    head = [column_heads[key].format(n=n) for key, n in columns]
    lines = ["## Model Throughput", "", *note, ""]
    lines.append("| " + " | ".join(["Model", "Run", *head]) + " |")
    lines.append("|:------|:----|" + "------:|" * len(columns))
    for model, d in sorted(throughput.items()):
        if "error" in d:
            cells = [f"{_FAIL} **{model}**", _table_cell(d["error"])] + ["—"] * len(columns)
        elif models is not None and models.get(d.get("test_suite", model), {"failed": 1})["failed"]:
            cells = [f"{_FAIL} **{model}**", "withheld: its model tests did not pass"]
            cells += ["—"] * len(columns)
        else:
            cells = [f"**{model}**", d["run"]]
            for key, n in columns:
                value = d.get(key, {}).get(str(n))
                fmt = ".2f" if key.startswith("decode") else ",.0f"
                cells.append("—" if value is None else format(value, fmt))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _shift_table(
    title: str,
    base_label: str,
    rows: list[dict],
    sort_key,
    delta_fmt: str,
    note: str | None = None,
) -> list[str]:
    """One movement table: the op, the config, both readings, the delta."""
    lines = [title, ""]
    if note:
        lines += [note, ""]
    lines.append(f"| Op | Config | {base_label} (ms) | Current (ms) | Delta | TFLOPS |")
    lines.append("|:---|:-------|------------:|-----------:|------:|-------:|")
    for r in sorted(rows, key=sort_key):
        tflops_str = f"{r['tflops']:.2f}" if r.get("tflops") else "-"
        lines.append(
            f"| **{r['op']}** | {r['config']} "
            f"| {r['base_ms']:.4f} | {r['curr_ms']:.4f} "
            f"| {delta_fmt.format(r['delta_pct'])} | {tflops_str} |"
        )
    lines.append("")
    return lines


def _alert_rows(alerts: list[dict]) -> list[str]:
    """One baseline-alert table for the given rows, worst first."""
    lines = ["| | Op | Config | TileOPs (ms) | Baseline (ms) | Ratio | Via |"]
    lines.append("|:-|:---|:-------|------------:|-------------:|------:|:----|")
    for a in alerts:
        emoji = _ratio_emoji(a["ratio"])
        lines.append(
            f"| {emoji} | **{a['op']}** | {a['config']} "
            f"| {a['tileops_ms']:.4f} | {a['baseline_ms']:.4f} "
            f"| {a['ratio']:.1%} | {a['baseline_tag']} |"
        )
    lines.append("")
    return lines


def _ratio_emoji(ratio: float) -> str:
    """Return an emoji indicator for a baseline ratio value."""
    if ratio >= 1.5:
        return _GREEN
    if ratio >= 1.0:
        return _BLUE
    if ratio >= BASELINE_RATIO_ALERT:
        return _YELLOW
    return _RED


def _failing_tests_cell(names: list[str]) -> str:
    """The first three failing test names, then a count of the rest."""
    shown = 3
    cell = ", ".join(names[:shown])
    if len(names) > shown:
        cell += f", ... (+{len(names) - shown})"
    return cell


def generate_report(
    test_ops: dict | None,
    bench_ops: dict | None,
    bench_failures: list[dict],
    regressions: list[dict],
    improvements: list[dict],
    baseline_alerts: list[dict],
    coverage: list[dict] | None = None,
    coverage_prev: dict | None = None,
    bench_skips: int = 0,
    bench_unavailable: int = 0,
    previous_run_shifts: list[dict] | None = None,
    sol_anomalies: list[dict] | None = None,
    have_gpu_profile: bool = False,
    history_window: str = "not read",
    test_results: list[dict] | None = None,
    scale: dict[str, int] | None = None,
    implemented: set[str] | None = None,
    new_ops: list[dict] | None = None,
    models: dict[str, dict] | None = None,
    throughput: dict[str, dict] | None = None,
) -> str:
    """Generate markdown report."""
    lines = []
    commit = git_commit()
    gpu = _get_gpu_name()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    sol_fails = [a for a in (sol_anomalies or []) if a["level"] == "FAIL"]
    sig = _coverage_signals(coverage) if coverage else None

    # ── Header ────────────────────────────────────────────────────────────
    # Every testcase, not only those attributed to an op: the rest fail the job just the same.
    outcomes = [r["outcome"] for r in (test_results or [])]
    n_bench_ops = len(bench_ops) if bench_ops else 0
    n_failures = sum(1 for d in (test_ops or {}).values() if d["failed"] > 0)
    if outcomes:
        total_tests = len(outcomes)
        total_passed = sum(1 for o in outcomes if o == "passed")
        n_failures = sum(1 for o in outcomes if o == "failed")
    else:
        total_tests = sum(
            d["passed"] + d["failed"] + d["skipped"] for d in (test_ops or {}).values()
        )
        total_passed = sum(d["passed"] for d in (test_ops or {}).values())

    # An empty result is a model run that wrote no testcase: it crashed or collected nothing.
    model_failures = sum(d["failed"] for d in (models or {}).values()) or int(models == {})
    health = (
        _PASS
        if (
            n_failures == 0
            and model_failures == 0
            and not regressions
            and not bench_failures
            and not sol_fails
        )
        else _FAIL
    )
    lines.append(f"# {health} TileOPs Nightly Report")
    lines.append("")
    lines.append(f"> **{now}** &ensp;|&ensp; `{commit}` &ensp;|&ensp; {gpu}")
    lines.append("")

    # ── Summary ───────────────────────────────────────────────────────────
    corr_icon = _PASS if n_failures == 0 else f"{_FAIL} {n_failures} failed"
    bench_fail_icon = f"{_FAIL} {len(bench_failures)}" if bench_failures else f"{_PASS} None"
    if bench_skips:
        bench_fail_icon += f" &ensp;|&ensp; {_WARN} {bench_skips} skipped"
    if bench_unavailable:
        bench_fail_icon += f" &ensp;|&ensp; {bench_unavailable} unavailable"
    reg_icon = f"{_PASS} None" if not regressions else f"{_WARN} {len(regressions)}"
    alert_icon = f"{_WARN} {len(baseline_alerts)}" if baseline_alerts else f"{_PASS} None"

    lines.append("| | |")
    lines.append("|---|---|")
    # Ahead of the run's own figures: these two say how large the library is,
    # and the rows under them say how it did tonight.
    if scale:
        lines.append(f"| **Operators** | {scale['operators']} |")
        if "kernels" in scale:
            lines.append(f"| **Kernels** | {scale['kernels']} |")
        lines.append(f"| **Specs** | {scale['specs']} |")
        lines.append(f"| **Workloads** | {scale['workloads']} |")
    # Ops first: the question the row answers is how much of the library was
    # established tonight, and the test count is the evidence, not the answer.
    verified = _ops_verified(test_ops, bench_ops, implemented)
    scope = f"{verified[0]}/{verified[1]} ops verified, " if verified else ""
    lines.append(
        f"| **Correctness** | {corr_icon} &ensp; ({scope}{total_passed}/{total_tests} tests) |"
    )
    if models is not None:
        model_tests = sum(d["passed"] + d["failed"] + d["skipped"] for d in models.values())
        model_passed = sum(d["passed"] for d in models.values())
        model_icon = (
            f"{_FAIL} no results"
            if not models
            else _PASS
            if model_failures == 0
            else f"{_FAIL} {model_failures} failed"
        )
        lines.append(
            f"| **Models** | {model_icon} &ensp; ({len(models)} models, "
            f"{model_passed}/{model_tests} tests) |"
        )
    lines.append(f"| **Benchmarked Ops** | {n_bench_ops} |")
    lines.append(f"| **Benchmark Failures** | {bench_fail_icon} |")
    lines.append(f"| **Regressions** (vs 14-day median) | {reg_icon} |")
    lines.append(f"| **Baseline Alerts** (< {BASELINE_RATIO_ALERT:.0%}) | {alert_icon} |")
    # The alert count is the rows behind; the split below it adds the rows ahead of
    # or level with their baseline. The total is stated because it is not the workload
    # count above it: a workload is benchmarked once per dtype it declares, so these
    # rows run about 1.6x the manifest entries they come from.
    ahead_or_level, behind = baseline_standing(bench_ops or {})
    if ahead_or_level or behind:
        lines.append(
            f"| **vs Baseline** | {_UP} {ahead_or_level} &ensp;·&ensp; {_DOWN} {behind}"
            f" &ensp;/&ensp; {ahead_or_level + behind} rows |"
        )
    unverified = _unverified_rows(bench_ops or {})
    if unverified:
        lines.append(f"| **Rows no reference checked** | {_WARN} {len(unverified)} |")
    lines.append(f"| **History window** | {history_window} |")
    if have_gpu_profile:
        sol_icon = (
            f"{_FAIL} {len(sol_fails)} impossible"
            if sol_fails
            else f"{_WARN} {len(sol_anomalies)}"
            if sol_anomalies
            else f"{_PASS} None"
        )
        lines.append(f"| **Roofline anomalies** | {sol_icon} |")
    if improvements:
        lines.append(f"| **Improvements** (vs 14-day best) | {_PARTY} {len(improvements)} |")
    if new_ops:
        n_ops = len({r["op"] for r in new_ops})
        lines.append(
            f"| **New ops** (no 14-day history) | {_NEW} {n_ops} ops · {len(new_ops)} rows |"
        )
    if previous_run_shifts:
        lines.append(f"| **Moved since previous run** | {_BLUE} {len(previous_run_shifts)} |")
    if coverage:
        # One row per concern: a single untested-line total would double-count
        # ops/ against its own branch figure and bury perf/, where a wrong
        # number fails silently.
        prev = coverage_prev or {}
        sep = " &ensp;·&ensp; "
        if sig["never_built"]:
            worst = sig["never_built"][0]
            lines.append(
                f"| **Never-built kernels** | {_WARN} "
                f"{len(sig['never_built'])} files"
                f"{_delta(len(sig['never_built']), prev.get('never_built'))}"
                f"{sep}`{worst['path']}` at "
                f"{_pct(worst['covered'], worst['stmts'])} |"
            )
        else:
            lines.append(f"| **Never-built kernels** | {_PASS} None |")
        rl_worst = sig["roofline_worst"]
        rl_hint = (
            f"{sep}`{rl_worst['path']}` at {_pct(rl_worst['covered'], rl_worst['stmts'])}"
            if rl_worst
            else ""
        )
        lines.append(
            f"| **Untested roofline math** | {sig['roofline_untested']} lines"
            f" in `perf/`"
            f"{_delta(sig['roofline_untested'], prev.get('roofline_untested'))}"
            f"{rl_hint} |"
        )
        op_branch_pct = (
            100 * sig["op_branches_hit"] / sig["op_branches"] if sig["op_branches"] else 0.0
        )
        prev_branch_pct = (
            100 * prev.get("op_branches_hit", 0) / prev["op_branches"]
            if prev.get("op_branches")
            else None
        )
        lines.append(
            f"| **Untested op logic** | {sig['op_untested']} lines in `ops/`"
            f"{_delta(sig['op_untested'], prev.get('op_untested'))}"
            f"{sep}{op_branch_pct:.1f}% of branches taken"
            f"{_delta(op_branch_pct, prev_branch_pct, 'pp')} |"
        )
        if prev.get("date"):
            lines.append(
                "| | <sub>coverage compared against the "
                f"{prev['date']} run; no figure means it held</sub> |"
            )
    lines.append("")

    # ── Models ────────────────────────────────────────────────────────────
    if models:
        lines.append("## Models")
        lines.append("")
        lines.append("| Model | Passed | Failed | Skipped | Failing Tests |")
        lines.append("|:------|:------:|:------:|:-------:|:--------------|")
        for model, d in sorted(models.items()):
            icon = _PASS if d["failed"] == 0 else _FAIL
            lines.append(
                f"| {icon} **{model}** | {d['passed']} | {d['failed']} | {d['skipped']} "
                f"| {_failing_tests_cell(d['failing_tests'])} |"
            )
        lines.append("")

    if throughput is not None:
        lines += _throughput_section(throughput, models)

    # ── Test Failures (only if any) ───────────────────────────────────────
    failed_ops = {op: d for op, d in (test_ops or {}).items() if d["failed"] > 0}
    if failed_ops:
        lines.append(f"## {_FAIL} Test Failures")
        lines.append("")
        lines.append("| Op | Module | Failed / Total | Failing Tests |")
        lines.append("|:---|:-------|:--------------:|:--------------|")
        for op, d in sorted(failed_ops.items()):
            total = d["passed"] + d["failed"] + d["skipped"]
            lines.append(
                f"| **{op}** | `{d['module'] or 'N/A'}` | {d['failed']}/{total} "
                f"| {_failing_tests_cell(d['failing_tests'])} |"
            )
        lines.append("")

    # Failures no reference comparison attributed to an op. They are counted in
    # Correctness above, so leaving them out here reports a number with nothing
    # behind it: the reader sees N failed and a table that does not hold N rows.
    unattributed = [r for r in (test_results or []) if r["outcome"] == "failed" and not r.get("op")]
    if unattributed:
        lines.append(f"## {_FAIL} Test Failures (no op attributed)")
        lines.append("")
        lines.append("| Test | Message |")
        lines.append("|:-----|:--------|")
        for r in sorted(unattributed, key=lambda r: r["nodeid"])[:_UNATTRIBUTED_SHOWN]:
            message = _table_cell(r.get("failure_message") or "")
            lines.append(f"| `{r['nodeid']}` | {message} |")
        if len(unattributed) > _UNATTRIBUTED_SHOWN:
            lines.append(f"| ... | (+{len(unattributed) - _UNATTRIBUTED_SHOWN} more) |")
        lines.append("")

    # ── Benchmark Failures (only if any) ─────────────────────────────────
    if bench_failures:
        lines.append(f"## {_FAIL} Benchmark Failures")
        lines.append("")
        lines.append("| Test | Error |")
        lines.append("|:-----|:------|")
        for f in bench_failures:
            lines.append(f"| {f['name']} | {_table_cell(f.get('failure_message') or '')} |")
        lines.append("")

    # ── Movement tables ───────────────────────────────────────────────────
    if regressions:
        lines += _shift_table(
            f"## {_WARN} Performance Regressions (vs 14-day median)",
            "Median",
            regressions,
            lambda x: -x["delta_pct"],
            "+{:.1f}%",
        )
    if improvements:
        lines += _shift_table(
            f"## {_PARTY} Performance Improvements (vs 14-day best)",
            "Prev Best",
            improvements,
            lambda x: x["delta_pct"],
            "{:.1f}%",
        )
    if new_ops:
        lines.append(f"## {_NEW} New Ops (no 14-day history)")
        lines.append("")
        lines.append("| Op | Config | Current (ms) | TFLOPS |")
        lines.append("|:---|:-------|-----------:|-------:|")
        for r in new_ops:
            tflops_str = f"{r['tflops']:.2f}" if r.get("tflops") else "-"
            lines.append(f"| **{r['op']}** | {r['config']} | {r['curr_ms']:.4f} | {tflops_str} |")
        lines.append("")
    if previous_run_shifts:
        lines += _shift_table(
            f"## {_BLUE} Moved Since Previous Run",
            "Previous",
            previous_run_shifts,
            lambda x: x["delta_pct"],
            "{:+.1f}%",
            note=(
                "> Moves against the most recent reading. A row restored to its"
                " old level appears only here: returning is not a new 14-day record."
            ),
        )

    # ── Roofline anomalies ────────────────────────────────────────────────
    if sol_anomalies:
        lines.append(f"## {_WARN} Roofline Model Anomalies")
        lines.append("")
        lines.append(
            "> A FAIL row implies a rate above the hardware's theoretical"
            " ceiling: its (flops, bytes) formula or declared roof is wrong,"
            " and its SOL reading cannot be trusted. A WARN row exceeds the"
            " calibrated ceiling; recheck the formula or the calibration."
        )
        lines.append("")
        lines.append("| Level | Op | Config | Signal |")
        lines.append("|:------|:---|:-------|:-------|")
        for a in sorted(sol_anomalies, key=lambda x: (x["level"] != "FAIL", x["op"])):
            lines.append(f"| {a['level']} | **{a['op']}** | {a['config']} | {a['signal']} |")
        lines.append("")

    # ── Baseline Alerts ───────────────────────────────────────────────────
    if baseline_alerts:
        lines.append(f"## {_RED} Baseline Performance Alerts")
        lines.append("")
        lines.append(
            "> TileOPs is slower than baseline"
            f" (ratio < {BASELINE_RATIO_ALERT:.0%})."
            " Ratio = baseline device-busy / tileops device-busy."
        )
        lines.append("")
        ranked = sorted(baseline_alerts, key=lambda x: x.get("ratio", 1))
        worst, rest = ranked[:BASELINE_ALERT_WORST_N], ranked[BASELINE_ALERT_WORST_N:]
        lines.extend(_alert_rows(worst))
        if rest:
            lines.append("<details>")
            lines.append(f"<summary><strong>{len(rest)} more alerts</strong></summary>")
            lines.append("")
            lines.extend(_alert_rows(rest))
            lines.append("</details>")
            lines.append("")

    # ── Coverage ──────────────────────────────────────────────────────────
    if sig:
        lines.extend(_coverage_section(sig))

    return "\n".join(lines)


def _pct(hit: int, total: int) -> str:
    return f"{100 * hit / total:.1f}%" if total else "-"


def _coverage_section(signals: dict, worst_n: int = _COVERAGE_WORST_N) -> list[str]:
    """Three explicit signals, each with what it means and what to do about it."""
    s = signals
    lines = ["## Coverage", ""]
    lines.append("| Signal | Value | What it means | What a bad number costs |")
    lines.append("| --- | --- | --- | --- |")
    lines.append(
        f"| Never-built kernels | {len(s['never_built'])} files "
        "| no test constructs these kernels "
        "| the kernel stops compiling and nothing says so until someone runs it |"
    )
    lines.append(
        f"| Untested roofline math | {s['roofline_untested']} lines in `perf/` "
        "| cost-model statements that never executed "
        "| benchmarks report wrong TFLOPS while every correctness test passes |"
    )
    lines.append(
        f"| Untested op logic | {s['op_untested']} lines in `ops/`, "
        f"{_pct(s['op_branches_hit'], s['op_branches'])} of branches "
        "| validation and dispatch paths not taken "
        "| a reversed shape or dtype check returns a wrong result instead of raising |"
    )
    lines.append("")
    lines.append(
        f"Everything outside `kernels/` accounts for {s['untested_lines']} untested "
        "lines; the two rows above carry the ones with an owner. Track the "
        "direction, not the absolute value. Smoke-only cases run in "
        "`gpu-smoke.yml`, so code reached solely by them counts as untested here."
    )
    lines.append("")

    if s["never_built"]:
        lines.append("### Never-built kernels")
        lines.append("")
        lines.append("| File | Executed |")
        lines.append("| --- | --- |")
        for f in s["never_built"]:
            lines.append(f"| `{f['path']}` | {_pct(f['covered'], f['stmts'])} |")
        lines.append("")

    if s["untested"]:
        lines.append("<details>")
        lines.append(f"<summary>Untested pure Python, worst {worst_n} files</summary>")
        lines.append("")
        lines.append("| File | Uncovered | Executed |")
        lines.append("| --- | --- | --- |")
        for f in s["untested"][:worst_n]:
            lines.append(
                f"| `{f['path']}` | {f['stmts'] - f['covered']} "
                f"| {_pct(f['covered'], f['stmts'])} |"
            )
        lines.append("")
        lines.append("</details>")
        lines.append("")

    lines.append(
        "Per-line detail is in the `htmlcov/` directory of this run's `tileops_op_test` artifact."
    )
    lines.append("")
    return lines
