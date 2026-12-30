"""The markdown of a serving result: what a reader of the night's log judges it by."""

from __future__ import annotations

import html

from scripts.nightly.render import _FAIL, _PASS, _WARN, _table_cell


def _ms(value: float | None) -> str:
    return "—" if value is None else f"{value:,.2f}" if value < 100 else f"{value:,.0f}"


def _times(p: dict, metric: str) -> str:
    if metric not in p:
        return "—"
    t = p[metric]
    return f"{_ms(t['median'])} ({_ms(t['min'])}–{_ms(t['max'])})"


def _score_cell(score: dict | None) -> str:
    if score is None:
        return "not scored"
    cell = f"{score['not_top1']} not top-1, max gap {score['max_gap']:.3f}"
    if score["first_bad_token"] is not None:
        cell += f", first bad token {score['first_bad_token']}"
    return cell


def headline(result: dict) -> str:
    """One line: whether the answers were right and how the times stand."""
    summary, run = result["summary"], result["run"]
    if not summary or summary["status"] == "error":
        where = " ".join(str(run[k]) for k in ("impl", "stage", "item") if run[k])
        error = run["error"] or "a check has no result"
        if summary and not run["error"] and summary["decode_used_graph"] is None:
            error = "the server logged no decode, so its use of the CUDA graph is unknown"
        return f"{_FAIL} did not finish: {where}: {error}"
    icon = _PASS if summary["status"] == "pass" else _FAIL
    text = f"{icon} {summary['cases_passed']}/{summary['cases_total']} answers correct"
    if not summary["decode_used_graph"]:
        return f"{text}, but decode did not run from the CUDA graph"
    regressions = summary["regressions"]
    if regressions:
        return f"{text}, {_WARN} {len(regressions)} worse than the last nights"
    if not any(p["eligible"] for p in summary["perf"]):
        return f"{text}, {_WARN} no valid times to compare"
    if not summary["values_compared"]:
        return f"{text}, too few past nights to compare the times with"
    return f"{text}, no regression found"


def overview(result: dict) -> list[str]:
    """The tables: performance per scenario, then cold start and regressions."""
    target, summary = result["target"], result["summary"]
    lines = [
        f"### {target['model']} in {target['engine']} {target['engine_version']}",
        "",
        headline(result),
        "",
    ]
    if not summary:
        return lines
    speedup = {s["scenario"]: s for s in summary["speedup"]}
    lines += [
        f"One request at a time on {target['gpu_count']} × {target['gpu']}, {target['dtype']}. "
        "Median (min–max) of the valid repeats, at the client. "
        "Native is the engine's own model; speedup is native ÷ TileOPs.",
        "",
        "| Scenario | In / out | Model | TTFT ms | TPOT ms | End to end ms | ITL p99 ms "
        "| Decode tok/s | Speedup | First request ms (compiled) |",
        "|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    sizes = {s["id"]: f"{s['prompt_tokens']} / {s['output_tokens']}" for s in result["scenarios"]}
    for p in summary["perf"]:
        gain = speedup.get(p["scenario"]) if p["impl"] == "tileops" else None
        if p["n_valid"]:
            rate = f"{p['decode_tok_s']:.1f}"
        else:
            rate = _table_cell(", ".join(p["invalid_reasons"]) or "not run")
        cells = [
            p["scenario"],
            sizes[p["scenario"]],
            "TileOPs" if p["impl"] == "tileops" else "native",
            *(_times(p, m) for m in ("ttft_ms", "tpot_ms", "e2e_ms")),
            _ms(p.get("itl_p99_ms")),
            rate,
            f"**{gain['e2e']:.2f}×**" if gain else "—",
            f"{_ms(p['first_ttft_ms'])} ({p['first_compiled_kernels']})"
            if p["first_ttft_ms"] is not None
            else "—",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Server, from empty caches | Ready s | Weights s | Kernels compiled | Compile s "
        "| Weights GiB | KV cache GiB | Card peak GiB | Card otherwise idle |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|:--|",
    ]
    for s in result["servers"]:
        keys = ("ready_s", "weights_load_s", "startup_compiled_kernels", "startup_compile_s")
        keys += ("weights_gib", "kv_cache_gib", "peak_gpu_gib", "gpu_idle")
        facts = [("—" if s.get(k) is None else str(s[k])) for k in keys]
        lines.append("| " + " | ".join([s["impl"], *facts]) + " |")
    lines.append("")
    if summary["unstable_scenarios"]:
        names = ", ".join(summary["unstable_scenarios"])
        lines += [f"{_WARN} TileOPs' repeats of one prompt gave different tokens: {names}", ""]
    changed = summary["changed_outputs"]
    if changed and changed["ids"]:
        names = ", ".join(changed["ids"])
        lines += [f"{_WARN} Answers that differ from {changed['since']}: {names}", ""]
    if summary["regressions"]:
        lines += ["| Worse than the last nights | Metric | Tonight | Median | Delta |"]
        lines += ["|:--|:--|--:|--:|--:|"]
        for r in summary["regressions"]:
            changed = ", ".join(f"{k} {a} → {b}" for k, (a, b) in r["stack_changes"].items())
            delta = "new" if r["delta_pct"] is None else f"{r['delta_pct']:+.1f}%"
            name = f"{r['scenario'] or 'server start'} ({r['impl']})" + (
                f", {changed}" if changed else ""
            )
            lines.append(
                f"| {_table_cell(name)} | {r['metric']} | {_ms(r['current'])} "
                f"| {_ms(r['baseline_median'])} | {delta} |"
            )
        lines.append("")
    return lines


def excerpt(text: str, limit: int) -> str:
    """*text*, or its two ends where it is longer than *limit* characters."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters ...]\n{text[-half:]}"


def _exchange(icon: str, id_: str, note: str, prompt: str, answer: str, opened: bool) -> list[str]:
    """One workload's input and output, folded."""
    # The step summary holds 1 MiB; result.json has the texts whole.
    shown = 2000
    return [
        f"<details{' open' if opened else ''}><summary>{icon} <b>{id_}</b> — "
        f"{html.escape(note)}</summary>",
        "",
        "Input:",
        f"<pre>{html.escape(excerpt(prompt, shown))}</pre>",
        "Output:",
        f"<pre>{html.escape(excerpt(answer, shown))}</pre>",
        "</details>",
        "",
    ]


def full_report(result: dict, log_tail: str = "") -> str:
    """The overview, then every answer with its input, then *log_tail* of a run that failed."""
    lines = overview(result) + exchanges(result)
    if log_tail:
        lines += ["#### End of the server log", "", f"<pre>{html.escape(log_tail)}</pre>", ""]
    return "\n".join(lines) + "\n"


def exchanges(result: dict) -> list[str]:
    """Every workload's input and TileOPs' output, with the verdict on it."""
    summary = result["summary"]
    # A scenario with several outputs shows the one furthest from the native model's choices.
    scores = {
        s.get("case") or s.get("scenario"): s
        for s in sorted(result["scores"], key=lambda s: s["max_gap"])
    }
    icons = {"pass": _PASS, "fail": _FAIL, "not_run": _WARN}
    lines = [
        "#### Inputs and outputs",
        "",
        "The native model scores each output token given the ones before it. A token is wrong when "
        f"its log-probability is over {summary.get('max_gap_threshold')} below the first choice.",
        "",
    ]
    for c in result["cases"]:
        status = summary.get("cases", {}).get(c["id"], "not_run")
        note = f"{len(c['input_ids'])} in / {c.get('completion_tokens', 0)} out; "
        if c["expect"] is not None:
            found = {True: "found", False: "missing", None: "not checked"}[c.get("expect_found")]
            note += f"expects {c['expect']!r}: {found}; "
        note += _score_cell(scores.get(c["id"]))
        answer = c.get("output_text", "")
        # A reader can judge the short questions at a glance.
        opened = c["kind"] == "readable" or status == "fail"
        lines += _exchange(icons[status], c["id"], note, c["input_text"], answer, opened)
    for s in result["scenarios"]:
        status = summary.get("scenarios", {}).get(s["id"], "not_run")
        index = scores.get(s["id"], {}).get("index") or 0
        shown = next(
            (
                r
                for r in result["requests"]
                if (r["scenario"], r["impl"], r["index"]) == (s["id"], "tileops", index)
            ),
            None,
        )
        note = f"{s['prompt_tokens']} in / {s['output_tokens']} out; "
        note += _score_cell(scores.get(s["id"]))
        answer = shown["output_text"] if shown else ""
        opened = status == "fail"
        lines += _exchange(icons[status], s["id"], note, s["input_text"], answer, opened)
    return lines
