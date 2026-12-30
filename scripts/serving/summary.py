"""The verdicts and statistics of a serving result, all computed from its raw records."""

from __future__ import annotations

import hashlib
import json
import statistics
from datetime import date, timedelta

from scripts.nightly.history import HISTORY_RETENTION_DAYS
from scripts.serving.engine import IMPLS, TokenScores

# How far below the native model's first choice a token's log-probability may be: rounding
# decides between near-tied tokens. The bound separates those ties from the gaps that injected
# attention, page table and position faults leave.
MAX_GAP = 0.25

_TIMES = ("ttft_ms", "tpot_ms", "e2e_ms")
# What a cold start costs, and how much of the baseline it may exceed. A night measures each once,
# so the times get more room than a median of repeats; a kernel more is always listed.
_COLD_START = {
    "ready_s": 0.2,
    "startup_compile_s": 0.2,
    "startup_compiled_kernels": 0.0,
    "first_ttft_ms": 0.2,
    "first_compiled_kernels": 0.0,
}


def judge(request: dict, prompt_tokens: int, output_tokens: int) -> dict:
    """The derived times of a timed *request*, and whether they may enter the statistics."""
    (start, prefilled), (end, tokens) = request["arrivals"][0], request["arrivals"][-1]
    # Tokens that all came in one event have no decode time.
    tpot = (end - start) / (tokens - prefilled) if tokens > prefilled else None
    evidence = ("prompt_tokens", "cached_tokens", "compiled_kernels", "gpu_shared")
    if tpot is None or any(request[k] is None for k in evidence):
        reason = "telemetry_unknown"
    elif (request["prompt_tokens"], request["completion_tokens"]) != (prompt_tokens, output_tokens):
        reason = "wrong_length"
    elif request["cached_tokens"]:
        reason = "cache_hit"
    elif request["gpu_shared"]:
        reason = "gpu_shared"
    elif request["compiled_kernels"] and request["phase"] == "repeat":
        reason = "compiled"
    else:
        reason = None
    return {"tpot_ms": tpot, "valid": reason is None, "invalid_reason": reason}


def score_facts(output: list[int], scores: TokenScores) -> dict:
    """What the native model's *scores* say of an *output*."""
    gaps = [
        max(0.0, top - own) for top, own in zip(scores.top1_logprobs, scores.logprobs, strict=True)
    ]
    bad = next((i for i, gap in enumerate(gaps) if gap > MAX_GAP), None)
    return {
        "not_top1": sum(a != b for a, b in zip(output, scores.top1_ids, strict=True)),
        "max_gap": max(gaps),
        "first_bad_token": bad,
        "status": "pass" if bad is None else "fail",
    }


def _itl_ms(arrivals: list) -> list[float] | None:
    """The gaps between tokens as the client received them, or ``None`` if tokens came grouped."""
    if [n for _, n in arrivals] != list(range(1, len(arrivals) + 1)):
        return None
    times = [t for t, _ in arrivals]
    return [b - a for a, b in zip(times, times[1:], strict=False)]


def _performance(result: dict, scenario: dict, impl: str, correct: bool) -> dict:
    """One scenario's statistics on one server, over its valid repeats."""
    requests = [
        r for r in result["requests"] if r["impl"] == impl and r["scenario"] == scenario["id"]
    ]
    # The fewest whose median one outlier cannot set.
    min_repeats = 3
    first = next((r for r in requests if r["phase"] == "first"), None)
    valid = [r for r in requests if r["phase"] == "repeat" and r["valid"]]
    entry = {
        "impl": impl,
        "scenario": scenario["id"],
        "n_valid": len(valid),
        "eligible": correct and len(valid) >= min_repeats,
        "first_ttft_ms": first and first["ttft_ms"],
        "first_compiled_kernels": first and first["compiled_kernels"],
        "invalid_reasons": sorted({r["invalid_reason"] for r in requests if not r["valid"]}),
    }
    if not valid:
        return entry
    for name in _TIMES:
        times = [r[name] for r in valid]
        entry[name] = {"median": statistics.median(times), "min": min(times), "max": max(times)}
    gaps = [_itl_ms(r["arrivals"]) for r in valid]
    pooled = None if None in gaps else sorted(g for gap in gaps for g in gap)
    entry["itl_p99_ms"] = pooled[int(0.99 * (len(pooled) - 1))] if pooled else None
    entry["prefill_tok_s"] = 1000 * scenario["prompt_tokens"] / entry["ttft_ms"]["median"]
    entry["decode_tok_s"] = 1000 / entry["tpot_ms"]["median"]
    return entry


def _case_status(case: dict, score: dict | None) -> str:
    if "output_ids" not in case or score is None:
        return "not_run"
    short = case["ignore_eos"] and case["completion_tokens"] != case["max_new_tokens"]
    failed = short or case["expect_found"] is False or score["status"] == "fail"
    return "fail" if failed else "pass"


def _comparable(result: dict) -> str:
    """What two nights must share for their times to be compared, but for the scenario."""
    commands = {s["impl"]: s["command"] for s in result["servers"]}
    return json.dumps([result["target"], commands], sort_keys=True)


def _outputs(result: dict) -> dict[str, str]:
    """A hash of each TileOPs answer, by workload and version."""
    answers = [(c["id"], c["version"], c) for c in result["cases"] if "output_ids" in c]
    versions = {s["id"]: s["version"] for s in result["scenarios"]}
    answers += [
        (r["scenario"], versions[r["scenario"]], r)
        for r in result["requests"]
        if r["impl"] == "tileops" and r["phase"] == "first"
    ]
    return {
        f"{id_}@{version}": hashlib.sha256(json.dumps(a["output_ids"]).encode()).hexdigest()[:16]
        for id_, version, a in answers
    }


def _changed_outputs(result: dict, history: list[dict]) -> dict | None:
    """The workloads whose answer differs from the last of *history* with this target and command;
    ``None`` without such a night."""
    run_id, comparable = result["run"]["run_id"], _comparable(result)
    nights = [h for h in history if h["comparable"] == comparable and h["run_id"] != run_id]
    if not nights:
        return None
    last, now = nights[-1], _outputs(result)
    changed = [k.split("@")[0] for k, v in now.items() if last["outputs"].get(k, v) != v]
    return {"since": last["date"], "ids": changed}


def _unstable_scenarios(result: dict) -> list[str]:
    """The scenarios whose repeats TileOPs did not all answer with the same tokens."""
    seen: dict[str, set] = {}
    for r in result["requests"]:
        if r["impl"] == "tileops":
            seen.setdefault(r["scenario"], set()).add(tuple(r["output_ids"]))
    return [id_ for id_, outputs in seen.items() if len(outputs) > 1]


def history_entry(result: dict) -> dict:
    """What later nights compare with: the *result*'s statistics without its raw records."""
    environment = result["environment"]
    # TileOPs' cold start: the server's, then every scenario's first request. Times are left out
    # where another process used the card.
    cold_starts = [(None, s, s.get("gpu_idle")) for s in result["servers"][:1]] + [
        (
            r["scenario"],
            {"first_ttft_ms": r["ttft_ms"], "first_compiled_kernels": r["compiled_kernels"]},
            r["valid"],
        )
        for r in result["requests"]
        if r["phase"] == "first" and r["impl"] == "tileops"
    ]
    passed = result["summary"].get("status") == "pass"
    return {
        "date": result["run"]["started_at"][:10],
        "run_id": result["run"]["run_id"],
        "comparable": _comparable(result),
        "stack": {k: environment.get(k) for k in ("image", "torch", "tilelang", "driver")},
        "versions": {s["id"]: s["version"] for s in result["scenarios"]},
        "perf": [p for p in result["summary"].get("perf", []) if p["eligible"]],
        "cold_start": [
            {"scenario": scenario, "metric": metric, "value": record[metric]}
            for scenario, record, undisturbed in cold_starts
            for metric in _COLD_START
            if passed
            and record.get(metric) is not None
            and (undisturbed or metric.endswith("_kernels"))
        ],
        "outputs": _outputs(result),
    }


def _series(night: dict) -> dict[tuple, tuple[float, float]]:
    """A night's compared values and the share each may grow by, by implementation, scenario and
    version, and metric."""
    # Most repeats of one run stay this close to each other, and their median moves less.
    regression = 0.05
    versions = night["versions"]
    warm = {
        (p["impl"], p["scenario"], versions[p["scenario"]], m): (p[m]["median"], regression)
        for p in night["perf"]
        for m in _TIMES
    }
    cold = {
        ("tileops", c["scenario"], versions.get(c["scenario"]), c["metric"]): (
            c["value"],
            _COLD_START[c["metric"]],
        )
        for c in night["cold_start"]
    }
    return warm | cold


def _regressions(result: dict, history: list[dict]) -> tuple[list[dict], int]:
    """The values that grew past their share over the median of the comparable nights of the
    retention window, and how many values had enough such nights to compare."""
    # A median of fewer follows single noisy nights.
    min_nights = 5
    current = history_entry(result)
    cutoff = (date.today() - timedelta(days=HISTORY_RETENTION_DAYS)).isoformat()
    comparable = {
        h["date"]: h
        for h in history
        if h["date"] >= cutoff
        and h["run_id"] != current["run_id"]
        and h["comparable"] == current["comparable"]
        # A failed run must not hide an earlier good one of its date.
        and (h["perf"] or h["cold_start"])
    }
    nights = [(h, _series(h)) for _, h in sorted(comparable.items())]
    found, compared = [], 0
    for key, (value, share) in _series(current).items():
        past = [(night, series[key][0]) for night, series in nights if key in series]
        if len(past) < min_nights:
            continue
        compared += 1
        baseline = statistics.median(v for _, v in past)
        if value <= baseline * (1 + share):
            continue
        impl, scenario, _, metric = key
        last = past[-1][0]["stack"]
        found.append(
            {
                "impl": impl,
                "scenario": scenario,
                "metric": metric,
                "current": value,
                "baseline_median": baseline,
                "baseline_run_ids": [night["run_id"] for night, _ in past],
                "delta_pct": 100 * (value / baseline - 1) if baseline else None,
                "stack_changes": {
                    k: [last[k], v] for k, v in current["stack"].items() if v != last[k]
                },
            }
        )
    return found, compared


def summarize(result: dict, history: list[dict]) -> dict:
    """The conclusions of *result*. *history* holds past nights' :func:`history_entry`."""
    case_scores = {s["case"]: s for s in result["scores"] if "case" in s}
    scenario_scores: dict[str, set] = {s["id"]: set() for s in result["scenarios"]}
    for s in result["scores"]:
        if "scenario" in s:
            scenario_scores[s["scenario"]].add(s["status"])
    cases = {c["id"]: _case_status(c, case_scores.get(c["id"])) for c in result["cases"]}
    scenarios = {
        id_: "fail" if "fail" in found else "pass" if found else "not_run"
        for id_, found in scenario_scores.items()
    }
    # The served configuration decodes from the CUDA graph.
    graph = next(
        (s.get("decode_used_graph") for s in result["servers"] if s["impl"] == "tileops"), None
    )
    verdicts = [*cases.values(), *scenarios.values()]
    if result["run"]["error"] or not verdicts or "not_run" in verdicts or graph is None:
        status = "error"
    else:
        status = "fail" if "fail" in verdicts or not graph else "pass"
    perf = [
        _performance(result, s, impl, status == "pass")
        for s in result["scenarios"]
        for impl in IMPLS
    ]
    by_impl = {(p["scenario"], p["impl"]): p for p in perf if p["eligible"]}
    speedup = [
        {"scenario": s}
        | {
            m.removesuffix("_ms"): by_impl[s, "native"][m]["median"]
            / by_impl[s, "tileops"][m]["median"]
            for m in _TIMES
        }
        for s in scenarios
        if (s, "native") in by_impl and (s, "tileops") in by_impl
    ]
    judged = result | {"summary": {"status": status, "perf": perf}}
    regressions, compared = _regressions(judged, history)
    return {
        "status": status,
        "max_gap_threshold": MAX_GAP,
        "decode_used_graph": graph,
        "cases": cases,
        "scenarios": scenarios,
        "cases_passed": sum(v == "pass" for v in verdicts),
        "cases_total": len(verdicts),
        "perf": perf,
        "speedup": speedup,
        "regressions": regressions,
        "values_compared": compared,
        "unstable_scenarios": _unstable_scenarios(result),
        "changed_outputs": _changed_outputs(result, history),
    }
