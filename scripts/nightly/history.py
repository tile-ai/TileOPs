"""Perf history and the verdicts against it: regressions, improvements, new ops and
shifts from the previous run."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from scripts.nightly.parse import _dtypes_of, case_id

REGRESSION_THRESHOLD = 0.10  # 10% latency change => regression or improvement
NOISE_MULTIPLE = 2.5  # a delta within 2.5x the row's p90-p10 spread is noise
REGRESSION_ABS_MIN = 0.01  # noise floor for rows recorded without percentiles

# A row below this ratio is behind its fastest baseline and raises an alert; from it up to
# 1.0 the two are level, as the tracker issues count them.
BASELINE_RATIO_ALERT = 0.99

HISTORY_RETENTION_DAYS = 14


def load_history(path: str | None) -> list[dict]:
    """Load perf history JSON, returning list of runs."""
    if not path:
        return []
    data = json.loads(Path(path).read_text())
    return data.get("runs", [])


def history_window(runs: list[dict]) -> list[dict]:
    """The runs the verdicts compare against, ordered by date: the last run of each date
    within the period, so a day run twice does not weigh twice."""
    cutoff = (datetime.now() - timedelta(days=HISTORY_RETENTION_DAYS)).strftime("%Y-%m-%d")
    kept = {d: r for r in runs if (d := r.get("date") or "") >= cutoff}
    return sorted(kept.values(), key=lambda r: r["date"])


class _WorkCounts(NamedTuple):
    """The FLOP and byte counts of the work a reading timed."""

    flops: float | None
    nbytes: float | None


def _work_counts(reading: dict) -> _WorkCounts:
    return _WorkCounts(reading.get("flops"), reading.get("bytes"))


def _same_workload(current: _WorkCounts, historical: _WorkCounts) -> bool:
    """Whether two readings timed the same workload, taking an unknown count as a match."""
    return all(c is None or h is None or c == h for c, h in zip(current, historical, strict=True))


class _Reading(NamedTuple):
    ms: float
    spread: float | None  # p90 - p10 of the run that produced ``ms``


def _spread(props: dict) -> float | None:
    lo, hi = props.get("device_busy_p10_ms"), props.get("device_busy_p90_ms")
    return hi - lo if lo is not None and hi is not None else None


def _alias_name(
    runs: list[dict], op: str, config_name: str, work: _WorkCounts, current: frozenset[str]
) -> str | None:
    """The unique prior name of this row in history, or None.

    A prior name has the row's exact FLOP and byte counts and dtypes, and shares no run with
    the current name, in history or in *current*, the case ids of this run: a renamed row and
    its new name never co-occur, while another variant of the workload does.
    """
    if work.flops is None or work.nbytes is None:
        return None
    dtypes = _dtypes_of(config_name)
    candidates: set[str] = set()
    excluded: set[str] = set()
    for run in runs:
        cfgs = run.get("ops", {}).get(op, {})
        has_current = config_name in cfgs
        for name, entry in cfgs.items():
            if name == config_name:
                continue
            if has_current:
                excluded.add(name)
                continue
            if _work_counts(entry.get("tileops", {})) == work and _dtypes_of(name) == dtypes:
                candidates.add(name)
    candidates -= excluded | current
    return candidates.pop() if len(candidates) == 1 else None


def _config_readings(
    runs: list[dict],
    op: str,
    config_name: str,
    work: _WorkCounts,
    current: frozenset[str],
    l2_flush: str | None,
) -> list[_Reading]:
    """Workload-matched positive readings for one row, oldest first.

    Per run the current display name wins; a run that recorded the row only
    under its prior name (see ``_alias_name``) contributes that reading. Only matching
    cache preparation methods provide comparable baselines.
    """
    alias = _alias_name(runs, op, config_name, work, current)
    readings = []
    for run in runs:
        cfgs = run.get("ops", {}).get(op, {})
        for name in (config_name, alias):
            if name is None or name not in cfgs:
                continue
            tileops_data = cfgs[name].get("tileops", {})
            ms = tileops_data.get("device_busy_ms")
            if ms is None or ms <= 0 or not _same_workload(work, _work_counts(tileops_data)):
                continue
            if tileops_data.get("l2_flush") != l2_flush:
                continue
            readings.append(_Reading(ms, _spread(tileops_data)))
            break
    return readings


def _reportable(delta_ms: float, base: _Reading, curr_spread: float | None) -> bool:
    """Whether a move of ``delta_ms`` against ``base`` clears both gates.

    Relative gate: ``REGRESSION_THRESHOLD`` of the baseline. Noise gate:
    ``NOISE_MULTIPLE`` times the wider of the two runs' p90-p10 spreads, or
    ``REGRESSION_ABS_MIN`` when neither run recorded percentiles.
    """
    spreads = [s for s in (curr_spread, base.spread) if s is not None]
    floor = NOISE_MULTIPLE * max(spreads) if spreads else REGRESSION_ABS_MIN
    return delta_ms / base.ms > REGRESSION_THRESHOLD and delta_ms > floor


def _verdict_inputs(bench_ops: dict, history_runs: list[dict]):
    """Yield one verdict input per config with a positive reading and history."""
    for op, data in bench_ops.items():
        current = frozenset(case_id(cfg["name"]) for cfg in data["configs"])
        for cfg in data["configs"]:
            lat = cfg.get("tileops_device_busy_ms")
            if lat is None or lat <= 0:
                continue
            props = {k.removeprefix("tileops_"): v for k, v in cfg.items()}
            readings = _config_readings(
                history_runs,
                op,
                case_id(cfg["name"]),
                _work_counts(props),
                current,
                props.get("l2_flush"),
            )
            if readings:
                yield op, cfg, lat, _spread(props), readings


def _record(op: str, cfg: dict, base_ms: float, curr_ms: float) -> dict:
    return {
        "op": op,
        "config": cfg["name"],
        "base_ms": base_ms,
        "curr_ms": curr_ms,
        "delta_pct": (curr_ms - base_ms) / base_ms * 100,
        "tflops": cfg.get("tileops_tflops"),
    }


def detect_regressions(bench_ops: dict, history_runs: list[dict]) -> list[dict]:
    """Rows slower than their 14-day median by the threshold and the noise gate.

    Why the median: the window minimum is a lucky extremum of one-sample
    nights and would alarm on every later normal night.
    """
    out = []
    for op, cfg, lat, curr_spread, readings in _verdict_inputs(bench_ops, history_runs):
        ordered = sorted(readings, key=lambda r: r.ms)
        middle = ordered[(len(ordered) - 1) // 2 : len(ordered) // 2 + 1]
        spreads = [r.spread for r in middle if r.spread is not None]
        base = _Reading(sum(r.ms for r in middle) / len(middle), max(spreads, default=None))
        if _reportable(lat - base.ms, base, curr_spread):
            out.append(_record(op, cfg, base.ms, lat))
    return out


def detect_improvements(bench_ops: dict, history_runs: list[dict]) -> list[dict]:
    """Rows faster than every 14-day reading by the threshold and the noise gate."""
    out = []
    for op, cfg, lat, curr_spread, readings in _verdict_inputs(bench_ops, history_runs):
        base = min(readings, key=lambda r: r.ms)
        if _reportable(base.ms - lat, base, curr_spread):
            out.append(_record(op, cfg, base.ms, lat))
    return out


def detect_new_ops(bench_ops: dict, history_runs: list[dict]) -> list[dict]:
    """Rows of the ops no run in the window measured.

    Going from unmeasured to measured is progress with no 14-day best to beat, so these
    rows sit beside the improvements instead of in them. A row needs a positive reading,
    and so does a history entry for its op to count as measured. A renamed op reads as
    new for the night of its rename. Empty without history, where every op would read
    as new.
    """
    if not history_runs:
        return []
    measured = set()
    for run in history_runs:
        for op, cfgs in run.get("ops", {}).items():
            for entry in cfgs.values():
                ms = entry.get("tileops", {}).get("device_busy_ms")
                if ms is not None and ms > 0:
                    measured.add(op)
    out = []
    for op, data in bench_ops.items():
        if op in measured:
            continue
        for cfg in data["configs"]:
            lat = cfg.get("tileops_device_busy_ms")
            if lat is None or lat <= 0:
                continue
            out.append(
                {
                    "op": op,
                    "config": cfg["name"],
                    "curr_ms": lat,
                    "tflops": cfg.get("tileops_tflops"),
                }
            )
    return out


def detect_previous_run_shifts(bench_ops: dict, history_runs: list[dict]) -> list[dict]:
    """Rows that moved either way since their most recent comparable reading.

    A fix that returns a row to its old level reads as 0% against the 14-day
    best; this lens reports it.
    """
    out = []
    for op, cfg, lat, curr_spread, readings in _verdict_inputs(bench_ops, history_runs):
        base = readings[-1]
        if _reportable(abs(lat - base.ms), base, curr_spread):
            out.append(_record(op, cfg, base.ms, lat))
    return out


def _unverified_count(bench_ops: dict) -> int:
    """The number of rows no reference checked.

    A row carries ``no_ratio`` where nothing established it: the workload has no reference,
    the baseline computes a different function, or no reference runs at this shape. A
    `Partial` row is excluded; its reference checked part of the result and its note names
    what that leaves open.
    """
    count = 0
    for data in bench_ops.values():
        for cfg in data["configs"]:
            for key in cfg:
                if not key.endswith("_no_ratio") or not cfg[key]:
                    continue
                tag = key[: -len("_no_ratio")]
                # The alias conftest writes beside the first baseline's own tag.
                if tag == "baseline" and f"{cfg.get('baseline_tag', '')}_no_ratio" in cfg:
                    continue
                count += 1
    return count


def _rated_configs(bench_ops: dict):
    """Yield ``(op, cfg, ratio, tag, baseline_ms)`` per row that has a timed baseline.

    The ratio is the row's lowest, so every consumer judges a row against the
    strongest baseline that was timed for it rather than against whichever one
    the manifest happens to name first.
    """
    for op, data in bench_ops.items():
        for cfg in data["configs"]:
            primary = cfg.get("baseline_tag", "baseline")
            candidates = [(cfg.get("baseline_ratio"), primary, cfg.get("baseline_device_busy_ms"))]
            candidates += [
                (bl.get("ratio"), tag, bl.get("device_busy_ms"))
                for tag, bl in cfg.get("baselines", {}).items()
                if tag != primary
            ]
            timed = [c for c in candidates if c[0] is not None]
            if timed:
                ratio, tag, baseline_ms = min(timed, key=lambda c: c[0])
                yield op, cfg, ratio, tag, baseline_ms


def baseline_standing(bench_ops: dict) -> tuple[int, int]:
    """``(rows ahead of or level with baseline, rows behind it)``, over rows that have one.

    Rows behind are the rows that alert. The two cover every comparable row, so
    their sum is the population the alert count is drawn from.
    """
    ratios = [ratio for _, _, ratio, _, _ in _rated_configs(bench_ops)]
    ahead_or_level = sum(1 for r in ratios if r >= BASELINE_RATIO_ALERT)
    return ahead_or_level, len(ratios) - ahead_or_level
