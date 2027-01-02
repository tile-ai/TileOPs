"""The night's results of every target as one file for the snapshot repository, and its history.

python -m scripts.serving.snapshot --results-dir <artifacts> --out serving_results.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from scripts.nightly.history import HISTORY_RETENTION_DAYS
from scripts.serving.report import full_report
from scripts.serving.run import SCHEMA_VERSION
from scripts.serving.summary import history_entry, summarize
from scripts.serving.targets import TARGETS

SNAPSHOT_FILE = "serving_results.json"


def _check(result: dict) -> None:
    """Raise unless *result* has this schema and its own records give the summary it states."""
    if result["schema_version"] != SCHEMA_VERSION or result["run"]["target"] not in TARGETS:
        raise ValueError("a result of another schema or target")
    summary = result["summary"]
    if summary and summarize(result, [])["status"] != summary["status"]:
        raise ValueError("the summary does not follow from the records")
    full_report(result)


def collect(results_dir: Path, targets: list[str] | None = None) -> dict:
    """The ``result.json`` of every target below *results_dir*. A target without a readable one is
    under ``missing``."""
    expected = list(TARGETS) if targets is None else targets
    results, unreadable = {}, []
    for path in sorted(results_dir.rglob("result.json")):
        try:
            result = json.loads(path.read_text())
            _check(result)
            name = result["run"]["target"]
            if name in expected:
                results[name] = result
        except Exception as e:  # Another target's results do not depend on this file.
            unreadable.append(f"{type(e).__name__}: {e}")
    reason = "; ".join(["no result", *unreadable])
    return {
        "schema_version": SCHEMA_VERSION,
        "results": [results[name] for name in sorted(results)],
        "missing": [{"target": t, "reason": reason} for t in expected if t not in results],
    }


def past_nights(repo: Path, target: str) -> list[dict]:
    """What to compare *target* with, oldest first: every result its file on the checked out
    branch of the clone *repo* has held within the retention window."""
    git = ["git", "-C", str(repo)]
    listing = [*git, "log", "--reverse", "--format=%H"]
    listing += [f"--since={HISTORY_RETENTION_DAYS}.days", "--", SNAPSHOT_FILE]
    shas = subprocess.run(listing, capture_output=True, text=True, check=True).stdout.split()
    nights = []
    for sha in shas:
        show = [*git, "show", f"{sha}:{SNAPSHOT_FILE}"]
        shown = subprocess.run(show, capture_output=True, text=True)
        if shown.returncode == 0:
            results = json.loads(shown.stdout)["results"]
            nights += [history_entry(r) for r in results if r["run"]["target"] == target]
    return nights


def main() -> int:
    parser = argparse.ArgumentParser(description="Write the night's serving results as one file")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--target", action="append", choices=list(TARGETS), help="Expected target (default all)"
    )
    args = parser.parse_args()
    night = collect(args.results_dir, args.target)
    for m in night["missing"]:
        print(f"::error::serving target {m['target']}: {m['reason']}")
    args.out.write_text(json.dumps(night, ensure_ascii=False) + "\n")
    return 1 if night["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
