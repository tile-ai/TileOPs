#!/usr/bin/env python3
"""Serve a target's checkpoint with TileOPs' model and with the engine's own, check TileOPs'
answers and time realistic requests.

    python scripts/serving_benchmark.py --target sglang-qwen3.8-27b \
        --model-root <directory of checkpoints> --output-dir serving_out

Runs where the engine and its TileOPs plugin are installed. Writes ``result.json``, ``report.md``,
``run.log`` and each server's log; exits 1 unless every answer was checked and right.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.serving.report import full_report
from scripts.serving.run import run_target
from scripts.serving.snapshot import past_nights
from scripts.serving.targets import TARGETS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, choices=list(TARGETS))
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--snapshots", type=Path, help="Clone of the snapshots to compare with")
    args = parser.parse_args()

    history = []
    if args.snapshots and args.snapshots.is_dir():
        history = past_nights(args.snapshots, args.target)
    result = run_target(
        args.target,
        args.model_root,
        args.output_dir,
        run_id=os.environ.get("GITHUB_RUN_ID", "local"),
        commit=os.environ.get("GITHUB_SHA", "local"),
        history=history,
    )
    tail = ""
    if result["run"]["error"] and result["servers"]:
        log = args.output_dir / f"server-{result['servers'][-1]['impl']}.log"
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-60:])
    (args.output_dir / "report.md").write_text(full_report(result, tail))
    return 0 if result["run"]["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
