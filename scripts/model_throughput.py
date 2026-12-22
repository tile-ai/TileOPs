"""Batch-1 prefill and decode tokens/s of the models in ``tileops.models``, on one GPU, for the
nightly report.

Each model package's rows live in ``scripts/model_throughput_rows/<package>.py``, whose
``ROWS`` maps a row name to the function that times it; the module docstrings state how each
row runs. The weights are random: like a model test, the run reads no checkpoint. The prefills
cover ``NIGHTLY.prefill_lengths``; decode follows a prefill and is timed over
``NIGHTLY.decode_steps`` steps replayed from CUDA graphs.

Usage: ``python scripts/model_throughput.py --output model_throughput.json``.
Select a row with ``--models qwen3_8_flash_next/qwen_atten``; omit it to run every nightly row.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from scripts.model_throughput_rows import (
    deepseek_v4_flash,
    glm5_next,
    qwen3_5_moe,
    qwen3_8,
    qwen3_8_flash_next,
)
from scripts.model_throughput_rows.common import RunSizes
from tileops.models._causal_lm import indexed_device

# A short, a medium and a long prompt. The images are a small, a medium and a large one, in
# merged tokens of four 14-pixel patches: 448, 896 and 1792 pixels square, under the processor's
# 8000-token cap.
NIGHTLY = RunSizes(
    prefill_lengths=(512, 2048, 4096), decode_steps=32, image_tokens=(256, 1024, 4096)
)

_MODELS = {
    **deepseek_v4_flash.ROWS,
    **qwen3_8.ROWS,
    **qwen3_5_moe.ROWS,
    **glm5_next.ROWS,
    **qwen3_8_flash_next.ROWS,
}


def _hold_device(device: torch.device) -> None:
    """Create this process's context on *device*, waiting up to five minutes while another
    process holds the card. The card is Exclusive_Process, so the context keeps it for the run."""
    # An outside process holds the card for seconds; five minutes still leaves the step's
    # 40-minute budget to the models.
    deadline = time.monotonic() + 300
    while True:
        try:
            torch.zeros(1, device=device)
            return
        except torch.AcceleratorError as e:
            if "busy or unavailable" not in str(e) or time.monotonic() > deadline:
                raise
            time.sleep(5)


def main() -> int:
    """Time each model and write ``{model: result}`` to ``--output`` before the runs and after
    each one; a model not yet timed reads ``{"error": "the run did not finish"}``, so a run killed
    midway still lists it. Exit 1 if a model failed, its result then ``{"error": ...}``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, help="Path of the JSON to write")
    parser.add_argument(
        "--models", nargs="+", choices=list(_MODELS), help="Rows to run (default: all)"
    )
    args = parser.parse_args()
    output = Path(args.output)
    selected = args.models if args.models is not None else list(_MODELS)
    device = indexed_device("cuda")
    results = {name: {"error": "the run did not finish"} for name in selected}
    output.write_text(json.dumps(results, indent=2) + "\n")
    try:
        _hold_device(device)
    except Exception as e:
        traceback.print_exc()
        results = {name: {"error": f"{type(e).__name__}: {e}"} for name in selected}
        output.write_text(json.dumps(results, indent=2) + "\n")
        return 1
    for name in selected:
        run = _MODELS[name]
        try:
            with torch.inference_mode():
                results[name] = run(device, NIGHTLY)
        except Exception as e:
            traceback.print_exc()
            results[name] = {"error": f"{type(e).__name__}: {e}"}
        output.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps({name: results[name]}), flush=True)
    return int(any("error" in r for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
