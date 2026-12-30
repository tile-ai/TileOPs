"""SGLang behind the serving run's engine interface."""

from __future__ import annotations

import importlib.metadata
import json
import math
import re
import time
import urllib.request
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path

from scripts.serving.engine import Compile, Generation, Startup, TokenScores


class SGLangEngine:
    name = "sglang"

    def version(self) -> str:
        return importlib.metadata.version("sglang")

    def command(self, model_path: Path, port: int, args: Sequence[str]) -> list[str]:
        # The shortest answer must log at least one decode line, which names the CUDA graph.
        where = ["--model-path", str(model_path), "--port", str(port), "--decode-log-interval", "8"]
        return ["sglang", "serve", *where, *args]

    def environment(self, impl: str) -> dict[str, str]:
        return {"SGLANG_PLUGINS": {"tileops": "tileops", "native": "none"}[impl]}

    def is_ready(self, log: str) -> bool:
        return "The server is fired up and ready to roll!" in log

    def startup(self, log: str) -> Startup:
        weights = re.search(r"Load weight end\. elapsed=([\d.]+) s.*mem usage=([\d.]+) GB", log)
        pool = re.search(r"K size: ([\d.]+) GB, V size: ([\d.]+) GB", log)
        return Startup(
            weights_load_s=float(weights[1]) if weights else None,
            weights_gib=float(weights[2]) if weights else None,
            kv_cache_gib=float(pool[1]) + float(pool[2]) if pool else None,
        )

    def compiles(self, log: str) -> list[Compile]:
        line = (
            r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) "
            r".*TileLang (begins|completes) to compile kernel `([^`]+)`"
        )
        found, begun = [], {}
        for time_, event, kernel in re.findall(line, log):
            at = datetime.fromisoformat(time_)
            if event == "begins":
                begun[kernel] = at
            else:
                found.append(Compile(kernel, (at - begun.pop(kernel, at)).total_seconds()))
        return found

    def decode_used_graph(self, log: str) -> bool | None:
        used = re.findall(r"Decode batch.*cuda graph: (True|False)", log)
        return all(u == "True" for u in used) if used else None

    def generate(
        self,
        port: int,
        ids: list[int],
        max_new_tokens: int,
        *,
        ignore_eos: bool,
        timeout_s: float,
    ) -> Generation:
        body = {
            "input_ids": ids,
            "stream": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": ignore_eos,
            },
        }
        arrivals: list[tuple[float, int]] = []
        last: dict = {}
        start = time.perf_counter()
        for event in _events(port, body, timeout_s):
            now = (time.perf_counter() - start) * 1000
            count = event["meta_info"]["completion_tokens"]
            if count > (arrivals[-1][1] if arrivals else 0):
                arrivals.append((round(now, 3), count))
            last = event
        if not arrivals:
            raise RuntimeError("the server streamed no output")
        meta = last["meta_info"]
        finish = (meta.get("finish_reason") or {}).get("type")
        if finish not in ("stop", "length") or len(last["output_ids"]) != arrivals[-1][1]:
            raise RuntimeError(f"the reply is not complete: finish reason {finish}")
        return Generation(
            output_ids=last["output_ids"],
            output_text=last["text"],
            arrivals=arrivals,
            prompt_tokens=meta.get("prompt_tokens"),
            cached_tokens=meta.get("cached_tokens"),
            finish_reason=finish,
        )

    def score(self, port: int, ids: list[int], output: list[int], timeout_s: float) -> TokenScores:
        body = {
            "input_ids": ids + output,
            "return_logprob": True,
            # The first returned position has no score, so start one before the output.
            "logprob_start_len": len(ids) - 1,
            "top_logprobs_num": 1,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        }
        with _post(port, body, timeout_s) as response:
            meta = json.load(response)["meta_info"]
        scored = meta["input_token_logprobs"][-len(output) :]
        top = [entry[0] for entry in meta["input_top_logprobs"][-len(output) :]]
        if [entry[1] for entry in scored] != output:
            raise RuntimeError("the scores are not of the tokens asked for")
        scores = TokenScores(
            logprobs=[entry[0] for entry in scored],
            top1_ids=[entry[1] for entry in top],
            top1_logprobs=[entry[0] for entry in top],
        )
        if not all(map(math.isfinite, scores.logprobs + scores.top1_logprobs)):
            raise RuntimeError("a score is not finite")
        return scores


def _post(port: int, body: dict, timeout_s: float):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=timeout_s)


def _events(port: int, body: dict, timeout_s: float) -> Iterator[dict]:
    """The JSON events of a streamed reply."""
    with _post(port, body, timeout_s) as response:
        for line in response:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[len(b"data:") :])
            if "error" in event:
                raise RuntimeError(f"the server answered {event['error']}")
            yield event
