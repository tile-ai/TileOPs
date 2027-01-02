"""vLLM 0.35's OpenAI completions endpoint and runtime CUDA graph statistics."""

from __future__ import annotations

import importlib.metadata
import json
import math
import re
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from scripts.serving.engine import Generation, Startup, TokenScores, tilelang_compiles


class VLLMEngine:
    name = "vllm"
    compiles = staticmethod(tilelang_compiles)

    def version(self) -> str:
        return importlib.metadata.version("vllm")

    def command(self, model_path: Path, port: int, args: Sequence[str], *, impl: str) -> list[str]:
        overrides: dict[str, object] = {"head_dtype": "float32"}
        if impl == "tileops":
            overrides["architectures"] = ["TileOpsQwen3_8ForCausalLM"]
        return [
            "vllm",
            "serve",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "benchmark",
            "--hf-overrides",
            json.dumps(overrides),
            "--cudagraph-metrics",
            "--enable-prompt-tokens-details",
            *args,
        ]

    def environment(self, impl: str) -> dict[str, str]:
        return {
            "VLLM_PLUGINS": {"tileops": "tileops", "native": ""}[impl],
            "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
            "VLLM_LOG_STATS_INTERVAL": "1",
            "VLLM_LOGGING_COLOR": "0",
        }

    def is_ready(self, log: str) -> bool:
        return "Application startup complete." in log

    def startup(self, log: str) -> Startup:
        weights = re.search(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", log)
        return Startup(
            weights_load_s=float(weights[2]) if weights else None,
            weights_gib=float(weights[1]) if weights else None,
            kv_cache_gib=None,
        )

    def decode_used_graph(self, log: str) -> bool | None:
        # With one request and no speculation each decode contributes one token.
        modes = re.findall(r"\|\s*1\s*\|\s*1\s*\|\s*0\s*\|\s*(\w+)\s*\|\s*\d+\s*\|", log)
        return all(mode == "FULL" for mode in modes) if modes else None

    def generate(
        self, port: int, ids: list[int], max_new_tokens: int, *, ignore_eos: bool, timeout_s: float
    ) -> Generation:
        body = {
            "prompt": ids,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
        }
        tokens, text, arrivals = [], [], []
        finish = usage = None
        start = time.perf_counter()
        with _post(port, body, timeout_s) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                event = json.loads(line[5:])
                if "error" in event:
                    raise RuntimeError(f"vLLM generation failed: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    text.append(choice["text"])
                    if delta := choice.get("token_ids"):
                        tokens.extend(delta)
                        arrivals.append(
                            (round((time.perf_counter() - start) * 1000, 3), len(tokens))
                        )
                    finish = choice.get("finish_reason") or finish
        if (
            not tokens
            or finish not in ("stop", "length")
            or not usage
            or usage["completion_tokens"] != len(tokens)
        ):
            raise RuntimeError("Incomplete vLLM token stream")
        return Generation(
            output_ids=tokens,
            output_text="".join(text),
            arrivals=arrivals,
            prompt_tokens=usage["prompt_tokens"],
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            finish_reason=finish,
        )

    def score(self, port: int, ids: list[int], output: list[int], timeout_s: float) -> TokenScores:
        # Score the exact continuation under the native model, including its first token.
        prompt = ids + output
        body = {"prompt": prompt, "prompt_logprobs": 1, "max_tokens": 1}
        with _post(port, body, timeout_s) as response:
            choice = json.load(response)["choices"][0]
        rows = choice["prompt_logprobs"]
        if choice["prompt_token_ids"] != prompt or len(rows) != len(prompt):
            raise RuntimeError("vLLM scored a different prompt")
        scores = TokenScores([], [], [])
        for token, row in zip(output, rows[len(ids) :], strict=True):
            if not row or str(token) not in row:
                raise RuntimeError("Missing continuation logprob")
            values = {int(k): v["logprob"] for k, v in row.items()}
            if not all(map(math.isfinite, values.values())):
                raise RuntimeError("Nonfinite continuation logprob")
            best = max(values, key=values.get)
            scores.logprobs.append(values[token])
            scores.top1_ids.append(best)
            scores.top1_logprobs.append(values[best])
        return scores


def _post(port: int, body: dict, timeout_s: float):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(
            {
                "model": "benchmark",
                "temperature": 0,
                "return_token_ids": True,
                "add_special_tokens": False,
                **body,
            }
        ).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=timeout_s)
