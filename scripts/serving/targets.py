"""What the nightly serves: one target per engine and model."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.serving.engine import Engine
from scripts.serving.sglang_engine import SGLangEngine


@dataclass(frozen=True)
class Target:
    """An engine serving one checkpoint, and the workloads it runs, by id."""

    engine: Engine
    model: str  # the checkpoint's directory under the model root
    dtype: str
    gpu_count: int
    min_free_gib: float
    server_args: tuple[str, ...]
    scenarios: tuple[str, ...]
    cases: tuple[str, ...]


TARGETS = {
    "sglang-qwen3.8-27b": Target(
        engine=SGLangEngine(),
        model="Qwen3.8-27B",
        dtype="bfloat16",
        gpu_count=1,
        # The weights and the KV pool fit in the memory fraction below, and one prefill chunk's
        # activations in the rest.
        min_free_gib=75,
        # integrations/sglang/README.md gives the reason of each flag without one here.
        # The LM head runs in float32 in both servers, as the plugin's does.
        server_args=(
            "--json-model-override-args",
            '{"language_model_only": true}',
            # Keeps image processing, which no request here needs, off the card.
            "--image-processor-backend",
            "pil",
            "--page-size",
            "64",
            "--disable-prefill-cuda-graph",
            "--disable-radix-cache",
            "--chunked-prefill-size",
            "8192",
            "--max-running-requests",
            "1",
            "--enable-fp32-lm-head",
            # Caps the KV pool: the fraction below is of the memory free at the start.
            "--max-total-tokens",
            "81920",
            "--mem-fraction-static",
            "0.8",
        ),
        scenarios=("chat-short", "chat-long", "chat-xlong", "coding-agent"),
        cases=(
            "capital",
            "arithmetic",
            "zh-sky",
            "code-fib",
            "needle-8k",
            "page-63",
            "page-64",
            "page-65",
        ),
    ),
}
