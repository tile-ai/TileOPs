"""Qwen3.8-27B's throughput row: the whole model, decoding after the shortest and the longest
prefill."""

from __future__ import annotations

import functools

from scripts.model_throughput_rows.common import time_hybrid_model
from tests.models.references import qwen3_8 as reference
from tileops.models.qwen3_8 import Qwen3_8ForCausalLM

__all__ = ["ROWS"]

ROWS = {
    "qwen3_8": functools.partial(
        time_hybrid_model,
        model_type=Qwen3_8ForCausalLM,
        published=reference.QWEN3_8_27B_CONFIG,
        random_checkpoint=reference.random_checkpoint,
    )
}
