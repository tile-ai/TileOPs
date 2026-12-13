"""Qwen3.6-35B-A3B's throughput row: the whole model, decoding after the shortest and the longest
prefill."""

from __future__ import annotations

import functools

from models.qwen3_5_moe import Qwen3_5MoeForCausalLM
from scripts.model_throughput_rows.common import time_hybrid_model
from workloads.models import qwen3_5_moe as reference

__all__ = ["ROWS"]

ROWS = {
    "qwen3_5_moe": functools.partial(
        time_hybrid_model,
        model_type=Qwen3_5MoeForCausalLM,
        published=reference.QWEN3_6_35B_A3B_CONFIG,
        random_checkpoint=reference.random_checkpoint,
    )
}
