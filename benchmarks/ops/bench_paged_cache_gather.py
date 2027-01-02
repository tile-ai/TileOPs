"""Paged gather against the workload reference and both vLLM cache gather entry points."""

from math import prod

import pytest
import torch

from benchmarks.baselines import VLLM_TAG, vllm_op
from tileops.attention import PagedKVCacheGatherFwdOp
from tileops.validation import api as bench
from tileops.validation.api import private_inputs


def _vllm_gather(inputs):
    """The fused vLLM gather accepts flattened MLA widths 320 and 576 only."""
    cache, table, cu, dst = inputs[0], inputs[1], inputs[2], inputs[5]
    if prod(cache.shape[2:]) not in (320, 576):
        return None
    gather = vllm_op("gather_and_maybe_dequant_cache")
    unit = torch.ones(1, dtype=torch.float32, device=dst.device)
    batch_ids = torch.arange(table.shape[0], dtype=torch.int32, device=dst.device)
    # Serving builds this mapping once per chunk and reuses it across layers.
    token_to_seq = torch.repeat_interleave(batch_ids, cu[1:] - cu[:-1], output_size=dst.shape[0])

    def run(cache, table, cu, starts, scale, dst):
        gather(
            cache.flatten(2),
            dst.flatten(1),
            table,
            cu,
            token_to_seq,
            dst.shape[0],
            "fp8_e4m3" if scale is not None else "auto",
            scale if scale is not None else unit,
            starts,
        )
        return dst

    return private_inputs(run, inputs, 5)


def _vllm_cp_gather(inputs):
    """CP gather copies identical dtypes; it has no scale or dequantized-output contract."""
    if inputs[4] is not None:
        return None
    gather = vllm_op("cp_gather_cache")

    def run(cache, table, cu, starts, _scale, dst):
        gather(cache, dst, table, cu, table.shape[0], starts)
        return dst

    return private_inputs(run, inputs, 5)


@pytest.mark.parametrize("case", bench.cases(PagedKVCacheGatherFwdOp))
def test_paged_kv_cache_gather_bench(case):
    implementations = {"torch-ref": case.reference}
    fused = _vllm_gather(case.inputs)
    if fused is not None:
        implementations[VLLM_TAG] = fused
    cp = _vllm_cp_gather(case.inputs)
    if cp is not None:
        implementations["vllm-cp-gather"] = cp
    bench.Runner(PagedKVCacheGatherFwdOp(**case.arguments), case).compare(implementations)
