"""Benchmark for the top-k selector op.

The row is timed against torch eager, the same reference through inductor, and the
sparse-attention indexer top-k of FlashInfer and of vLLM. flag_gems' top-k selects over
the last dimension only, and this op selects over ``seq_len_kv``, dim 2 of 4.

Both libraries read one score row per query, which is ``seq_len_kv`` only while
``kv_group`` is 1, and fill a short window's slots with -1: a row filling with another
index has neither tag, and a window not starting at 0 has no vLLM tag. Their row metadata
is built once outside the timed call. FlashInfer adds a per-row offset to the positions it
selects, so a row with an offset passes it there; vLLM adds none, so its tag of such a row
times the call followed by the torch add that offsets the selections.
"""

import pytest
import torch

from benchmarks.baselines import (
    FLASHINFER_TAG,
    TORCH_COMPILE_TAG,
    VLLM_TAG,
    compiled_reference,
    flashinfer_op,
    vllm_op,
)
from tileops.attention import TopKSelectFwdOp
from tileops.validation import api as bench
from tileops.validation.workloads.attention.topk_select import TopKSelectCall


def _fills_with_minus_one(
    workload: TopKSelectCall, starts: torch.Tensor, ends: torch.Tensor
) -> bool:
    """Whether -1 filling, the libraries' only one, gives this row: it fills with -1, or
    every window holds ``top_k`` keys and nothing is filled."""
    return workload.fill_value == -1 or bool((ends - starts >= workload.topk).all())


def _flashinfer_topk(
    workload: TopKSelectCall,
    starts: torch.Tensor,
    ends: torch.Tensor,
    offset: int | torch.Tensor,
):
    """FlashInfer's indexer top-k, ``top_k_ragged_transform``, or None for a row it cannot
    serve.

    It selects ``[row_starts, row_starts + lengths)`` of each row and returns int32
    positions plus ``offsets``, here each window's start plus the call's ``offset``, one per
    batch row repeated over its queries when a tensor. Windows from 0 pass no ``row_starts``,
    which its cluster path, the fastest, requires.
    """
    if workload.kv_group != 1 or not _fills_with_minus_one(workload, starts, ends):
        return None

    transform = flashinfer_op("top_k_ragged_transform")
    rows, topk = workload.batch * workload.seq_len, workload.topk
    starts, ends = starts.reshape(rows), ends.reshape(rows)
    if isinstance(offset, torch.Tensor):
        offset = offset.repeat_interleave(workload.seq_len)
    offsets = starts + offset
    if bool((starts == 0).all()):
        lengths, windows = ends, {}
    else:
        lengths, windows = ends - starts, {"row_starts": starts}

    def fn(logits, *_):
        scores = logits.reshape(rows, workload.seq_len_kv)
        indices = transform(scores, offsets, lengths, topk, **windows)
        return indices.reshape(workload.batch, workload.seq_len, 1, topk)

    return fn


def _vllm_topk(workload: TopKSelectCall, starts: torch.Tensor, ends: torch.Tensor):
    """vLLM's indexer top-k, picked as ``sparse_attn_indexer`` picks it, or None for a row
    it cannot serve.

    Prefill takes ``top_k_per_row_prefill``, whose positions are relative to the window
    start, so a window not starting at 0 has no tag. Decode takes ``cooperative_topk``
    for at most 32 rows on SM90 with 16-byte aligned rows, else ``persistent_topk``, both
    for top_k 512, 1024 or 2048, else ``top_k_per_row_decode``; each reads windows
    ``[0, seq_len)``, one per row here.
    """
    if (
        workload.kv_group != 1
        or not bool((starts == 0).all())
        or not _fills_with_minus_one(workload, starts, ends)
    ):
        return None

    rows, topk, width = workload.batch * workload.seq_len, workload.topk, workload.seq_len_kv
    ends = ends.reshape(rows)
    out = torch.empty(rows, topk, dtype=torch.int32, device=ends.device)
    # vLLM's indexer serves a request of 1 + its speculative tokens as decode: one row, or two
    # under MTP. A longer request is prefill.
    if workload.seq_len > 2:
        prefill = vllm_op("top_k_per_row_prefill")
        starts = starts.reshape(rows)

        def select(scores):
            prefill(scores, starts, ends, out, rows, width, 1, topk)

    elif topk in (512, 1024, 2048):
        workspace = torch.empty(
            vllm_op("RADIX_TOPK_WORKSPACE_SIZE", "model_executor.layers.sparse_attn_indexer"),
            dtype=torch.uint8,
            device=ends.device,
        )
        major, minor = torch.cuda.get_device_capability(ends.device)
        if rows <= 32 and width % 4 == 0 and (major, minor) >= (9, 0) and major != 12:
            cooperative, longest = torch.ops._C.cooperative_topk, int(ends.max())

            def select(scores):
                cooperative(scores, ends, out, workspace, topk, longest)

        else:
            persistent = torch.ops._C.persistent_topk

            def select(scores):
                persistent(scores, ends, out, workspace, topk, width)

    else:
        decode = vllm_op("top_k_per_row_decode")

        def select(scores):
            decode(scores, 1, ends, out, rows, width, 1, topk)

    def fn(logits, *_):
        select(logits.reshape(rows, width))
        return out.reshape(workload.batch, workload.seq_len, 1, topk)

    return fn


def _offset(fn, offset: int | torch.Tensor):
    """``fn``, a library top-k that adds no offset, with ``offset``, an ``int`` or one per
    batch row, added to the positions it selects, its -1 fills left."""
    if fn is None or (isinstance(offset, int) and offset == 0):
        return fn
    shift = offset.view(-1, 1, 1, 1) if isinstance(offset, torch.Tensor) else offset

    def offset_fn(*args):
        indices = fn(*args)
        return torch.where(indices >= 0, indices + shift, indices)

    return offset_fn


@pytest.mark.parametrize("case", bench.cases(TopKSelectFwdOp))
def test_topk_select_bench(case) -> None:
    inputs = case.inputs

    op = TopKSelectFwdOp(**case.arguments)
    op.request_tune()

    implementations = {
        "torch": case.reference,
        TORCH_COMPILE_TAG: compiled_reference(case.reference),
    }
    # The external selectors return only top-k; include the pools' expansion to positions and
    # the tail's concatenation, or its placement by tail_align, in timing.
    tail, pool, offset = inputs[4], case.workload.pool_size, inputs[3]
    members = torch.arange(pool, dtype=torch.int32, device=inputs[0].device)
    # The selectors return key p shifted to p + offset; its pool starts at p * pool + offset.
    shift = offset.view(-1, 1, 1, 1, 1) if isinstance(offset, torch.Tensor) else offset
    members = members - shift * (pool - 1)

    tails = () if tail is None else (case.workload.group_tail(tail),)
    # With tail_align the tail's place depends only on the row's fixed windows: map it once.
    source = None
    if tail is not None and case.workload.tail_align is not None:
        source = case.workload.tail_source(inputs[1], inputs[2], tails[0].shape[-1])

    def with_tail(fn):
        if fn is None or (tail is None and pool == 1):
            return fn

        def appended(*args):
            indices = fn(*args)
            if pool > 1:
                slots = indices[..., None]
                indices = torch.where(slots >= 0, slots * pool + members, slots).flatten(-2)
            indices = torch.cat((indices, *tails), -1)
            if source is not None:
                return indices.gather(-1, source.expand_as(indices))
            return indices

        return appended

    adapters = (
        (FLASHINFER_TAG, with_tail(_flashinfer_topk(case.workload, *inputs[1:4]))),
        (VLLM_TAG, with_tail(_offset(_vllm_topk(case.workload, inputs[1], inputs[2]), inputs[3]))),
    )
    for tag, fn in adapters:
        if fn is not None:
            implementations[tag] = fn

    bench.Runner(op, case).compare(implementations)
