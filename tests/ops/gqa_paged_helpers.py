"""Case builders shared by the gqa_paged tests of the op and of its H200 kernels."""

import torch

from tileops.validation.workloads.attention.gqa.paged import GQAPagedFwdWorkload


def paged_case(
    q_lens: list[int],
    cache_lens: list[int],
    page_size: int,
    dtype: torch.dtype,
    *,
    heads: int = 32,
    heads_kv: int = 8,
    dim: int = 128,
    pool_pages: int | None = None,
    **semantics,
) -> GQAPagedFwdWorkload:
    """A packed call over tables as wide as the longest cache, by default one table's pages a
    request."""
    width = -(-max(cache_lens) // page_size)
    return GQAPagedFwdWorkload(
        heads,
        heads_kv,
        dim,
        q_lens,
        cache_lens,
        page_size,
        width,
        pool_pages or len(q_lens) * width,
        dtype,
        **semantics,
    )


def paged_decode_case(
    batch: int,
    heads: int,
    heads_kv: int,
    cache_lens: list[int],
    dim: int,
    page_size: int,
    dtype: torch.dtype = torch.float16,
    *,
    pool_pages: int | None = None,
    q_len: int = 1,
    **semantics,
) -> GQAPagedFwdWorkload:
    """A decode call: ``q_len`` query tokens per request, tables as wide as the longest cache."""
    return paged_case(
        [q_len] * batch,
        cache_lens,
        page_size,
        dtype,
        heads=heads,
        heads_kv=heads_kv,
        dim=dim,
        pool_pages=pool_pages,
        **semantics,
    )


def poisoned_inputs(workload: GQAPagedFwdWorkload) -> tuple:
    """The workload's inputs with NaN in every page row past each request's cache."""
    inputs = workload.gen_inputs()
    k_cache, v_cache, block_table = inputs[1], inputs[2], inputs[3]
    page_size = workload.page_size
    for request, length in enumerate(workload.cache_lens):
        slots = torch.arange(length, block_table.shape[1] * page_size, device=v_cache.device)
        stale = (block_table[request, slots // page_size], slots % page_size)
        k_cache[stale] = float("nan")
        v_cache[stale] = float("nan")
    return inputs
