"""Helpers for building paged KV cache block tables and page pools."""

import torch

from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.workload_base import WORKLOAD_SEED


def make_fragmented_block_table(
    batch: int, pages_per_req: int, pool_pages: int, seed: int = WORKLOAD_SEED
) -> torch.Tensor:
    """Block table over a fragmented page pool, the layout a serving cache has.

    A pool holding ``batch * pages_per_req`` pages gives every request a
    disjoint set; a smaller pool gives every request its own permutation of the
    same pages. The fixed seed keeps two runs on the same layout.
    """
    if pages_per_req > pool_pages:
        raise ValueError(f"a request needs {pages_per_req} pages but the pool holds {pool_pages}")
    generator = torch.Generator().manual_seed(seed)
    if pool_pages >= batch * pages_per_req:
        pages = torch.randperm(pool_pages, generator=generator)[: batch * pages_per_req]
        table = pages.reshape(batch, pages_per_req)
    else:
        table = torch.stack(
            [torch.randperm(pool_pages, generator=generator)[:pages_per_req] for _ in range(batch)]
        )
    return table.to(device=run_device(), dtype=torch.int32).contiguous()


def request_rows(
    cache_rows: torch.Tensor, table_row: torch.Tensor, page_size: int, length: int, start: int = 0
) -> torch.Tensor:
    """Positions ``start`` to ``start + length`` of one request, read through its block-table
    row from a pool of ``page_size``-row pages flattened to ``[pages * page_size, ...]``."""
    positions = torch.arange(start, start + length, device=cache_rows.device)
    return cache_rows[table_row[positions // page_size].long() * page_size + positions % page_size]
