"""Inputs and the independent reference for the paged KV cache write."""

from dataclasses import dataclass

import torch

from workloads.device import run_device
from workloads.numerics import Exact
from workloads.workload_base import CallWorkload, WorkloadBase

__all__ = [
    "PagedCacheWriteWorkload",
    "PagedKVCacheWriteCall",
    "PagedKVCacheWriteWorkload",
    "paged_cache_write_result",
]


def paged_cache_write_result(subject, *inputs):
    """Expose the two declared cache writes as the numeric result of an in-place op."""
    subject(*inputs)
    return inputs[2], inputs[3]


class PagedCacheWriteWorkload(WorkloadBase):
    """New rows scattered by slot into a cache of ``num_pages`` pages of ``page_size`` rows.

    A subclass declares ``tokens``, ``page_size``, ``num_pages``, ``dtype`` and
    ``cache_dtype``; an omitted ``cache_dtype`` is ``dtype``.
    """

    def __post_init__(self) -> None:
        self.cache_dtype = self.dtype if self.cache_dtype is None else self.cache_dtype

    @property
    def physical_tokens(self) -> int:
        return self.num_pages * self.page_size

    @property
    def quantized(self) -> bool:
        return self.cache_dtype == torch.float8_e4m3fn

    def _metadata(self, values: list[int] | None, name: str, high: int, distinct: bool):
        """The given int64 row indices, or rows drawn below `high` (distinct if `distinct`)."""
        device = run_device()
        if values is not None:
            if len(values) != self.tokens:
                raise ValueError(f"{name} holds {len(values)} rows for {self.tokens} tokens")
            return torch.tensor(values, dtype=torch.int64, device=device)
        if distinct:
            if self.tokens > high:
                raise ValueError(
                    f"{self.tokens} tokens need {self.tokens} distinct slots but the cache "
                    f"holds {high} rows"
                )
            drawn = torch.randperm(high, generator=self.rng(name))[: self.tokens]
        else:
            drawn = torch.randint(0, high, (self.tokens,), generator=self.rng(name))
        return drawn.to(device=device, dtype=torch.int64)


@dataclass(eq=False)
class PagedKVCacheWriteWorkload(PagedCacheWriteWorkload):
    """New rows scattered into a paged cache by slot, the pool's other rows left alone.

    ``slots[n]`` is the pool row token ``n`` writes, or ``-1`` for a token that writes
    nothing. Omitted, the slots are distinct random rows.
    """

    tokens: int
    heads_kv: int
    dim: int
    page_size: int
    num_pages: int
    dtype: torch.dtype
    cache_dtype: torch.dtype | None = None
    slots: list[int] | None = None

    def gen_inputs(self):
        if self.quantized and self.tokens > 0 and self.physical_tokens <= 0:
            raise ValueError("a quantized cache needs at least one row")
        device = run_device()
        row = (self.heads_kv, self.dim)
        k = self.randn((self.tokens, *row), "k", self.dtype)
        v = self.randn((self.tokens, *row), "v", self.dtype)
        pool = self.randn((self.num_pages, self.page_size, *row), "pages", torch.float32)
        # The two pools differ, so a kernel writing one row to both cannot pass.
        k_cache = pool.to(self.cache_dtype)
        v_cache = (-pool).to(self.cache_dtype)
        slots = self._metadata(self.slots, "slots", self.physical_tokens, distinct=True)
        if self.quantized:
            # Distinct, non-unit divisors: a kernel that drops one, or swaps the two,
            # stores something the reference does not.
            k_scale = torch.tensor([1.25], dtype=torch.float32, device=device)
            v_scale = torch.tensor([0.75], dtype=torch.float32, device=device)
        else:
            k_scale = v_scale = None
        return k, v, k_cache, v_cache, slots, k_scale, v_scale

    def ref_program(self, k, v, k_cache, v_cache, slot_mapping, k_scale=None, v_scale=None):
        """Scatter by index, with saturating FP8 conversion that preserves NaN.

        The pages are cloned before they are written: the reference runs on the shared
        inputs, and a call that wrote them would leave nothing to compare against. A
        token whose slot is ``-1`` writes nothing, and a row no token names keeps the
        value it was handed, which the caller's comparison reads back.
        """
        k_cache, v_cache = k_cache.clone(), v_cache.clone()
        written = (slot_mapping >= 0).nonzero().squeeze(1)
        rows = slot_mapping[written]
        for pages, new, scale in (
            (k_cache, k, k_scale),
            (v_cache, v, v_scale),
        ):
            flat = pages.view(-1, *pages.shape[2:])
            stored = new[written]
            if scale is not None:
                # Express saturation explicitly: some torch FP8 casts turn overflow
                # into NaN. torch.clamp preserves NaN while bounding other values.
                limit = torch.finfo(pages.dtype).max
                stored = (stored.float() / scale[0]).clamp(-limit, limit).to(pages.dtype)
            flat[rows] = stored
        return k_cache, v_cache

    def verification(self, *inputs):
        # The stored bytes are the whole result: a named row is written exactly and a row
        # no slot names must still hold what it held, so no tolerance is owed either way.
        return Exact(rtol=0, atol=0)


class PagedKVCacheWriteCall(CallWorkload, PagedKVCacheWriteWorkload):
    """The write manifest call, including the device-resident slots."""

    def __init__(self, call):
        CallWorkload.__init__(self, call)
        PagedKVCacheWriteWorkload.__init__(
            self,
            tokens=call.indices["N"],
            heads_kv=call.indices["H_kv"],
            dim=call.indices["D"],
            page_size=call.indices["PS"],
            num_pages=call.indices["NP"],
            dtype=getattr(torch, call.tensors["k"][1]),
            cache_dtype=getattr(torch, call.tensors["k_cache"][1]),
            slots=call.metadata_values("slot_mapping"),
        )

    gen_inputs = PagedKVCacheWriteWorkload.gen_inputs
