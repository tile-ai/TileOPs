"""Workload definitions for the MHA paged decode op."""

from dataclasses import dataclass

import torch

from tileops.validation.workloads.attention.paged_kv_cache import (
    make_fragmented_block_table,
    request_rows,
)
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import Custom, reference_tolerance
from tileops.validation.workloads.workload_base import CallWorkload, WorkloadBase


@dataclass(eq=False)
class MHADecodePagedWorkload(WorkloadBase):
    batch: int
    heads: int
    seqlen_q: int
    seqlen_kv: int
    dim: int
    page_size: int
    is_causal: bool
    dtype: torch.dtype

    def gen_inputs(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_pages = self.seqlen_kv // self.page_size
        cache_seqlens = torch.full(
            (self.batch,), self.seqlen_kv, dtype=torch.int32, device=run_device()
        )
        q = torch.randn(
            self.batch, self.seqlen_q, self.heads, self.dim, device=run_device(), dtype=self.dtype
        )
        k_cache = torch.randn(
            self.seqlen_kv, self.heads, self.dim, device=run_device(), dtype=self.dtype
        )
        v_cache = torch.randn(
            self.seqlen_kv, self.heads, self.dim, device=run_device(), dtype=self.dtype
        )
        block_table = make_fragmented_block_table(self.batch, num_pages, num_pages)
        return q, k_cache, v_cache, block_table, cache_seqlens

    def ref_program(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        """Reassemble paged K/V to logical layout per batch, then attend.

        A causal query ``i`` sees the keys up to position ``i + kv_len - seqlen_q``; a query
        that sees no key outputs zeros.
        """
        seqlen_q, dim = q.shape[1], q.shape[-1]
        outputs = []
        for b in range(q.shape[0]):
            kv_len = int(cache_seqlens[b])
            k_b, v_b = (
                request_rows(cache, block_table[b], self.page_size, kv_len).float().transpose(0, 1)
                for cache in (k_cache, v_cache)
            )
            scores = q[b].float().transpose(0, 1) @ k_b.transpose(1, 2) * dim**-0.5
            if self.is_causal:
                last_key = torch.arange(seqlen_q, device=q.device)[:, None] + kv_len - seqlen_q
                visible = torch.arange(kv_len, device=q.device) <= last_key
                scores = scores.masked_fill(~visible, float("-inf"))
            probs = scores.softmax(-1).nan_to_num(0.0)
            outputs.append((probs @ v_b).transpose(0, 1).to(q.dtype))
        return torch.stack(outputs)

    def verification(self, *inputs):
        # Weights rounded to bfloat16 for the value product leave the output one ulp off; the
        # bound is that ulp plus half an ulp of 1.0, which still rejects two.
        if inputs[0].dtype == torch.bfloat16:
            tolerance = {"atol": 2**-8, "rtol": 2**-7}
        else:
            tolerance = reference_tolerance(inputs[0].dtype)

        def validate(got, expected):
            torch.testing.assert_close(got, expected, **tolerance)
            cosine = torch.nn.functional.cosine_similarity(
                got.reshape(self.batch, -1), expected.reshape(self.batch, -1), dim=-1
            )
            assert cosine.min() > 0.99

        return Custom(validate, "attention values and cosine agreement")


class MHADecodePagedCall(CallWorkload, MHADecodePagedWorkload):
    """A manifest call of MHAPagedFwdOp."""

    def __init__(self, call) -> None:
        CallWorkload.__init__(self, call)
        indices, params = call.indices, call.params
        MHADecodePagedWorkload.__init__(
            self,
            indices["B"],
            indices["H"],
            indices["S_q"],
            indices["N_kv"],
            indices["D"],
            params["page_size"],
            params["is_causal"],
            getattr(torch, indices["T"]),
        )
