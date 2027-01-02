"""FP32 ReLU head scores of the same BF16 queries and keys, with per-query windows."""

import torch

from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import Custom, Exact, NegativeControl
from tileops.validation.workloads.workload_base import CallWorkload, WorkloadBase


class ReLUIndexScoresWorkload(WorkloadBase):
    """Unscaled scores from Qwen's compressed-key indexer, before top-k selection."""

    def __init__(self, batch=1, queries=1, heads=4, dim=128, keys=1032):
        self.batch, self.queries, self.heads, self.dim, self.keys = batch, queries, heads, dim, keys

    def gen_inputs(self):
        b, s, h, d, n = self.batch, self.queries, self.heads, self.dim, self.keys
        q = self.randn((b, s, h, d), "q", torch.bfloat16)
        k = self.randn((b, n, d), "k", torch.bfloat16)
        starts = torch.zeros((b, s), dtype=torch.int32, device=run_device())
        ends = torch.full((b, s), n, dtype=torch.int32, device=run_device())
        return q, k, starts, ends

    def ref_program(self, q, k, starts, ends, head_weights=None):
        scores = torch.einsum("bshd,bnd->bshn", q.float(), k.float()).relu()
        if head_weights is not None:
            scores = scores * head_weights[..., None]
        scores = scores.sum(dim=2)
        columns = torch.arange(k.shape[1], device=k.device)
        live = (columns >= starts[..., None]) & (columns < ends[..., None])
        return scores.masked_fill(~live, float("-inf"))

    def verification(self, q, k, starts, ends, head_weights=None):
        if head_weights is None:
            return Exact()

        def validate(got, expected):
            assert (got.shape, got.dtype, got.device) == (
                expected.shape,
                expected.dtype,
                expected.device,
            )
            # Signed weights cancel, so a score near 0 still rounds with its terms' magnitude.
            # Each side sums D products, weighs them, then sums H heads in float32 in its own
            # order, within (D + H) roundings of eps / 2 of the absolute terms.
            gamma = (q.shape[-1] + q.shape[2]) * torch.finfo(torch.float32).eps
            masked = expected == float("-inf")
            assert torch.equal(got == float("-inf"), masked)
            for first in range(0, q.shape[1], 256):
                rows = slice(first, first + 256)
                terms = torch.einsum("bshd,bnd->bshn", q[:, rows].float().abs(), k.float().abs())
                bound = gamma * (terms * head_weights[:, rows, :, None].abs()).sum(dim=2)
                error = (got[:, rows] - expected[:, rows]).abs()
                assert (error <= bound).logical_or_(masked[:, rows]).all(), first

        # The unweighted head sum must fail the bound.
        unweighted = NegativeControl("head-weights-dropped", lambda ref, args: ref(*args[:4]))
        return Custom(
            validate, "weighted scores within a float32 summation bound", controls=(unweighted,)
        )


class ReLUIndexScoresCall(CallWorkload, ReLUIndexScoresWorkload):
    """Manifest inputs and the same independent FP32 score reference."""

    def __init__(self, call):
        CallWorkload.__init__(self, call)


class ReLUIndexScoresWideOffsetsWorkload(ReLUIndexScoresWorkload):
    """Row-constant integer vectors give an exact oracle without a large FP32 contraction."""

    def gen_inputs(self):
        b, s, h, d, n = self.batch, self.queries, self.heads, self.dim, self.keys
        device = run_device()
        batches = torch.arange(b, device=device)[:, None]
        q_rows = ((torch.arange(s, device=device)[None, :] + batches) % 5 - 2).to(torch.bfloat16)
        k_rows = ((torch.arange(n, device=device)[None, :] + batches) % 3 + 1).to(torch.bfloat16)
        if s == 1:
            q_rows = (batches + 1).to(torch.bfloat16)
        q = q_rows[:, :, None, None].expand(b, s, h, d).contiguous()
        k = k_rows[:, :, None].expand(b, n, d).contiguous()
        # Shifted short windows reach keys near the end of each batch's storage.
        starts = (
            (torch.arange(s, device=device)[None, :] % 2 * max(0, n - 2))
            .expand(b, s)
            .int()
            .contiguous()
        )
        ends = (starts + min(2, n)).contiguous()
        # With one query, read the final key rows as well as write the final output tile.
        if s == 1:
            starts.fill_(max(0, n - 2))
            ends.fill_(n)
        return q, k, starts, ends

    def ref_program(self, q, k, starts, ends):
        # Every channel in a row has the same small integer; these products and sums are exact.
        q_rows, k_rows = q[:, :, 0, 0].float(), k[:, :, 0].float()
        scores = (q_rows[:, :, None] * k_rows[:, None, :] * q.shape[-1]).relu_()
        scores.mul_(q.shape[2])
        columns = torch.arange(k.shape[1], device=k.device)
        for b in range(q.shape[0]):
            for first in range(0, q.shape[1], 64):
                last = first + 64
                live = (columns >= starts[b, first:last, None]) & (
                    columns < ends[b, first:last, None]
                )
                scores[b, first:last].masked_fill_(~live, float("-inf"))
        return scores

    def verification(self, *inputs):
        def validate(got, expected):
            assert (got.shape, got.dtype, got.device) == (
                expected.shape,
                expected.dtype,
                expected.device,
            )
            # Check every element with bounded temporary memory, including all masked stores.
            actual, reference = got.flatten(), expected.flatten()
            for first in range(0, actual.numel(), 1 << 20):
                last = first + (1 << 20)
                assert torch.equal(actual[first:last], reference[first:last]), first

        return Custom(validate, "exact integer row scores and every masked slot, checked in chunks")
