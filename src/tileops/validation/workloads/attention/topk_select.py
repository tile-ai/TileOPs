from dataclasses import dataclass

import torch

from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import Custom
from tileops.validation.workloads.workload_base import CallWorkload, WorkloadBase


def _per_row(offset: int | torch.Tensor) -> int | torch.Tensor:
    """``offset`` broadcast over ``[B, S, S_kv or top_k, G]``: an ``int`` as it is, a
    per-batch tensor along the batch axis."""
    return offset.view(-1, 1, 1, 1) if isinstance(offset, torch.Tensor) else offset


@dataclass(eq=False)
class TopKSelectWorkload(WorkloadBase):
    batch: int
    seq_len: int
    seq_len_kv: int
    kv_group: int
    topk: int
    in_dtype: torch.dtype
    out_dtype: torch.dtype
    fill_value: int | None = None
    pool_size: int = 1
    tail_align: int | None = None

    def fill(self, seq_len_kv: int) -> int:
        """The index of an unselected slot for scores over *seq_len_kv* keys."""
        return seq_len_kv * self.pool_size if self.fill_value is None else self.fill_value

    def gen_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = torch.randn(
            self.batch,
            self.seq_len,
            self.seq_len_kv,
            self.kv_group,
            dtype=self.in_dtype,
            device=run_device(),
        )
        starts = torch.zeros(self.batch, self.seq_len, dtype=self.out_dtype, device=run_device())
        ends = torch.full_like(starts, self.seq_len_kv)
        return logits, starts, ends

    def ref_program(
        self,
        logits: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        offset: int | torch.Tensor = 0,
        tail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positions = torch.arange(logits.shape[2], device=logits.device)[None, None, :, None]
        valid = (positions >= starts[:, :, None, None]) & (positions < ends[:, :, None, None])
        masked = logits.masked_fill(~valid, -float("inf"))
        selected = min(self.topk, logits.shape[2])
        fill = self.fill(logits.shape[2])
        indexes = torch.topk(masked, selected, dim=2).indices
        in_window = valid.expand_as(logits).gather(2, indexes)
        # [B, S, k, G, pool_size], the positions each selected key stands for.
        members = torch.arange(self.pool_size, device=logits.device)
        positions = indexes[..., None] * self.pool_size + members
        shift = _per_row(offset)
        shift = shift[..., None] if isinstance(shift, torch.Tensor) else shift
        indexes = torch.where(in_window[..., None], positions + shift, fill)
        indexes = indexes.permute(0, 1, 3, 2, 4).flatten(-2)
        indexes = torch.nn.functional.pad(
            indexes, (0, (self.topk - selected) * self.pool_size), value=fill
        ).to(self.out_dtype)
        if tail is not None:
            indexes = self.place_tail(indexes, starts, ends, tail)
        return indexes

    def group_tail(self, tail: torch.Tensor) -> torch.Tensor:
        """``tail``, ``[B, S, *R]``, as each group's tail entries, ``[B, S, G, prod(R)]``."""
        rows = tail.reshape(self.batch, self.seq_len, 1, -1)
        return rows.expand(-1, -1, self.kv_group, -1)

    def tail_start(self, starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        """The entry each row's tail starts at, ``[B, S, 1, 1]``: after all ``topk *
        pool_size`` entries, or with ``tail_align`` on the first multiple of it at or past a
        short window's selected positions."""
        width = self.topk * self.pool_size
        if self.tail_align is None:
            return torch.full((*starts.shape, 1, 1), width, device=starts.device)
        selected = (ends.long() - starts.long()).clamp(0, self.topk) * self.pool_size
        aligned = -(-selected // self.tail_align) * self.tail_align
        return aligned.clamp(max=width)[:, :, None, None]

    def tail_source(self, starts: torch.Tensor, ends: torch.Tensor, tail_len: int) -> torch.Tensor:
        """The gather map, ``[B, S, 1, topk * pool_size + tail_len]``, that takes the tail
        appended after all ``topk * pool_size`` entries to each row's ``tail_start``, the
        entries from there moved past it."""
        width = self.topk * self.pool_size
        n = self.tail_start(starts, ends)
        slot = torch.arange(width + tail_len, device=starts.device)
        return torch.where(
            slot < n,
            slot,
            torch.where(slot < n + tail_len, width + slot - n, slot - tail_len),
        )

    def place_tail(
        self, indexes: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, tail: torch.Tensor
    ) -> torch.Tensor:
        """``indexes`` (``[B, S, G, topk * pool_size]``, selected positions then fills) with
        ``tail`` at each row's ``tail_start``, the entries from there moved past it."""
        tails = self.group_tail(tail)
        full = torch.cat((indexes, tails), -1)
        if self.tail_align is None:
            return full
        source = self.tail_source(starts, ends, tails.shape[-1])
        return full.gather(-1, source.expand_as(full))

    def split_tail(
        self, indexes: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, tail_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The inverse of ``place_tail``: each row's ``topk * pool_size`` selected and filled
        slots, and its ``tail_len`` tail entries."""
        width = indexes.shape[-1] - tail_len
        n = self.tail_start(starts, ends)
        slot = torch.arange(width, device=indexes.device)
        selected = torch.where(slot < n, slot, slot + tail_len)
        tails = n + torch.arange(tail_len, device=indexes.device)
        lead = indexes.shape[:-1]
        return (
            indexes.gather(-1, selected.expand(*lead, width)),
            indexes.gather(-1, tails.expand(*lead, tail_len)),
        )

    def verification(self, *inputs):
        def validate(got, expected):
            assert got.shape == expected.shape and got.dtype == expected.dtype
            scores, starts, ends, *options = inputs
            offset = options[0] if options else 0
            tail = options[1] if len(options) > 1 else None
            if tail is not None:
                tail_len = got.shape[-1] - self.topk * self.pool_size
                got, got_tail = self.split_tail(got, starts, ends, tail_len)
                assert torch.equal(got_tail, self.group_tail(tail))
                expected, _ = self.split_tail(expected, starts, ends, tail_len)
            seq_len_kv = scores.shape[2]
            fill = self.fill(seq_len_kv)
            shift = _per_row(offset)
            if self.pool_size > 1:
                # Each slot holds its pool's positions in order, or fills; compare the pools.
                members = torch.arange(self.pool_size, device=got.device)

                def pools(indices):
                    slots = indices.unflatten(-1, (self.topk, self.pool_size))
                    first = slots[..., 0] - shift
                    filled = (slots == fill).all(-1)
                    whole = (slots - slots[..., :1] == members).all(-1)
                    assert (filled | (whole & (first % self.pool_size == 0))).all()
                    return torch.where(filled, -1, first // self.pool_size)

                got, expected, fill, shift = pools(got), pools(expected), -1, 0
            padding = got == fill
            got = torch.where(padding, got, got - shift)
            expected = torch.where(expected == fill, expected, expected - shift)
            assert (
                padding | ((got >= starts[:, :, None, None]) & (got < ends[:, :, None, None]))
            ).all()
            assert torch.equal(padding.sum(-1), (expected == fill).sum(-1))
            ordered = got.sort(-1).values
            assert ((ordered[..., 1:] != ordered[..., :-1]) | (ordered[..., 1:] == fill)).all(), (
                "duplicate selected index"
            )
            # A filled slot reads the -inf past the last score.
            scores = torch.nn.functional.pad(scores.movedim(2, -1), (0, 1), value=-float("inf"))

            def picked(indices):
                indices = indices.masked_fill(indices == fill, seq_len_kv).long()
                return scores.gather(-1, indices).sort(-1).values

            torch.testing.assert_close(picked(got), picked(expected), rtol=0, atol=0)

        return Custom(validate, "selected values, unique indices and exact padding")


class TopKSelectCall(CallWorkload, TopKSelectWorkload):
    """A manifest call of TopKSelectFwdOp; the row's generators give the windows."""

    def __init__(self, call) -> None:
        CallWorkload.__init__(self, call)
        indices = call.indices
        TopKSelectWorkload.__init__(
            self,
            indices["B"],
            indices["S"],
            indices["S_kv"],
            indices["G"],
            indices["top_k"],
            torch.float32,
            torch.int32,
            call.params["fill_value"],
            call.params["pool_size"],
            call.params["tail_align"],
        )
