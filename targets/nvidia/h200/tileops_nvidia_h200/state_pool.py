"""Where a kernel finds a sequence's state: in batch order, or in its slot of a state pool."""

import tilelang.language as T
import torch

__all__ = ["history_argument", "state_pool_type", "state_row"]


def state_row(slots, row, history=None):
    """The row of a state tensor that holds *row*'s state: its slot of a pool, else *row*.

    A slot is widened to int64: a pool's flat offsets pass int32 well within one GPU's
    memory. Without a pool the row is returned unchanged, so a kernel that calls this at each
    use site and is built without a pool generates no new local.

    A slot of -1 reads and writes nothing: TileLang guards each global access whose index it
    cannot bound with ``0 <= slot < pool``.
    Pass *history* only for loads. A fresh sequence then reads zero even when
    its destination slot still contains a previous request's state.
    """
    if slots is None:
        return row
    slot = T.cast(slots[row], "int64")
    return slot if history is None else T.if_then_else(history[row] != 0, slot, T.int64(-1))


def history_argument(slots, history):
    """The launch argument a program declares for *history*. A program built without one never
    reads it, so *slots* stands in for an absent mask."""
    return slots if history is None else history.view(torch.uint8)


def state_pool_type(shape, dtype, slot_stride):
    """A four-dimensional pool of packed states, with optional padding between slots."""
    if not slot_stride:
        return T.Tensor(shape, dtype)
    return T.StridedTensor(shape, (slot_stride, shape[2] * shape[3], shape[3], 1), dtype)
