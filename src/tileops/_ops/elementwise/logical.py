"""Element-wise logical ops (output bool)."""

from tileops._ops.elementwise._base import _BinaryPredicateOp, _UnaryPredicateOp


class LogicalAndFwdOp(_BinaryPredicateOp):
    """Element-wise logical AND with broadcast using non-zero truthiness."""


class LogicalOrFwdOp(_BinaryPredicateOp):
    """Element-wise logical OR with broadcast using non-zero truthiness."""


class LogicalNotFwdOp(_UnaryPredicateOp):
    """Element-wise logical NOT with bool output."""
