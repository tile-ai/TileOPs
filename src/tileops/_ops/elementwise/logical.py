"""Element-wise logical ops (output bool)."""

from tileops._kernels.elementwise import (
    LogicalAndBoolStorageFwdKernel,
    LogicalAndFwdKernel,
    LogicalNotBoolStorageFwdKernel,
    LogicalNotFwdKernel,
    LogicalOrBoolStorageFwdKernel,
    LogicalOrFwdKernel,
)
from tileops._ops.elementwise._base import _BinaryPredicateOp, _UnaryPredicateOp


class LogicalAndFwdOp(_BinaryPredicateOp):
    """Element-wise logical AND with broadcast using non-zero truthiness."""

    kernel_types = {
        "logical_and": LogicalAndFwdKernel,
        "logical_and_bool": LogicalAndBoolStorageFwdKernel,
    }


class LogicalOrFwdOp(_BinaryPredicateOp):
    """Element-wise logical OR with broadcast using non-zero truthiness."""

    kernel_types = {
        "logical_or": LogicalOrFwdKernel,
        "logical_or_bool": LogicalOrBoolStorageFwdKernel,
    }


class LogicalNotFwdOp(_UnaryPredicateOp):
    """Element-wise logical NOT with bool output."""

    kernel_types = {
        "logical_not": LogicalNotFwdKernel,
        "logical_not_bool": LogicalNotBoolStorageFwdKernel,
    }
