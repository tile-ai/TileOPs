"""Element-wise comparison ops (output bool)."""

from tileops._ops.elementwise._base import _BinaryPredicateOp, _UnaryPredicateOp


class EqFwdOp(_BinaryPredicateOp):
    """Element-wise equality with broadcast: ``y = (a == b)``."""


class NeFwdOp(_BinaryPredicateOp):
    """Element-wise not-equal with broadcast: ``y = (a != b)``."""


class GtFwdOp(_BinaryPredicateOp):
    """Element-wise greater-than with broadcast: ``y = (a > b)``."""


class LtFwdOp(_BinaryPredicateOp):
    """Element-wise less-than with broadcast: ``y = (a < b)``."""


class GeFwdOp(_BinaryPredicateOp):
    """Element-wise greater-equal with broadcast: ``y = (a >= b)``."""


class LeFwdOp(_BinaryPredicateOp):
    """Element-wise less-equal with broadcast: ``y = (a <= b)``."""


class IsnanFwdOp(_UnaryPredicateOp):
    """Element-wise isnan with bool output.

    Always False on integer / bool input (no NaN representation in those
    dtypes).
    """


class IsinfFwdOp(_UnaryPredicateOp):
    """Element-wise isinf with bool output.

    Always False on integer / bool input (no Inf representation in those
    dtypes).
    """


class IsfiniteFwdOp(_UnaryPredicateOp):
    """Element-wise isfinite with bool output.

    Always True on integer / bool input (every value in those dtypes is
    finite).
    """
