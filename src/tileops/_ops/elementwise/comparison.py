"""Element-wise comparison ops (output bool)."""

from tileops._kernels.elementwise import (
    AlwaysFalseFwdKernel,
    AlwaysTrueFwdKernel,
    EqBoolStorageFwdKernel,
    EqFwdKernel,
    GeBoolStorageFwdKernel,
    GeFwdKernel,
    GtBoolStorageFwdKernel,
    GtFwdKernel,
    IsfiniteFwdKernel,
    IsinfFwdKernel,
    IsnanFwdKernel,
    LeBoolStorageFwdKernel,
    LeFwdKernel,
    LtBoolStorageFwdKernel,
    LtFwdKernel,
    NeBoolStorageFwdKernel,
    NeFwdKernel,
)
from tileops._ops.elementwise._base import _BinaryPredicateOp, _UnaryPredicateOp


class EqFwdOp(_BinaryPredicateOp):
    """Element-wise equality with broadcast: y = (a == b)."""

    kernel_types = {"eq": EqFwdKernel, "eq_bool": EqBoolStorageFwdKernel}


class NeFwdOp(_BinaryPredicateOp):
    """Element-wise not-equal with broadcast: y = (a != b)."""

    kernel_types = {"ne": NeFwdKernel, "ne_bool": NeBoolStorageFwdKernel}


class GtFwdOp(_BinaryPredicateOp):
    """Element-wise greater-than with broadcast: y = (a > b)."""

    kernel_types = {"gt": GtFwdKernel, "gt_bool": GtBoolStorageFwdKernel}


class LtFwdOp(_BinaryPredicateOp):
    """Element-wise less-than with broadcast: y = (a < b)."""

    kernel_types = {"lt": LtFwdKernel, "lt_bool": LtBoolStorageFwdKernel}


class GeFwdOp(_BinaryPredicateOp):
    """Element-wise greater-equal with broadcast: y = (a >= b)."""

    kernel_types = {"ge": GeFwdKernel, "ge_bool": GeBoolStorageFwdKernel}


class LeFwdOp(_BinaryPredicateOp):
    """Element-wise less-equal with broadcast: y = (a <= b)."""

    kernel_types = {"le": LeFwdKernel, "le_bool": LeBoolStorageFwdKernel}


class IsnanFwdOp(_UnaryPredicateOp):
    """Element-wise isnan with bool output.

    Always False on integer / bool input (no NaN representation in those
    dtypes).
    """

    kernel_types = {"isnan": IsnanFwdKernel, "isnan_exact": AlwaysFalseFwdKernel}


class IsinfFwdOp(_UnaryPredicateOp):
    """Element-wise isinf with bool output.

    Always False on integer / bool input (no Inf representation in those
    dtypes).
    """

    kernel_types = {"isinf": IsinfFwdKernel, "isinf_exact": AlwaysFalseFwdKernel}


class IsfiniteFwdOp(_UnaryPredicateOp):
    """Element-wise isfinite with bool output.

    Always True on integer / bool input (every value in those dtypes is
    finite).
    """

    kernel_types = {"isfinite": IsfiniteFwdKernel, "isfinite_exact": AlwaysTrueFwdKernel}
