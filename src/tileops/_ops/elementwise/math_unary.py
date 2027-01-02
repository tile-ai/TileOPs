"""Unary math elementwise ops (exp/log/sqrt/abs/neg/round/etc.)."""

from collections.abc import Mapping
from typing import ClassVar

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.elementwise._base import ELEMENTWISE, UnaryOp
from tileops.backend import Target
from tileops.contracts.elementwise import (
    ReciprocalFwdInterface,
    RoundCall,
    RoundFwdInterface,
)


class ExpFwdOp(UnaryOp):
    """Element-wise ``exp(x)``."""


class LogFwdOp(UnaryOp):
    """Element-wise ``log(x)``."""


class SqrtFwdOp(UnaryOp):
    """Element-wise ``sqrt(x)``."""


class RsqrtFwdOp(UnaryOp):
    """Element-wise ``1 / sqrt(x)``."""


class AbsFwdOp(UnaryOp):
    """Element-wise ``|x|``."""


class NegFwdOp(UnaryOp):
    """Element-wise ``-x``."""


class ReciprocalFwdOp(UnaryOp):
    """Element-wise ``1 / x``.

    An integral input gives a float32 output, as ``torch.reciprocal`` promotes it; a
    floating input keeps its dtype. A float16 or bfloat16 result equals
    ``torch.reciprocal``'s bit for bit at every input.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: ReciprocalFwdInterface
    }


class SignFwdOp(UnaryOp):
    """Element-wise ``sign(x)``: -1, 0 or +1."""


class SinFwdOp(UnaryOp):
    """Element-wise ``sin(x)``."""


class CosFwdOp(UnaryOp):
    """Element-wise ``cos(x)``."""


class FloorFwdOp(UnaryOp):
    """Element-wise ``floor(x)``."""


class CeilFwdOp(UnaryOp):
    """Element-wise ``ceil(x)``."""


class RoundFwdOp(UnaryOp):
    """Element-wise ``round(x)``, half to even, to ``decimals`` decimal places, as ``torch.round``."""

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {ELEMENTWISE: RoundFwdInterface}
    _call_type = RoundCall

    def __init__(
        self,
        *,
        decimals: int = 0,
        target: Target = None,
    ):
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            decimals: Number of decimal places to round to (default 0).
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.decimals = decimals
        super().__init__(target=target)


class TruncFwdOp(UnaryOp):
    """Element-wise ``trunc(x)``."""


class ErfFwdOp(UnaryOp):
    """Element-wise ``erf(x)``.

    On float16 and bfloat16 the error function is evaluated as a polynomial that
    saturates to exactly +/-1; its worst case over the real line is 1.7e-5, an
    order below half a float16 ulp at 1.0. float32 keeps ``erff``.
    """


class Log1pFwdOp(UnaryOp):
    """Element-wise ``log(1 + x)``."""


class Expm1FwdOp(UnaryOp):
    """Element-wise ``exp(x) - 1``."""
