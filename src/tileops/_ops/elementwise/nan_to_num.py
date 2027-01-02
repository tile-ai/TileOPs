"""NanToNum op: replace NaN, +Inf, -Inf with specified values."""

from collections.abc import Mapping
from typing import ClassVar

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.elementwise._base import ELEMENTWISE, UnaryOp
from tileops.backend import Target
from tileops.contracts.elementwise import NanToNumCall, NanToNumFwdInterface


class NanToNumFwdOp(UnaryOp):
    """Replace NaN, +Inf and -Inf with the given values, as ``torch.nan_to_num``."""

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {ELEMENTWISE: NanToNumFwdInterface}
    _call_type = NanToNumCall

    def __init__(
        self,
        *,
        nan: float = 0.0,
        posinf: float | None = None,
        neginf: float | None = None,
        target: Target = None,
    ):
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            nan: Replacement for NaN (default 0.0).
            posinf: Replacement for +Inf. The default ``None`` resolves
                to the largest finite value representable in the element type of the
                call (matches ``torch.nan_to_num``). An explicit value outside
                that element type's finite range is stored as Inf, as torch does.
            neginf: Replacement for -Inf. The default ``None`` resolves
                to the smallest (most negative) finite value representable
                in the element type of the call.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for
                the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.nan = nan
        self.posinf = posinf
        self.neginf = neginf
        super().__init__(target=target)
