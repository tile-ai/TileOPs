"""Element-wise bitwise ops."""

from tileops._ops.elementwise._base import BinaryOp, UnaryOp


class BitwiseAndFwdOp(BinaryOp):
    """Element-wise bitwise AND with broadcast: ``y = a & b``."""


class BitwiseOrFwdOp(BinaryOp):
    """Element-wise bitwise OR with broadcast: ``y = a | b``."""


class BitwiseXorFwdOp(BinaryOp):
    """Element-wise bitwise XOR with broadcast: ``y = a ^ b``."""


class BitwiseNotFwdOp(UnaryOp):
    """Element-wise bitwise NOT, ``~x``, for bool or integer inputs."""
