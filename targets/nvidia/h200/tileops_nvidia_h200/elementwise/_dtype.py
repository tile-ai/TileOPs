"""Dtype and scalar coercion helpers for elementwise kernels."""

import math

import tilelang.language as T
import torch

# Bool has no vectorised CUDA type, so a bool result is stored one byte per element.
BOOL_STORAGE_DTYPE = "int8"


BITWISE_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
INT_DTYPES = BITWISE_DTYPES[1:]
FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
BINARY_FULL_DTYPES = BITWISE_DTYPES + FLOAT_DTYPES
BINARY_NO_BOOL_DTYPES = tuple(dt for dt in BINARY_FULL_DTYPES if dt is not torch.bool)


def log_for_output_precision(value, wide):
    """Return ``log(wide)`` computed to the precision *value*'s dtype can keep."""
    return T.log(wide) if value.dtype == "float32" else T.__log(wide)


def log1p_for_output_precision(value, wide):
    """Return ``log(1 + wide)`` computed to the precision *value*'s dtype can keep.

    A float32 ``1 + wide`` rounds a small *wide* away, which every dtype can hold.
    """
    if value.dtype == "float32":
        return T.log1p(wide)
    one = T.cast(1.0, "float32")
    return _small_or(wide, -0.5, log_for_output_precision(value, one + wide))


def expm1_for_output_precision(value, wide):
    """Return ``exp(wide) - 1`` computed to the precision *value*'s dtype can keep."""
    one = T.cast(1.0, "float32")
    if value.dtype == "float32":
        # exp(x) - 1 = tanh(x / 2) (exp(x) + 1), which subtracts nothing; below 2**-24 it is x,
        # whose half a subnormal x cannot hold.
        product = T.tanh(wide * T.cast(0.5, "float32")) * (T.exp(wide) + one)
        return T.if_then_else(T.abs(wide) < T.cast(2.0**-24, "float32"), wide, product)
    return _small_or(wide, 0.5, T.exp(wide) - one)


def _small_or(wide, second, otherwise):
    """``wide + second * wide**2`` where ``|wide| < 2**-8``, else *otherwise*. Either series
    is within 2**-17 of its function there, and past it a float32 ``1 + wide`` is as close."""
    series = wide * (T.cast(1.0, "float32") + T.cast(second, "float32") * wide)
    return T.if_then_else(T.abs(wide) < T.cast(2.0**-8, "float32"), series, otherwise)


def dtype_refusal(supported, dtype) -> str | None:
    """``None`` where *supported* holds *dtype*, else the refusal that names what it holds."""
    if dtype in supported:
        return None
    return f"serves dtypes [{', '.join(str(dt) for dt in supported)}], not {dtype}"


def clamp_to_dtype_range(value, dtype: torch.dtype):
    """Normalize *value* into the storage representation of *dtype*."""
    if dtype == torch.bool:
        return 1 if bool(value) else 0
    if dtype in BITWISE_DTYPES:
        if isinstance(value, float) and math.isinf(value):
            iinfo = torch.iinfo(dtype)
            return iinfo.max if value > 0 else iinfo.min
        if (
            dtype == torch.uint8
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value < 0
        ):
            return value & 0xFF
        return int(value)
    fvalue = float(value)
    if math.isnan(fvalue):
        return fvalue
    finfo = torch.finfo(dtype)
    if math.isinf(fvalue):
        return fvalue
    return max(finfo.min, min(finfo.max, fvalue))
