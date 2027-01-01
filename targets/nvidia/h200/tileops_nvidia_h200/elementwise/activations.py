"""Activation kernels, parameter-free and parametric, plus the fused gated forms."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Entry
from tileops.contracts.elementwise import (
    BoundedUnaryFwdInterface,
    BoundsCall,
    ELUCall,
    ELUFwdInterface,
    GELUAndMulCall,
    GELUCall,
    LeakyReLUCall,
    LeakyReLUFwdInterface,
    SiLUAndMulCall,
    SiLUAndMulFwdInterface,
    SoftplusCall,
    SoftplusFwdInterface,
    UnaryElementwiseFwdInterface,
)
from tileops_nvidia_h200.elementwise._base import (
    FloatUnaryKernel,
    FusedGatedKernel,
    MultiInputElementwiseKernel,
    ScalarParamUnaryKernel,
)
from tileops_nvidia_h200.elementwise._division import (
    approx_fdiv,
    quartered_fdiv,
    refined_reciprocal,
)
from tileops_nvidia_h200.elementwise._dtype import FLOAT_DTYPES, log_for_output_precision
from tileops_nvidia_h200.elementwise._erf import gelu
from tileops_nvidia_h200.elementwise._nan import nan_max, nan_min

__all__ = [
    "ELUFwdKernel",
    "GELUAndMulFwdKernel",
    "GELUFwdKernel",
    "GELUTanhAndMulFwdKernel",
    "GELUTanhFwdKernel",
    "HardsigmoidFwdKernel",
    "HardswishFwdKernel",
    "HardtanhFwdKernel",
    "LeakyReLUFwdKernel",
    "MishFwdKernel",
    "ReLUFwdKernel",
    "SELUFwdKernel",
    "SiLUAndMulFwdKernel",
    "SiLUFwdKernel",
    "SigmoidFwdKernel",
    "SoftplusFwdKernel",
    "TanhFwdKernel",
]

# sqrt(2/pi) and the cubic coefficient of torch's tanh-approximate GELU, which the plain and
# the gated tanh-GELU kernels must both match.
_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_TANH_COEFF = 0.044715


def _gelu_tanh(x_f32):
    """torch's tanh-approximate GELU of a float32 *x_f32*, through ``tanhf``."""
    sqrt_2_over_pi = T.cast(_SQRT_2_OVER_PI, "float32")
    coeff = T.cast(_GELU_TANH_COEFF, "float32")
    half = T.cast(0.5, "float32")
    one = T.cast(1.0, "float32")
    inner = sqrt_2_over_pi * (x_f32 + coeff * x_f32 * x_f32 * x_f32)
    return half * x_f32 * (one + T.tanh(inner))


def _approx_exp2(exponent):
    """exp2 of a float32 *exponent* without ``exp2f``'s subnormal guard (``approx_math.h``)."""
    return T.call_extern("float32", "tileops::approx_exp2", exponent)


def silu(x, float16_divide):
    """x / (1 + exp2(-x * log2 e)), in fp32: :func:`_wide_silu` of *x* widened."""
    return _wide_silu(T.cast(x, "float32"), str(x.dtype), float16_divide)


def _wide_silu(wide, dtype, float16_divide):
    """wide / (1 + exp2(-wide * log2 e)) of a float32 *wide* whose result rounds to *dtype*.

    16-bit results skip the IEEE divide and ``exp2f``'s subnormal guard: a flushed
    subnormal vanishes when added to 1. bfloat16 divides with ``quartered_fdiv``,
    float16 with *float16_divide*.
    """
    one = T.cast(1.0, "float32")
    exponent = -wide * T.cast(LOG2E, "float32")
    if dtype == "float32":
        return wide / (one + T.exp2(exponent))
    den = one + _approx_exp2(exponent)
    if dtype == "bfloat16":
        return quartered_fdiv(wide, den)
    return float16_divide(wide, den)


def silu_and_mul(gate, value, dtype, limit):
    """silu(gate) * value in fp32, for a result rounded to *dtype*; a positive *limit* first
    clamps the gate to at most it and the value to within plus or minus it, keeping NaN."""
    g = T.cast(gate, "float32")
    u = T.cast(value, "float32")
    if limit > 0:
        hi = T.cast(limit, "float32")
        g = T.if_then_else(T.isnan(g), g, T.min(g, hi))
        u = T.if_then_else(T.isnan(u), u, T.min(T.max(u, -hi), hi))
    return _wide_silu(g, dtype, quartered_fdiv) * u


def _approximate_refusal(call, approximate: str, form: str) -> str | None:
    """The refusal of a GELU kernel that evaluates *form*, the ``approximate`` it names."""
    if call.approximate != approximate:
        return f"evaluates {form}, not approximate={call.approximate!r}"
    return None


class ReLUFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """ReLU: y = max(x, 0), NaN where x is NaN."""

    @staticmethod
    def op_func(x):
        # Preserve NaN and the sign of zero, as torch's relu does.
        return T.if_then_else(x < T.cast(0, x.dtype), T.cast(0, x.dtype), x)


class GELUFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise GELU using the standard erf formulation."""

    BYTES_PER_THREAD = 32
    # The erf body costs more than its access, so a row the shrink reaches keeps two
    # elements a thread instead of four.
    MIN_NUM_PER_THREAD = 2
    # nvcc compiles the erf body past 32 registers at the larger elements-a-thread settings.
    FULL_OCCUPANCY = True

    @classmethod
    def refusal(cls, call: GELUCall) -> str | None:
        return _approximate_refusal(call, "none", "the erf form") or super().refusal(call)

    @staticmethod
    def op_func(x):
        return gelu(x, x.dtype)


class GELUTanhFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise GELU, ``torch.nn.functional.gelu(x, approximate='tanh')``."""

    # nvcc compiles the tanh body past 32 registers at the larger elements-a-thread settings.
    FULL_OCCUPANCY = True

    @classmethod
    def refusal(cls, call: GELUCall) -> str | None:
        return _approximate_refusal(call, "tanh", "the tanh approximation") or super().refusal(call)

    @staticmethod
    def op_func(x):
        return _gelu_tanh(T.cast(x, "float32"))


class SiLUFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise SiLU (Swish): x * sigmoid(x)."""

    CSRC_HEADERS = ("approx_math.h",)

    def __init__(self, dtype):
        # The float32 body's IEEE divide costs more than its loads; more blocks hide it.
        if dtype == torch.float32:
            self.MIN_NUM_PER_THREAD = 2
        super().__init__(dtype)

    @staticmethod
    def op_func(x):
        # float16 divides with ``approx_fdiv``: its zero past a divisor of ``2**126`` is
        # the float16 result there.
        return silu(x, approx_fdiv)


class SigmoidFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise sigmoid(x)."""

    CSRC_HEADERS = ("approx_math.h",)

    BYTES_PER_THREAD = 32

    def _bytes_per_thread(self, n: int) -> int:
        """Two 16-byte vectors a thread; one for float32 once its input exceeds L2.

        Why: a smaller input stays in L2 between calls, where two run faster.
        """
        size = n * self.dtype.itemsize
        one = self.dtype == torch.float32 and size > self.build_target.l2_bytes
        return 16 if one else self.BYTES_PER_THREAD

    @staticmethod
    def op_func(x):
        """1 / (1 + exp2(-x * log2 e)), in fp32.

        bfloat16 and float32 skip ``exp2f``'s subnormal guard, since a flushed subnormal
        vanishes when added to 1, and divide with ``quartered_fdiv``. float16 takes
        ``refined_reciprocal``, which rounds to torch's value at every float16 input.
        """
        one = T.cast(1.0, "float32")
        exponent = -T.cast(x, "float32") * T.cast(LOG2E, "float32")
        if str(x.dtype) == "float16":
            return refined_reciprocal(one + T.exp2(exponent))
        return quartered_fdiv(one, one + _approx_exp2(exponent))


class TanhFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise tanh(x)."""

    BYTES_PER_THREAD = 32

    @property
    def FULL_OCCUPANCY(self) -> bool:
        """Whether the program holds nvcc to the full-occupancy register budget.

        Why: a 16-bit thread holds twice the elements of a float32 thread at the same
        bytes a thread, and nvcc gives its ``tanhf`` evaluations more than 32 registers;
        a float32 program stays within the budget without the request.
        """
        return self.dtype != torch.float32

    @staticmethod
    def op_func(x):
        return T.tanh(T.cast(x, "float32"))


class HardswishFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise HardSwish: x * clamp(x + 3, 0, 6) * (1 / 6).

    Scaling by the reciprocal is what ``torch.nn.functional.hardswish`` does, so
    finite inputs come out bit-identical to it; dividing by 6 lowers to
    ``div.rn.f32``.
    """

    @staticmethod
    def op_func(x):
        three = T.cast(3.0, "float32")
        six = T.cast(6.0, "float32")
        zero = T.cast(0.0, "float32")
        one_sixth = T.cast(1.0 / 6.0, "float32")
        clamped = T.min(T.max(x + three, zero), six)
        return x * clamped * one_sixth


class HardsigmoidFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise HardSigmoid: clamp(x + 3, 0, 6) * (1 / 6).

    Scaling by the reciprocal is what ``torch.nn.functional.hardsigmoid`` does, so
    finite inputs come out bit-identical to it; dividing by 6 lowers to
    ``div.rn.f32``. A NaN input gives NaN, as in torch.
    """

    @staticmethod
    def op_func(x):
        three = T.cast(3.0, "float32")
        six = T.cast(6.0, "float32")
        zero = T.cast(0.0, "float32")
        one_sixth = T.cast(1.0 / 6.0, "float32")
        return nan_min(nan_max(x + three, zero), six) * one_sixth


class MishFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise Mish: x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))."""

    @staticmethod
    def op_func(x):
        """With ``e = exp(x)``, ``tanh(log(1 + e))`` is exactly ``(e^2 + 2e)/(e^2 + 2e + 2)``.

        Clamping the exponent's argument at ``saturation`` keeps ``e^2`` finite and the
        element loop vectorised, where ``T.if_then_else`` would not.
        """
        # Where Mish's tanh factor reaches 1 in fp32, and below where ``e**2`` overflows.
        saturation = 20.0
        two = T.cast(2.0, "float32")
        wide = T.cast(x, "float32")
        e = T.exp(T.min(wide, T.cast(saturation, "float32")))
        saturated = e * e + two * e
        return wide * (saturated / (saturated + two))


class SELUFwdKernel(FloatUnaryKernel, UnaryElementwiseFwdInterface):
    """Element-wise SELU: scale * (max(0,x) + min(0, alpha*(exp(x)-1)))."""

    @staticmethod
    def op_func(x):
        alpha = T.cast(1.6732632423543772, "float32")
        scale = T.cast(1.0507009873554805, "float32")
        one = T.cast(1.0, "float32")
        zero = T.cast(0.0, "float32")
        x32 = T.cast(x, "float32")
        return scale * T.if_then_else(x32 > zero, x32, alpha * (T.exp(x32) - one))


class LeakyReLUFwdKernel(ScalarParamUnaryKernel, LeakyReLUFwdInterface):
    """Leaky ReLU: y = x if x > 0 else negative_slope * x."""

    @classmethod
    def entry_for(cls, call: LeakyReLUCall) -> Entry:
        return cls.identity(call), lambda: cls(call.dtype, negative_slope=call.negative_slope)

    def _make_op_func(self, negative_slope):
        # The slope multiplies in fp32: in a narrow dtype a large slope would overflow
        # before the product does, and a small one would lose precision.
        def op_func(x):
            zero = T.cast(0, "float32")
            slope = T.cast(negative_slope, "float32")
            wide = T.cast(x, "float32")
            return T.if_then_else(wide > zero, x, T.Cast(x.dtype, slope * wide))

        return op_func


class ELUFwdKernel(ScalarParamUnaryKernel, ELUFwdInterface):
    """ELU: y = x if x > 0 else alpha * (exp(x) - 1)."""

    @classmethod
    def entry_for(cls, call: ELUCall) -> Entry:
        return cls.identity(call), lambda: cls(call.dtype, alpha=call.alpha)

    def _make_op_func(self, alpha):
        def op_func(x):
            zero = T.cast(0, "float32")
            one = T.cast(1.0, "float32")
            a = T.cast(alpha, "float32")
            wide = T.cast(x, "float32")
            return T.if_then_else(wide > zero, x, T.Cast(x.dtype, a * (T.exp(wide) - one)))

        return op_func


class HardtanhFwdKernel(ScalarParamUnaryKernel, BoundedUnaryFwdInterface):
    """Hardtanh: y = clamp(x, min_val, max_val)."""

    @classmethod
    def entry_for(cls, call: BoundsCall) -> Entry:
        return cls.identity(call), lambda: cls(
            call.dtype, min_val=call.min_val, max_val=call.max_val
        )

    def _make_op_func(self, min_val, max_val):
        def op_func(x):
            lo = T.cast(min_val, "float32")
            hi = T.cast(max_val, "float32")
            wide = T.cast(x, "float32")
            return T.Cast(x.dtype, nan_min(nan_max(wide, lo), hi))

        return op_func


@target_cache(maxsize=32)
def _make_softplus_kernel(N, dtype, beta, threshold):
    """Build softplus: y = log(1 + exp(x*beta))/beta if x*beta <= threshold else x.

    Binding ``softplus`` as a statement lifts the exponential and the logarithm
    out of the guard.
    """

    @tilelang.jit(out_idx=[1])
    def kernel(threads, num_per_thread):
        block_size = threads * num_per_thread

        @T.prim_func
        def main(x: T.Tensor((N,), dtype), y: T.Tensor((N,), dtype)):
            with T.Kernel(T.ceildiv(N, block_size), threads=threads) as bx:
                x_reg = T.alloc_fragment((block_size,), dtype)
                y_reg = T.alloc_fragment((block_size,), dtype)
                T.copy(x[bx * block_size : (bx + 1) * block_size], x_reg)
                for i, j in T.Parallel(threads, num_per_thread):
                    val = x_reg[i * num_per_thread + j]
                    v32 = T.cast(val, "float32")
                    b = T.cast(beta, "float32")
                    t = T.cast(threshold, "float32")
                    one = T.cast(1.0, "float32")
                    scaled = v32 * b
                    if val.dtype == "float32":
                        # log(1 + e) loses e once e is below float32's epsilon at 1.
                        softplus = T.log1p(T.exp(scaled)) / b
                    else:
                        softplus = log_for_output_precision(val, one + T.exp(scaled)) / b
                    y_reg[i * num_per_thread + j] = T.if_then_else(
                        scaled > t,
                        val,
                        T.Cast(val.dtype, softplus),
                    )
                T.copy(y_reg, y[bx * block_size : (bx + 1) * block_size])

        return main

    return kernel


class SoftplusFwdKernel(MultiInputElementwiseKernel, SoftplusFwdInterface):
    """Softplus: y = log(1 + exp(x*beta))/beta if x*beta <= threshold else x."""

    INPUTS = (("x", "tile"),)

    @classmethod
    def entry_for(cls, call: SoftplusCall) -> Entry:
        return call, lambda: cls(call.n_total, call.dtype, call.beta, call.threshold)

    def __init__(self, N_total, dtype, beta=1.0, threshold=20.0):
        self.beta = beta
        self.threshold = threshold
        super().__init__(N_total, dtype)

    _builder = staticmethod(_make_softplus_kernel)

    def _builder_args(self):
        return (self.beta, self.threshold)

    def forward(self, x):
        return self._run(x=x)


class SiLUAndMulFwdKernel(FusedGatedKernel, SiLUAndMulFwdInterface):
    """SiLU-and-Mul: y = silu(gate) * value = (gate * sigmoid(gate)) * value.

    A positive *swiglu_limit* clamps the gate and the value in float32, keeping NaN, and a
    *row_scaled* kernel multiplies each row's product by its float32 scale; either way the
    result rounds once.
    """

    SUPPORTED_DTYPES = FLOAT_DTYPES

    @classmethod
    def entry_for(cls, call: SiLUAndMulCall) -> Entry:
        return call, lambda: cls(
            call.m,
            call.n,
            call.dtype,
            swiglu_limit=call.swiglu_limit,
            row_scaled=call.has_scale,
        )

    def __init__(self, M, N, dtype, *, swiglu_limit=0.0, row_scaled=False):
        self.swiglu_limit = swiglu_limit
        self.row_scaled = row_scaled
        super().__init__(M, N, dtype)

    def _get_effective_op_func(self):
        limit = self.swiglu_limit
        if limit <= 0 and not self.row_scaled:
            return super()._get_effective_op_func()
        dtype = self.dtype_str

        def fused_op(gate, value, row_scale=None):
            product = silu_and_mul(gate, value, dtype, limit)
            return product if row_scale is None else product * row_scale

        cls = type(self)
        name = (
            f"{cls.__module__}.{cls.__qualname__}|{dtype}|{self.strategy}"
            f"|swiglu_limit={limit!r}|row_scaled={self.row_scaled}"
        )
        return name, fused_op

    def forward(self, x, scale=None):
        if scale is None:
            return super().forward(x)
        self._require_devices(x=x, scale=scale)
        return self.program(self._compile)(x, scale)

    @staticmethod
    def activation_func(x):
        # float16 divides with ``quartered_fdiv`` too: the product with an infinite value
        # needs the activation's sign past a divisor of ``2**126``, where ``approx_fdiv``
        # returns zero.
        return silu(x, quartered_fdiv)


class GELUAndMulFwdKernel(FusedGatedKernel):
    """GELU-and-Mul: y = gelu(gate) * value with the erf GELU, in float32 and rounded once."""

    SUPPORTED_DTYPES = FLOAT_DTYPES

    @classmethod
    def refusal(cls, call: GELUAndMulCall) -> str | None:
        return _approximate_refusal(call, "none", "the erf form") or super().refusal(call)

    @staticmethod
    def activation_func(x):
        return gelu(x, x.dtype)


class GELUTanhAndMulFwdKernel(FusedGatedKernel):
    """GELU-Tanh-and-Mul: y = gelu_tanh(gate) * value, in float32 and rounded once."""

    SUPPORTED_DTYPES = FLOAT_DTYPES

    @classmethod
    def refusal(cls, call: GELUAndMulCall) -> str | None:
        return _approximate_refusal(call, "tanh", "the tanh approximation") or super().refusal(call)

    @staticmethod
    def activation_func(x):
        """A 16-bit *x* takes ``1 + tanh(u)`` as ``2 / (1 + exp(-2u))``.

        One MUFU.EX2 and one MUFU.RCP replace ``tanhf``'s software sequence, whose issue
        cost would set the kernel's time instead of the memory stream.
        ``(2 * rcp - 1) + 1`` rounds the quotient onto tanh's float32 grid near -1, as the
        float32 reference's ``1 + tanh`` is, so down the negative tail the result keeps the
        reference's steps and zeros.
        """
        x_f32 = T.cast(x, "float32")
        if x.dtype == "float32":
            return _gelu_tanh(x_f32)
        one = T.cast(1.0, "float32")
        # -2 * log2(e) * inner = x * (scale + scale * coeff * x^2)
        scale = -2.0 * LOG2E * _SQRT_2_OVER_PI
        cubic = T.cast(scale * _GELU_TANH_COEFF, "float32")
        exponent = x_f32 * (T.cast(scale, "float32") + cubic * x_f32 * x_f32)
        den = one + _approx_exp2(exponent)
        rcp = T.call_extern("float32", "tileops::approx_rcp", den)
        one_plus_tanh = (T.cast(2.0, "float32") * rcp - one) + one
        return T.cast(0.5, "float32") * x_f32 * one_plus_tanh
