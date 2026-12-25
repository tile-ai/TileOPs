from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.elementwise import SiLUAndMulFwdKernel
from tileops._kernels.elementwise.call_spec import SiLUAndMulCall, SiLUAndMulFwdInterface
from tileops._kernels.gemm import (
    GEMMCall,
    GEMMCpAsyncKernel,
    GEMMFP8Block128WaveFwdKernel,
    GEMMFP8BlockScaleKernel,
    GEMMFP8Call,
    GEMMFP8FwdInterface,
    GEMMFP8SwapABKernel,
    GEMMFP8TensorScaleKernel,
    GEMMFP81D2DFwdKernel,
    GEMMFwdInterface,
    GEMMINT8W8A8Call,
    GEMMINT8W8A8FwdInterface,
    GEMMINT8W8A8Kernel,
    GEMMINT8W8A8PingPongKernel,
    GEMMINT8W8A8SimpleKernel,
    GEMMSiLUAndMulKernel,
    GEMMTMAKernel,
    GEMMW4A8Call,
    GEMMW4A8DecodeKernel,
    GEMMW4A8FwdInterface,
    GEMMW4A8PrefillKernel,
    GEMMW4A16Call,
    GEMMW4A16FwdInterface,
    GEMMW4A16Kernel,
    GEMMW4A16MMAKernel,
    GEMMW4A16TwoGroupKernel,
    GemvKernel,
    W4A8RepackCall,
    W4A8RepackFwdInterface,
    W4A8RepackKernel,
    W4A16RepackCall,
    W4A16RepackFwdInterface,
    W4A16RepackKernel,
)
from tileops._kernels.gemm.w4a8_repack import GROUP_SIZE as W4A8_TABLE_GROUP
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["GEMMFP8FwdOp", "GEMMFwdOp", "GEMMINT8W8A8FwdOp", "GEMMW4A8FwdOp", "GEMMW4A16FwdOp"]


def _check_packed(packed_weight: torch.Tensor) -> None:
    """Refuse a packed INT4 weight that is not a rank-2 ``uint8`` tensor."""
    if packed_weight.dtype != torch.uint8:
        raise ValueError(f"repack expects uint8 packed_weight, got {packed_weight.dtype}")
    if packed_weight.ndim != 2:
        raise ValueError(f"repack expects a rank-2 weight, got {packed_weight.ndim}")


class GEMMFwdOp(Op):
    """Dense GEMM with an optional bias. Nothing is committed at construction: ``m, n, k``
    and the dtype come from the ``forward`` inputs, so ``eval_roofline()`` is valid only
    after a call.

    The ``(trans_a, trans_b)`` pair selects one of four layouts:

    | Flags | Layout | Product |
    | --- | --- | --- |
    | ``(False, True)`` | NT, the default | $d = a \\mathbin{@} b^{\\top}$ |
    | ``(False, False)`` | NN | $d = a \\mathbin{@} b$ |
    | ``(True, False)`` | TN | $d = a^{\\top} \\mathbin{@} b$ |
    | ``(True, True)`` | TT | $d = a^{\\top} \\mathbin{@} b^{\\top}$ |

    A bias is added to every row of the product: the contraction accumulates in
    ``float32``, the bias is added to that sum, and the result is rounded once to the
    input dtype, as ``torch.nn.functional.linear`` rounds it. ``out_dtype=torch.float32``
    returns that sum unrounded, as ``F.linear(a.float(), b.float())`` computes it.

    ``activation="silu_and_mul"`` takes ``b`` as the ``N`` gate rows, then the ``N`` up rows
    (columns under NN), and returns ``silu(gate) * up``, $[M \\times N]$. The result equals
    this op without ``activation`` followed by ``SiLUAndMulFwdOp``: gate and up are rounded
    to the output dtype first, and the product is rounded once.

    Accuracy of a float32 output: each K step's products are added to the float32 sum with
    truncation, so the error grows as $K^{1.5}$ (below about 2e-3 at $K = 4096$ over
    standard normal operands).

    ``pdl=True`` launches an SM90 call of one row of ``a`` that reads ``b`` into registers
    as a programmatic dependent launch (PDL): it may start while the kernel before it on the
    stream still runs, waits for that kernel before reading any input, and lets the next
    kernel start early. Its results are bitwise those without it; other calls ignore it.

    The next kernel on the stream must wait for this one as well: a TileLang kernel built
    with ``T.pdl_sync()`` does, and so does any kernel launched without PDL, but TileLang
    launches every cluster kernel as PDL, waiting or not, and one that does not wait may
    read this kernel's output before it is written. Followed by such a kernel, the results
    are not guaranteed.
    """

    contraction_dtype_from = "T"

    launch_parameters: ClassVar[tuple[str, ...]] = ("pdl",)
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gemm_tma": GEMMTMAKernel,
        "gemm_cp_async": GEMMCpAsyncKernel,
        "gemv": GemvKernel,
        "gemm_silu_and_mul": GEMMSiLUAndMulKernel,
        "silu_and_mul": SiLUAndMulFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gemm": GEMMFwdInterface,
        "silu_and_mul": SiLUAndMulFwdInterface,
    }

    def __init__(
        self,
        trans_a: bool = False,
        trans_b: bool = True,
        *,
        out_dtype: torch.dtype | None = None,
        activation: str | None = None,
        target: Target = None,
        pdl: bool = False,
    ) -> None:
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            trans_a: Whether ``a`` is stored transposed ($[K \\times M]$).
            trans_b: Whether ``b`` is stored transposed ($[N \\times K]$). Default ``True`` (NT).
            out_dtype: ``torch.float32`` for an unrounded float32 ``d``; ``None`` rounds to
                the operands' dtype.
            activation: ``"silu_and_mul"`` to apply SiLU-and-mul over ``b``'s gate and up
                rows; ``None`` for the plain product. The call raises on any other value.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
            pdl: Launch the calls the class docstring names as programmatic dependent
                launches; results are unchanged.
        """
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.out_dtype = out_dtype
        self.activation = activation
        self.pdl = pdl
        super().__init__(target=target)

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Multiply the two matrices under the layout the constructor selected, and add
        the bias.

        Args:
            a: Left operand, $[M \\times K]$, or $[K \\times M]$ when ``trans_a``.
            b: Right operand, $[N \\times K]$ under the default NT layout, or
                $[K \\times N]$ when ``trans_b`` is false; $2N$ rows (columns) under
                ``activation``.
            bias: Optional bias, $[N]$, or $[2N]$ under ``activation``, in the dtype of the
                inputs.

        Returns:
            The product plus bias, or its ``activation``, $[M \\times N]$, in ``out_dtype``,
            or the dtype of the inputs when it is ``None``.

        Example:
            ```python linenums="1"
            op = GEMMFwdOp()                      # NT by default
            d = op(a, b)                          # a=[M,K], b=[N,K] -> d=[M,N]
            d = op(a, b, bias)                    # bias=[N], added to every row
            flops, nbytes = op.eval_roofline()    # valid after the forward
            ```
        """
        a, b = a.contiguous(), b.contiguous()
        inputs = (a, b) if bias is None else (a, b, bias.contiguous())
        n = b.shape[0] if self.trans_b else b.shape[1]

        def call() -> GEMMCall:
            m, k = (a.shape[1], a.shape[0]) if self.trans_a else a.shape
            return GEMMCall(
                m=m,
                n=n,
                k=k,
                dtype=a.dtype,
                trans_a=self.trans_a,
                trans_b=self.trans_b,
                has_bias=bias is not None,
                out_dtype=self.out_dtype,
                activation=self.activation,
                pdl=self.pdl,
                device=a.device,
            )

        gemm = self.kernel_for("gemm", call)
        d = gemm(*inputs)
        if self.activation is None or gemm.fuses_activation:
            return d
        silu_and_mul = self.kernel_for(
            "silu_and_mul",
            lambda: SiLUAndMulCall(device=d.device, m=d.shape[0], n=n // 2, dtype=d.dtype),
        )
        return silu_and_mul(d)


class GEMMFP8FwdOp(Op):
    """Dense FP8 NT GEMM, input-inferred: $d = (a \\cdot s_a) \\mathbin{@} (b \\cdot s_b)^{\\top} + \\text{bias}$.

    ``a`` is $[M \\times K]$ and ``b`` is $[N \\times K]$ (NT only, no transpose flag).
    ``a_scale`` and ``b_scale`` are both per-tensor $[1 \\times 1]$ scales, or ``a_scale`` is
    per 1x128 block along K, $[M \\times \\lceil K/128 \\rceil]$, with ``b_scale`` per 1x128
    block, $[N \\times \\lceil K/128 \\rceil]$, or per 128x128 block, $[\\lceil N/128 \\rceil
    \\times \\lceil K/128 \\rceil]$.

    ``pdl=True`` launches an SM90 call of at most 16 rows of ``a`` that streams ``b`` as a
    programmatic dependent launch (PDL): it may start while the kernel before it on the
    stream still runs, waits for that kernel before reading any input, and lets the next
    kernel start early. Its results are bitwise those without it; other calls ignore it.

    The next kernel on the stream must wait for this one as well: a TileLang kernel built
    with ``T.pdl_sync()`` does, and so does any kernel launched without PDL, but TileLang
    launches every cluster kernel as PDL, waiting or not, and one that does not wait may
    read this kernel's output before it is written. Followed by such a kernel, the results
    are not guaranteed.
    """

    contraction_dtype_from = "T"

    launch_parameters: ClassVar[tuple[str, ...]] = ("pdl",)
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gemm_fp8_tensor_scale": GEMMFP8TensorScaleKernel,
        "gemm_fp8_block_scale": GEMMFP8BlockScaleKernel,
        "gemm_fp8_1d2d": GEMMFP81D2DFwdKernel,
        "gemm_fp8_block128_wave": GEMMFP8Block128WaveFwdKernel,
        "gemm_fp8_swap_ab": GEMMFP8SwapABKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"gemm_fp8": GEMMFP8FwdInterface}

    def __init__(
        self,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        target: Target = None,
        pdl: bool = False,
    ) -> None:
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            out_dtype: Output dtype, ``torch.bfloat16`` or ``torch.float16``.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
            pdl: Launch the calls the class docstring names as programmatic dependent
                launches; results are unchanged.
        """
        self.out_dtype = out_dtype
        self.pdl = pdl
        super().__init__(target=target)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_scale: torch.Tensor,
        b_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply the two FP8 matrices, apply the scales, and add the bias.

        Args:
            a: Left operand, $[M \\times K]$, ``torch.float8_e4m3fn``.
            b: Right operand, $[N \\times K]$, same dtype as ``a``.
            a_scale: ``torch.float32`` scales for ``a``: per-tensor $[1 \\times 1]$, or
                per 1x128 block $[M \\times \\lceil K/128 \\rceil]$.
            b_scale: ``torch.float32`` scales for ``b``: $[1 \\times 1]$ when ``a_scale`` is,
                else per 1x128 block $[N \\times \\lceil K/128 \\rceil]$ or per 128x128
                block $[\\lceil N/128 \\rceil \\times \\lceil K/128 \\rceil]$.
            bias: Optional bias, $[N]$, in ``out_dtype``.

        Returns:
            The scaled product plus bias, $[M \\times N]$, in ``out_dtype``.

        Example:
            ```python linenums="1"
            op = GEMMFP8FwdOp(out_dtype=torch.bfloat16)
            d = op(a, b, a_scale, b_scale)        # per-tensor scales
            flops, nbytes = op.eval_roofline()    # valid after the forward
            ```
        """
        a, b, a_scale, b_scale = (t.contiguous() for t in (a, b, a_scale, b_scale))
        bias = None if bias is None else bias.contiguous()
        (m, k), n = a.shape, b.shape[0]
        kernel = self.kernel_for(
            "gemm_fp8",
            lambda: GEMMFP8Call(
                m=m,
                n=n,
                k=k,
                dtype=a.dtype,
                scale_a_shape=tuple(a_scale.shape),
                scale_b_shape=tuple(b_scale.shape),
                out_dtype=self.out_dtype,
                has_bias=bias is not None,
                pdl=self.pdl,
                device=a.device,
            ),
        )
        return kernel(a, b, a_scale, b_scale, bias)


class GEMMINT8W8A8FwdOp(Op):
    """INT8 NT GEMM with per-token and per-channel dequantization, input-inferred:
    $d = (a \\mathbin{@} b^{\\top}) \\cdot s_a \\cdot s_b + \\text{bias}$.

    ``a`` is an $[M \\times K]$ activation and ``b`` an $[N \\times K]$ weight, both
    ``torch.int8`` (NT only, no transpose flag). ``a_scale`` is one ``float32`` scale for ``a``
    ($[1 \\times 1]$) or one per token ($[M \\times 1]$); ``b_scale`` one for ``b`` ($[1 \\times
    1]$) or one per output channel ($[1 \\times N]$).

    Accuracy: the product is accumulated in int32 and is exact while $K \\le 131071$
    ($|a_i b_i| \\le 2^{14}$); past it a sum can wrap. Each result is
    converted to float32, multiplied by its token scale and then its channel scale, the bias
    is added in float32, and the sum is rounded once to ``out_dtype``. A result can differ
    from ``vllm._custom_ops.cutlass_scaled_mm`` by one unit in the last place of
    ``out_dtype``, where the two order the float32 multiplies differently.
    """

    contraction_dtype_from = "a"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gemm_int8_w8a8": GEMMINT8W8A8Kernel,
        "gemm_int8_w8a8_pingpong": GEMMINT8W8A8PingPongKernel,
        "gemm_int8_w8a8_simple": GEMMINT8W8A8SimpleKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gemm_int8_w8a8": GEMMINT8W8A8FwdInterface
    }

    def __init__(
        self,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and scale granularities are taken from each call.

        Args:
            out_dtype: Output dtype, ``torch.bfloat16`` or ``torch.float16``.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.out_dtype = out_dtype
        super().__init__(target=target)

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_scale: torch.Tensor,
        b_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply the two INT8 matrices, dequantize, and add the bias.

        Args:
            a: Activation, $[M \\times K]$, ``torch.int8``.
            b: Weight, $[N \\times K]$, ``torch.int8``.
            a_scale: ``torch.float32`` scale of ``a``: $[1 \\times 1]$, or one per row,
                $[M \\times 1]$.
            b_scale: ``torch.float32`` scale of ``b``: $[1 \\times 1]$, or one per row of
                ``b``, $[1 \\times N]$.
            bias: Optional bias, $[N]$, in ``out_dtype``.

        Returns:
            The dequantized product plus bias, $[M \\times N]$, in ``out_dtype``.

        Example:
            ```python linenums="1"
            op = GEMMINT8W8A8FwdOp(out_dtype=torch.bfloat16)
            d = op(a, b, a_scale, b_scale)        # a=[M,K], b=[N,K] -> d=[M,N]
            flops, nbytes = op.eval_roofline()    # valid after the forward
            ```
        """
        a, b, a_scale, b_scale = (t.contiguous() for t in (a, b, a_scale, b_scale))
        bias = None if bias is None else bias.contiguous()
        (m, k), n = a.shape, b.shape[0]
        kernel = self.kernel_for(
            "gemm_int8_w8a8",
            lambda: GEMMINT8W8A8Call(
                m=m,
                n=n,
                k=k,
                per_token=tuple(a_scale.shape) == (m, 1),
                per_channel=tuple(b_scale.shape) == (1, n),
                out_dtype=self.out_dtype,
                has_bias=bias is not None,
                device=a.device,
            ),
        )
        return kernel(a, b, a_scale, b_scale, bias)


class GEMMW4A16FwdOp(Op):
    """Dense W4A16 NT GEMM with group-wise affine weight dequantization.

    Inputs are activation ``[M, K]``, prepacked weight ``[N, K/2]``, and scale
    and zero-point tensors ``[N, K/group_size]``. Weight ``(n, k)`` is
    ``(q - zero[n, g]) * scale[n, g]`` with ``g = k // group_size`` and ``q`` its
    INT4 value. ``repack`` converts a row-major packed weight once at load time; the
    two layouts have the same shape and dtype and cannot be distinguished at runtime.
    The output is ``activation @ W.T`` with shape ``[M, N]``. The in-tree kernel serves
    ``group_size = 128`` only and refuses any other value when it is built.
    """

    contraction_dtype_from = "T"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gemm_w4a16": GEMMW4A16Kernel,
        "gemm_w4a16_two_group": GEMMW4A16TwoGroupKernel,
        "gemm_w4a16_mma": GEMMW4A16MMAKernel,
        "w4a16_repack": W4A16RepackKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gemm_w4a16": GEMMW4A16FwdInterface,
        "w4a16_repack": W4A16RepackFwdInterface,
    }

    def __init__(
        self,
        group_size: int = 128,
        *,
        target: Target = None,
    ) -> None:
        """Build the op; shapes and dtypes arrive with each call.

        Args:
            group_size: Weights per dequantization group along K (default 128).
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.group_size = group_size
        super().__init__(target=target)

    def repack(self, packed_weight: torch.Tensor) -> torch.Tensor:
        """Put a row-major packed weight into the order ``forward`` reads.

        Args:
            packed_weight: Row-major packed weights, $[N \\times K/2]$, ``torch.uint8``:
                two INT4 per byte, even $K$ in the low nibble.

        Returns:
            A prepacked tensor with the same shape and dtype.

        Raises:
            ValueError: The input is not a rank-2 uint8 tensor whose K dimension
                contains whole MMA steps.
        """
        _check_packed(packed_weight)
        n, packed_k = packed_weight.shape
        packed_weight = packed_weight.contiguous()
        return self.kernel_for(
            "w4a16_repack",
            lambda: W4A16RepackCall(n=n, packed_k=packed_k, device=packed_weight.device),
        )(packed_weight)

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zero: torch.Tensor,
    ) -> torch.Tensor:
        """Multiply the activations by the dequantized INT4 weight.

        Args:
            activation: Activations, $[M \\times K]$, ``torch.float16``.
            packed_weight: Weights, $[N \\times K/2]$, ``torch.uint8``, in the order
                ``repack`` returns.
            weight_scale: Group scales, $[N \\times K/\\text{group\\_size}]$, in the
                activation dtype.
            weight_zero: Group zero points, $[N \\times K/\\text{group\\_size}]$,
                ``torch.uint8``.

        Returns:
            The product, $[M \\times N]$, in ``torch.float16``.

        Example:
            ```python linenums="1"
            op = GEMMW4A16FwdOp()
            d = op(activation, packed_weight, weight_scale, weight_zero)
            flops, nbytes = op.eval_roofline()    # valid after the forward
            ```
        """
        inputs = tuple(
            t.contiguous() for t in (activation, packed_weight, weight_scale, weight_zero)
        )
        (m, k), n = activation.shape, packed_weight.shape[0]
        kernel = self.kernel_for(
            "gemm_w4a16",
            lambda: GEMMW4A16Call(
                m=m,
                n=n,
                k=k,
                dtype=activation.dtype,
                group_size=self.group_size,
                device=activation.device,
            ),
        )
        return kernel(*inputs)


class GEMMW4A8FwdOp(Op):
    """Dense W4A8 NT GEMM: FP8 activations times a group-scaled signed INT4 weight.

    Inputs are activation ``[M, K]`` in ``float8_e4m3fn``, prepacked weight ``[N, K/2]``,
    ``float8_e4m3fn`` group scales ``[N, K/group_size]``, and ``float32`` channel scales
    ``[N]`` and token scales ``[M]``; the output is ``[M, N]`` in ``bfloat16``.

    Weight ``(n, k)`` enters the product as ``q * weight_group_scale[n, k // group_size]``
    rounded to ``float8_e4m3fn``, nearest even, with ``q`` its signed INT4 value in
    ``[-8, 7]``. Output ``(m, n)`` is that FP8 product summed over K in FP32, times
    ``activation_scale[m] * weight_channel_scale[n]``, rounded to ``bfloat16``.

    Accuracy: for finite inputs each output is within ``5e-5 * K + 2e-2 * |r|`` of ``r``,
    the FP32 contraction with token-first scaling and BF16 rounding, and the squared error
    of the whole output is at most ``5e-5`` of its and ``r``'s combined energy. Where a zero
    channel or token scale makes ``r`` zero, the output is exactly zero. Infinities and NaNs
    appear where ``r`` has them; NaN payloads and the sign of zero are unspecified.
    Results are not bitwise reproducible across calls.

    ``forward`` reads the weight in the order ``repack`` returns, which has the shape and
    dtype of the row-major packing, so passing the row-major weight gives wrong results
    rather than an error. M must be positive, N a positive multiple of 16 and K a positive
    multiple of 128. The in-tree kernels serve ``group_size = 128`` only and refuse any other
    value when one is selected. One instance must not run on two streams at once.
    """

    contraction_dtype_from = "activation"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gemm_w4a8_decode": GEMMW4A8DecodeKernel,
        "gemm_w4a8_prefill": GEMMW4A8PrefillKernel,
        "w4a8_repack": W4A8RepackKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gemm_w4a8": GEMMW4A8FwdInterface,
        "w4a8_repack": W4A8RepackFwdInterface,
    }

    def __init__(
        self,
        group_size: int = 128,
        *,
        target: Target = None,
    ) -> None:
        """Build the op; shapes arrive with each call.

        Args:
            group_size: Weights per group scale along K (default 128).
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.group_size = group_size
        super().__init__(target=target)

    def repack(
        self, packed_weight: torch.Tensor, *, weight_group_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Put a row-major packed weight into the order ``forward`` reads.

        Args:
            packed_weight: Row-major packed weights, $[N \\times K/2]$, ``torch.uint8``: two
                signed two's-complement INT4 per byte, even $K$ in the low nibble.
            weight_group_scale: Group scales, $[N \\times K/\\text{group\\_size}]$,
                ``torch.float8_e4m3fn``, or None. When given, the prepacked weight's storage
                also holds their decode tables, 16 bytes per row and 128-K step: 0.125 bytes
                per weight, a quarter of the INT4 weight. Prefill tiles then load the tables
                instead of building them from the scales each call.

        Returns:
            A prepacked tensor with the same shape and dtype. A copy of it holds no tables.

        Raises:
            ValueError: The input is not a rank-2 uint8 tensor with N a positive multiple of 16 and
                K a positive multiple of 128, or the group scales are given and are not
                $[N \\times K/128]$ ``torch.float8_e4m3fn`` with ``group_size`` 128.
        """
        _check_packed(packed_weight)
        n, k = packed_weight.shape[0], 2 * packed_weight.shape[1]
        scales = () if weight_group_scale is None else (weight_group_scale.contiguous(),)
        if scales and (
            self.group_size != W4A8_TABLE_GROUP
            or weight_group_scale.dtype != torch.float8_e4m3fn
            or tuple(weight_group_scale.shape) != (n, k // W4A8_TABLE_GROUP)
        ):
            raise ValueError(
                f"repack writes tables of float8_e4m3fn group scales of shape "
                f"{(n, k // W4A8_TABLE_GROUP)} with group_size {W4A8_TABLE_GROUP}, got "
                f"{weight_group_scale.dtype} {tuple(weight_group_scale.shape)} with group_size "
                f"{self.group_size}"
            )
        packed_weight = packed_weight.contiguous()
        return self.kernel_for(
            "w4a8_repack", lambda: W4A8RepackCall(n=n, k=k, device=packed_weight.device)
        )(packed_weight, *scales)

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_group_scale: torch.Tensor,
        weight_channel_scale: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Multiply the FP8 activations by the scaled INT4 weight.

        Args:
            activation: Activations, $[M \\times K]$, ``torch.float8_e4m3fn``.
            packed_weight: Weights, $[N \\times K/2]$, ``torch.uint8``, in the order
                ``repack`` returns.
            weight_group_scale: Group scales, $[N \\times K/\\text{group\\_size}]$,
                ``torch.float8_e4m3fn``. When ``repack`` stored decode tables with the
                weight, these must be the scales it was given: prefill tiles that load the
                tables read them in place of these scales, so other scales give undefined
                results.
            weight_channel_scale: Channel scales, $[N]$, ``torch.float32``.
            activation_scale: Token scales, $[M]$, ``torch.float32``.

        Returns:
            The product, $[M \\times N]$, in ``torch.bfloat16``.

        Example:
            ```python linenums="1"
            op = GEMMW4A8FwdOp()
            # once, at load time
            prepacked = op.repack(packed_weight, weight_group_scale=group_scale)
            d = op(activation, prepacked, group_scale, channel_scale, token_scale)
            flops, nbytes = op.eval_roofline()    # valid after the forward
            ```
        """
        inputs = tuple(
            t.contiguous()
            for t in (
                activation,
                packed_weight,
                weight_group_scale,
                weight_channel_scale,
                activation_scale,
            )
        )
        (m, k), n = activation.shape, packed_weight.shape[0]
        return self.kernel_for(
            "gemm_w4a8",
            lambda: GEMMW4A8Call(
                m=m, n=n, k=k, group_size=self.group_size, device=activation.device
            ),
        )(*inputs)
