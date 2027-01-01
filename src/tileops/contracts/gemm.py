"""The facts of one GEMM-family call after the op has inferred its dimensions, and the kernel
interfaces the implementations serving it inherit.
"""

import dataclasses
from abc import abstractmethod
from typing import ClassVar, Literal

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.constants import QUANT_SCALE_BLOCK
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "W4A8_GROUP_SIZE",
    "BMMCall",
    "BMMFP8Call",
    "BMMFP8FwdInterface",
    "BMMFP8TransposeCall",
    "BMMFP8TransposeFwdInterface",
    "BMMFwdInterface",
    "BMMW8A16Call",
    "BMMW8A16FwdInterface",
    "GEMMCall",
    "GEMMFP8Call",
    "GEMMFP8FwdInterface",
    "GEMMFwdInterface",
    "GEMMINT8W8A8Call",
    "GEMMINT8W8A8FwdInterface",
    "GEMMW4A8Call",
    "GEMMW4A8FwdInterface",
    "GEMMW4A16Call",
    "GEMMW4A16FwdInterface",
    "GroupedGEMMCall",
    "GroupedGEMMFwdInterface",
    "W4A8RepackCall",
    "W4A8RepackFwdInterface",
    "W4A16RepackCall",
    "W4A16RepackFwdInterface",
]

# The only weight group along K the W4A8 GEMMs serve.
W4A8_GROUP_SIZE = 128


@dataclasses.dataclass(frozen=True)
class GEMMCall(CallSpec):
    """One dense matmul, as the op knows it after inferring ``(m, n, k)``, whether it adds a
    bias, its output dtype (``None`` for the operands' dtype) and the gated activation the op
    applies to the product: ``None``, or ``"silu_and_mul"`` over ``b``'s gate rows then up rows,
    ``n`` of them together.
    """

    m: int = 0
    n: int = 0
    k: int = 0
    dtype: torch.dtype | None = None
    trans_a: bool = False
    trans_b: bool = False
    has_bias: bool = False
    out_dtype: torch.dtype | None = None
    activation: str | None = None
    # Whether the op asks for programmatic dependent launch (see GEMMFwdOp).
    pdl: bool = False


@dataclasses.dataclass(frozen=True)
class GEMMFP8Call(CallSpec):
    """One FP8 NT matmul, with the scale grids and the bias the call carries.

    The layout is fixed: ``a`` is ``[m, k]`` and ``b`` is ``[n, k]``, so no flags.
    """

    m: int = 0
    n: int = 0
    k: int = 0
    dtype: torch.dtype | None = None
    scale_a_shape: tuple[int, ...] | None = None
    scale_b_shape: tuple[int, ...] | None = None
    out_dtype: torch.dtype | None = None
    has_bias: bool = False
    # Whether the op asks for programmatic dependent launch (see GEMMFP8FwdOp).
    pdl: bool = False


@dataclasses.dataclass(frozen=True)
class GEMMINT8W8A8Call(CallSpec):
    """One INT8 NT matmul, with the granularity of each scale and the bias the call carries.

    ``a`` is ``[m, k]`` and ``b`` is ``[n, k]``. ``per_token`` says ``scale_a`` is
    ``[m, 1]`` rather than ``[1, 1]``, ``per_channel`` that ``scale_b`` is ``[1, n]``
    rather than ``[1, 1]``.
    """

    m: int = 0
    n: int = 0
    k: int = 0
    per_token: bool = False
    per_channel: bool = False
    out_dtype: torch.dtype | None = None
    has_bias: bool = False


@dataclasses.dataclass(frozen=True)
class GEMMW4A16Call(CallSpec):
    """One W4A16 NT matmul against a prepacked INT4 weight."""

    m: int = 0
    n: int = 0
    k: int = 0
    dtype: torch.dtype | None = None
    # The dequantization group along K its kernels are compiled for.
    group_size: int = 0


@dataclasses.dataclass(frozen=True)
class W4A16RepackCall(CallSpec):
    """One conversion of a row-major packed INT4 weight into the order the GEMM reads."""

    n: int = 0
    # Bytes per weight row, ``k / 2``.
    packed_k: int = 0


@dataclasses.dataclass(frozen=True)
class GEMMW4A8Call(CallSpec):
    """One W4A8 NT matmul: FP8 activations against a prepacked signed INT4 weight."""

    m: int = 0
    n: int = 0
    k: int = 0
    # The weight scale group along K its kernels are compiled for.
    group_size: int = 0


@dataclasses.dataclass(frozen=True)
class W4A8RepackCall(CallSpec):
    """One conversion of a row-major packed signed INT4 weight into the order the GEMM reads."""

    n: int = 0
    k: int = 0


@dataclasses.dataclass(frozen=True)
class BMMCall(CallSpec):
    """One batched matmul after the op has inferred ``(batch, m, n, k)``."""

    batch: int = 0
    m: int = 0
    n: int = 0
    k: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class BMMFP8Call(CallSpec):
    """One batched FP8 matmul, with the output dtype its epilogue writes."""

    batch: int = 0
    m: int = 0
    n: int = 0
    k: int = 0
    dtype: torch.dtype | None = None
    out_dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class BMMW8A16Call(CallSpec):
    """One batched matmul of bfloat16 activations against block-scaled e4m3 weights."""

    batch: int = 0
    m: int = 0
    n: int = 0
    k: int = 0


@dataclasses.dataclass(frozen=True)
class BMMFP8TransposeCall(CallSpec):
    """One swap of the last two axes of a contiguous ``[batch, rows, cols]`` tensor."""

    batch: int = 0
    rows: int = 0
    cols: int = 0
    dtype: torch.dtype | None = None


class GEMMFwdInterface(KernelInterface):
    """Dense matmul under the ``(trans_a, trans_b)`` layout the call states, plus a bias."""

    request = GEMMCall
    # The implementation applies ``call.activation`` itself; otherwise the op applies it.
    fuses_activation: ClassVar[bool] = False

    @abstractmethod
    def forward(
        self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Multiply the two matrices and add the bias; nothing is written in place.

        Every tensor is contiguous on ``call.device`` in ``call.dtype``, which is
        ``float16`` or ``bfloat16``. The contraction accumulates in ``float32``, the
        bias is added to the ``float32`` sum, and the result is rounded once. A call
        passes a bias exactly where ``call.has_bias`` says it does.

        Args:
            a: ``(call.m, call.k)``, or ``(call.k, call.m)`` when ``call.trans_a``.
            b: ``(call.n, call.k)`` when ``call.trans_b``, else ``(call.k, call.n)``.
            bias: ``(call.n,)``, added to every row, or ``None``.

        Returns:
            A new ``(call.m, call.n)`` tensor in ``call.out_dtype``, or ``call.dtype`` when
            that is ``None``. Under ``fuses_activation``, the ``(call.m, call.n / 2)``
            ``call.activation`` of it instead.
        """


class GEMMFP8FwdInterface(KernelInterface):
    """FP8 NT matmul: the scaled product of two ``float8_e4m3fn`` operands, plus a bias."""

    request = GEMMFP8Call

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply, apply both scales and add the bias; nothing is written in place.

        Every tensor is contiguous on ``call.device``. The scales are ``float32`` and
        their shapes are ``call.scale_a_shape`` and ``call.scale_b_shape``: either both
        ``(1, 1)``, or ``scale_a`` per 1x128 block along K and ``scale_b`` per 1x128 or
        per 128x128 block (:meth:`block_scale_grid`). The scaled product accumulates in
        ``float32``, the bias is added to that sum, and the result is rounded once. The
        program is compiled for one side of ``call.has_bias``, so a call passes a bias
        exactly where the call spec said it would.

        Args:
            a: ``(call.m, call.k)`` in ``call.dtype``.
            b: ``(call.n, call.k)`` in ``call.dtype``.
            scale_a: ``float32`` scales of *a*, shaped ``call.scale_a_shape``.
            scale_b: ``float32`` scales of *b*, shaped ``call.scale_b_shape``.
            bias: ``(call.n,)`` in ``call.out_dtype``, or ``None``.

        Returns:
            A new ``(call.m, call.n)`` tensor in ``call.out_dtype``.
        """

    @classmethod
    def block_scale_grid(cls, call: GEMMFP8Call) -> Literal["1d1d", "1d2d"] | None:
        """Which block128 grid the scales form, or ``None`` for any other pair.

        Both grids take ``scale_a`` per 1x128 block, ``[m, ceil(k / 128)]``. ``"1d1d"``
        takes ``scale_b`` the same way, ``[n, ceil(k / 128)]``; ``"1d2d"`` takes it per
        128x128 block, ``[ceil(n / 128), ceil(k / 128)]``. At ``n == 1`` the two grids
        coincide and mean the same product; that shape reads as ``"1d1d"``.
        """
        scale_k = -(-call.k // QUANT_SCALE_BLOCK)
        if call.scale_a_shape != (call.m, scale_k):
            return None
        if call.scale_b_shape == (call.n, scale_k):
            return "1d1d"
        if call.scale_b_shape == (-(-call.n // QUANT_SCALE_BLOCK), scale_k):
            return "1d2d"
        return None


class GEMMINT8W8A8FwdInterface(KernelInterface):
    """INT8 NT matmul accumulated in int32, dequantized by a row and a column scale."""

    request = GEMMINT8W8A8Call

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply exactly in int32, scale in fp32, add the bias; nothing is written in place.

        Every tensor is contiguous on ``call.device``. The program is compiled for one side
        of ``call.has_bias``, so a call passes a bias exactly where the call spec said it
        would.

        Args:
            a: ``(call.m, call.k)`` ``int8``.
            b: ``(call.n, call.k)`` ``int8``.
            scale_a: ``float32``, ``(call.m, 1)`` when ``call.per_token``, else ``(1, 1)``.
            scale_b: ``float32``, ``(1, call.n)`` when ``call.per_channel``, else ``(1, 1)``.
            bias: ``(call.n,)`` in ``call.out_dtype``, or ``None``.

        Returns:
            A new ``(call.m, call.n)`` tensor in ``call.out_dtype``.
        """


class GEMMW4A16FwdInterface(KernelInterface):
    """W4A16 NT matmul with group-wise affine dequantization of a prepacked weight."""

    request = GEMMW4A16Call

    @abstractmethod
    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zero: torch.Tensor,
    ) -> torch.Tensor:
        """Multiply the activations by the dequantized INT4 weight; nothing is in place.

        Every tensor is contiguous on ``call.device``. Weight element ``(n, k)`` is
        ``(q - weight_zero[n, g]) * weight_scale[n, g]`` with ``g = k // call.group_size``
        and ``q`` its INT4 value. *packed_weight* is in the order
        :class:`W4A16RepackFwdInterface` produces, which has the same shape and dtype as the
        row-major packing and cannot be told from it at runtime.

        Args:
            activation: ``(call.m, call.k)`` in ``call.dtype``.
            packed_weight: ``(call.n, call.k // 2)`` ``uint8``, two INT4 per byte.
            weight_scale: ``(call.n, call.k // call.group_size)`` in ``call.dtype``.
            weight_zero: ``(call.n, call.k // call.group_size)`` ``uint8``.

        Returns:
            A new ``(call.m, call.n)`` tensor in ``call.dtype``.
        """


class W4A16RepackFwdInterface(KernelInterface):
    """The weight order :class:`GEMMW4A16FwdInterface` reads, produced once at load time."""

    request = W4A16RepackCall

    @abstractmethod
    def forward(self, packed_weight: torch.Tensor) -> torch.Tensor:
        """Reorder the nibbles of a row-major packed weight; nothing is written in place.

        The order is the one this backend's W4A16 GEMM decodes, so the two are replaced
        together.

        Args:
            packed_weight: ``(call.n, call.packed_k)`` ``uint8`` on ``call.device``,
                contiguous, two INT4 per byte with even K in the low nibble.

        Returns:
            A new ``(call.n, call.packed_k)`` ``uint8`` tensor holding the same nibbles.
        """


class GEMMW4A8FwdInterface(KernelInterface):
    """W4A8 NT matmul: FP8 activations times a group-scaled signed INT4 weight."""

    request = GEMMW4A8Call

    @abstractmethod
    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_group_scale: torch.Tensor,
        weight_channel_scale: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Multiply the FP8 activations by the scaled INT4 weight; nothing is in place.

        Every tensor is contiguous on ``call.device``. Weight element ``(n, k)`` enters the
        FP8 tensor-core product as ``float8_e4m3fn(q * weight_group_scale[n, g])``, rounded
        to nearest even, with ``g = k // call.group_size`` and ``q`` its signed INT4 value;
        output element ``(m, n)`` is ``bfloat16(acc * weight_channel_scale[n] *
        activation_scale[m])``. *packed_weight* is in the order
        :class:`W4A8RepackFwdInterface` produces, which has the same shape and dtype as the
        row-major packing and cannot be told from it at runtime. Its storage may also hold
        the decode tables the repack derived from the group scales.

        Args:
            activation: ``(call.m, call.k)`` ``float8_e4m3fn``.
            packed_weight: ``(call.n, call.k // 2)`` ``uint8``, two INT4 per byte.
            weight_group_scale: ``(call.n, call.k // call.group_size)`` ``float8_e4m3fn``.
            weight_channel_scale: ``(call.n,)`` ``float32``.
            activation_scale: ``(call.m,)`` ``float32``.

        Returns:
            A new ``(call.m, call.n)`` ``bfloat16`` tensor.
        """


class W4A8RepackFwdInterface(KernelInterface):
    """The weight order :class:`GEMMW4A8FwdInterface` reads, produced once at load time."""

    request = W4A8RepackCall

    @abstractmethod
    def forward(
        self, packed_weight: torch.Tensor, weight_group_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Reorder and re-encode the nibbles of a row-major packed weight; nothing is in place.

        The order, nibble code and table layout are the ones this backend's W4A8 GEMMs decode,
        so the four are replaced together.

        Args:
            packed_weight: ``(call.n, call.k // 2)`` ``uint8`` on ``call.device``,
                contiguous, two signed two's-complement INT4 per byte with even K in the
                low nibble.
            weight_group_scale: ``(call.n, call.k // 128)`` ``float8_e4m3fn`` on
                ``call.device``, contiguous, or None. When given, the storage of the result
                also holds the decode tables of these scales, after the weight bytes.

        Returns:
            A new ``(call.n, call.k // 2)`` ``uint8`` tensor holding the same weights.
        """


class BMMFwdInterface(KernelInterface):
    """Batched dense matmul, one independent GEMM per batch item."""

    request = BMMCall

    @abstractmethod
    def forward(
        self, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Multiply the two batches into ``out``, or into a new tensor.

        Both operands are on ``call.device`` in ``call.dtype``, which is ``float16`` or
        ``bfloat16``; the contraction accumulates in ``float32``. ``b`` is contiguous; ``a``
        has a unit stride along its last axis and any other strides; ``out`` has any strides.

        Args:
            a: ``(call.batch, call.m, call.k)``.
            b: ``(call.batch, call.k, call.n)``.
            out: ``(call.batch, call.m, call.n)`` in ``call.dtype``, sharing no byte with
                ``a`` or ``b``, or None.

        Returns:
            ``out`` holding the product, or a new contiguous
            ``(call.batch, call.m, call.n)`` tensor in ``call.dtype`` without one.
        """


class BMMFP8FwdInterface(KernelInterface):
    """Batched FP8 matmul with one per-tensor scale on each operand."""

    request = BMMFP8Call

    @abstractmethod
    def forward(
        self, a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
    ) -> torch.Tensor:
        """Multiply the two batches and apply both scales; nothing is in place.

        Every tensor is contiguous on ``call.device``; *b* is K-innermost, since FP8 WGMMA
        has no transposed operand mode.

        Args:
            a: ``(call.batch, call.m, call.k)`` in ``call.dtype``.
            b: ``(call.batch, call.n, call.k)`` in ``call.dtype``.
            scale_a: A one-element ``float32`` tensor scaling every element of *a*.
            scale_b: A one-element ``float32`` tensor scaling every element of *b*.

        Returns:
            A new ``(call.batch, call.m, call.n)`` tensor in ``call.out_dtype``.
        """


class BMMW8A16FwdInterface(KernelInterface):
    """Batched matmul of bfloat16 activations against e4m3 weights dequantized by their
    128x128 block scales.
    """

    request = BMMW8A16Call

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply each activation batch item by its dequantized weight into ``out``, or into
        a new tensor.

        Every tensor is on ``call.device``. ``b`` and ``scale`` are contiguous; ``a`` has a
        unit stride along its last axis and any other strides; ``out`` has any strides.

        Args:
            a: ``(call.batch, call.m, call.k)`` bfloat16.
            b: ``(call.batch, call.n, call.k)`` e4m3 codes.
            scale: ``(call.batch, ceil(call.n / 128), call.k / 128)`` float32 block scales.
            out: ``(call.batch, call.m, call.n)`` bfloat16, sharing no byte with ``a``,
                ``b`` or ``scale``, or None.

        Returns:
            ``out`` holding the product, or a new contiguous ``(call.batch, call.m, call.n)``
            bfloat16 tensor without one.
        """


class BMMFP8TransposeFwdInterface(KernelInterface):
    """The axis swap that puts a batched FP8 operand K-innermost for the WGMMA kernel."""

    request = BMMFP8TransposeCall

    @abstractmethod
    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """Swap the last two axes; nothing is written in place.

        Data movement only: the result is bit-identical to
        ``src.transpose(-2, -1).contiguous()``.

        Args:
            src: Contiguous ``(call.batch, call.rows, call.cols)`` in ``call.dtype`` on
                ``call.device``.

        Returns:
            A new contiguous ``(call.batch, call.cols, call.rows)`` tensor in
            ``call.dtype``.
        """


@dataclasses.dataclass(frozen=True)
class GroupedGEMMCall(CallSpec):
    """One grouped GEMM over a tight, per-group row layout.

    ``numel`` and ``num_experts`` are the declared spread, not the routed one: the
    routing lands on the device, so a region over these holds for every call.
    """

    numel: int = 0
    num_experts: int = 0
    n: int = 0
    k: int = 0
    dtype: torch.dtype | None = None
    transpose_a: bool = False
    transpose_b: bool = True


class GroupedGEMMFwdInterface(KernelInterface):
    """One GEMM per group, with the groups packed along a single axis.

    ``transpose_a`` says which axis the groups split: rows of *a* (NT / NN), or the
    contraction (TN / TT). ``transpose_b`` says whether the per-group operand is stored
    transposed.
    """

    request = GroupedGEMMCall

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        batch_sizes: torch.Tensor,
        batch_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Run every group's GEMM; nothing is written in place.

        Every tensor is contiguous on ``call.device``, the operands in ``call.dtype``.
        The metadata values are the caller's obligation and are not checked, since
        checking them would synchronise: ``batch_sizes`` sums to ``call.numel`` and
        ``batch_offsets`` is its exclusive prefix sum.

        Args:
            a: ``(call.numel, call.k)``, or ``(call.numel, call.n)`` when
                ``call.transpose_a``.
            b: ``(call.num_experts, call.n, call.k)`` when ``call.transpose_b``, else
                ``(call.num_experts, call.k, call.n)``; with ``call.transpose_a``,
                ``(call.k, call.numel)`` or ``(call.numel, call.k)``.
            batch_sizes: ``(call.num_experts,)`` ``int32`` rows per group.
            batch_offsets: ``(call.num_experts,)`` ``int32`` start row of each group.

        Returns:
            A new tensor in ``call.dtype``: ``(call.numel, call.n)``, or
            ``(call.num_experts, call.n, call.k)`` when ``call.transpose_a``.
        """
