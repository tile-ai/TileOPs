"""``FP8LightningIndexQueryFwdOp``'s reference, inputs and verification."""

import math

import torch

from workloads.device import run_device
from workloads.numerics import Custom, zeroed_input
from workloads.quantization.fp8_quant import fp8_quant_per_group
from workloads.quantization.quantize import fp4_quant_per_group
from workloads.transform import hadamard_transform
from workloads.workload_base import CallWorkload, WorkloadBase


def _transform(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seqlen_offsets: int | torch.Tensor
) -> torch.Tensor:
    """Each head row of *q* with its trailing ``2 * Rh`` columns rotated by adjacent pairs, then
    :func:`hadamard_transform`ed: the bfloat16 rows the FP4 fake quantization reads.

    Token ``s`` reads table row ``s + seqlen_offsets``, the nearest row where that falls
    outside. A pair ``(lo, hi)`` becomes ``lo * c - hi * s`` and ``lo * s + hi * c`` with the
    second product of each rounded to float32 first, the fused multiply-add the op states:
    the rest is exact in float64 and rounds to float32, then to bfloat16.
    """
    seqlen, _, dim = q.shape
    offset = seqlen_offsets.long() if isinstance(seqlen_offsets, torch.Tensor) else seqlen_offsets
    rows = (torch.arange(seqlen, device=q.device) + offset).clamp(0, cos.shape[0] - 1)
    c, s = cos[rows].double().unsqueeze(1), sin[rows].double().unsqueeze(1)
    rotated = q.clone()
    pairs = rotated[..., dim - 2 * cos.shape[1] :]
    lo, hi = pairs[..., 0::2].double(), pairs[..., 1::2].double()
    pairs[..., 0::2] = (lo * c - (hi * s).float().double()).float().to(q.dtype)
    pairs[..., 1::2] = (lo * s + (hi * c).float().double()).float().to(q.dtype)
    return hadamard_transform(rotated)


def _quantize(transformed: torch.Tensor, weights: torch.Tensor) -> tuple:
    """The codes and folded weights of the bfloat16 rows *transformed*:
    :func:`fp4_quant_per_group` per 32 columns, then :func:`fp8_quant_per_group` of each row
    under a power-of-two scale, its maximum floored at ``1e-4``, the scale times ``weights`` in
    float32."""
    seqlen, heads, dim = transformed.shape
    fake = fp4_quant_per_group(transformed.clone(), 32, inplace=True)[2]
    codes, scale = fp8_quant_per_group(fake, dim, 1e-4, True, torch.float32, False)
    return codes, weights.float() * scale.view(seqlen, heads)


def index_query(
    q: torch.Tensor,
    weights: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: int | torch.Tensor = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``FP8LightningIndexQueryFwdOp``'s reference: each head row's trailing ``2 * Rh``
    columns rotated by adjacent pairs as the op's fused multiply-adds round them,
    :func:`hadamard_transform`, :func:`fp4_quant_per_group` per 32 columns, then
    :func:`fp8_quant_per_group` of each row under a power-of-two scale, its maximum floored at
    ``1e-4``; the scale times ``weights`` in float32 is the second output."""
    return _quantize(_transform(q, cos, sin, seqlen_offsets), weights)


def _magnitude_step(x: torch.Tensor, step: int) -> torch.Tensor:
    """The bfloat16 *x* one representable value larger in magnitude (*step* 1) or smaller
    (*step* -1, a zero staying zero), its sign kept; infinities and NaNs as they are."""
    bits = x.view(torch.int16).int() & 0xFFFF
    sign, magnitude = bits & 0x8000, bits & 0x7FFF
    finite = magnitude < 0x7F80
    stepped = torch.where(finite, (magnitude + step).clamp(min=0), magnitude) | sign
    return torch.where(stepped >= 0x8000, stepped - 0x10000, stepped).to(torch.int16).view(x.dtype)


def index_query_verification(
    q: torch.Tensor,
    weights: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: int | torch.Tensor = 0,
) -> Custom:
    """Each product of a folded weight and its code equals the reference's computed from the
    reference's bfloat16 transformed rows, or from those rows all one bfloat16 step larger or
    all one smaller in magnitude; each folded weight is its weight times a positive power of
    two.

    The transform's float32 sums run in another order than the reference's, so a transformed
    value may round to its bfloat16 neighbour: that moves its FP4 code where the value sits
    one step from an e2m1 tie, and a block's or a row's scale where its maximum sits one step
    from a scale edge. A product the indexer reads, the weight times the fake-quantized value, is
    what is compared, so a row scale moved by the same step and its codes are accepted. A
    call without a query row has no output a zeroed query could change, and no control.
    """
    transformed = _transform(q, cos, sin, seqlen_offsets)
    candidates = [
        _quantize(rows, weights)
        for rows in (transformed, *(_magnitude_step(transformed, s) for s in (1, -1)))
    ]

    def products(codes: torch.Tensor, folded: torch.Tensor) -> torch.Tensor:
        return folded.unsqueeze(-1) * codes.float()

    def validate(got, expected) -> None:
        codes, folded = got
        nonzero = weights != 0
        ratio = (folded / weights.float())[nonzero]
        mantissa, _ = torch.frexp(ratio)
        assert bool(((ratio > 0) & (mantissa == 0.5)).all()), (
            "a folded weight is not its weight times a positive power of two"
        )
        made = products(codes, folded)
        matched = torch.zeros_like(made, dtype=torch.bool)
        for candidate in candidates:
            matched |= made == products(*candidate)
        assert bool(matched.all()), (
            f"{int((~matched).sum())} of {made.numel()} products match no rounding of the "
            "reference's transformed rows"
        )

    return Custom(
        validate,
        "products as the reference's from its transformed rows or their bfloat16 neighbours",
        controls=(zeroed_input(0, "q-zeroed"),) if q.numel() else (),
    )


class FP8LightningIndexQueryWorkload(WorkloadBase):
    """``seqlen`` tokens of ``heads`` rows of ``head_dim``, normal draws times ``magnitude``,
    their trailing ``2 * rotary_half`` columns rotated by unit-norm tables of ``table`` rows,
    from table row ``offset``: an int, or an int32 tensor where ``offset_tensor``."""

    def __init__(
        self,
        seqlen: int,
        heads: int,
        head_dim: int,
        rotary_half: int,
        table: int,
        offset: int = 0,
        offset_tensor: bool = False,
        weights_dtype: torch.dtype = torch.bfloat16,
        magnitude: float = 1.0,
    ) -> None:
        self.seqlen = seqlen
        self.heads = heads
        self.head_dim = head_dim
        self.rotary_half = rotary_half
        self.table = table
        self.offset = offset
        self.offset_tensor = offset_tensor
        self.weights_dtype = weights_dtype
        self.magnitude = magnitude

    def gen_inputs(self) -> tuple:
        device = run_device()
        shape = (self.seqlen, self.heads, self.head_dim)
        q = (torch.randn(shape, device=device) * self.magnitude).to(torch.bfloat16)
        weights = torch.randn(self.seqlen, self.heads, device=device).to(self.weights_dtype)
        angles = 2 * math.pi * torch.rand(self.table, self.rotary_half, device=device)
        offsets = (
            torch.tensor([self.offset], dtype=torch.int32, device=device)
            if self.offset_tensor
            else self.offset
        )
        return q, weights, angles.cos(), angles.sin(), offsets

    def ref_program(self, q, weights, cos, sin, seqlen_offsets=0):
        return index_query(q, weights, cos, sin, seqlen_offsets)

    def verification(self, q, weights, cos, sin, seqlen_offsets=0):
        return index_query_verification(q, weights, cos, sin, seqlen_offsets)


class FP8LightningIndexQueryCall(CallWorkload):
    """A manifest call of ``FP8LightningIndexQueryFwdOp`` checked against
    :func:`index_query`."""

    def ref_program(self, q, weights, cos, sin, seqlen_offsets=0):
        return index_query(q, weights, cos, sin, seqlen_offsets)

    def verification(self, q, weights, cos, sin, seqlen_offsets=0):
        return index_query_verification(q, weights, cos, sin, seqlen_offsets)
