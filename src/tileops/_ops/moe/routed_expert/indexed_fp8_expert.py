"""Block-scaled FP8 expert MLP of one token, its experts read by id: gate/up, then down."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import torch
from torch import Tensor

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.moe import (
    IndexedExpertCall,
    IndexedExpertDownFP8FwdInterface,
    IndexedExpertDownFP8Kernel,
    IndexedExpertFP8Call,
    IndexedExpertGateUpFP8FwdInterface,
    IndexedExpertGateUpFP8Kernel,
    IndexedWeightedReduceFwdInterface,
    IndexedWeightedReduceKernel,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["IndexedExpertDownFP8FwdOp", "IndexedExpertGateUpFP8FwdOp"]


class IndexedExpertGateUpFP8FwdOp(Op):
    """The gate/up half of a routed FP8 expert MLP, from FP8 rows to FP8 rows.

    Route ``k`` projects the token through expert ``topk_ids[0, k]``'s gate and up weights,
    applies ``SiLUAndMulFwdOp``'s SwiGLU and quantizes each 128 columns of the result as
    ``FP8QuantPerTokenGroupFwdOp(128, eps=eps)`` does. Each 128-wide K block is contracted from
    the raw FP8 values, multiplied by its two scales and added in float32; the projection and
    the activation each round once to bfloat16. ``IndexedExpertDownFP8FwdOp`` takes the rows.

    The in-tree kernel serves one token (``T = 1``) on SM90. The ids are not checked, since
    checking would synchronise; one outside ``[0, E)`` reads outside the weights.

    Accuracy: each scale is within ``2e-2`` relative of an fp32 reference's, and each code times
    its scale within one e4m3 step of the reference's.
    """

    contraction_dtype_from = "w_gate_up"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "expert_gate_up_fp8": IndexedExpertGateUpFP8Kernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "expert_gate_up_fp8": IndexedExpertGateUpFP8FwdInterface
    }

    def __init__(
        self, swiglu_limit: float = 0.0, eps: float = 1e-10, *, target: Target = None
    ) -> None:
        """Fix the activation's clamp and the quantizer's floor; the extents come per call.

        Args:
            swiglu_limit: A positive limit clamps the gate to at most it and the up value to
                within plus or minus it, before the activation; 0 clamps neither.
            eps: Floor of each group's absolute maximum.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.swiglu_limit = swiglu_limit
        self.eps = eps
        super().__init__(target=target)

    def roofline_data_terms(self) -> dict[str, int]:
        """The experts this call's routing selected, which its weight reads follow."""
        from tileops._perf.formulas import routed_active_experts

        return {"active_experts": routed_active_experts(self.last_call)}

    def forward(
        self,
        x: Tensor,
        x_scale: Tensor,
        w_gate_up: Tensor,
        w_gate_up_scale: Tensor,
        topk_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project, activate and quantize each route of the token.

        Args:
            x: $[T \\times H]$ ``float8_e4m3fn`` tokens.
            x_scale: $[T \\times H / 128]$ float32 scales of ``x``.
            w_gate_up: $[E \\times 2F \\times H]$ ``float8_e4m3fn`` weights, each expert's gate
                rows, then its up rows.
            w_gate_up_scale: $[E \\times 2F / 128 \\times H / 128]$ float32 block scales.
            topk_ids: $[T \\times K]$ int32 expert of each route.

        Returns:
            $[T \\times K \\times F]$ ``float8_e4m3fn`` codes in route order, and their
            $[T \\times K \\times F / 128]$ float32 scales.
        """
        experts, ffn2, hidden = w_gate_up.shape
        kernel = self.kernel_for(
            "expert_gate_up_fp8",
            lambda: IndexedExpertFP8Call(
                num_tokens=topk_ids.shape[0],
                top_k=topk_ids.shape[1],
                num_experts=experts,
                hidden_size=hidden,
                ffn_size=ffn2 // 2,
                swiglu_limit=float(self.swiglu_limit),
                quant_eps=float(self.eps),
                device=x.device,
            ),
        )
        return kernel(x, x_scale, w_gate_up, w_gate_up_scale, topk_ids)


class IndexedExpertDownFP8FwdOp(Op):
    """The down half of a routed FP8 expert MLP and the weighted sum of the token's routes.

    ``output = sum_k topk_weights[0, k] * (x[0, k] @ w_down[topk_ids[0, k]]^T) + residual``,
    with ``x`` the rows ``IndexedExpertGateUpFP8FwdOp`` returns. Each 128-wide K block is
    contracted from the raw FP8 values, multiplied by its two scales and added in float32, and
    each route's projection rounds once to bfloat16. The sum runs in float32 in route order,
    adds the ``residual`` (for example a shared expert's output) and is cast once.

    The in-tree kernel serves one token (``T = 1``) on SM90. The ids are not checked, since
    checking would synchronise; one outside ``[0, E)`` reads outside the weights.
    """

    contraction_dtype_from = "w_down"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "expert_down_fp8": IndexedExpertDownFP8Kernel,
        "weighted_reduce": IndexedWeightedReduceKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "expert_down_fp8": IndexedExpertDownFP8FwdInterface,
        "weighted_reduce": IndexedWeightedReduceFwdInterface,
    }

    def __init__(self, *, target: Target = None) -> None:
        """Every extent comes per call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    roofline_data_terms = IndexedExpertGateUpFP8FwdOp.roofline_data_terms

    def forward(
        self,
        x: Tensor,
        x_scale: Tensor,
        w_down: Tensor,
        w_down_scale: Tensor,
        topk_weights: Tensor,
        topk_ids: Tensor,
        *,
        out: Tensor | None = None,
        residual: Tensor | None = None,
    ) -> Tensor:
        """Project each route down and reduce the token's routes.

        Args:
            x: $[T \\times K \\times F]$ ``float8_e4m3fn`` rows in route order.
            x_scale: $[T \\times K \\times F / 128]$ float32 scales of ``x``.
            w_down: $[E \\times H \\times F]$ ``float8_e4m3fn`` weights.
            w_down_scale: $[E \\times H / 128 \\times F / 128]$ float32 block scales.
            topk_weights: $[T \\times K]$ float32 routing weights.
            topk_ids: $[T \\times K]$ int32 expert of each route.
            out: Optional $[T \\times H]$ bfloat16 buffer the result is written into. It must
                overlap no input, or a ``ValueError`` is raised before anything runs.
            residual: $[T \\times H]$ bfloat16 added before the cast, or ``None``.

        Returns:
            The $[T \\times H]$ bfloat16 result: ``out`` when given, else a new tensor.
        """
        tokens, top_k = topk_ids.shape
        experts, hidden, ffn = w_down.shape
        down = self.kernel_for(
            "expert_down_fp8",
            lambda: IndexedExpertFP8Call(
                num_tokens=tokens,
                top_k=top_k,
                num_experts=experts,
                hidden_size=hidden,
                ffn_size=ffn,
                device=x.device,
            ),
        )
        reduce = self.kernel_for(
            "weighted_reduce",
            lambda: IndexedExpertCall(
                num_tokens=tokens,
                top_k=top_k,
                num_experts=experts,
                hidden_size=hidden,
                ffn_size=ffn,
                dtype=torch.bfloat16,
                has_residual=residual is not None,
                device=x.device,
            ),
        )
        rows = down(x, x_scale, w_down, w_down_scale, topk_ids)
        output = rows.new_empty(tokens, hidden) if out is None else out
        return reduce(rows, topk_weights, output, residual)
