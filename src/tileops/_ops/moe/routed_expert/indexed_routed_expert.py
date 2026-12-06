"""Indexed small-route expert MLP implementation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from torch import Tensor

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.moe import (
    IndexedExpertCall,
    IndexedExpertMLPFwdInterface,
    IndexedExpertMLPKernel,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["IndexedExpertMLPFwdOp"]


class IndexedExpertMLPFwdOp(Op):
    """Route-major expert MLP: what ``FusedMoEExpertsFwdOp`` computes for ``silu_and_mul``
    without biases, with each of the ``T * K`` routes a row of its expert's GEMM.

    Routes that share an expert read its weights once, so the roofline prices one weight
    read per distinct expert. Suited to calls with few routes per expert.
    """

    contraction_dtype_from = "D"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "indexed_expert_mlp": IndexedExpertMLPKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "indexed_expert_mlp": IndexedExpertMLPFwdInterface
    }

    def __init__(
        self,
        routed_scaling_factor: float = 1.0,
        *,
        target: Target = None,
    ) -> None:
        """Fix the scalar applied to the reduced output; the route extents come per call.

        Args:
            routed_scaling_factor: Scalar applied to the final reduced output.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.routed_scaling_factor = routed_scaling_factor
        super().__init__(target=target)

    def roofline_data_terms(self) -> dict[str, int]:
        """The experts this call's routing selected, which its weight reads follow."""
        from tileops._perf.formulas import routed_active_experts

        return {"active_experts": routed_active_experts(self.last_call)}

    def forward(
        self,
        hidden_states: Tensor,
        w_gate_up: Tensor,
        w_down: Tensor,
        topk_weights: Tensor,
        topk_ids: Tensor,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Run the routed expert MLP and reduce each token's routes.

        Args:
            hidden_states: $[T \\times H]$ tokens.
            w_gate_up: $[E \\times 2F \\times H]$ stacked gate and up weights.
            w_down: $[E \\times H \\times F]$ down weights.
            topk_weights: $[T \\times K]$ float32 routing weights.
            topk_ids: $[T \\times K]$ int32 expert of each route.
            out: Optional $[T \\times H]$ buffer the result is written into. It must not
                overlap ``topk_weights``, which the reduction reads while it writes ``out``,
                or a ``ValueError`` is raised before anything runs.

        Returns:
            The $[T \\times H]$ weighted and reduced result: ``out`` when given, else a new
            tensor.
        """
        tokens, top_k = topk_ids.shape
        experts, ffn2, hidden = w_gate_up.shape
        kernel = self.kernel_for(
            "indexed_expert_mlp",
            lambda: IndexedExpertCall(
                num_tokens=tokens,
                top_k=top_k,
                num_experts=experts,
                hidden_size=hidden,
                ffn_size=ffn2 // 2,
                dtype=hidden_states.dtype,
                routed_scaling_factor=self.routed_scaling_factor,
                device=hidden_states.device,
            ),
        )
        return kernel(hidden_states, w_gate_up, w_down, topk_weights, topk_ids, out)
