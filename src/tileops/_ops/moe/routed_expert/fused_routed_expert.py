"""Routed expert MLP with indexed and tight backends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from torch import Tensor

from tileops._ops.moe.contracts import ContiguousLayoutSpec, RoutingEpilogueSpec
from tileops._ops.moe.routed_expert.indexed_routed_expert import IndexedExpertMLPFwdOp
from tileops._ops.moe.staged import (
    MoEGroupedGEMMFwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["FusedMoEExpertsFwdOp"]


_TIGHT = ContiguousLayoutSpec.tight_physical_psum()


class FusedMoEExpertsFwdOp(Op):
    """Routed expert MLP: tokens and their routing in, the routing-weighted sum per token out.

    ``output[t] = scale * sum_k w[t, k] * (down_k(act(gate_up_k(h[t]) + b_gate_up[k]))
    + b_down[k])`` over each token's routed experts ``k``, where ``scale`` is
    ``routed_scaling_factor``. Each bias joins its GEMM's result before the activation or the
    cast; the routing weight then scales the biased down output. The biases are optional and
    independent of each other and of the activation.

    ``act`` is the gated activation ``activation`` names, and ``w_gate_up`` and
    ``b_gate_up`` hold gate and up rows in the order it reads, both as
    ``MoEGroupedGEMMFwdOp`` defines them.

    A call with ``T * K <= 2 * E`` on ``silu_and_mul`` with no bias, ``H % 128 == 0`` and
    ``F % 256 == 0`` runs ``IndexedExpertMLPFwdOp``; every other call runs the staged
    pipeline.
    """

    contraction_dtype_from = "D"

    delegate_types: ClassVar[Mapping[str, type[Op]]] = {
        "pre_permute": MoEPrePermuteWithScalesFwdOp,
        "gate_up": MoEGroupedGEMMFwdOp,
        "down": MoEGroupedGEMMFwdOp,
        "post_permute": MoEPostPermuteFwdOp,
        "indexed_small_route": IndexedExpertMLPFwdOp,
    }

    def __init__(
        self,
        routed_scaling_factor: float = 1.0,
        *,
        activation: str = "silu_and_mul",
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            routed_scaling_factor: Scalar applied to the final reduced output.
            activation: Gated activation applied to gate_up: 'silu_and_mul' or
                'gelu_and_mul' over a stacked ``w_gate_up``, 'swigluoai' over an
                interleaved one.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.routed_scaling_factor = routed_scaling_factor
        self.activation = activation
        super().__init__(target=target)
        # Build the sub-ops now: a traced forward cannot build one on a miss.
        self._gate_up()
        self._down()
        self._post_permute()
        self._indexed_mlp()

    def _gate_up(self) -> Op:
        return self.delegate_for("gate_up", None, layout=_TIGHT, activation=self.activation)

    def _down(self) -> Op:
        return self.delegate_for("down", None, layout=_TIGHT)

    def _post_permute(self) -> Op:
        epilogue = RoutingEpilogueSpec(routed_scaling_factor=self.routed_scaling_factor)
        return self.delegate_for("post_permute", None, layout=_TIGHT, epilogue=epilogue)

    def _indexed_mlp(self) -> Op | None:
        """The indexed small-route pipeline, which fuses only the SiLU activation."""
        if self.activation != "silu_and_mul":
            return None
        return self.delegate_for(
            "indexed_small_route", None, routed_scaling_factor=self.routed_scaling_factor
        )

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
        b_gate_up: Tensor | None = None,
        b_down: Tensor | None = None,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Run the local expert pipeline and reduce each token's routes.

        Args:
            hidden_states: $[T \\times H]$ tokens.
            w_gate_up: $[E \\times 2F \\times H]$ gate and up weights, stacked or
                interleaved as ``activation`` reads them.
            w_down: $[E \\times H \\times F]$ down weights.
            topk_weights: $[T \\times K]$ float32 routing weights.
            topk_ids: $[T \\times K]$ int32 expert of each route.
            b_gate_up: Optional $[E \\times 2F]$ gate/up bias in ``w_gate_up``'s row order.
            b_down: Optional $[E \\times H]$ down bias.
            out: Optional $[T \\times H]$ buffer the reduced result is written into. It
                must not overlap ``topk_weights``, which the reduction reads while it writes
                ``out``, or a ``ValueError`` is raised before anything runs.

        Returns:
            The $[T \\times H]$ reduced result: ``out`` when given, else a new tensor.
        """
        tokens, top_k = topk_ids.shape
        experts, ffn2, hidden = w_gate_up.shape
        output = hidden_states.new_empty(hidden_states.shape) if out is None else out
        indexed = self._indexed_mlp()
        # The indexed kernels add no bias.
        if (
            indexed is not None
            and b_gate_up is None
            and b_down is None
            and hidden % 128 == 0
            and (ffn2 // 2) % 256 == 0
            and tokens * top_k <= 2 * experts
        ):
            return indexed(hidden_states, w_gate_up, w_down, topk_weights, topk_ids, out=output)
        pre_permute = self.delegate_for(
            "pre_permute", experts, layout=_TIGHT, num_local_experts=experts
        )
        expert_input, physical_ends, inverse_indices = pre_permute(hidden_states, topk_ids)[:3]
        activated = self._gate_up()(expert_input, w_gate_up, physical_ends, bias=b_gate_up)
        expert_output = self._down()(activated, w_down, physical_ends, bias=b_down)
        return self._post_permute()(expert_output, topk_weights, inverse_indices, out=output)
