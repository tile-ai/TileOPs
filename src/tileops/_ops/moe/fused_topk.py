"""MoE fused top-k routing operator."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.moe import FusedTopKCall, FusedTopKFwdInterface

__all__ = ["FusedTopKFwdOp"]


class FusedTopKFwdOp(Op):
    """Mixture-of-Experts (MoE) top-k routing: each token's expert weights and ids.

    Scores router logits (softmax, sigmoid or ``sqrt(softplus(x))``) and selects the top-k
    experts per token, or takes them from ``expert_ids``. Scoring runs in float32. An expert or
    group within 1e-5 relative plus 1e-6 absolute of the last one kept may replace it; otherwise
    selection matches the float32 reference, ties to the lower index. NaN ranks above every
    number. Every row returns ``top_k`` distinct experts. Weights are within 1e-4 relative of
    the float32 scores.

    With ``num_expert_group > 1`` (DeepSeek grouped routing) each group of consecutive experts is
    scored by the sum of its two best biased scores with ``correction_bias``, else by its best
    score; top-k is selected inside the ``topk_group`` best groups, ties to the lower group
    index. An expert of a dropped group scores -inf, so it ties with a kept expert scoring
    -inf. Weights are the unbiased scores, renormalized when ``renormalize``, times
    ``routed_scaling_factor``.

    ``scoring_func="sqrtsoftplus"`` and ``expert_ids`` follow DeepSeek-V4-Flash's gate. Under
    sigmoid, a logit below about -87 scores 0; a renormalized row of only such logits
    returns NaN. Softmax selection with a ``correction_bias`` raises ``OpNotAvailableError``.

    Example:
        ```python linenums="1"
        op = FusedTopKFwdOp(top_k=8)
        topk_weights, topk_ids = op(gating_output)
        # topk_weights: [512, 8] float32
        # topk_ids:     [512, 8] int32
        ```
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "fused_topk": FusedTopKFwdInterface
    }

    def __init__(
        self,
        top_k: int,
        scoring_func: str = "softmax",
        renormalize: bool = False,
        num_expert_group: int = 1,
        topk_group: int = 1,
        routed_scaling_factor: float = 1.0,
        *,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            top_k: Number of experts to select per token K.
            scoring_func: "softmax" (Qwen3/Qwen2), "sigmoid" (DeepSeek-V3/GLM-4/Kimi K2)
                or "sqrtsoftplus" (DeepSeek-V4). A ``correction_bias`` passed to ``forward``
                is added to the scores for selection only, and the output weights stay the
                original scores.
            renormalize: If True, normalize top-k weights to sum to 1.
            num_expert_group: Groups of consecutive experts the selection is restricted
                by; must divide E. 1 (the default) selects over all experts. DeepSeek-V3: 8.
            topk_group: Groups kept per token, at most ``num_expert_group``; they must hold
                at least ``top_k`` experts. DeepSeek-V3: 4.
            routed_scaling_factor: Positive multiplier on the returned weights, applied
                after renormalization. DeepSeek-V3: 2.5.
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for the
                in-tree kernels, or ``None`` to decide from the input device.
        """
        self.top_k = top_k
        self.scoring_func = scoring_func
        self.renormalize = renormalize
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.routed_scaling_factor = routed_scaling_factor
        super().__init__(target=target)

    def forward(
        self,
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor | None = None,
        *,
        expert_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run top-k routing.

        Args:
            gating_output: ``[T, E]`` router logits, ``bfloat16``, ``float16`` or ``float32``.
            correction_bias: ``[E]`` ``float32`` per-expert bias added for selection only, or
                ``None``. Not read with ``expert_ids``.
            expert_ids: ``[T, K]`` ``int32`` experts chosen by the caller, or ``None`` to select
                them. With it, the weights are the scores of the given experts.

        Returns:
            topk_weights: ``[T, K]`` ``float32``, times ``routed_scaling_factor``.
            topk_ids: ``[T, K]`` ``int32``.
        """
        num_tokens, num_experts = gating_output.shape
        kernel = self.kernel_for(
            "fused_topk",
            lambda: FusedTopKCall(
                num_tokens=num_tokens,
                num_experts=num_experts,
                top_k=self.top_k,
                scoring_func=self.scoring_func,
                renormalize=self.renormalize,
                with_correction_bias=correction_bias is not None,
                with_expert_ids=expert_ids is not None,
                num_expert_group=self.num_expert_group,
                topk_group=self.topk_group,
                routed_scaling_factor=self.routed_scaling_factor,
                dtype=gating_output.dtype,
                device=gating_output.device,
            ),
        )
        return kernel(gating_output, correction_bias, expert_ids)
