"""The chain speculative sampling op."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.contracts.sampling import ChainSpeculativeSamplingFwdInterface, SamplingCall

__all__ = ["ChainSpeculativeSamplingFwdOp"]


class ChainSpeculativeSamplingFwdOp(Op):
    """Chain speculative sampling: verifies each request's ``N`` draft tokens in order.

    Draft token ``i`` is accepted with probability ``min(1, target / draft)`` at its id, as
    FlashInfer's ``chain_speculative_sampling`` tests ``u * draft < target``. At the first
    rejection a token is drawn from ``normalize(max(0, target - draft))`` of that position and
    the rest of the row is ``-1``. When every draft is accepted, a bonus token is drawn from
    target row ``N``. Probability rows must be finite, non-negative and normalized, and each
    draft token must have positive draft probability.

    The draws are a function of the Philox state ``(seed, offset)``: the same pair and inputs
    give the same result, whatever the batch. Other implementations need not draw the same
    tokens from one pair. ``num_accepted`` and the accepted prefix equal the float32 reference's
    exactly.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "chain_speculative_sampling": ChainSpeculativeSamplingFwdInterface
    }

    def forward(
        self,
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify the draft chains and draw the token after each accepted prefix.

        Args:
            draft_probs: ``[B, N, V]`` float32 draft model probabilities.
            draft_token_ids: ``[B, N]`` int32 draft tokens, each in ``[0, V)``.
            target_probs: ``[B, N + 1, V]`` float32 target model probabilities.
            seed: ``[1]`` int64 Philox seed.
            offset: ``[1]`` int64 Philox offset.

        Returns:
            output_token_ids: ``[B, N + 1]`` int32: the accepted drafts, the drawn token, then
                ``-1``.
            num_accepted: ``[B]`` int32 accepted prefix length, the bonus token excluded.
        """
        draft_probs = draft_probs.contiguous()
        draft_token_ids = draft_token_ids.contiguous()
        target_probs = target_probs.contiguous()
        seed = seed.contiguous()
        offset = offset.contiguous()
        batch, num_draft, vocab = draft_probs.shape
        kernel = self.kernel_for(
            "chain_speculative_sampling",
            lambda: SamplingCall(
                device=draft_probs.device,
                batch=batch,
                vocab=vocab,
                dtype=draft_probs.dtype,
                num_draft=num_draft,
            ),
        )
        return kernel(draft_probs, draft_token_ids, target_probs, seed, offset)
