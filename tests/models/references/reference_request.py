"""One request through a Hugging Face causal LM whose decoder layers return a tensor."""

from __future__ import annotations

import torch

__all__ = ["ReferenceRequest"]


class ReferenceRequest:
    """One request through a Hugging Face causal LM, call by call, as a model under test takes
    it; records each decoder layer's output of the last call in ``layers``."""

    def __init__(self, model) -> None:
        self.model = model
        self.cache = None
        self.layers: list[torch.Tensor] = []
        for layer in model.model.layers:
            layer.register_forward_hook(lambda _m, _args, out: self.layers.append(out))

    @torch.inference_mode()
    def __call__(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Run ``input_ids`` ``[1, S]`` from ``start_pos``; return the float32 logits of its
        last token, ``[1, vocab_size]``."""
        if start_pos == 0:
            self.cache = None
        device = self.model.lm_head.weight.device
        positions = torch.arange(start_pos, start_pos + input_ids.shape[1], device=device)
        self.layers = []
        out = self.model(
            input_ids=input_ids.to(device),
            position_ids=positions.view(1, -1),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        self.cache = out.past_key_values
        return out.logits[:, -1].float()
