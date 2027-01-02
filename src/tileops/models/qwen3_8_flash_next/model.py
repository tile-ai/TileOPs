"""Flash-Next's single-device text decoder, with PLE and four residual streams."""

from typing import Any

import torch

from tileops.models._causal_lm import CausalLM
from tileops.models._components.step import rope_cos_sin
from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.models.qwen3_8_flash_next.layers import DecoderLayer, GatedResidual, Step
from tileops.models.qwen3_8_flash_next.loader import load_weights
from tileops.models.qwen3_8_flash_next.ops import ModelOps

__all__ = ["Qwen3_8FlashNextForCausalLM"]


class Qwen3_8FlashNextForCausalLM(CausalLM):
    """Embedding, hybrid decoder layers, a final stream mixer and an untied LM head.

    ``fused_decode=True`` enables the single-token BF16 residual fusions at the
    published channel widths on SM90 with at least 132 SMs. Prefill and the final
    mixer use the ordinary public operators. The fused path requires complete
    single-device experts; it provides no tensor/expert-parallel communication.
    """

    _config_type = Qwen3_8FlashNextConfig
    _load_weights = staticmethod(load_weights)

    def __init__(
        self, config: Qwen3_8FlashNextConfig, *, fused_decode: bool = False, **options: Any
    ):
        """Build the model for ``config``; ``options`` are ``CausalLM``'s keywords.

        Args:
            config: The model config.
            fused_decode: Use the single-token fused decode path the class describes.
        """
        super().__init__(config, **options)
        self._ops = ModelOps(config, fused_decode=fused_decode)
        self._layers = [
            DecoderLayer(config, i, self.max_seq_len, self.device, pack_experts=fused_decode)
            for i in range(config.num_hidden_layers)
        ]
        self._final_mixer = GatedResidual(config, use_combine=False)
        self._cos_sin = rope_cos_sin(config, self.max_seq_len, self.device)
        self._embed: torch.Tensor
        self._lm_head: torch.Tensor

    def reset(self) -> None:
        for layer in self._layers:
            layer.reset()
        super().reset()

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(start_pos, seqlen, self._cos_sin)

    def _streams(self, ids: torch.Tensor) -> torch.Tensor:
        """Repeat each token's embedding into the residual streams."""
        return self._ops.embedding(ids[0], self._embed).repeat(1, self.config.hc_count)

    def _logits(self, h: torch.Tensor) -> torch.Tensor:
        """Float32 vocabulary logits of the last token after the final stream mixer."""
        mixed, _ = self._final_mixer.mix(self._ops, h[-1:])
        return self._ops.gemm_f32(mixed, self._lm_head)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self._streams(ids)
        for layer in self._layers:
            h = layer(self._ops, h, ids, step)
        return self._logits(h)
