"""DeepSeek-V4-Flash causal language model composed from TileOPs ops."""

from __future__ import annotations

from typing import Any

import torch

from tileops.models._causal_lm import CausalLM
from tileops.models.deepseek_v4_flash.config import DeepseekV4FlashConfig
from tileops.models.deepseek_v4_flash.layers import Block, MTPBlock, Step
from tileops.models.deepseek_v4_flash.loader import load_weights
from tileops.models.deepseek_v4_flash.ops import ModelOps, RoPETable

__all__ = ["DeepseekV4FlashForCausalLM"]


class DeepseekV4FlashForCausalLM(CausalLM):
    """DeepSeek-V4-Flash text decoder: embedding, mHC blocks, ``hc_head`` collapse and LM head.

    A call at ``start_pos`` 0 is a prefill; a later call is a decode step of one token. A
    decode phase is which compressors close a window and whether the indexers hold an entry.

    With ``mtp``, the model also builds and loads its MTP layer and keeps the last call's last
    decoder layer's streams, ``[S, hc_mult, dim]`` bfloat16, which :meth:`draft` reads. The MTP
    layer runs a request's positions as the decoder does: a draft at ``start_pos`` 0 the
    prefill's first positions, a later draft one position.
    """

    config_type = DeepseekV4FlashConfig
    load_weights = staticmethod(load_weights)

    def __init__(self, config: DeepseekV4FlashConfig, *, mtp: bool = False, **options: Any) -> None:
        """``options`` are :class:`CausalLM`'s; ``mtp`` builds the MTP layer, which the
        config must have, attending to a sliding window only."""
        super().__init__(config, **options)
        if mtp and config.n_mtp_layers != 1:
            raise ValueError(
                f"the model drafts with one MTP layer, the config has {config.n_mtp_layers}"
            )
        if mtp and config.compress_ratios[config.n_layers]:
            raise ValueError(
                "the MTP layer attends to a sliding window only, its compress ratio is "
                f"{config.compress_ratios[config.n_layers]}"
            )
        max_seq_len = self.max_seq_len
        self.ops = ModelOps(config, self.device)
        self.layers = [Block(config, i, max_seq_len, self.device) for i in range(config.n_layers)]
        self.mtp = MTPBlock(config, max_seq_len, self.device) if mtp else None
        blocks = self.layers + ([self.mtp.block] if self.mtp is not None else [])
        self._ratios = tuple(sorted({layer.attn.ratio for layer in self.layers} - {0}))
        self._indexed_ratios = tuple(r for r in self._ratios if config.indexed(r))
        ropes: dict[bool, RoPETable] = {}
        for layer in blocks:
            compressed = layer.attn.ratio != 0
            if compressed not in ropes:
                base = config.compress_rope_theta if compressed else config.rope_theta
                ratios = self._ratios if compressed else ()
                ropes[compressed] = RoPETable(
                    config, base, compressed, max_seq_len, self.device, ratios
                )
            layer.rope = ropes[compressed]
        self.embed: torch.Tensor
        self.norm: torch.Tensor
        self.head: torch.Tensor
        self.hc_head: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        if mtp:
            self._step_hidden = torch.empty(
                1, config.hc_mult, config.dim, dtype=torch.bfloat16, device=self.device
            )

    def _check_call(self, start_pos: int, seqlen: int) -> None:
        if start_pos and seqlen != 1:
            raise ValueError(f"a call after position 0 runs one token, got {seqlen}")

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(self.config, start_pos, seqlen, self.device)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self.streams(ids)
        for layer in self.layers:
            h = layer(self.ops, h, ids, step)
        h = self.ops.hc_post(*h)
        if self.mtp is not None:
            self._keep_hidden(h[0])
        return self.logits(h)

    def _draft(self, ids: torch.Tensor, step: Step, rows: torch.Tensor) -> torch.Tensor:
        """Return the MTP layer's logits for ``ids`` (``[1, S]``) at ``step``'s positions.

        ``rows`` holds the decoder's last-layer streams at those positions."""
        ops = self.ops
        h = self.mtp(ops, ops.embedding(ids[0], self.embed), rows.unsqueeze(0), ids, step)
        return self.logits(h, self.mtp)

    def _phase(self, step: Step) -> tuple[bool, ...]:
        """For each compression ratio, whether ``step`` closes a window, then for each indexed
        ratio, whether the indexer holds an entry."""
        return tuple(step.closes(r) for r in self._ratios) + tuple(
            step.has_entries(r) for r in self._indexed_ratios
        )

    def streams(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The ``hc_mult`` residual streams ``[1, S, hc_mult, dim]`` the layers take for
        ``input_ids`` (``[1, S]`` on ``device``): copies of each token's embedding."""
        x = self.ops.embedding(input_ids, self.embed)
        return x.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

    def logits(self, h: torch.Tensor, mtp: MTPBlock | None = None) -> torch.Tensor:
        """The float32 logits ``[1, vocab_size]`` of the last token of the layers' output
        streams ``h``, collapsed by ``hc_head`` and ``norm``, the MTP layer's if given."""
        own = self if mtp is None else mtp
        x = self.ops.hc_head(h[:, -1].contiguous(), *own.hc_head)
        return self.ops.gemm_f32(self.ops.norm(x, own.norm), self.head)
