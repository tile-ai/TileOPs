"""DeepSeek-V4-Flash causal language model composed from TileOPs ops."""

from __future__ import annotations

from typing import Any

import torch

from models.causal_lm import CausalLM
from models.deepseek_v4_flash.config import DeepseekV4FlashConfig
from models.deepseek_v4_flash.layers import Block, MTPBlock, Step
from models.deepseek_v4_flash.loader import load_weights
from models.deepseek_v4_flash.ops import ModelOps, RoPETable

__all__ = ["DeepseekV4FlashForCausalLM"]


class DeepseekV4FlashForCausalLM(CausalLM):
    """DeepSeek-V4-Flash text decoder: embedding, mHC blocks, ``hc_head`` collapse and LM head.

    A call at ``start_pos`` 0 is a prefill; a later call is a decode step of one token. A
    decode phase is which compressors close a window and whether the indexers hold an entry.

    With ``mtp``, the model also builds and loads its MTP layer and keeps the last call's last
    decoder layer's streams, ``hidden`` (``[S, hc_mult, dim]`` bfloat16), which :meth:`draft`
    reads: a prefill's own, and a decode step's in a fixed buffer its CUDA graph writes.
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
        self._call: tuple[int, int] | None = None
        self._draft_pos = 0

    def reset(self) -> None:
        """End the request; the next call must start at position 0."""
        self._call, self._draft_pos = None, 0
        super().reset()

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        seqlen = super()._continue(input_ids, start_pos)
        if start_pos and seqlen != 1:
            raise ValueError(f"a decode step takes one token, got {seqlen}")
        self._call = start_pos, seqlen
        if self.mtp is not None:
            self.hidden = self._step_hidden
        return seqlen

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(self.config, start_pos, seqlen, self.device)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self.streams(ids)
        for layer in self.layers:
            h = layer(self.ops, h, ids, step)
        if self.mtp is not None:
            if h.shape[1] == 1:
                self._step_hidden.copy_(h[0])
            else:
                self.hidden = h[0]
        return self.logits(h)

    @torch.inference_mode()
    def draft(self, next_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Run the MTP layer over positions ``start_pos`` to ``start_pos + S - 1`` of the last
        call; return the float32 logits ``[1, vocab_size]`` drafting the token after the last
        of ``next_ids``.

        ``next_ids`` (``[1, S]``) holds the token after each position: the request's next
        tokens, the last one chosen from the logits of the position before it. The MTP layer
        keeps its own decoding state, so it runs a request's positions in order, from 0, each
        once, as the decoder does: a draft at ``start_pos`` 0 runs the prefill's first
        positions, a later draft one position.
        """
        if self.mtp is None:
            raise ValueError("the model was built without its MTP layer (mtp=False)")
        batch, seqlen = next_ids.shape
        if batch != 1 or seqlen == 0:
            raise ValueError(f"draft runs one request's tokens, got shape {tuple(next_ids.shape)}")
        if self._call is None or self._next_pos != sum(self._call):
            raise ValueError("draft follows a call of the request")
        if start_pos != self._draft_pos:
            raise ValueError(
                f"the MTP layer continues at position {self._draft_pos}, got {start_pos}"
            )
        if start_pos and seqlen != 1:
            raise ValueError(f"a draft after position 0 runs one position, got {seqlen}")
        first, length = self._call
        if start_pos < first or start_pos + seqlen > first + length:
            raise ValueError(
                f"the last call ran positions {first} to {first + length - 1}, the draft "
                f"positions {start_pos} to {start_pos + seqlen - 1}"
            )
        ops, mtp = self.ops, self.mtp
        with torch.accelerator.device_index(self.device.index):
            ids = next_ids.to(self.device)
            rows = self.hidden[start_pos - first : start_pos - first + seqlen].unsqueeze(0)
            step = self._step(start_pos, seqlen)
            h = mtp(ops, ops.embedding(ids[0], self.embed), rows, ids, step)
            logits = self.logits(h, mtp)
        self._draft_pos = start_pos + seqlen
        return logits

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
