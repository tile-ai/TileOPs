"""GLM-5.3-Flash composed from TileOPs ops: the text decoder alone, or with its vision encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from models.causal_lm import CausalLM
from models.glm5_next.config import Glm5NextConfig, Glm5NextMultimodalConfig
from models.glm5_next.layers import DecoderLayer, KimiDeltaAttention, MTPLayer, Step
from models.glm5_next.loader import load_multimodal_weights, load_weights
from models.glm5_next.ops import ModelOps
from models.glm5_next.vision import VisionEncoder

__all__ = ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]


class Glm5NextForCausalLM(CausalLM):
    """GLM-5.3-Flash text decoder: embedding, ``hc_mult`` streams through the decoder layers,
    their mean, final norm, LM head.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill). A decode phase
    is whether the step's token closes an indexer pool and whether any pool has closed.

    With ``mtp``, the model also builds and loads its MTP layer and keeps each call's
    normalized last hidden states, which :meth:`draft` reads. Its KDA layers then keep a state
    for each token of a continuing call of up to ``DRAFTS`` tokens, which runs as decode steps
    do and which :meth:`verify` returns the logits of every token of: the call after it may
    start after any of its tokens, rolling back the rest. :meth:`speculate` decodes greedily
    with a draft a step.
    """

    # The tokens a verified call passes: the last chosen token and one draft.
    DRAFTS = 2

    config_type = Glm5NextConfig
    load_weights = staticmethod(load_weights)
    draft_graphs = True

    def __init__(self, config: Glm5NextConfig, *, mtp: bool = False, **options: Any) -> None:
        """``options`` are :class:`CausalLM`'s; ``mtp`` builds the MTP layer, which the
        config must have."""
        super().__init__(config, **options)
        if mtp and config.num_nextn_predict_layers != 1:
            raise ValueError(
                f"the model drafts with one MTP layer, the config has "
                f"{config.num_nextn_predict_layers}"
            )
        self.ops = ModelOps(config, self.device)
        drafts = self.DRAFTS if mtp else 1
        self.layers = [
            DecoderLayer(config, i, self.max_seq_len, self.device, drafts)
            for i in range(config.num_hidden_layers)
        ]
        self.mtp = MTPLayer(config, self.max_seq_len, self.device) if mtp else None
        if mtp:
            self._step_hidden = torch.empty(
                drafts, config.hidden_size, dtype=torch.bfloat16, device=self.device
            )
            self.graph_lengths = tuple(range(1, drafts + 1))
            # The tokens of the last incremental call the next one starts after.
            self.accepted = torch.ones(1, dtype=torch.int32, device=self.device)
        self.embed: torch.Tensor
        self.norm: torch.Tensor
        self.lm_head: torch.Tensor

    def reset(self) -> None:
        """Clear every layer's decoding state; the next call must start at position 0."""
        for layer in self.layers:
            layer.reset()
        if self.mtp is not None:
            self.mtp.reset()
        super().reset()

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        """Check the call as :class:`CausalLM` does; after an incremental call it may also
        start after any of that call's tokens, rolling back the rest, the MTP layer's drafts of
        them included."""
        last, resumed = self._call, self._next_pos
        incremental = last is not None and self._incremental_call(*last)
        if incremental and last[0] < start_pos < resumed:
            self._next_pos = start_pos
        try:
            seqlen = super()._continue(input_ids, start_pos)
        except ValueError:
            self._next_pos = resumed
            raise
        if self.mtp is not None and start_pos:
            accepted = start_pos - last[0] if incremental else 1
            if self._incremental_call(start_pos, seqlen):
                self.accepted.fill_(accepted)
            else:
                for layer in self.layers:
                    if isinstance(layer.mixer, KimiDeltaAttention):
                        layer.mixer.settle(accepted)
        return seqlen

    def _incremental_call(self, start_pos: int, seqlen: int) -> bool:
        """Whether the call runs as an incremental step."""
        return self.mtp is not None and start_pos > 0 and seqlen <= self.DRAFTS

    def _step(self, start_pos: int, seqlen: int) -> Step:
        accepted = self.accepted if self._incremental_call(start_pos, seqlen) else None
        return Step.build(start_pos, seqlen, self.config.index_kpool, self.device, accepted)

    def _phase(self, step: Step) -> tuple[bool, bool] | bool:
        if step.incremental:
            return step.has_pools()
        return step.closes(), step.has_pools()

    def embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """The embeddings ``[S, hidden]`` of the token IDs ``[1, S]``."""
        return self.ops.embedding(ids[0], self.embed)

    def streams(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed the token IDs and expand each embedding into the mHC streams."""
        x = self.embeddings(ids)
        return x.unsqueeze(1).expand(-1, self.config.hc_mult, -1).contiguous()

    def logits(self, streams: torch.Tensor) -> torch.Tensor:
        """Collapse the last token's streams and project to vocabulary logits."""
        return self.ops.gemm_f32(self._final(streams[-1:]), self.lm_head)

    def _final(self, streams: torch.Tensor) -> torch.Tensor:
        """The normalized hidden states ``[T, hidden]`` of the streams ``[T, hc_mult,
        hidden]``: their mean under the final norm."""
        return self.ops.norm(self.ops.stream_mean(streams), self.norm)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self.streams(ids)
        for layer in self.layers:
            h = layer(self.ops, h, step)
        h = self.ops.hc_post(*h)
        if self.mtp is None:
            return self.logits(h)
        x = self._final(h)
        self._keep_hidden(x)
        return self.ops.gemm_f32(x if step.incremental else x[-1:], self.lm_head)

    @torch.inference_mode()
    def verify(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Continue the request with ``input_ids`` (``[1, S]``, ``S`` up to ``DRAFTS``), the
        last chosen token and the drafts after it; return the float32 logits of every token,
        ``[S, vocab_size]``. The next call may start after any of these tokens."""
        if self.mtp is None:
            raise ValueError("the model was built without its MTP layer (mtp=False)")
        if not start_pos or input_ids.shape[1] > self.DRAFTS:
            raise ValueError(
                f"verify continues a request with up to {self.DRAFTS} tokens, got "
                f"{input_ids.shape[1]} at position {start_pos}"
            )
        return self._forward(input_ids, start_pos)

    @torch.inference_mode()
    def speculate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        eos_token_id: int | Sequence[int] | None = None,
        **inputs: Any,
    ) -> tuple[list[int], int]:
        """Greedily extend one prompt as :meth:`generate` does, drafting each step's next token
        with the MTP layer and verifying it with the step; return the tokens and how many
        drafts were accepted.

        A step passes the last chosen token and its draft at once. The decoder's choice after
        the token is the next token; when it equals the draft, the decoder's choice after the
        draft follows it. The MTP layer then drafts from the accepted positions.
        """
        if self.mtp is None:
            raise ValueError("the model was built without its MTP layer (mtp=False)")
        prompt, logits, budget, eos_ids = self._prefill(
            prompt_ids, max_new_tokens, eos_token_id, inputs
        )
        pos = prompt.shape[1]
        out: list[int] = []
        accepted = 0
        if not budget:
            return out, accepted
        with torch.accelerator.device_index(self.device.index):
            token = self.ops.argmax(logits)
        chosen = [int(token.item())]
        # The draft of the token after ``token``, at ``pos``, from the positions before it.
        draft = self._choose(self.draft(torch.cat([prompt[:, 1:], token.view(1, 1)], 1), 0))
        while True:
            for t in chosen:
                out.append(t)
                if t in eos_ids or len(out) == budget:
                    return out, accepted
            ids = torch.cat([token.view(1, 1), draft.view(1, 1)], 1)
            if budget - len(out) == 1:
                ids = ids[:, :1]
            preds = self._choose(self.verify(ids, pos))
            # One host read a step: the decoder's choices and the draft they verify.
            *choices, drafted = torch.cat([preds, draft.view(1)]).tolist()
            n = 2 if len(choices) == 2 and choices[0] == drafted else 1
            accepted += n - 1
            chosen = choices[:n]
            token = preds[n - 1]
            draft = self._choose(self.draft(preds[:n].view(1, n), pos))
            pos += n

    def _choose(self, logits: torch.Tensor) -> torch.Tensor:
        """The greedy token IDs ``[S]`` of the logits ``[S, vocab_size]``."""
        with torch.accelerator.device_index(self.device.index):
            return self.ops.argmax(logits).view(-1)

    def _draft(
        self, ids: torch.Tensor, step: Step, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the MTP layer's logits for ``ids`` (``[1, S]``) at ``step``'s positions.

        ``rows`` holds the decoder's hidden states at those positions; it defaults to the
        leading rows of ``_step_hidden``."""
        ops = self.ops
        rows = self._step_hidden[: ids.shape[1]] if rows is None else rows
        x = self.mtp(ops, self._draft_embeddings(ids, step.start_pos), rows, step)
        return ops.gemm_f32(x[-1:], self.lm_head)

    def _draft_embeddings(self, ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Return the MTP layer's input embeddings ``[S, hidden]`` for ``ids`` (``[1, S]``).

        ``ids`` are the tokens that follow the positions from ``start_pos``; the text model
        embeds them as tokens."""
        return self.ops.embedding(ids[0], self.embed)


class Glm5NextForConditionalGeneration(Glm5NextForCausalLM):
    """GLM-5.3-Flash with its vision encoder, ``visual``: the merged tokens of a request's
    images and videos take the embeddings of the prompt's placeholder tokens.

    Images and videos come with a request's first call, at ``start_pos`` 0, as the Hugging Face
    processor gives them: ``pixel_values`` ``[N, patch_dim]`` with ``image_grid_thw``
    ``[images, 3]``, and ``pixel_values_videos`` with ``video_grid_thw``. That call encodes
    them all; each call of the prefill then places the next of their tokens, in order, at its
    placeholders. A placeholder (``image_token_id``) between a ``video_start_token_id`` and a
    ``video_end_token_id``, in this call or an earlier one, takes a video token, any other an
    image token. A call with more placeholders of a kind than its tokens left, and a decode
    step or an incremental call before every token is placed, raise ``ValueError``; as in HF,
    placeholders of a kind the request gives none of keep their token's embedding. The text
    decoder has no positional encoding, so decode steps run as the text model's do. The MTP
    layer reads the embeddings the decoder read, merged tokens included.
    """

    config_type = Glm5NextMultimodalConfig
    load_weights = staticmethod(load_multimodal_weights)

    def __init__(self, config: Glm5NextMultimodalConfig, **options: Any) -> None:
        super().__init__(config.text, **options)
        self.multimodal = config
        self.visual = VisionEncoder(config.vision, self.device)
        # Per kind given, the request's merged tokens and how many of them are placed.
        self._tokens: dict[str, tuple[torch.Tensor, int]] = {}
        self._open_videos = 0
        # Where this call places tokens, from ``_place``: a prefill call of a request given
        # images or videos.
        self._placement: tuple[dict[str, tuple[torch.Tensor, int]], int] | None = None
        # The images and videos of the call in progress, by kind.
        self._given: dict[str, tuple[torch.Tensor, Any]] = {}
        # The embeddings of the last call's tokens, if it placed merged tokens, for its drafts.
        self._merged: torch.Tensor | None = None

    def reset(self) -> None:
        """End the request and free its merged tokens."""
        self._tokens, self._open_videos, self._placement, self._merged = {}, 0, None, None
        super().reset()

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | Sequence[Sequence[int]] | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | Sequence[Sequence[int]] | None = None,
    ) -> torch.Tensor:
        """Run ``input_ids`` (``[1, S]``) from ``start_pos`` as the text model does, the
        placeholders of this call taking the next merged tokens of the request's images and
        videos, which the call at ``start_pos`` 0 gives."""
        inputs = {
            "image": (pixel_values, image_grid_thw),
            "video": (pixel_values_videos, video_grid_thw),
        }
        for kind, (pixels, grid) in inputs.items():
            if (pixels is None) != (grid is None):
                raise ValueError(f"the {kind} pixel values and grid come together")
        self._given = {kind: v for kind, v in inputs.items() if v[0] is not None}
        return super().forward(input_ids, start_pos)

    __call__ = forward

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        """Check the call as the text model does and the images and videos it gives, then
        encode them."""
        given, self._given = self._given, {}
        self._placement = None
        # An incremental call runs as decode steps do, after every token is placed. A refused
        # call leaves the request unchanged, so these checks come before the text model's.
        seqlen = input_ids.shape[1]
        decode = bool(start_pos) and (seqlen == 1 or self._incremental_call(start_pos, seqlen))
        if start_pos:
            if given:
                raise ValueError("images and videos come with a request's first call")
            left = {
                kind: len(t) - used for kind, (t, used) in self._tokens.items() if used < len(t)
            }
            if decode and left:
                raise ValueError(f"a decode step before the prompt places every token: {left} left")
            self._placement = self._place(input_ids) if self._tokens and not decode else None
        seqlen = super()._continue(input_ids, start_pos)
        self._merged = None
        if not start_pos:
            self._tokens, self._open_videos = {}, 0
            with torch.accelerator.device_index(self.device.index):
                for kind, (pixels, grid) in given.items():
                    grid = grid.tolist() if isinstance(grid, torch.Tensor) else grid
                    self._tokens[kind] = self.visual(pixels, self.visual.patches(pixels, grid)), 0
                self._placement = self._place(input_ids) if self._tokens else None
        return seqlen

    def embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """The token embeddings, the placeholders' replaced by the next merged tokens."""
        x = super().embeddings(ids)
        if self._placement is None:
            return x
        placed, opened = self._placement
        self._placement = None
        self._open_videos += opened
        for kind, (mask, n) in placed.items():
            tokens, used = self._tokens[kind]
            self._tokens[kind] = tokens, used + n
            x = self.visual.ops.scatter(x, mask.unsqueeze(-1), tokens[used : used + n])
        if self.mtp is not None:
            self._merged = x
        return x

    def _draft_embeddings(self, ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Return the token embeddings of ``ids``, with the merged embeddings the last call read
        in place of its tokens, and the next merged token in place of a placeholder right after
        that call."""
        x = super()._draft_embeddings(ids, start_pos)
        if self._merged is None:
            return x
        first, length = self._call
        inside = min(ids.shape[1], first + length - 1 - start_pos)
        x[:inside] = self._merged[start_pos + 1 - first : start_pos + 1 - first + inside]
        if inside < ids.shape[1] and ids[0, -1].item() == self.multimodal.image_token_id:
            kind = "video" if self._open_videos else "image"
            tokens, used = self._tokens.get(kind, (None, 0))
            if tokens is not None and used < len(tokens):
                x[-1] = tokens[used]
        return x

    def _place(self, input_ids: torch.Tensor) -> tuple[dict[str, tuple[torch.Tensor, int]], int]:
        """Where the call's placeholders take merged tokens: each kind's mask and count, and how
        many videos the call leaves open; refuses more placeholders of a kind than its tokens
        left, before the call changes the request."""
        cfg = self.multimodal
        ids = input_ids[0].to(self.device)
        opens = (ids == cfg.video_start_token_id).cumsum(0) - (
            ids == cfg.video_end_token_id
        ).cumsum(0)
        in_video = opens + self._open_videos > 0
        placeholder = ids == cfg.image_token_id
        image, video = placeholder & ~in_video, placeholder & in_video
        images, videos, opened = torch.stack([image.sum(), video.sum(), opens[-1]]).tolist()
        placed = {
            kind: (mask, n)
            for kind, mask, n in (("image", image, images), ("video", video, videos))
            if n and kind in self._tokens
        }
        for kind, (_, n) in placed.items():
            tokens, used = self._tokens[kind]
            if used + n > len(tokens):
                raise ValueError(
                    f"the prompt holds more {kind} placeholders than the {len(tokens)} {kind} "
                    "tokens given"
                )
        return placed, opened
