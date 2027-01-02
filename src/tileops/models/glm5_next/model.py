"""GLM-5.3-Flash composed from TileOPs ops: the text decoder alone, or with its vision encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from tileops.models._causal_lm import CausalLM
from tileops.models.glm5_next.config import Glm5NextConfig, Glm5NextMultimodalConfig
from tileops.models.glm5_next.layers import DecoderLayer, KimiDeltaAttention, MTPLayer, Step
from tileops.models.glm5_next.loader import load_multimodal_weights, load_weights
from tileops.models.glm5_next.ops import ModelOps
from tileops.models.glm5_next.vision import VisionEncoder

__all__ = ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]


class Glm5NextForCausalLM(CausalLM):
    """GLM-5.3-Flash text decoder: embedding, ``hc_mult`` streams through the decoder layers,
    their mean, final norm, LM head.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill). A decode phase
    is whether the step's token closes an indexer pool and whether any pool has closed.

    With ``mtp``, the model also builds and loads its MTP layer and keeps each call's
    normalized last hidden states, which ``draft`` reads. A continuing call of up to
    ``DRAFTS`` tokens then runs as decode steps do, its KDA layers keeping a state per token.
    """

    _config_type = Glm5NextConfig
    _load_weights = staticmethod(load_weights)

    def __init__(self, config: Glm5NextConfig, *, mtp: bool = False, **options: Any) -> None:
        """Build the model for ``config``; ``options`` are ``CausalLM``'s keywords.

        Args:
            config: The model config.
            mtp: Build the multi-token prediction (MTP) layer, which the config must have.
        """
        super().__init__(config, **options)
        if mtp and config.num_nextn_predict_layers != 1:
            raise ValueError(
                f"the model drafts with one MTP layer, the config has "
                f"{config.num_nextn_predict_layers}"
            )
        self._ops = ModelOps(config, self.device)
        drafts = self.DRAFTS if mtp else 1
        self._layers = [
            DecoderLayer(config, i, self.max_seq_len, self.device, drafts)
            for i in range(config.num_hidden_layers)
        ]
        self._mtp = MTPLayer(config, self.max_seq_len, self.device) if mtp else None
        if mtp:
            self._step_hidden = torch.empty(
                drafts, config.hidden_size, dtype=torch.bfloat16, device=self.device
            )
            self._graph_lengths = tuple(range(1, drafts + 1))
            # The tokens of the last incremental call the next one starts after.
            self._accepted = torch.ones(1, dtype=torch.int32, device=self.device)
        self._embed: torch.Tensor
        self._norm: torch.Tensor
        self._lm_head: torch.Tensor

    def reset(self) -> None:
        for layer in self._layers:
            layer.reset()
        if self._mtp is not None:
            self._mtp.reset()
        super().reset()

    def _continue(self, input_ids: torch.Tensor, start_pos: int) -> int:
        """Check the call as ``CausalLM`` does, then set how many of the last incremental
        call's tokens the KDA states keep."""
        last = self._call
        seqlen = super()._continue(input_ids, start_pos)
        if self._mtp is not None and start_pos:
            accepted = start_pos - last[0] if self._incremental_call(*last) else 1
            if self._incremental_call(start_pos, seqlen):
                self._accepted.fill_(accepted)
            else:
                for layer in self._layers:
                    if isinstance(layer.mixer, KimiDeltaAttention):
                        layer.mixer.settle(accepted)
        return seqlen

    def _incremental_call(self, start_pos: int, seqlen: int) -> bool:
        return self._mtp is not None and start_pos > 0 and seqlen <= self.DRAFTS

    def _step(self, start_pos: int, seqlen: int) -> Step:
        accepted = self._accepted if self._incremental_call(start_pos, seqlen) else None
        return Step.build(start_pos, seqlen, self.config.index_kpool, self.device, accepted)

    def _phase(self, step: Step) -> tuple[bool, bool] | bool:
        if step.incremental:
            return step.has_pools()
        return step.closes(), step.has_pools()

    def _embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """The embeddings ``[S, hidden]`` of the token IDs ``[1, S]``."""
        return self._ops.embedding(ids[0], self._embed)

    def _streams(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed the token IDs and expand each embedding into the mHC streams."""
        x = self._embeddings(ids)
        return x.unsqueeze(1).expand(-1, self.config.hc_mult, -1).contiguous()

    def _logits(self, streams: torch.Tensor) -> torch.Tensor:
        """Collapse the last token's streams and project to vocabulary logits."""
        return self._ops.gemm_f32(self._final(streams[-1:]), self._lm_head)

    def _final(self, streams: torch.Tensor) -> torch.Tensor:
        """The normalized hidden states ``[T, hidden]`` of the streams ``[T, hc_mult,
        hidden]``: their mean under the final norm."""
        return self._ops.norm(self._ops.stream_mean(streams), self._norm)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self._streams(ids)
        for layer in self._layers:
            h = layer(self._ops, h, step)
        h = self._ops.hc_post(*h)
        if self._mtp is None:
            return self._logits(h)
        x = self._final(h)
        self._keep_hidden(x)
        return self._ops.gemm_f32(x if step.incremental else x[-1:], self._lm_head)

    def _draft(
        self, ids: torch.Tensor, step: Step, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the MTP layer's logits for ``ids`` (``[1, S]``) at ``step``'s positions.

        ``rows`` holds the decoder's hidden states at those positions; it defaults to the
        leading rows of ``_step_hidden``."""
        ops = self._ops
        rows = self._step_hidden[: ids.shape[1]] if rows is None else rows
        x = self._mtp(ops, self._draft_embeddings(ids, step.start_pos), rows, step)
        return ops.gemm_f32(x[-1:], self._lm_head)

    def _draft_embeddings(self, ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Return the MTP layer's input embeddings ``[S, hidden]`` for ``ids`` (``[1, S]``).

        ``ids`` are the tokens that follow the positions from ``start_pos``; the text model
        embeds them as tokens."""
        return self._ops.embedding(ids[0], self._embed)


class Glm5NextForConditionalGeneration(Glm5NextForCausalLM):
    """GLM-5.3-Flash with its vision encoder: the merged tokens of a request's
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

    _config_type = Glm5NextMultimodalConfig
    _load_weights = staticmethod(load_multimodal_weights)

    def __init__(self, config: Glm5NextMultimodalConfig, **options: Any) -> None:
        """Build the model and its vision encoder; ``options`` are ``CausalLM``'s keywords.

        Args:
            config: The multimodal config.
        """
        super().__init__(config.text, **options)
        self._multimodal = config
        self._visual = VisionEncoder(config.vision, self.device)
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
        """Run ``input_ids`` from ``start_pos`` as the text model does.

        The placeholders of this call take the next merged tokens of the request's images and
        videos, which the call at ``start_pos`` 0 gives.

        Args:
            input_ids: ``[1, S]`` token ids.
            start_pos: The position of the first token.
            pixel_values: Image patches ``[N, patch_dim]``, or ``None``.
            image_grid_thw: The grid of each image, ``[images, 3]``; given with
                ``pixel_values``.
            pixel_values_videos: Video patches, or ``None``.
            video_grid_thw: The grid of each video; given with ``pixel_values_videos``.

        Returns:
            The float32 logits of the last token, ``[1, vocab_size]``.

        Raises:
            ValueError: When pixel values and their grid do not come together, or as the
                class describes.
        """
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
                    self._tokens[kind] = self._visual(pixels, self._visual.patches(pixels, grid)), 0
                self._placement = self._place(input_ids) if self._tokens else None
        return seqlen

    def _embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """The token embeddings, the placeholders' replaced by the next merged tokens."""
        x = super()._embeddings(ids)
        if self._placement is None:
            return x
        placed, opened = self._placement
        self._placement = None
        self._open_videos += opened
        for kind, (mask, n) in placed.items():
            tokens, used = self._tokens[kind]
            self._tokens[kind] = tokens, used + n
            x = self._visual.ops.scatter(x, mask.unsqueeze(-1), tokens[used : used + n])
        if self._mtp is not None:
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
        if inside < ids.shape[1] and ids[0, -1].item() == self._multimodal.image_token_id:
            kind = "video" if self._open_videos else "image"
            tokens, used = self._tokens.get(kind, (None, 0))
            if tokens is not None and used < len(tokens):
                x[-1] = tokens[used]
        return x

    def _place(self, input_ids: torch.Tensor) -> tuple[dict[str, tuple[torch.Tensor, int]], int]:
        """Where the call's placeholders take merged tokens: each kind's mask and count, and how
        many videos the call leaves open; refuses more placeholders of a kind than its tokens
        left, before the call changes the request."""
        cfg = self._multimodal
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
