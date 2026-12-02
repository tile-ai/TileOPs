"""GLM-5.3-Flash composed from TileOPs ops: the text decoder alone, or with its vision encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from models.causal_lm import CausalLM
from models.glm5_next.config import Glm5NextConfig, Glm5NextMultimodalConfig
from models.glm5_next.layers import DecoderLayer, Step
from models.glm5_next.loader import load_multimodal_weights, load_weights
from models.glm5_next.ops import ModelOps
from models.glm5_next.vision import VisionEncoder

__all__ = ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]


class Glm5NextForCausalLM(CausalLM):
    """GLM-5.3-Flash text decoder: embedding, ``hc_mult`` streams through the decoder layers,
    their mean, final norm, LM head.

    A call at ``start_pos`` 0 clears the decoding state; a later call continues the request
    with one token (a decode step) or several (a chunk of a chunked prefill). A decode phase
    is whether the step's token closes an indexer pool and whether any pool has closed. The
    MTP layer is not built.
    """

    config_type = Glm5NextConfig
    load_weights = staticmethod(load_weights)

    def __init__(self, config: Glm5NextConfig, **options: Any) -> None:
        super().__init__(config, **options)
        self.ops = ModelOps(config)
        self.layers = [
            DecoderLayer(config, i, self.max_seq_len, self.device)
            for i in range(config.num_hidden_layers)
        ]
        self.embed: torch.Tensor
        self.norm: torch.Tensor
        self.lm_head: torch.Tensor

    def reset(self) -> None:
        """Clear every layer's decoding state; the next call must start at position 0."""
        for layer in self.layers:
            layer.reset()
        super().reset()

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(start_pos, seqlen, self.config.index_kpool, self.device)

    def _phase(self, step: Step) -> tuple[bool, bool]:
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
        ops = self.ops
        x = ops.stream_mean(streams[-1:])
        return ops.gemm_f32(ops.norm(x, self.norm), self.lm_head)

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self.streams(ids)
        for layer in self.layers:
            h = layer(self.ops, h, step)
        return self.logits(h)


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
    step before every token is placed, raise ``ValueError``; as in HF, placeholders of a kind
    the request gives none of keep their token's embedding. The text decoder has no
    positional encoding, so decode steps run as the text model's do.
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
        # Whether this call places tokens: a prefill call of a request given images or videos.
        self._placing = False
        # The images and videos of the call in progress, by kind.
        self._given: dict[str, tuple[torch.Tensor, Any]] = {}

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
        seqlen = super()._continue(input_ids, start_pos)
        decode = bool(start_pos) and seqlen == 1
        if start_pos:
            if given:
                raise ValueError("images and videos come with a request's first call")
            left = {
                kind: len(t) - used for kind, (t, used) in self._tokens.items() if used < len(t)
            }
            if decode and left:
                raise ValueError(f"a decode step before the prompt places every token: {left} left")
        else:
            self._tokens, self._open_videos = {}, 0
            with torch.accelerator.device_index(self.device.index):
                for kind, (pixels, grid) in given.items():
                    grid = grid.tolist() if isinstance(grid, torch.Tensor) else grid
                    self._tokens[kind] = self.visual(pixels, self.visual.patches(pixels, grid)), 0
        self._placing = bool(self._tokens) and not decode
        return seqlen

    def embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """The token embeddings, the placeholders' replaced by the next merged tokens."""
        x = super().embeddings(ids)
        if not self._placing:
            return x
        cfg = self.multimodal
        ids = ids[0]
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
        # Check every kind before placing any, so a refused call leaves the request unchanged.
        for kind, (_, n) in placed.items():
            tokens, used = self._tokens[kind]
            if used + n > len(tokens):
                raise ValueError(
                    f"the prompt holds more {kind} placeholders than the {len(tokens)} {kind} "
                    "tokens given"
                )
        self._open_videos += opened
        for kind, (mask, n) in placed.items():
            tokens, used = self._tokens[kind]
            self._tokens[kind] = tokens, used + n
            x = self.visual.ops.scatter(x, mask.unsqueeze(-1), tokens[used : used + n])
        return x
