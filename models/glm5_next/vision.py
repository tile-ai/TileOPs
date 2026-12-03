"""The GLM-5.3-Flash vision encoder: patch embedding, pre-norm blocks of bidirectional attention
with 2D axial RoPE and a clamped SwiGLU MLP, then a merger of each 2 x 2 block of patches into
one token of the text decoder's width.

The encoder runs on the patches of a batch of images or video frames, ``[N, patch_dim]``, as
the Hugging Face processor flattens them: each image's patches in row-major order of its
``spatial_merge_size`` x ``spatial_merge_size`` blocks, a block's patches consecutive. Weights
are filled by the loader in the layouts the ops read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch

from models.glm5_next.config import Glm5NextVisionConfig
from models.glm5_next.ops import VisionOps

__all__ = ["Patches", "VisionBlock", "VisionEncoder"]


@dataclasses.dataclass(frozen=True)
class Patches:
    """The index metadata of one encoder call, shared by its blocks.

    ``grids`` holds each frame's ``(rows, columns)`` of patches, an image being one frame
    and a video of ``t`` frames ``t`` of them; ``cu_seqlens`` (int32 ``[frames + 1]``) bounds
    each frame's patches, which attend to each other only. ``cos`` and ``sin`` (float32
    ``[N, head_dim / 2]``) hold each patch's rotary angles: the first half rotated by its row,
    the second by its column, each at the ``head_dim / 4`` frequencies of HF's axial RoPE.
    """

    grids: tuple[tuple[int, int], ...]
    cu_seqlens: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor

    @classmethod
    def build(
        cls, grid_thw: Sequence[Sequence[int]], cfg: Glm5NextVisionConfig, device: torch.device
    ) -> Patches:
        """The metadata of the images or videos of ``grid_thw``, each ``(t, h, w)`` patches."""
        m = cfg.spatial_merge_size
        entries = [(int(t), int(h), int(w)) for t, h, w in grid_thw]
        grids = tuple((h, w) for t, h, w in entries for _ in range(t))
        if not grids:
            raise ValueError("grid_thw names no frames")
        ragged = [g for g in grids if g[0] % m or g[1] % m]
        if ragged:
            raise ValueError(f"frames of {ragged[0]} patches are not whole {m} x {m} merge blocks")
        positions = []
        for t, h, w in entries:
            rows, cols = torch.meshgrid(
                torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
            )
            blocks = (h // m, m, w // m, m)
            frame = torch.stack(
                [p.reshape(blocks).transpose(1, 2).flatten() for p in (rows, cols)], dim=-1
            )
            positions.append(frame.repeat(t, 1))
        spatial = cfg.head_dim // 2
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, spatial, 2, dtype=torch.float32, device=device) / spatial)
        )
        # [N, head_dim / 2]: each patch's row angles, then its column angles.
        angles = (torch.cat(positions)[..., None].float() * inv_freq).flatten(1)
        sizes = torch.tensor([h * w for h, w in grids], device=device)
        cu_seqlens = torch.nn.functional.pad(sizes.cumsum(0), (1, 0)).to(torch.int32)
        return cls(
            grids=grids,
            cu_seqlens=cu_seqlens,
            cos=angles.cos(),
            sin=angles.sin(),
        )

    @property
    def count(self) -> int:
        """The number of patches."""
        return sum(h * w for h, w in self.grids)


class VisionAttention:
    """Bidirectional attention within each frame. ``qkv`` stacks the query, key and value rows,
    each ``num_heads`` heads; the query and key heads are RMS-normalized, then rotated."""

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        self.heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.qkv: torch.Tensor
        self.qkv_bias: torch.Tensor
        self.q_norm: torch.Tensor
        self.k_norm: torch.Tensor
        self.proj: torch.Tensor
        self.proj_bias: torch.Tensor

    def __call__(self, ops: VisionOps, x: torch.Tensor, patches: Patches) -> torch.Tensor:
        n = x.shape[0]
        qkv = ops.gemm(x, self.qkv, self.qkv_bias).view(n, 3, self.heads, self.head_dim)
        q = ops.head_norm(qkv[:, 0], self.q_norm)
        k = ops.head_norm(qkv[:, 1], self.k_norm)
        for heads in (q, k):
            ops.rope(heads.unsqueeze(0), patches.cos, patches.sin)
        out = ops.attention(q, k, qkv[:, 2], patches.cu_seqlens, patches.cu_seqlens)
        return ops.gemm(out.view(n, -1), self.proj, self.proj_bias)


class VisionBlock:
    """A pre-norm block: attention, then the MLP, each added to the residual stream.

    ``gate_up`` stacks the MLP's gate rows on its up rows, ``gate_up_bias`` their biases; the
    SwiGLU clamps the gate to at most ``swiglu_limit`` and the up value to within it.
    """

    def __init__(self, cfg: Glm5NextVisionConfig) -> None:
        self.attn = VisionAttention(cfg)
        self.norm1: torch.Tensor
        self.norm2: torch.Tensor
        self.gate_up: torch.Tensor
        self.gate_up_bias: torch.Tensor
        self.down: torch.Tensor
        self.down_bias: torch.Tensor

    def __call__(
        self, ops: VisionOps, x: torch.Tensor, residual: torch.Tensor | None, patches: Patches
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the block on ``x`` plus ``residual``, the stream before it, or on ``x`` alone
        for the first block; return the MLP's output and the stream before it, which the next
        norm adds."""
        if residual is None:
            residual = x
            h = ops.norm(x, self.norm1)
        else:
            h, residual = ops.add_norm(x, residual, self.norm1)
        h, residual = ops.add_norm(self.attn(ops, h, patches), residual, self.norm2)
        mlp = ops.swiglu(ops.gemm(h, self.gate_up, self.gate_up_bias))
        return ops.gemm(mlp, self.down, self.down_bias), residual


class VisionEncoder:
    """Patches ``[N, patch_dim]`` to merged tokens ``[N / spatial_merge_size ** 2,
    out_hidden_size]``.

    ``patch_embed`` is HF's Conv3d weight flattened over its input, ``[hidden, patch_dim]``:
    the convolution's kernel is its stride, a patch, so it is one GEMM. ``downsample`` is HF's
    Conv2d weight with its input ordered as the patches of a merge block are, ``[out_hidden,
    merge ** 2 * hidden]`` over (block row, block column, channel): the ``merge ** 2``
    consecutive rows of a block, read as one row, are its input. The merger then projects,
    LayerNorms, applies GELU and a clamped SwiGLU, all without biases but the LayerNorm's.
    """

    def __init__(self, cfg: Glm5NextVisionConfig, device: torch.device) -> None:
        self.config = cfg
        self.device = device
        self.ops = VisionOps(cfg)
        self.blocks = [VisionBlock(cfg) for _ in range(cfg.depth)]
        self.patch_embed: torch.Tensor
        self.patch_bias: torch.Tensor
        self.post_norm: torch.Tensor
        self.downsample: torch.Tensor
        self.downsample_bias: torch.Tensor
        self.merger_proj: torch.Tensor
        self.merger_norm: torch.Tensor
        self.merger_norm_bias: torch.Tensor
        self.merger_gate_up: torch.Tensor
        self.merger_down: torch.Tensor

    def patches(self, pixels: torch.Tensor, grid_thw: Sequence[Sequence[int]]) -> Patches:
        """The metadata of ``pixels``'s patches, checked against ``grid_thw``."""
        patches = Patches.build(grid_thw, self.config, self.device)
        if tuple(pixels.shape) != (patches.count, self.config.patch_dim):
            raise ValueError(
                f"pixel values of shape {tuple(pixels.shape)} are not the "
                f"{patches.count} x {self.config.patch_dim} patches of grid {list(grid_thw)}"
            )
        return patches

    def __call__(self, pixels: torch.Tensor, patches: Patches) -> torch.Tensor:
        """The merged tokens of ``pixels`` ``[N, patch_dim]``, any float dtype, rounded to
        bfloat16 first as HF does."""
        ops = self.ops
        x = ops.gemm(pixels.to(self.device, torch.bfloat16), self.patch_embed, self.patch_bias)
        residual = None
        for block in self.blocks:
            x, residual = block(ops, x, residual, patches)
        return self.merge(ops.add_norm(x, residual, self.post_norm)[0])

    def merge(self, h: torch.Tensor) -> torch.Tensor:
        """Merge the normalized patches ``h`` ``[N, hidden]``, each merge block's rows
        consecutive, into tokens ``[N / merge ** 2, out_hidden]``."""
        ops = self.ops
        x = ops.gemm(h.view(-1, self.downsample.shape[1]), self.downsample, self.downsample_bias)
        x = ops.gemm(x, self.merger_proj)
        x = ops.gelu(ops.merger_norm(x, self.merger_norm, self.merger_norm_bias))
        return ops.gemm(ops.swiglu(ops.gemm(x, self.merger_gate_up)), self.merger_down)
