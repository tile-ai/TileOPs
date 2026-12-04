"""Batch-one Flash-Next text components, with deferred weight loading.

Weights use Transformers' state-dict names and layouts. Activations are token-major
bfloat16, without padding. The caller owns request continuity and resets all
layers before a new request; a shared Step supplies absolute positions and RoPE tables.
No checkpoint is read here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from models.qwen3_8_flash_next.ops import ModelOps

__all__ = ["PLE", "GatedDeltaNet", "GatedResidual", "MoE", "QwenAtten", "QwenAttenIndexer", "Step"]


@dataclass(frozen=True)
class Step:
    """One unpadded request's call, built once and passed unchanged through its layers.

    RoPE tables cover absolute positions and contain half the rotary width. The caller
    owns continuity: reset every layer before position zero, then append contiguous calls.
    This metadata does not track a layer's cache validity or implement CUDA graph replay.
    """

    start_pos: int
    tokens: int
    cos: torch.Tensor
    sin: torch.Tensor
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_k: torch.Tensor
    token_indices: torch.Tensor

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.tokens

    @classmethod
    def build(cls, start_pos: int, tokens: int, cos: torch.Tensor, sin: torch.Tensor) -> Step:
        if start_pos < 0 or tokens <= 0:
            raise ValueError("Step requires a nonnegative start_pos and positive token count")
        if (
            cos.ndim != 2
            or sin.shape != cos.shape
            or cos.shape[0] < start_pos + tokens
            or cos.shape[1] == 0
            or cos.dtype != torch.bfloat16
            or sin.dtype != cos.dtype
            or sin.device != cos.device
        ):
            raise ValueError("RoPE tables must match and cover absolute positions in bfloat16")
        device = cos.device
        local = torch.arange(tokens, dtype=torch.int32, device=device)
        return cls(
            start_pos,
            tokens,
            cos,
            sin,
            local + start_pos,
            torch.tensor([0, tokens], dtype=torch.int32, device=device),
            torch.tensor([0, start_pos + tokens], dtype=torch.int32, device=device),
            torch.stack((torch.zeros_like(local), local), dim=-1),
        )

    def check(self, x: torch.Tensor, rotary_dim: int | None = None) -> None:
        """Reject a mismatched call before any component updates its cache; ``rotary_dim`` is
        the width of a component that reads the RoPE tables."""
        if x.shape[0] != self.tokens:
            raise ValueError("Step token count must match the activations")
        if x.device != self.cos.device or x.dtype != self.cos.dtype:
            raise ValueError("Step dtype and device must match the activations")
        if rotary_dim is not None and self.cos.shape[1] * 2 != rotary_dim:
            raise ValueError("Step RoPE width must match the component")


def _check_tokens(x: torch.Tensor, width: int) -> None:
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != width:
        raise ValueError(f"expected nonempty token-major [T, {width}] input")
    if x.dtype != torch.bfloat16:
        raise ValueError("components take bfloat16 activations")


class GatedDeltaNet:
    """Flash-Next GDN with a sigmoid output gate and one request's in-place states.

    The loader stacks qkv, z, b and a projection rows. Convolution reads its qkv
    slice and retains the last kernel_size - 1 inputs. The recurrent state is
    float32 [1, value_heads, key_dim, value_dim]; q/k heads are shared across
    value heads. Output RMSNorm scales by w (not 1 + w), independently per head.
    The caller resets before a new request and owns position continuity.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        self.value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj: torch.Tensor
        self.conv_weight: torch.Tensor
        self.A_log: torch.Tensor
        self.dt_bias: torch.Tensor
        self.norm: torch.Tensor
        self.out_proj: torch.Tensor
        self.conv_state = torch.zeros(
            1, self.conv_dim, cfg.linear_conv_kernel_dim - 1, dtype=torch.bfloat16, device=device
        )
        self.state = torch.zeros(
            1,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            dtype=torch.float32,
            device=device,
        )
        self.has_state = torch.ones(1, dtype=torch.bool, device=device)
        self.slot = torch.zeros(1, dtype=torch.int32, device=device)

    def reset(self) -> None:
        self.conv_state.zero_()
        self.state.zero_()

    def __call__(self, ops: ModelOps, x: torch.Tensor, step: Step) -> torch.Tensor:
        cfg = self.cfg
        _check_tokens(x, cfg.hidden_size)
        step.check(x)
        if x.device != self.state.device:
            raise ValueError("activations and GDN state must be on the same device")
        tokens, hk, hv = x.shape[0], cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        proj = ops.gemm(x, self.in_proj)
        mixed, z, b, a = proj.split([self.conv_dim, self.value_dim, hv, hv], dim=-1)
        if tokens == 1 and step.start_pos > 0:
            mixed = ops.gdn_conv_update(mixed, self.conv_weight, self.conv_state)
        else:
            mixed = ops.gdn_conv(
                mixed, self.conv_weight, self.conv_state, step.cu_seqlens, None, self.has_state
            )
        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        out, _ = ops.gdn(
            q.view(1, tokens, hk, dk),
            k.view(1, tokens, hk, dk),
            v.view(1, tokens, hv, dv),
            a.view(1, tokens, hv),
            b.view(1, tokens, hv),
            self.state,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=self.slot,
        )
        out = ops.gated_norm(out.view(tokens, self.value_dim), self.norm, None, z)
        return ops.gemm(out, self.out_proj)


class MoE:
    """Bfloat16 routed SwiGLU experts plus a sigmoid-gated shared expert.

    The router projects to bfloat16 before softmax and top-k. Expert weights store
    gate rows before up rows, [experts, 2 * intermediate, hidden]. This stateless
    branch returns [tokens, hidden]; the caller's gated residual injects it.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig):
        self.cfg = cfg
        self.gate: torch.Tensor
        self.gate_up: torch.Tensor
        self.down: torch.Tensor
        self.shared_gate_up: torch.Tensor
        self.shared_down: torch.Tensor
        self.shared_gate: torch.Tensor

    def __call__(self, ops: ModelOps, x: torch.Tensor) -> torch.Tensor:
        _check_tokens(x, self.cfg.hidden_size)
        shared, routed = ops.moe(
            x,
            ops.gemm(x, self.gate).float(),
            self.gate_up,
            self.down,
            shared_w_gate_up=self.shared_gate_up,
            shared_w_down=self.shared_down,
        )
        gate = ops.sigmoid(ops.gemm(x, self.shared_gate))
        return ops.add(routed, ops.mul(shared, gate))


class GatedResidual:
    """Mix residual streams and optionally inject a branch output back into them.

    ``mix`` returns [T, hidden] and injection weights [T, streams, 1], or None for
    the final mixer. The caller keeps the original residual until ``combine``.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, *, use_combine: bool = True):
        self.cfg = cfg
        self.use_combine = use_combine
        self.hc_norm: torch.Tensor
        self.mix_down: torch.Tensor
        self.mix_up: torch.Tensor
        self.inject: torch.Tensor

    def mix(self, ops: ModelOps, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        cfg = self.cfg
        _check_tokens(x, cfg.hc_count * cfg.hidden_size)
        normed = ops.group_norm(x, self.hc_norm)
        low = ops.silu(ops.divide(ops.gemm(normed, self.mix_down), cfg.hc_count))
        mix = ops.sigmoid(ops.gemm(low, self.mix_up))
        mixed = ops.mean(ops.mul(mix, normed).view(-1, cfg.hc_count, cfg.hidden_size))
        if not self.use_combine:
            return mixed, None
        gate = ops.sigmoid(ops.divide(ops.gemm(normed, self.inject), cfg.hc_count))
        return mixed, ops.add(gate, gate).unsqueeze(-1)

    def combine(
        self,
        ops: ModelOps,
        residual: torch.Tensor,
        branch: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        update = ops.mul(injection, branch.unsqueeze(1)).flatten(1)
        return ops.add(residual, update)


class PLE:
    """Per-layer embedding (PLE) contribution, before the caller's residual addition.

    The hash buffers and embedding table are provided alongside the projection weights.
    State holds raw token history and nine convolution inputs at the published dimensions.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, device: torch.device):
        self.cfg = cfg
        self.multipliers: torch.Tensor
        self.vocab_sizes: torch.Tensor
        self.offsets: torch.Tensor
        self.embedding: torch.Tensor
        self.key_proj: torch.Tensor
        self.value_proj: torch.Tensor
        self.norm_key: torch.Tensor
        self.norm_query: torch.Tensor
        self.norm_conv: torch.Tensor
        self.conv_weight: torch.Tensor
        self.context = torch.full(
            (1, cfg.ngram_size - 1),
            cfg.eos_token_id,
            dtype=torch.int64,
            device=device,
        )
        self.conv_state = torch.zeros(
            (1, cfg.hc_count * cfg.hidden_size, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size),
            dtype=torch.bfloat16,
            device=device,
        )
        self.has_state = torch.ones(1, dtype=torch.bool, device=device)

    def reset(self) -> None:
        self.context.fill_(self.cfg.eos_token_id)
        self.conv_state.zero_()

    def __call__(
        self, ops: ModelOps, x: torch.Tensor, tokens: torch.Tensor, step: Step
    ) -> torch.Tensor:
        cfg = self.cfg
        _check_tokens(x, cfg.hc_count * cfg.hidden_size)
        step.check(x)
        if x.device != self.context.device:
            raise ValueError("activations and PLE cache must be on the same device")
        if (
            tokens.shape != (x.shape[0],)
            or tokens.dtype != torch.int64
            or tokens.device != x.device
        ):
            raise ValueError("input_ids must be int64 [T] matching the activations")
        ids = ops.hash(
            tokens.unsqueeze(0),
            self.context,
            self.multipliers,
            self.vocab_sizes,
            self.offsets,
        )
        embeddings = ops.embedding(ids, self.embedding).view(
            x.shape[0],
            cfg.ple_embed_dim,
        )
        key = ops.group_norm(ops.gemm(embeddings, self.key_proj), self.norm_key)
        query = ops.group_norm(x, self.norm_query)
        gate = ops.divide(
            ops.sum_last(ops.mul(key, query).view(-1, cfg.hc_count, cfg.hidden_size)),
            cfg.hidden_size**0.5,
        )
        signed_root = ops.mul(ops.sqrt(ops.clamp(ops.abs(gate), min=1e-6)), ops.sign(gate))
        value = ops.gemm(embeddings, self.value_proj)
        gated = ops.mul(ops.sigmoid(signed_root), value.unsqueeze(1)).flatten(1)
        conv_input = ops.group_norm(gated, self.norm_conv)
        if x.shape[0] == 1:
            convolved = ops.conv_update(conv_input, self.conv_weight, self.conv_state)
        else:
            convolved = ops.conv(
                conv_input, self.conv_weight, self.conv_state, step.cu_seqlens, None, self.has_state
            )
        return ops.add(gated, ops.silu(convolved))


class QwenAttenIndexer:
    """QwenAtten (Qwen sparse attention) block selector with bf16 keys and float32 scores.

    Cache stores raw keys and normalized, rotated complete-block keys. A selection has
    ``budget / ratio + 1`` slots: top complete blocks, then the incomplete tail block.
    Empty slots are -1; attention applies the per-query causal limit within the tail.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, max_seq_len: int, device: torch.device):
        self.cfg, self.max_seq_len = cfg, max_seq_len
        self.qk_proj: torch.Tensor
        self.q_norm: torch.Tensor
        self.k_norm: torch.Tensor
        self.raw_keys = torch.zeros(
            (max_seq_len, cfg.indexer_head_dim), dtype=torch.bfloat16, device=device
        )
        self.block_keys = torch.zeros(
            (max_seq_len // cfg.indexer_compress_ratio, cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=device,
        )

    def reset(self) -> None:
        self.raw_keys.zero_()
        self.block_keys.zero_()

    def scores(self, ops: ModelOps, q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """[T, H, D] queries against [P, D] keys, without quantization or bf16 logits."""
        dot = ops.gemm_f32(q.flatten(0, 1), keys).view(q.shape[0], q.shape[1], keys.shape[0])
        return ops.divide(ops.sum_heads(ops.relu(dot)), self.cfg.indexer_head_dim**0.5)

    def check(self, x: torch.Tensor, step: Step) -> None:
        _check_tokens(x, self.cfg.hidden_size)
        step.check(x, self.cfg.rotary_dim)
        if step.end_pos > self.max_seq_len:
            raise ValueError("call exceeds max_seq_len")
        if x.device != self.raw_keys.device:
            raise ValueError("activations and QwenAtten cache must be on the same device")

    def __call__(
        self,
        ops: ModelOps,
        x: torch.Tensor,
        step: Step,
    ) -> torch.Tensor:
        self.check(x, step)
        cfg = self.cfg
        start, end = step.start_pos, step.end_pos
        cos, sin = step.cos, step.sin
        ratio, dim = cfg.indexer_compress_ratio, cfg.indexer_head_dim
        projected = ops.gemm(x, self.qk_proj)
        q, raw = projected.split((cfg.indexer_n_heads * dim, dim), dim=-1)
        q = ops.index_norm(q.reshape(-1, cfg.indexer_n_heads, dim), self.q_norm)
        q = ops.rotary(q, cos[start:end], sin[start:end])
        self.raw_keys[start:end].copy_(raw)
        first, count = start // ratio, end // ratio
        if count > first:
            pooled = ops.pool(self.raw_keys[first * ratio : count * ratio].view(-1, ratio, dim))
            pooled = ops.index_norm(pooled.to(x.dtype), self.k_norm)
            keys = ops.rotary(
                pooled.unsqueeze(1),
                cos[first * ratio : count * ratio : ratio],
                sin[first * ratio : count * ratio : ratio],
            ).squeeze(1)
            self.block_keys[first:count].copy_(keys)
        positions = step.positions + 1
        ends = (positions // ratio).view(1, -1)
        topk = cfg.indexer_budget // ratio
        selected = torch.full((x.shape[0], topk + 1), -1, dtype=torch.int32, device=x.device)
        if count:
            # Bounds each float32 score tensor to 4 * score_chunk * heads bytes per block.
            score_chunk = 256
            for offset in range(0, x.shape[0], score_chunk):
                stop = min(offset + score_chunk, x.shape[0])
                logits = self.scores(ops, q[offset:stop], self.block_keys[:count])
                limits = ends[:, offset:stop].contiguous()
                chosen = ops.topk(logits[None, :, :, None], torch.zeros_like(limits), limits)
                selected[offset:stop, :topk] = chosen.view(stop - offset, topk)
        selected[:, -1] = torch.where(positions % ratio != 0, positions // ratio, -1)
        return selected


class QwenAtten:
    """Complete text QwenAtten branch over contiguous KV storage, for one unpadded request.

    Returns the branch output and selected block ids; the latter also exposes the
    discrete indexer's result independently of floating-point attention outputs.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, max_seq_len: int, device: torch.device):
        self.cfg = cfg
        self.indexer = QwenAttenIndexer(cfg, max_seq_len, device)
        self.q_proj: torch.Tensor
        self.k_proj: torch.Tensor
        self.v_proj: torch.Tensor
        self.o_proj: torch.Tensor
        self.q_norm: torch.Tensor
        self.k_norm: torch.Tensor
        self.keys = torch.zeros(
            (max_seq_len, cfg.num_key_value_heads, cfg.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.values = torch.zeros_like(self.keys)

    def reset(self) -> None:
        self.indexer.reset()
        self.keys.zero_()
        self.values.zero_()

    def __call__(
        self,
        ops: ModelOps,
        x: torch.Tensor,
        step: Step,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        start, end = step.start_pos, step.end_pos
        cos, sin = step.cos, step.sin
        # The indexer checks the call before any cache is written.
        blocks = self.indexer(ops, x, step)
        q, gate = (
            ops.gemm(x, self.q_proj)
            .view(-1, cfg.num_attention_heads, 2 * cfg.head_dim)
            .chunk(2, -1)
        )
        q = ops.head_norm(q, self.q_norm)
        k = ops.head_norm(
            ops.gemm(x, self.k_proj).view(-1, cfg.num_key_value_heads, cfg.head_dim),
            self.k_norm,
        )
        q = ops.rotary(q, cos[start:end], sin[start:end])
        k = ops.rotary(k, cos[start:end], sin[start:end])
        self.keys[start:end].copy_(k)
        self.values[start:end].copy_(
            ops.gemm(x, self.v_proj).view(-1, cfg.num_key_value_heads, cfg.head_dim),
        )
        # NSA's invalid id lies beyond the sequence; -1 is the indexer's fill convention.
        padded = torch.where(
            blocks < 0, (end + cfg.indexer_compress_ratio - 1) // cfg.indexer_compress_ratio, blocks
        )
        indices = padded.unsqueeze(1).expand(-1, cfg.num_key_value_heads, -1)
        counts = torch.full(
            indices.shape[:2],
            indices.shape[-1],
            dtype=torch.int32,
            device=x.device,
        )
        attended = ops.attention(
            q,
            self.keys[:end],
            self.values[:end],
            indices,
            counts,
            step.cu_seqlens,
            step.token_indices,
            cu_seqlens_k=step.cu_seqlens_k,
        )
        gated = ops.mul(attended.flatten(1), ops.sigmoid(gate.reshape(x.shape[0], -1)))
        return ops.gemm(gated, self.o_proj), blocks
