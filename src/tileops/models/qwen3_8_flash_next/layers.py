"""Batch-one Flash-Next text components, with deferred weight loading.

Weights use Transformers' state-dict names and layouts. Activations are token-major
bfloat16, without padding. The caller owns request continuity and resets all
layers before a new request; a shared Step supplies absolute positions and the RoPE
table. No checkpoint is read here.
"""

from __future__ import annotations

import dataclasses

import torch

from tileops.models._components import gated_delta_net, step
from tileops.models._components.gated_attention import project_qkv
from tileops.models._components.moe import MoE
from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.models.qwen3_8_flash_next.ops import ModelOps

__all__ = [
    "PLE",
    "DecoderLayer",
    "GatedDeltaNet",
    "GatedResidual",
    "QwenAtten",
    "QwenAttenIndexer",
    "Step",
]


@dataclasses.dataclass(frozen=True)
class Step(step.Step):
    """A call of one request from ``start_pos``; ``cu_seqlens_k`` is int32
    ``[0, start_pos + T]``."""

    start_pos: int
    cu_seqlens_k: torch.Tensor

    @classmethod
    def build(cls, start_pos: int, tokens: int, cos_sin: torch.Tensor) -> Step:
        base = step.Step.build(start_pos, tokens, cos_sin)
        end = start_pos + tokens
        return cls(
            **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)},
            start_pos=start_pos,
            cu_seqlens_k=torch.arange(0, 2 * end, end, dtype=torch.int32, device=cos_sin.device),
        )

    def moved_to(self, start_pos: int) -> Step:
        super().moved_to(start_pos)
        self.cu_seqlens_k[1:].fill_(start_pos + 1)
        return dataclasses.replace(self, start_pos=start_pos)


def _check_tokens(x: torch.Tensor, width: int) -> None:
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != width:
        raise ValueError(f"expected nonempty token-major [T, {width}] input")
    if x.dtype != torch.bfloat16:
        raise ValueError("components take bfloat16 activations")


def _check_call(x: torch.Tensor, width: int, step: Step) -> None:
    """Reject a malformed call, or one its ``step`` does not describe, before any cache
    changes."""
    _check_tokens(x, width)
    if step.positions.shape[-1] != x.shape[0]:
        raise ValueError("Step token count must match the activations")
    if x.device != step.positions.device:
        raise ValueError("Step device must match the activations")


class GatedDeltaNet(gated_delta_net.GatedDeltaNet):
    """The shared GDN owning one request's states, its recurrent state ``[HV, K, V]`` as the
    fused decode reads it; ``ModelOps`` sets its output gate."""

    def __init__(self, cfg: Qwen3_8FlashNextConfig, device: torch.device) -> None:
        super().__init__(cfg)
        self.hidden_size = cfg.hidden_size
        self.conv_state = torch.zeros(
            1, self.conv_dim, cfg.linear_conv_kernel_dim - 1, dtype=torch.bfloat16, device=device
        )
        self.state = torch.zeros(
            1,
            self.value_heads,
            self.key_head_dim,
            self.value_head_dim,
            dtype=torch.float32,
            device=device,
        )
        self._request = gated_delta_net.GatedDeltaNetState(
            self.conv_state,
            self.state,
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.bool, device=device),
        )

    def reset(self) -> None:
        self.conv_state.zero_()
        self.state.zero_()

    def __call__(self, ops: ModelOps, x: torch.Tensor, step: Step) -> torch.Tensor:
        _check_call(x, self.hidden_size, step)
        if x.device != self.state.device:
            raise ValueError("activations and GDN state must be on the same device")
        return super().__call__(ops, x, step, self._request)


class GatedResidual:
    """Mix residual streams and optionally inject a branch output back into them.

    ``mix`` returns [T, hidden] and injection weights [T, streams, 1], or None for
    the final mixer. The caller keeps the original residual until ``combine``.
    ``mix_down`` and ``inject`` hold HF's weights divided by ``hc_count``, a power of two,
    so the products equal HF's division of the rounded projections unless a weight or
    product falls to a subnormal or overflows.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, *, use_combine: bool = True):
        self.cfg = cfg
        self.use_combine = use_combine
        self.hc_norm: torch.Tensor
        self.mix_joint: torch.Tensor
        self.mix_down: torch.Tensor
        self.mix_up: torch.Tensor
        self.inject: torch.Tensor

    def mix(self, ops: ModelOps, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        cfg = self.cfg
        _check_tokens(x, cfg.hc_count * cfg.hidden_size)
        normed = ops.group_norm(x, self.hc_norm)
        low = ops.silu(ops.gemm(normed, self.mix_down))
        logits = ops.gemm(low, self.mix_up)
        shape = (-1, cfg.hc_count, cfg.hidden_size)
        if ops.gated_mean is not None and x.shape[0] > 1:
            mixed = ops.gated_mean(logits.view(shape), normed.view(shape))
        else:
            mixed = ops.mean(ops.mul(ops.sigmoid(logits), normed).view(shape))
        if not self.use_combine:
            return mixed, None
        gate = ops.sigmoid(ops.gemm(normed, self.inject))
        return mixed, ops.add(gate, gate).unsqueeze(-1)

    def combine(
        self,
        ops: ModelOps,
        residual: torch.Tensor,
        branch: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        if ops.gated_inject is not None and residual.shape[0] > 1:
            streams = residual.view(-1, self.cfg.hc_count, self.cfg.hidden_size)
            return ops.gated_inject(streams, branch, injection).flatten(1)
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
            cfg.ple_eos_token_id,
            dtype=torch.int64,
            device=device,
        )
        self.conv_state = torch.zeros(
            (1, cfg.hc_count * cfg.hidden_size, (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size),
            dtype=torch.bfloat16,
            device=device,
        )
        self.has_state = torch.ones(1, dtype=torch.bool, device=device)
        # HF divides by the float32 root, not by its bfloat16 rounding.
        self.gate_divisor = torch.tensor(cfg.hidden_size**0.5, dtype=torch.float32, device=device)

    def reset(self) -> None:
        self.context.fill_(self.cfg.ple_eos_token_id)
        self.conv_state.zero_()

    def __call__(
        self, ops: ModelOps, x: torch.Tensor, tokens: torch.Tensor, step: Step
    ) -> torch.Tensor:
        cfg = self.cfg
        _check_call(x, cfg.hc_count * cfg.hidden_size, step)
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
        dot = ops.sum_last(ops.mul(key, query).view(-1, cfg.hc_count, cfg.hidden_size))
        gate = ops.div(dot.float(), self.gate_divisor).to(dot.dtype)
        signed_root = ops.mul(ops.sqrt(ops.clamp(ops.abs(gate), min=1e-6)), ops.sign(gate))
        value = ops.gemm(embeddings, self.value_proj)
        gated = ops.mul(ops.sigmoid(signed_root), value.unsqueeze(1)).flatten(1)
        conv_input = ops.group_norm(gated, self.norm_conv)
        if x.shape[0] == 1 and step.start_pos > 0:
            convolved = ops.conv_update(conv_input, self.conv_weight, self.conv_state)
        else:
            convolved = ops.conv(
                conv_input, self.conv_weight, self.conv_state, step.cu_seqlens, None, self.has_state
            )
        return ops.add(gated, ops.silu(convolved))


class QwenAttenIndexer:
    """QwenAtten (Qwen sparse attention) block selector with bf16 keys and float32 scores.

    Cache stores a one-block raw-key ring and normalized, rotated complete-block keys. A selection has
    ``budget / ratio + 1`` slots: top complete blocks, then the incomplete tail block.
    Empty slots are -1; attention applies the per-query causal limit within the tail.
    Its rotations round as HF's do, since selection must match HF's exactly.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, max_seq_len: int, device: torch.device):
        self.cfg = cfg
        self.q_norm: torch.Tensor
        self.k_norm: torch.Tensor
        self.raw_keys = torch.zeros(
            (cfg.indexer_compress_ratio, cfg.indexer_head_dim), dtype=torch.bfloat16, device=device
        )
        self.block_keys = torch.zeros(
            (max_seq_len // cfg.indexer_compress_ratio, cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        # HF divides by the float32 root, not by a float64 one.
        self.score_divisor = torch.tensor(
            cfg.indexer_head_dim**0.5, dtype=torch.float32, device=device
        )

    def reset(self) -> None:
        self.raw_keys.zero_()
        self.block_keys.zero_()

    def decode(self, ops: ModelOps, qk: torch.Tensor, step: Step) -> torch.Tensor:
        """One token at the device-resident position, including a newly completed block.

        Cache and output shapes stay fixed; every position read follows ``step.positions``, so
        a graph replay serves any position.
        """
        cfg = self.cfg
        ratio, dim = cfg.indexer_compress_ratio, cfg.indexer_head_dim
        q, raw = qk.split((cfg.indexer_n_heads * dim, dim), dim=-1)
        q, starts, ends, tail = ops.indexer_prepare(
            q.reshape(1, cfg.indexer_n_heads, dim),
            raw,
            self.q_norm.reshape(dim),
            self.k_norm.reshape(dim),
            step.positions[0],
            step.cos_sin,
            self.raw_keys[None],
            self.block_keys[None],
        )
        topk = cfg.indexer_budget // ratio
        if self.block_keys.shape[0]:
            scores = ops.index_scores(q[None], self.block_keys[None], starts, ends)
            logits = ops.div(scores, self.score_divisor)
            return ops.topk(logits[..., None], starts, ends, tail=tail).view(1, topk + 1)
        # The cache cannot hold even one complete block.
        selected = tail.new_full((1, topk + 1), -1)
        selected[:, -1:] = tail
        return selected

    def __call__(self, ops: ModelOps, qk: torch.Tensor, step: Step) -> torch.Tensor:
        """Select blocks for the projected queries and key, ``qk`` [T, (heads + 1) * dim]."""
        cfg = self.cfg
        tokens, ratio, dim = qk.shape[0], cfg.indexer_compress_ratio, cfg.indexer_head_dim
        start, end = step.start_pos, step.start_pos + tokens
        q, raw = qk.split((cfg.indexer_n_heads * dim, dim), dim=-1)
        q = ops.index_norm(q.reshape(-1, cfg.indexer_n_heads, dim), self.q_norm)
        q = ops.rotary(q, step.cos_sin[start:end])
        first, count = start // ratio, end // ratio
        if count > first:
            prefix = start % ratio
            joined = torch.cat((self.raw_keys[:prefix], raw), dim=0) if prefix else raw
            pooled = ops.pool(joined[: (count - first) * ratio].reshape(-1, ratio, dim))
            pooled = ops.index_norm(pooled.to(qk.dtype), self.k_norm)
            keys = ops.rotary(
                pooled.unsqueeze(1), step.cos_sin[first * ratio : count * ratio : ratio]
            ).squeeze(1)
            self.block_keys[first:count].copy_(keys)
        kept = min(tokens, ratio)
        slots = torch.arange(end - kept, end, device=qk.device) % ratio
        self.raw_keys.index_copy_(0, slots, raw[-kept:])
        # One past each query: its complete blocks end there, and it sees a tail block unless
        # it closes one.
        visible = step.positions[0] + 1
        ends = torch.div(visible, ratio, rounding_mode="floor").to(torch.int32)
        topk = cfg.indexer_budget // ratio
        selected = torch.full((tokens, topk + 1), -1, dtype=torch.int32, device=qk.device)
        if count:
            # Bounds each float32 score tensor to 4 * score_chunk bytes per block.
            score_chunk = 256
            starts = torch.zeros((1, min(tokens, score_chunk)), dtype=torch.int32, device=qk.device)
            for offset in range(0, tokens, score_chunk):
                stop = min(offset + score_chunk, tokens)
                first_key, last_key = starts[:, : stop - offset], ends[None, offset:stop]
                scores = ops.index_scores(
                    q[None, offset:stop], self.block_keys[None, :count], first_key, last_key
                )
                logits = ops.div(scores, self.score_divisor)
                chosen = ops.topk(logits[..., None], first_key, last_key)
                selected[offset:stop, :topk] = chosen.view(stop - offset, topk)
        selected[:, -1] = torch.where(visible % ratio != 0, ends, -1)
        return selected


class QwenAtten:
    """Complete text QwenAtten branch over contiguous KV storage, for one unpadded request.

    ``proj`` stacks the q rows of HF's ``q_proj`` (the first half of each head's rows), then
    ``k_proj`` and ``v_proj``, then the gate rows (the second half of each head's rows), then
    the indexer's ``index_qk_proj``. A one-token call projects all of them in one product,
    whose q, k and v part is contiguous; a longer one projects q, k and v apart from the rest,
    as the q and k norm rewrites them in place and takes them contiguous.
    Returns the branch output and the selected block ids.
    """

    def __init__(self, cfg: Qwen3_8FlashNextConfig, max_seq_len: int, device: torch.device):
        self.cfg, self.max_seq_len = cfg, max_seq_len
        self.indexer = QwenAttenIndexer(cfg, max_seq_len, device)
        self.proj: torch.Tensor
        self.o_proj: torch.Tensor
        self.q_norm: torch.Tensor
        self.k_norm: torch.Tensor
        self.keys = torch.zeros(
            (max_seq_len, cfg.num_key_value_heads, cfg.head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.values = torch.zeros_like(self.keys)
        # The attention's per-token metadata: request 0 at each local index, and every
        # selection slot consulted.
        local = torch.arange(max_seq_len, dtype=torch.int32, device=device)
        self.token_indices = torch.stack((torch.zeros_like(local), local), dim=-1)
        self.counts = torch.full(
            (max_seq_len, cfg.num_key_value_heads),
            cfg.indexer_budget // cfg.indexer_compress_ratio + 1,
            dtype=torch.int32,
            device=device,
        )
        # An empty-query second request accounts for the unused KV capacity, so packed
        # offsets end at the tensor's full row count during graph replay.
        self.decode_cu_seqlens = torch.tensor([0, 1, 1], dtype=torch.int32, device=device)
        self.kv_capacity = torch.tensor([max_seq_len], dtype=torch.int32, device=device)

    def reset(self) -> None:
        self.indexer.reset()
        self.keys.zero_()
        self.values.zero_()

    def gated(
        self,
        ops: ModelOps,
        x: torch.Tensor,
        step: Step,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        _check_call(x, cfg.hidden_size, step)
        tokens, start = x.shape[0], step.start_pos
        end = start + tokens
        # Both the indexer and the fused q/k norm read the table: reject what either refuses
        # before the indexer writes its cache.
        table = step.cos_sin
        if table.ndim != 2 or table.shape[1] != cfg.rotary_dim or table.shape[0] < end:
            raise ValueError("Step RoPE table must cover the call at the rotary width")
        if table.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Step RoPE table must be float16, bfloat16 or float32")
        if table.device != x.device:
            raise ValueError("Step RoPE table must be on the activations' device")
        if end > self.max_seq_len:
            raise ValueError("call exceeds max_seq_len")
        if x.device != self.keys.device:
            raise ValueError("activations and QwenAtten cache must be on the same device")
        h, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qkv_rows = (h + 2 * hkv) * d
        qkv, rest = project_qkv(ops.gemm, x, self.proj, qkv_rows)
        gate, qk = rest.split([h * d, rest.shape[-1] - h * d], dim=-1)
        # The fused kernel may still refuse the call; it writes only this call's qkv, so it
        # runs before the indexer writes its cache.
        ops.qk_norm_rope(qkv, self.q_norm, self.k_norm, step.cos_sin, step.positions[0])
        decode = tokens == 1 and start > 0
        blocks = self.indexer.decode(ops, qk, step) if decode else self.indexer(ops, qk, step)
        q, k, v = qkv.split([h * d, hkv * d, hkv * d], dim=-1)
        if decode and ops.decode_attention is not None:
            gated = ops.decode_attention(
                q.view(1, h, d),
                k.view(1, hkv, d),
                v.view(1, hkv, d),
                gate.view(1, h, d),
                blocks,
                step.positions[0],
                self.keys.unsqueeze(0),
                self.values.unsqueeze(0),
            )
            return gated.flatten(1), blocks
        if decode:
            self.keys.index_copy_(0, step.positions[0], k.view(tokens, hkv, d))
            self.values.index_copy_(0, step.positions[0], v.view(tokens, hkv, d))
        else:
            self.keys[start:end].copy_(k.view(tokens, hkv, d))
            self.values[start:end].copy_(v.view(tokens, hkv, d))
        # NSA's invalid id lies beyond the sequence; -1 is the indexer's fill convention.
        ratio = cfg.indexer_compress_ratio
        extent = self.max_seq_len if decode else end
        padded = torch.where(blocks < 0, (extent + ratio - 1) // ratio, blocks)
        cu_q = self.decode_cu_seqlens if decode else step.cu_seqlens
        cu_k = torch.cat((step.cu_seqlens_k, self.kv_capacity)) if decode else step.cu_seqlens_k
        attended = ops.attention(
            q.view(tokens, h, d),
            self.keys[:extent],
            self.values[:extent],
            padded.unsqueeze(1).expand(-1, hkv, -1),
            self.counts[:tokens],
            cu_q,
            self.token_indices[:tokens],
            cu_seqlens_k=cu_k,
        )
        gated = ops.mul(attended.flatten(1), ops.sigmoid(gate))
        return gated, blocks

    def __call__(
        self, ops: ModelOps, x: torch.Tensor, step: Step
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gated, blocks = self.gated(ops, x, step)
        return ops.gemm(gated, self.o_proj), blocks


class DecoderLayer:
    """PLE, when configured, then gated attention and gated MoE residual updates."""

    def __init__(
        self,
        cfg: Qwen3_8FlashNextConfig,
        layer_id: int,
        max_seq_len: int,
        device: torch.device,
        *,
        pack_experts: bool = False,
    ):
        self.cfg = cfg
        self.layer_id = layer_id
        self.ple = PLE(cfg, device) if layer_id + 1 in cfg.ple_layer_ids else None
        self.mixer = (
            GatedDeltaNet(cfg, device)
            if cfg.layer_types[layer_id] == "linear_attention"
            else QwenAtten(cfg, max_seq_len, device)
        )
        self.attn_residual = GatedResidual(cfg)
        self.mlp_residual = GatedResidual(cfg)
        self.mlp = MoE(cfg)
        # Packing needs equal routed and shared widths. Only Flash-Next's (D, F, K) is checked
        # bitwise against the unpacked decode; other shapes take the unpacked path.
        self.pack_experts = (
            pack_experts
            and cfg.hidden_size == 2560
            and cfg.moe_intermediate_size == cfg.shared_expert_intermediate_size == 640
            and cfg.num_experts_per_tok == 10
        )
        self.joint_router: torch.Tensor
        self.joint_gate_up: torch.Tensor
        self.joint_down: torch.Tensor

    def reset(self) -> None:
        self.mixer.reset()
        if self.ple is not None:
            self.ple.reset()

    def __call__(
        self, ops: ModelOps, h: torch.Tensor, ids: torch.Tensor, step: Step
    ) -> torch.Tensor:
        if self.ple is not None:
            h = ops.add(h, self.ple(ops, h, ids[0], step))
        if ops.fused_decode and h.shape[0] == 1 and step.start_pos > 0:
            return self.decode_fused(ops, h, step)
        x, injection = self.attn_residual.mix(ops, h)
        branch = self.mixer(ops, x, step)
        if isinstance(self.mixer, QwenAtten):
            branch = branch[0]
        h = self.attn_residual.combine(ops, h, branch, injection)
        x, injection = self.mlp_residual.mix(ops, h)
        return self.mlp_residual.combine(ops, h, self.mlp(ops, x), injection)

    def decode_fused(self, ops: ModelOps, h: torch.Tensor, step: Step) -> torch.Tensor:
        """Run the opt-in single-device decoder path with public fused operators."""
        _check_call(h, self.cfg.hc_count * self.cfg.hidden_size, step)
        residual = self.attn_residual
        x, logits = ops.decode_mix(
            h,
            residual.hc_norm.view(self.cfg.hc_count, self.cfg.hidden_size),
            residual.mix_joint,
            residual.mix_up,
        )
        if isinstance(self.mixer, GatedDeltaNet):
            gdn = self.mixer
            branch = ops.decode_gdn(
                x,
                gdn.in_proj,
                gdn.conv_weight,
                gdn.conv_state,
                gdn.state,
                gdn.A_log,
                gdn.dt_bias,
                gdn.norm,
            )
            weight = gdn.out_proj
        else:
            branch, _ = self.mixer.gated(ops, x, step)
            weight = self.mixer.o_proj
        h = ops.decode_projection(branch, weight, h, logits)
        residual = self.mlp_residual
        x, logits = ops.decode_mix(
            h,
            residual.hc_norm.view(self.cfg.hc_count, self.cfg.hidden_size),
            residual.mix_joint,
            residual.mix_up,
        )
        if self.pack_experts:
            scores = ops.gemm(x, self.joint_router)
            weights, experts = ops.decode_topk(scores[:, :-1])
            return ops.decode_experts(
                x, self.joint_gate_up, self.joint_down, weights, experts, scores[:, -1:], logits, h
            )
        moe = self.mlp
        shared, routed = ops.moe(
            x,
            ops.gemm(x, moe.gate).float(),
            moe.gate_up,
            moe.down,
            shared_w_gate_up=moe.shared_gate_up,
            shared_w_down=moe.shared_down,
        )
        return ops.decode_merge(shared, routed, ops.gemm(x, moe.shared_gate), logits, h)
