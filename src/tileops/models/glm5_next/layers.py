"""GLM-5.3-Flash decoder layers: KDA or DeepSeek sparse attention, then a SwiGLU MLP or routed
experts, each block between the pre and post steps of a ``hc_mult``-stream mHC.

Every layer works on one request's tokens, ``[T, hidden]``, and keeps that request's decoding
state. Weights are filled by the loader in the layouts the ops read.
"""

from __future__ import annotations

import dataclasses

import torch

from tileops.models._components.fp8_linear import FP8Linear
from tileops.models._components.hyper_connection import MixedLater
from tileops.models.glm5_next.config import DENSE_MLP, LINEAR_ATTENTION, Glm5NextConfig
from tileops.models.glm5_next.ops import ModelOps

__all__ = [
    "DecoderLayer",
    "Indexer",
    "KimiDeltaAttention",
    "MTPLayer",
    "MoE",
    "SparseAttention",
    "Step",
    "SwiGLU",
]


@dataclasses.dataclass(frozen=True)
class Step:
    """The index metadata of one forward call, shared by its layers.

    ``positions`` is ``[T]`` int64, each token's position; ``cu_seqlens`` is int32
    ``[0, T]``; ``starts`` is int32 ``[start_pos]`` and ``slots`` int32 ``[0]``, as the
    pooling op reads them. For each query, ``pools_seen`` (int32 ``[1, T]``) counts the
    ``kpool``-token pools its position closes or follows, the window its indexer selects
    from, which ``pool_starts`` (int32 zeros ``[1, T]``) opens, and ``tail`` (int32
    ``[T, kpool - 1]``) holds the positions of its own unclosed pool, -1 past them. A
    decode step branches on its position only through ``closes`` and ``has_pools`` and reads
    it from these tensors, so a step moved in place to a position where both answer the same
    serves a CUDA graph captured at another.

    An ``incremental`` step continues a request whose states keep a slot per draft: its tokens
    run as decode steps do, each leaving its states in its own slot, and it starts from the
    states after the last call's first ``accepted`` (int32 ``[1]``) tokens. It branches on its
    position only through ``has_pools``.
    """

    start_pos: int
    seqlen: int
    kpool: int
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    starts: torch.Tensor
    slots: torch.Tensor
    pools_seen: torch.Tensor
    pool_starts: torch.Tensor
    tail: torch.Tensor
    accepted: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        start_pos: int,
        seqlen: int,
        kpool: int,
        device: torch.device,
        accepted: torch.Tensor | None = None,
    ) -> Step:
        """The step of a call; an ``incremental`` one with ``accepted``."""
        positions = torch.arange(start_pos, start_pos + seqlen, device=device)
        step = cls(
            start_pos=start_pos,
            seqlen=seqlen,
            kpool=kpool,
            positions=positions,
            cu_seqlens=torch.tensor([0, seqlen], dtype=torch.int32, device=device),
            starts=torch.tensor([start_pos], dtype=torch.int32, device=device),
            slots=torch.zeros(1, dtype=torch.int32, device=device),
            pools_seen=torch.empty(1, seqlen, dtype=torch.int32, device=device),
            pool_starts=torch.zeros(1, seqlen, dtype=torch.int32, device=device),
            tail=torch.empty(seqlen, kpool - 1, dtype=torch.int32, device=device),
            accepted=accepted,
        )
        step._derive()
        return step

    def _derive(self) -> None:
        """Fill ``pools_seen`` and ``tail`` from ``positions``."""
        seen = self.positions + 1
        self.pools_seen.copy_((seen // self.kpool).view(1, -1))
        first = (seen - seen % self.kpool).view(-1, 1)
        tail = first + torch.arange(self.kpool - 1, device=seen.device)
        self.tail.copy_(torch.where(tail < seen.view(-1, 1), tail, -1))

    @property
    def decode(self) -> bool:
        """Whether this call is one token continuing a request, a decode step."""
        return self.seqlen == 1 and self.start_pos > 0

    @property
    def incremental(self) -> bool:
        """Whether this call's tokens run as decode steps on states with a slot per draft."""
        return self.accepted is not None

    def closes(self) -> bool:
        """Whether this decode step's token closes a pool."""
        return (self.start_pos + 1) % self.kpool == 0

    def has_pools(self) -> bool:
        """Whether a pool has closed by this call's last token."""
        return self.start_pos + self.seqlen >= self.kpool

    def moved_to(self, start_pos: int) -> Step:
        """This continuing step at ``start_pos``: its tensors rewritten in place."""
        torch.arange(
            start_pos, start_pos + self.seqlen, device=self.positions.device, out=self.positions
        )
        self.starts.fill_(start_pos)
        step = dataclasses.replace(self, start_pos=start_pos)
        step._derive()
        return step


class KimiDeltaAttention:
    """KDA token mixer with its causal-conv and float32 recurrent states, advanced in place.

    ``in_proj`` stacks the rows of HF's ``q_proj``, ``k_proj``, ``v_proj``, ``f_a_proj``,
    ``g_a_proj`` and ``b_proj``, which read the same input: a bfloat16 weight, as the checkpoint
    holds it, or with ``fp8_in_proj`` an :class:`FP8Linear` the loader quantizes it to.
    ``conv_weight`` is the q, k and v filters, float32. The forget gate's low-rank output is
    the raw gate the KDA op bounds by ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``.
    ``norm`` is HF's per-head output norm weight repeated over the heads: the norm runs head by
    head over a token's row.

    With ``drafts`` above 1, an incremental call of up to ``drafts`` tokens leaves the state
    after each of its tokens in its own slot of ``state`` and keeps their convolution history
    in ``conv_state``'s ``drafts - 1`` extra columns, so the next call resumes after any of
    them; a prefill call runs from and into the first slot, which ``settle`` moves the
    accepted state to.
    """

    def __init__(
        self,
        cfg: Glm5NextConfig,
        device: torch.device,
        drafts: int = 1,
        fp8_in_proj: bool = False,
    ) -> None:
        self.heads = cfg.linear_num_heads
        self.head_dim = cfg.linear_head_dim
        self.dim = self.heads * self.head_dim
        self.fp8_in_proj = fp8_in_proj
        self.in_proj: torch.Tensor | FP8Linear
        self.conv_weight: torch.Tensor
        self.f_b_proj: torch.Tensor
        self.g_b_proj: torch.Tensor
        self.A_log: torch.Tensor
        self.dt_bias: torch.Tensor
        self.norm: torch.Tensor
        self.o_proj: torch.Tensor
        self.width = cfg.linear_conv_kernel_dim - 1
        self.conv_state = torch.zeros(
            1, 3 * self.dim, self.width + drafts - 1, dtype=torch.bfloat16, device=device
        )
        self.state = torch.zeros(
            drafts, self.heads, self.head_dim, self.head_dim, dtype=torch.float32, device=device
        )
        self.has_state = torch.ones(1, dtype=torch.bool, device=device)
        self.slot = torch.zeros(1, dtype=torch.int32, device=device)
        self.slots = torch.arange(drafts, dtype=torch.int32, device=device).view(1, drafts)

    def reset(self) -> None:
        self.conv_state.zero_()
        self.state.zero_()

    def settle(self, accepted: int) -> None:
        """Move the states after the last incremental call's first ``accepted`` tokens to
        where a prefill call starts: the first slot and the first convolution columns."""
        if accepted > 1:
            self.state[0].copy_(self.state[accepted - 1])
            history = self.conv_state[..., accepted - 1 : accepted - 1 + self.width].clone()
            self.conv_state[..., : self.width].copy_(history)

    def __call__(self, ops: ModelOps, x: torch.Tensor, step: Step) -> torch.Tensor:
        tokens = x.shape[0]
        h, d, k = self.heads, self.dim, self.head_dim
        if isinstance(self.in_proj, FP8Linear):
            proj = self.in_proj(ops, x)
        else:
            proj = ops.gemm(x, self.in_proj)
        mixed, f_a, g_a, b = proj.split([3 * d, k, k, h], dim=-1)
        side = ops.side
        side.fork(step.decode or step.incremental)
        with side.on(0) as ops0:
            g = ops0.gemm(f_a.contiguous(), self.f_b_proj)
            beta = ops0.sigmoid(b.contiguous())
        with side.on(1) as ops1:
            gate = ops1.gemm(g_a.contiguous(), self.g_b_proj)
        rollback = {}
        if step.incremental:
            mixed = ops.conv_verify(
                mixed,
                self.conv_weight,
                self.conv_state,
                conv_state_indices=self.slot,
                num_accepted_tokens=step.accepted,
                query_start_loc=step.cu_seqlens,
            )
            rollback = {"state_indices": self.slots, "num_accepted_tokens": step.accepted}
        elif step.decode:
            mixed = ops.conv_update(mixed, self.conv_weight, self.conv_state)
        else:
            mixed = ops.conv(
                mixed, self.conv_weight, self.conv_state, step.cu_seqlens, None, self.has_state
            )
        q, key, v = mixed.split([d, d, d], dim=-1)
        side.join(0)
        o, _ = ops.kda(
            q.view(1, tokens, h, k),
            key.view(1, tokens, h, k),
            v.view(1, tokens, h, k),
            g.view(1, tokens, h, k),
            beta.view(1, tokens, h),
            self.state,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            **({"state_indices": self.slot} | rollback),
        )
        side.join(1)
        o = ops.gated_norm(o.view(tokens, d), self.norm, None, gate)
        return ops.gemm(o, self.o_proj)


class Indexer:
    """Selects each query's keys of a sparse-attention layer from ``kpool``-token pools.

    Each closed pool's key is the gated-softmax mix of its tokens' normalized ``wk`` keys,
    held in ``keys``, ``[max_seq_len / kpool, index_head_dim]`` bfloat16. A query scores a
    pool by ``sum_h w_h * relu(q_h . key)`` in float32, its ``w`` HF's ``weights_proj``
    output, selects its ``index_topk / kpool`` best closed pools, and attends to their tokens
    and to those of its own unclosed pool. HF also scales the scores by
    ``(index_n_heads * index_head_dim) ** -0.5``, a positive factor of every pool's score,
    which the ReLU commutes with and the ranking ignores.
    ``proj`` stacks HF's ``wk``, ``index_kpool_compress_gate`` and ``weights_proj`` rows.
    An incremental call writes the key of every token, a token that closes no pool into a
    spare row past ``keys``, so where its tokens close pools is read on the device only; a
    draft's key that the next call rolls back is rewritten by it before any query reads it.
    """

    # The most float32 scores one call holds at once: a prefill scores and selects its queries
    # in chunks that fit, so a long prompt's scores take no more memory than a layer's weights.
    score_elements = 1 << 28

    def __init__(self, cfg: Glm5NextConfig, max_seq_len: int, device: torch.device) -> None:
        self.heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.kpool = cfg.index_kpool
        self.top_pools = cfg.index_topk // cfg.index_kpool
        self.wq_b: torch.Tensor
        self.proj: torch.Tensor
        self.key_norm: torch.Tensor
        self.key_bias: torch.Tensor
        self.ape: torch.Tensor
        rows = -(-max_seq_len // self.kpool)
        self._keys = torch.zeros(rows + 1, self.head_dim, dtype=torch.bfloat16, device=device)
        self.keys = self._keys[:rows]
        ring = (1, self.kpool, self.head_dim)
        self.kv_state = torch.zeros(ring, dtype=torch.float32, device=device)
        self.score_state = torch.zeros(ring, dtype=torch.float32, device=device)

    def pool(self, ops: ModelOps, x: torch.Tensor, step: Step) -> torch.Tensor:
        """Pool the keys of ``x`` (``[T, hidden]``) into ``keys``; return the queries' head
        weights, ``[T, index_n_heads]`` float32."""
        k, h, kp = self.head_dim, self.heads, self.kpool
        proj = ops.gemm(x, self.proj)
        key, score, w = proj.split([k, k, h], dim=-1)
        key = ops.key_norm(key, self.key_norm, self.key_bias)
        entries, _ = ops.pool(
            key,
            score,
            self.ape,
            self.kv_state,
            self.score_state,
            step.cu_seqlens,
            step.starts,
            step.slots,
        )
        if step.incremental:
            seen = step.positions + 1
            rows = torch.where(seen % kp == 0, seen // kp - 1, self.keys.shape[0])
            self._keys.index_copy_(0, rows, entries)
        elif step.decode:
            if step.closes():
                self.keys.index_copy_(0, step.pools_seen.view(-1).long() - 1, entries)
        else:
            # The call's first token to close a pool, and the pool it closes.
            first = (kp - 1 - step.start_pos % kp) % kp
            closed = entries[first::kp]
            row = (step.start_pos + first + 1) // kp - 1
            self.keys[row : row + closed.shape[0]] = closed
        return w.float()

    def queries(self, ops: ModelOps, q_resid: torch.Tensor, step: Step) -> torch.Tensor | None:
        """The index queries, ``[T, index_n_heads, index_head_dim]``, of the low-rank attention
        queries ``q_resid`` (``[T, q_lora_rank]``); None for a call that sees no closed pool."""
        if not step.has_pools():
            return None
        return ops.gemm(q_resid, self.wq_b).view(-1, self.heads, self.head_dim)

    def __call__(
        self, ops: ModelOps, q: torch.Tensor | None, weights: torch.Tensor, step: Step
    ) -> torch.Tensor:
        """Return ``[1, T, 1, index_topk + kpool - 1]`` int32 key positions, -1 padded, for
        the index queries ``q`` that ``queries`` returned, under the head weights ``pool``
        returned."""
        tokens, kp = step.seqlen, self.kpool
        if q is not None:
            # A decode or incremental step scores every row of ``keys``, the shape its CUDA
            # graph captures; its window reads the closed ones only.
            whole = step.decode or step.incremental
            pools = self.keys if whole else self.keys[: (step.start_pos + tokens) // kp]
            chunk = max(1, self.score_elements // pools.shape[0])
            chunks = [
                self._select(ops, q, weights, pools, step, slice(i, i + chunk))
                for i in range(0, tokens, chunk)
            ]
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
        positions = step.tail.new_full((tokens, self.top_pools * kp), -1)
        if step.decode or step.incremental:
            return torch.cat([positions, step.tail], dim=-1).view(1, tokens, 1, -1)
        # No pool selected in a prefill: the unclosed pool's positions first, where
        # index_topk_prefill puts them for an empty window, so the attention skips the fills.
        return torch.cat([step.tail, positions], dim=-1).view(1, tokens, 1, -1)

    def _select(
        self,
        ops: ModelOps,
        q: torch.Tensor,
        weights: torch.Tensor,
        pools: torch.Tensor,
        step: Step,
        rows: slice,
    ) -> torch.Tensor:
        """``[1, R, 1, index_topk + kpool - 1]`` int32: the positions the queries ``rows`` of
        ``q`` (``[T, heads, head_dim]``), under their head ``weights``, attend to among the
        pools of the keys ``pools`` (``[P, head_dim]``), -1 past the closed ones they see, and
        in their unclosed pool."""
        window = step.pool_starts[:, rows], step.pools_seen[:, rows]
        scores = ops.index_scores(
            q[None, rows], pools[None], *window, head_weights=weights[None, rows]
        )
        # A prefill aligns the tail only while it moves some row's tail. A window of n pools
        # starts its tail at min(roundup(n * kpool, align), top_pools * kpool), which grows
        # with n; the first of these rows has the smallest window, its (position + 1) // kpool
        # closed pools. Once its tail starts last every row's does, both layouts are the same,
        # and index_topk writes it.
        align = ops.index_topk_prefill.tail_align
        pools = min((step.start_pos + (rows.start or 0) + 1) // self.kpool, self.top_pools)
        moved = -(-pools * self.kpool // align) * align < self.top_pools * self.kpool
        prefill = not (step.decode or step.incremental)
        select = ops.index_topk_prefill if prefill and moved else ops.index_topk
        return select(scores.unsqueeze(-1), *window, tail=step.tail[None, rows])


class SparseAttention:
    """DeepSeek sparse attention on absorbed MLA without RoPE, over a latent KV cache.

    Queries and the shared KV latent come from low-rank FP8 projections; ``wq_a_kv`` stacks the
    rows of HF's ``q_a_proj`` and ``kv_a_proj_with_mqa``, which read the same input. HF's
    ``kv_b_proj`` splits per head into ``w_uk`` (``[heads, qk_nope_head_dim, kv_lora_rank]``),
    which takes a query into the latent space, and ``w_uv`` (``[heads, kv_lora_rank,
    v_head_dim]``), which takes an attended latent to the head's value; each query attends to
    the latent rows its indexer selects. ``cache`` holds the normalized latent of every
    position, ``[max_seq_len, kv_lora_rank]`` bfloat16.
    """

    def __init__(self, cfg: Glm5NextConfig, max_seq_len: int, device: torch.device) -> None:
        self.heads = cfg.num_attention_heads
        self.q_rank = cfg.q_lora_rank
        self.kv_rank = cfg.kv_lora_rank
        self.nope_dim = cfg.qk_nope_head_dim
        self.v_dim = cfg.v_head_dim
        self.wq_a_kv: FP8Linear
        self.q_norm: torch.Tensor
        self.kv_norm: torch.Tensor
        self.wq_b: FP8Linear
        self.w_uk: torch.Tensor
        self.w_uv: torch.Tensor
        self.o_proj: FP8Linear
        self.indexer = Indexer(cfg, max_seq_len, device)
        self.cache = torch.zeros(max_seq_len, self.kv_rank, dtype=torch.bfloat16, device=device)

    def reset(self) -> None:
        """Nothing to clear: a query reads only the cache rows its indexer selects, which its
        request wrote, and a pooling call at position 0 starts afresh."""

    def __call__(self, ops: ModelOps, x: torch.Tensor, step: Step) -> torch.Tensor:
        tokens, h = x.shape[0], self.heads
        side, parallel = ops.side, step.decode or step.incremental
        side.fork(parallel)
        with side.on(1) as ops1:
            weights = self.indexer.pool(ops1, x, step)
        q_low, kv = self.wq_a_kv(ops, x).split([self.q_rank, self.kv_rank], dim=-1)
        side.fork(parallel)
        with side.on(2) as ops2:
            self.cache.index_copy_(0, step.positions, ops2.norm(kv.contiguous(), self.kv_norm))
        q_resid = ops.norm(q_low.contiguous(), self.q_norm)
        side.fork(parallel)
        with side.on(0) as ops0:
            q = self.wq_b(ops0, q_resid).view(tokens, h, self.nope_dim)
            q_latent = torch.empty(tokens, h, self.kv_rank, dtype=x.dtype, device=x.device)
            ops0.bmm(q.transpose(0, 1), self.w_uk, out=q_latent.transpose(0, 1))
        q_index = self.indexer.queries(ops, q_resid, step)
        side.join(1)
        indices = self.indexer(ops, q_index, weights, step)
        side.join(0)
        side.join(2)
        latent = ops.attention(
            q_latent.view(1, tokens, h, self.kv_rank),
            self.cache.view(1, -1, 1, self.kv_rank),
            indices,
        )
        o = torch.empty(tokens, h, self.v_dim, dtype=x.dtype, device=x.device)
        ops.bmm(
            latent.view(tokens, h, self.kv_rank).transpose(0, 1), self.w_uv, out=o.transpose(0, 1)
        )
        return self.o_proj(ops, o.view(tokens, h * self.v_dim))


class SwiGLU:
    """A SwiGLU MLP of FP8 projections, its gate clamped above and its value on both sides at
    ``swiglu_limit``; ``gate_up`` stacks HF's ``gate_proj`` rows, then ``up_proj``'s."""

    def __init__(self) -> None:
        self.gate_up: FP8Linear
        self.down: FP8Linear

    def __call__(self, ops: ModelOps, x: torch.Tensor) -> torch.Tensor:
        return self.down(ops, ops.swiglu(self.gate_up(ops, x)))


class MoE:
    """Routed FP8 experts plus a shared SwiGLU expert.

    The router scores each expert by the sigmoid of its float32 logit, selects the top
    ``num_experts_per_tok`` by score plus ``bias``, and weights them by their scores,
    renormalized and scaled by ``routed_scaling_factor``. ``w13`` stacks each expert's
    ``gate_proj`` rows, then its ``up_proj``'s, ``[E, 2 * moe_intermediate_size, hidden]``;
    the weights scale the experts' outputs in the float32 combine the shared expert joins.
    The input is quantized once, for the shared expert and the routed rows alike. The routed
    gate/up, SwiGLU and quantization run as one op past ``ops.staged_gate_up_rows`` routed
    rows, and as three up to it.
    """

    def __init__(self) -> None:
        self.gate: torch.Tensor
        self.bias: torch.Tensor
        self.w13: torch.Tensor
        self.w13_scale: torch.Tensor
        self.w2: torch.Tensor
        self.w2_scale: torch.Tensor
        self.shared = SwiGLU()

    def __call__(self, ops: ModelOps, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 1:
            return self._one_token(ops, x)
        side = ops.side
        # The router reads the unquantized input, so it starts without waiting for the codes,
        # and the routed experts wait for its routes but not for the shared expert.
        side.fork(True)
        with side.on(0) as ops0:
            weights, ids = ops0.route(ops0.gemm_f32(x, self.gate), self.bias)
        codes, scales, _ = ops.act_quant(x)
        side.fork(True)
        with side.on(1) as ops1:
            shared = ops1.swiglu(self.shared.gate_up(ops1, (codes, scales)))
        side.join(0)
        a, metadata, inverse, a_scale, _ = ops.permute(codes, ids, hidden_scales=scales)
        staged = a.shape[0] <= ops.staged_gate_up_rows
        if staged:
            gate_up = ops.expert_gemm(a, a_scale, self.w13, self.w13_scale, metadata)
        else:
            a, a_scale = ops.expert_gate_up(a, a_scale, self.w13, self.w13_scale, metadata)
        side.fork(True)
        with side.on(1) as ops1:
            shared = self.shared.down(ops1, shared)
        if staged:
            a, a_scale, _ = ops.act_quant(ops.swiglu(gate_up))
        out = ops.expert_gemm(a, a_scale, self.w2, self.w2_scale, metadata)
        side.join(1)
        return ops.unpermute(out, weights, inverse, residual=shared)

    def _one_token(self, ops: ModelOps, x: torch.Tensor) -> torch.Tensor:
        """The call on one token, whose routed rows stay in route order and read their experts
        by id; the router starts before the quantization, and the shared expert runs whole
        beside the routed gate/up."""
        side = ops.side
        side.fork(True)
        with side.on(0) as ops0:
            weights, ids = ops0.route(ops0.gemm_f32(x, self.gate), self.bias)
        codes, scales, _ = ops.act_quant(x)
        side.fork(True)
        with side.on(1) as ops1:
            shared = self.shared(ops1, (codes, scales))
        side.join(0)
        a, a_scale = ops.indexed_gate_up(codes, scales, self.w13, self.w13_scale, ids)
        side.join(1)
        return ops.indexed_down(a, a_scale, self.w2, self.w2_scale, weights, ids, residual=shared)


class DecoderLayer:
    """A token mixer, then an MLP, each between the pre and post steps of the mHC.

    ``hc_attn`` and ``hc_ffn`` hold each mHC's ``(fn, scale, base)``, float32. The pre step
    collapses the streams into the block's input, which the block's RMSNorm normalizes; the
    post step mixes the block's output back into the streams under the pre step's mixes,
    rounded to bfloat16 first as HF rounds them.
    """

    def __init__(
        self,
        cfg: Glm5NextConfig,
        layer_id: int,
        max_seq_len: int,
        device: torch.device,
        drafts: int = 1,
        fp8_kda_in_proj: bool = False,
    ) -> None:
        """A KDA mixer keeps a state slot for each of ``drafts`` tokens of a call, and runs
        its input projection in FP8 with ``fp8_kda_in_proj``."""
        self.layer_id = layer_id
        self.input_norm: torch.Tensor
        self.post_norm: torch.Tensor
        self.hc_attn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        self.hc_ffn: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        if cfg.layer_types[layer_id] == LINEAR_ATTENTION:
            self.mixer: KimiDeltaAttention | SparseAttention = KimiDeltaAttention(
                cfg, device, drafts, fp8_kda_in_proj
            )
        else:
            self.mixer = SparseAttention(cfg, max_seq_len, device)
        self.mlp: SwiGLU | MoE = SwiGLU() if cfg.mlp_layer_types[layer_id] == DENSE_MLP else MoE()

    def reset(self) -> None:
        self.mixer.reset()

    def __call__(self, ops: ModelOps, h: torch.Tensor | MixedLater, step: Step) -> MixedLater:
        """Advance the streams ``h`` (``[T, hc_mult, hidden]``), or the previous layer's output
        not yet mixed into them, through this layer; its own MLP output is left for the next
        layer's pre step, or ``ops.hc_post``, to mix in."""
        if isinstance(h, MixedLater):
            h, post, comb, x = ops.hc_post_pre(*h, *self.hc_attn, self.input_norm)
        else:
            post, comb, x = ops.hc_pre(h, *self.hc_attn)
            post, comb = post.to(torch.bfloat16), comb.to(torch.bfloat16)
            x = ops.norm(x, self.input_norm)
        x = self.mixer(ops, x, step)
        h, post, comb, x = ops.hc_post_pre(x, h, post, comb, *self.hc_ffn, self.post_norm)
        return MixedLater(self.mlp(ops, x), h, post, comb)


class MTPLayer:
    """The multi-token prediction (MTP) layer, ``layers.<num_hidden_layers>`` of the checkpoint:
    from the decoder's normalized last hidden state of a position and the embedding of the
    token after it, the hidden state whose logits draft the token after that.

    ``eh_proj`` (bfloat16 ``[hidden, 2 * hidden]``) projects the ``enorm``-normalized
    embedding and the ``hnorm``-normalized hidden state, concatenated, into one sparse-attention
    and routed-experts block, which, unlike a decoder layer's, has no mHC: each part adds its
    output to a single residual stream. ``head_norm`` (HF's ``shared_head.norm``) normalizes
    the result for the decoder's LM head.
    """

    def __init__(self, cfg: Glm5NextConfig, max_seq_len: int, device: torch.device) -> None:
        self.layer_id = cfg.num_hidden_layers
        self.enorm: torch.Tensor
        self.hnorm: torch.Tensor
        self.eh_proj: torch.Tensor
        self.input_norm: torch.Tensor
        self.post_norm: torch.Tensor
        self.head_norm: torch.Tensor
        self.mixer = SparseAttention(cfg, max_seq_len, device)
        self.mlp = MoE()

    def reset(self) -> None:
        self.mixer.reset()

    def __call__(
        self, ops: ModelOps, embeds: torch.Tensor, hidden: torch.Tensor, step: Step
    ) -> torch.Tensor:
        """The normalized hidden states ``[T, hidden]`` of the positions ``step`` covers, from
        the embeddings of the tokens after them and the decoder's normalized hidden states at
        them, both ``[T, hidden]``."""
        both = torch.cat([ops.norm(embeds, self.enorm), ops.norm(hidden, self.hnorm)], dim=-1)
        x = ops.gemm(both, self.eh_proj)
        y, x = ops.add_norm(self.mixer(ops, ops.norm(x, self.input_norm), step), x, self.post_norm)
        return ops.add_norm(self.mlp(ops, y), x, self.head_norm)[0]
