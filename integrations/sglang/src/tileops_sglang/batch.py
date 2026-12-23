"""A TileOPs model's :class:`Step` and per-layer states for an SGLang ``ForwardBatch``, over
SGLang's own KV cache and recurrent-state pools."""

from __future__ import annotations

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool

from tileops.models._components.gated_attention import AttentionState
from tileops.models._components.gated_delta_net import GatedDeltaNetState
from tileops.models._components.hybrid_decoder import LINEAR_ATTENTION
from tileops.models._components.step import Step

__all__ = ["hybrid_step"]


def hybrid_step(
    batch: ForwardBatch, layer_types: tuple[str, ...], cos_sin: torch.Tensor
) -> tuple[Step, list[AttentionState | GatedDeltaNetState]]:
    """The step of ``batch``, an extend or a decode, and each layer's state in SGLang's pools:
    a Gated DeltaNet layer's recurrent and conv states, an attention layer's KV cache with page
    size 1."""
    mode = batch.forward_mode
    # Not is_extend(), which also takes speculative verification and diffusion steps.
    if mode not in (ForwardMode.EXTEND, ForwardMode.DECODE):
        raise ValueError(f"tileops-sglang runs extend and decode batches, not {mode.name}")
    if batch.bidir_blocks is not None:
        raise ValueError("tileops-sglang computes causal attention only")
    decode = mode == ForwardMode.DECODE
    tokens = batch.input_ids.shape[0]
    device = batch.input_ids.device
    positions = batch.mrope_positions
    if positions is None:
        positions = batch.positions.expand(3, -1)
    if decode:
        cu_seqlens = torch.arange(batch.batch_size + 1, dtype=torch.int32, device=device)
    else:
        end = torch.full((1,), tokens, dtype=torch.int32, device=device)
        cu_seqlens = torch.cat([batch.extend_start_loc.to(torch.int32), end])
    step = Step(
        positions=positions.to(torch.int64).contiguous(),
        cu_seqlens=cu_seqlens,
        cache_seqlens=batch.seq_lens.to(torch.int32),
        decode=decode,
        cos_sin=cos_sin,
    )

    kv_pool, req_pool = get_token_to_kv_pool(), get_req_to_token_pool()
    if kv_pool.page_size != 1:
        raise ValueError(f"tileops-sglang serves page size 1, not {kv_pool.page_size}")
    # Whole rows: a table as wide as the longest request would change the attention kernel's
    # specialization at every decode step.
    block_table = req_pool.req_to_token[batch.req_pool_indices]
    kv_slots = batch.out_cache_loc.to(torch.int64)
    state_slots = req_pool.get_mamba_indices(batch.req_pool_indices).to(torch.int32)
    if decode:
        continues = torch.ones(batch.batch_size, dtype=torch.bool, device=device)
    else:
        continues = batch.extend_prefix_lens > 0
    states: list[AttentionState | GatedDeltaNetState] = []
    for layer_id, kind in enumerate(layer_types):
        if kind == LINEAR_ATTENTION:
            cache = req_pool.mamba_pool.mamba2_layer_cache(req_pool.mamba_map[layer_id])
            conv, state = cache.conv[0], cache.temporal
            _check(conv, 3, torch.bfloat16, "conv state")
            _check(state, 4, torch.float32, "recurrent state")
            states.append(GatedDeltaNetState(conv, state, state_slots, continues))
        else:
            k, v = kv_pool.get_key_buffer(layer_id), kv_pool.get_value_buffer(layer_id)
            _check(k, 3, torch.bfloat16, "KV cache")
            # A page of one row: a token's KV row is its page.
            states.append(AttentionState(k.unsqueeze(1), v.unsqueeze(1), block_table, kv_slots))
    return step, states


def _check(t: torch.Tensor, dims: int, dtype: torch.dtype, name: str) -> None:
    """Raise ``ValueError`` unless SGLang's ``name`` buffer has the rank and dtype TileOPs reads,
    which environment settings such as an HND KV layout or a state dtype override change."""
    if t.dim() != dims or t.dtype != dtype:
        raise ValueError(
            f"tileops-sglang reads a {dims}-d {dtype} {name}, not {t.dim()}-d {t.dtype}"
        )
