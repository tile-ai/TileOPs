"""A TileOPs model's :class:`Step` and per-layer states for an SGLang ``ForwardBatch``, over
SGLang's own KV cache and recurrent-state pools."""

from __future__ import annotations

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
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
    decode = mode.is_decode()
    if not (decode or mode.is_extend()):
        raise ValueError(f"tileops-sglang runs extend and decode batches, not {mode}")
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
    longest = int(batch.seq_lens_cpu.max())
    block_table = req_pool.req_to_token[batch.req_pool_indices, :longest].to(torch.int32)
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
            states.append(GatedDeltaNetState(cache.conv[0], cache.temporal, state_slots, continues))
        else:
            # A page of one row: a token's KV row is its page.
            k = kv_pool.get_key_buffer(layer_id).unsqueeze(1)
            v = kv_pool.get_value_buffer(layer_id).unsqueeze(1)
            states.append(AttentionState(k, v, block_table, kv_slots))
    return step, states
