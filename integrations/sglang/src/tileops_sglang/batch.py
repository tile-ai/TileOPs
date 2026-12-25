"""SGLang's ``ForwardBatch`` and pools as a TileOPs :class:`Step` and layer states."""

from __future__ import annotations

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool

from tileops.models._components.gated_attention import AttentionState
from tileops.models._components.gated_delta_net import GatedDeltaNetState
from tileops.models._components.hybrid_decoder import LINEAR_ATTENTION
from tileops.models._components.step import Step

__all__ = ["hybrid_step", "witness_step"]


def hybrid_step(
    batch: ForwardBatch, layer_types: tuple[str, ...], cos_sin: torch.Tensor
) -> tuple[Step, list[AttentionState | GatedDeltaNetState]]:
    """The step of an extend or decode ``batch`` and each layer's state in SGLang's pools."""
    mode = batch.forward_mode
    # is_extend() also takes speculative verification and diffusion batches.
    if mode not in (ForwardMode.EXTEND, ForwardMode.DECODE):
        raise ValueError(f"tileops-sglang runs extend and decode batches, not {mode.name}")
    if batch.bidir_blocks is not None:
        raise ValueError("tileops-sglang computes causal attention only")
    decode = mode == ForwardMode.DECODE
    tokens = batch.input_ids.shape[0]
    device = batch.input_ids.device
    # Text only: each rotary section takes the token position. A decode graph's
    # mrope_positions buffer is not filled for a text batch.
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

    req_pool = get_req_to_token_pool()
    if decode:
        continues = torch.ones(batch.batch_size, dtype=torch.bool, device=device)
    else:
        continues = batch.extend_prefix_lens > 0
    states = _states(
        get_token_to_kv_pool(),
        req_pool,
        layer_types,
        req_pool.req_to_token[batch.req_pool_indices],
        batch.out_cache_loc.to(torch.int64),
        req_pool.get_mamba_indices(batch.req_pool_indices).to(torch.int32),
        continues,
    )
    return step, states


def witness_step(
    kv_pool,
    req_pool,
    layer_types: tuple[str, ...],
    cos_sin: torch.Tensor,
    tokens: int,
    decode: bool,
) -> tuple[torch.Tensor, Step, list[AttentionState | GatedDeltaNetState]]:
    """The token ids, step and layer states of one request's extend of ``tokens`` tokens, or
    of its decode step, over the pools' first slots. It overwrites their contents: run it only
    while no request holds them."""
    device = req_pool.req_to_token.device
    i32 = {"dtype": torch.int32, "device": device}
    step = Step(
        positions=torch.arange(tokens, device=device).expand(3, -1).contiguous(),
        cu_seqlens=torch.tensor([0, tokens], **i32),
        cache_seqlens=torch.tensor([tokens], **i32),
        decode=decode,
        cos_sin=cos_sin,
    )
    states = _states(
        kv_pool,
        req_pool,
        layer_types,
        req_pool.req_to_token[:1],
        torch.zeros(tokens, dtype=torch.int64, device=device),
        torch.zeros(1, **i32),
        torch.full((1,), decode, dtype=torch.bool, device=device),
    )
    return torch.zeros(tokens, dtype=torch.int64, device=device), step, states


def _states(
    kv_pool, req_pool, layer_types, block_table, kv_slots, state_slots, continues
) -> list[AttentionState | GatedDeltaNetState]:
    """Each layer's state in SGLang's pools for one batch."""
    if kv_pool.page_size != 1:
        raise ValueError(f"tileops-sglang serves page size 1, not {kv_pool.page_size}")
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
            # Page size 1: each token's KV row is a page. Whole rows keep the attention
            # kernel's specialization fixed across decode steps.
            states.append(AttentionState(k.unsqueeze(1), v.unsqueeze(1), block_table, kv_slots))
    return states


def _check(t: torch.Tensor, dims: int, dtype: torch.dtype, name: str) -> None:
    """Raise ``ValueError`` unless ``t`` has the rank and dtype TileOPs reads."""
    if t.dim() != dims or t.dtype != dtype:
        raise ValueError(
            f"tileops-sglang reads a {dims}-d {dtype} {name}, not {t.dim()}-d {t.dtype}"
        )
