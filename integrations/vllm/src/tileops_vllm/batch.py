"""Map one vLLM text request onto the TileOPs hybrid decoder."""

import torch

from tileops.models._components.gated_attention import AttentionState
from tileops.models._components.gated_delta_net import GatedDeltaNetState
from tileops.models._components.step import Step
from tileops_vllm.cache import GDNCache

__all__ = ["hybrid_step", "write_interleaved_kv"]


def write_interleaved_kv(k, v, k_cache, v_cache, slots):
    """Scatter into vLLM's interleaved KV pages. The TileOPs writer needs packed pools."""
    size = k_cache.shape[1]
    if k_cache.stride(0) == size * k_cache.stride(1):
        for cache, rows in ((k_cache, k), (v_cache, v)):
            cache.view(-1, *cache.shape[2:]).index_copy_(0, slots, rows)
    else:
        # A logical slot excludes padding between pages.
        page, offset = slots // size, slots % size
        k_cache[page, offset] = k
        v_cache[page, offset] = v


def hybrid_step(ctx, positions, layers, cos_sin):
    """Use the actual block table and one GDN state view per layer."""
    metadata = ctx.attn_metadata
    full_name = next(name for name, layer in layers.items() if not isinstance(layer, GDNCache))
    full = metadata[full_name]
    step = Step(
        positions=positions.to(torch.int64).contiguous(),
        cu_seqlens=full.query_start_loc,
        cache_seqlens=full.seq_lens,
        decode=positions.shape[1] == 1,
        cos_sin=cos_sin,
    )
    # State slots belong to a cache group. Each GDN page also contains padding
    # and both state types, so only a single active slot has packed strides.
    groups = {
        id(metadata[name]): metadata[name]
        for name, layer in layers.items()
        if isinstance(layer, GDNCache) and name in metadata
    }
    indices = [m.non_spec_state_indices_tensor[0] for m in groups.values()]
    first, kv_slot, *slots = torch.stack(
        [positions[0, 0], ctx.slot_mapping[full_name][0], *indices]
    ).tolist()
    # vLLM uses only padding slots for dummy warmup, and can omit GDN metadata.
    if kv_slot == -1:
        return None
    group_slots = dict(zip(groups, slots, strict=True))
    zero = torch.zeros(1, device=positions.device, dtype=torch.int32)
    continues = positions[0, :1] > 0
    states = []
    for name, layer in layers.items():
        meta = metadata[name]
        if isinstance(layer, GDNCache):
            slot = group_slots[id(meta)]
            conv, state = layer.kv_cache
            if not 0 <= slot < len(conv):
                raise ValueError("Invalid GDN slot")
            conv, state = conv[slot : slot + 1], state[slot : slot + 1]
            if first == 0:
                conv.zero_()
                state.zero_()
            states.append(GatedDeltaNetState(conv, state, zero, continues))
        else:
            pages = layer.kv_cache.transpose(1, 2)
            if (
                not pages[0].is_contiguous()
                or pages.dtype != torch.bfloat16
                or pages.stride(0) % pages.stride(1) != 0
            ):
                raise ValueError("Expected BF16 FlashAttention LBNHC cache")
            k, v = pages.chunk(2, dim=-1)
            states.append(AttentionState(k, v, meta.block_table, ctx.slot_mapping[name]))
    return step, states
