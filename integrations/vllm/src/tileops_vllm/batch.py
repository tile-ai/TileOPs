"""Map one vLLM text request onto the TileOPs hybrid decoder."""

import torch

from tileops.models._components.gated_attention import AttentionState
from tileops.models._components.gated_delta_net import GatedDeltaNetState
from tileops.models._components.step import Step
from tileops_vllm.cache import GDNCache

__all__ = ["hybrid_step", "make_kv_writer"]


def make_kv_writer(device):
    """Use vLLM's BF16 scatter, which skips padding slots even during graph capture."""
    scale = torch.ones(1, dtype=torch.float32, device=device)

    def write(k, v, k_cache, v_cache, slots):
        from vllm.v1.attention.backends.fa_utils import reshape_and_cache_flash

        reshape_and_cache_flash(k, v, k_cache, v_cache, slots, "auto", scale, scale)

    return write


def hybrid_step(ctx, positions, layers, cos_sin):
    """Use full GDN pools for decode and active-slot views for eager prefill."""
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
    if not groups:
        # Dummy warmup can omit all GDN metadata.
        return None
    # TileOPs uses single-token kernels for a one-token prompt, but vLLM
    # schedules that first chunk as eager prefill so we can reset its slot.
    use_pool = step.decode and all(m.num_prefills == 0 for m in groups.values())
    if use_pool:
        # Keep the slot on device even when capturing with a padding token.
        valid = ctx.slot_mapping[full_name][:1] >= 0
        group_slots = {
            key: torch.where(valid, meta.non_spec_state_indices_tensor[:1], -1)
            for key, meta in groups.items()
        }
    else:
        indices = [m.non_spec_state_indices_tensor[0] for m in groups.values()]
        first, kv_slot, *slots = torch.stack(
            [positions[0, 0], ctx.slot_mapping[full_name][0], *indices]
        ).tolist()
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
            if use_pool:
                states.append(GatedDeltaNetState(conv, state, slot, continues))
                continue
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
