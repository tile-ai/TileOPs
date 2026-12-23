"""Test cache addressing on CPU, including padded state pools and slot reuse."""

from types import SimpleNamespace

import pytest
import torch

from tileops_vllm import batch


class _StateLayer:
    def __init__(self):
        self.kv_cache = (
            torch.full((4, 5, 3), 7, dtype=torch.bfloat16)[:, :4],
            torch.full((4, 3, 2, 2), 9, dtype=torch.float32)[:, :2],
        )


@pytest.fixture
def pools(monkeypatch):
    monkeypatch.setattr(batch, "GDNCache", _StateLayer)
    pages = torch.zeros(4, 2, 2, 6, dtype=torch.bfloat16)
    layers = {
        "a": _StateLayer(),
        "b": _StateLayer(),
        "c": SimpleNamespace(kv_cache=pages.transpose(1, 2)),
    }
    return layers, pages


def _positions(first, tokens):
    return torch.arange(first, first + tokens).expand(3, -1)


def _ctx(first, tokens):
    return SimpleNamespace(
        attn_metadata={
            "a": SimpleNamespace(
                non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32)
            ),
            "b": SimpleNamespace(
                non_spec_state_indices_tensor=torch.tensor([1], dtype=torch.int32)
            ),
            "c": SimpleNamespace(
                block_table=torch.tensor([[3, 1]], dtype=torch.int32),
                seq_lens=torch.tensor([first + tokens], dtype=torch.int32),
                query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            ),
        },
        slot_mapping={"c": torch.tensor([6, 7, 2, 3])[first : first + tokens]},
    )


@pytest.mark.parametrize("first, tokens", [(0, 3), (0, 1), (2, 2), (3, 1)])
def test_step_binds_only_the_active_slot(pools, first, tokens):
    layers, pages = pools
    ctx = _ctx(first, tokens)
    pos = _positions(first, tokens)
    step, (a, b, c) = batch.hybrid_step(ctx, pos, layers, torch.empty(0))
    torch.testing.assert_close(step.positions, pos)
    assert step.decode == (tokens == 1)
    assert step.cache_seqlens.tolist() == [first + tokens]
    assert step.cu_seqlens.tolist() == [0, tokens]
    for layer, state, slot in ((layers["a"], a, 2), (layers["b"], b, 1)):
        conv, ssm = layer.kv_cache
        assert state.state_slots.tolist() == [0]
        assert state.has_initial_state.tolist() == [first > 0]
        assert state.conv_state.data_ptr() == conv[slot].data_ptr()
        assert state.state.data_ptr() == ssm[slot].data_ptr()
        assert state.state.is_contiguous() and state.conv_state.is_contiguous()
        assert (conv[slot] == (7 if first else 0)).all()
        assert (ssm[slot] == (9 if first else 0)).all()
        state.state.add_(1)
        assert (ssm[slot] == (10 if first else 1)).all()
        assert (ssm[0] == 9).all() and (conv[0] == 7).all()
    assert c.block_table is ctx.attn_metadata["c"].block_table
    assert c.kv_slots is ctx.slot_mapping["c"]
    k = torch.arange(tokens * 6, dtype=torch.bfloat16).reshape(tokens, 2, 3)
    batch.write_interleaved_kv(k, k + 10, c.k_cache, c.v_cache, c.kv_slots)
    expected = torch.zeros_like(pages)
    for row, slot in enumerate(c.kv_slots.tolist()):
        expected[slot // 2, slot % 2, :, :3] = k[row]
        expected[slot // 2, slot % 2, :, 3:] = k[row] + 10
    torch.testing.assert_close(pages, expected)


def test_invalid_slot_is_refused(pools):
    layers, _ = pools
    ctx = _ctx(0, 1)
    ctx.attn_metadata["a"].non_spec_state_indices_tensor.fill_(-1)
    with pytest.raises(ValueError, match="slot"):
        batch.hybrid_step(ctx, _positions(0, 1), layers, torch.empty(0))


def test_head_major_kv_cache_is_refused(pools):
    layers, _ = pools
    # LBHNC packs [pages, heads, page_size, 2 * head_dim] in head-major order.
    layers["c"].kv_cache = layers["c"].kv_cache.contiguous()
    with pytest.raises(ValueError, match="Expected BF16 FlashAttention LBNHC cache"):
        batch.hybrid_step(_ctx(0, 1), _positions(0, 1), layers, torch.empty(0))


def test_warmup_has_no_writable_slots(pools):
    layers, pages = pools
    ctx = _ctx(0, 1)
    ctx.slot_mapping["c"].fill_(-1)
    ctx.attn_metadata = {"c": ctx.attn_metadata["c"]}
    assert batch.hybrid_step(ctx, _positions(0, 1), layers, torch.empty(0)) is None
    assert (layers["a"].kv_cache[1] == 9).all()
    assert not pages.count_nonzero()


def test_page_padding_is_not_a_token(pools):
    layers, _ = pools
    storage = torch.full((4, 3, 2, 6), -1, dtype=torch.bfloat16)
    layers["c"].kv_cache = storage[:, :2].transpose(1, 2)
    _, (_, _, attn) = batch.hybrid_step(_ctx(0, 3), _positions(0, 3), layers, torch.empty(0))
    k = torch.arange(18, dtype=torch.bfloat16).view(3, 2, 3)
    batch.write_interleaved_kv(k, k + 20, attn.k_cache, attn.v_cache, attn.kv_slots)
    assert attn.k_cache.data_ptr() == storage.data_ptr()
    assert (storage[:, 2] == -1).all()
    torch.testing.assert_close(storage[3, :2, :, :3], k[:2])
    torch.testing.assert_close(storage[1, 0, :, 3:], k[2] + 20)
