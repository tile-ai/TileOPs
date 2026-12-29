"""Check cache addressing, slot reuse and CUDA graph replay."""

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
    num_prefills = int(first == 0 or tokens > 1)
    return SimpleNamespace(
        attn_metadata={
            "a": SimpleNamespace(
                num_prefills=num_prefills,
                non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32),
            ),
            "b": SimpleNamespace(
                num_prefills=num_prefills,
                non_spec_state_indices_tensor=torch.tensor([1], dtype=torch.int32),
            ),
            "c": SimpleNamespace(
                block_table=torch.tensor([[3, 1]], dtype=torch.int32),
                seq_lens=torch.tensor([first + tokens], dtype=torch.int32),
                query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            ),
        },
        slot_mapping={"c": torch.tensor([6, 7, 2, 3])[first : first + tokens]},
    )


@pytest.mark.parametrize("first, tokens", [(0, 1), (0, 3), (2, 2)])
def test_prefill_binds_only_the_active_slot(pools, first, tokens):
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
    assert c.k_cache.data_ptr() == pages.data_ptr()
    assert c.v_cache.data_ptr() == pages[..., 3:].data_ptr()


@pytest.mark.parametrize("padding", [False, True])
def test_decode_keeps_device_indices_and_full_pools(pools, monkeypatch, padding):
    layers, _ = pools
    ctx = _ctx(1, 1)
    if padding:
        ctx.slot_mapping["c"].fill_(-1)
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "tolist", lambda *args: pytest.fail("host read"))
        step, (a, b, _) = batch.hybrid_step(ctx, _positions(1, 1), layers, torch.empty(0))
    assert step.decode
    for name, state, slot in (("a", a, 2), ("b", b, 1)):
        conv, ssm = layers[name].kv_cache
        assert state.conv_state is conv and state.state is ssm
        assert state.state_slots.tolist() == [-1 if padding else slot]


@pytest.mark.cuda_only("cuda-graph")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_graph_replay_tracks_decode_slots_without_reset(pools):
    layers, _ = pools
    layer = layers["a"]
    backing = [
        torch.full((4, 8, 3), 7, dtype=torch.bfloat16, device="cuda"),
        torch.full((4, 4, 2, 2), 9, dtype=torch.float32, device="cuda"),
    ]
    layer.kv_cache = (backing[0][:, :4], backing[1][:, :2])
    layers.pop("b")
    ctx = _ctx(1, 1)
    slot = ctx.attn_metadata["a"].non_spec_state_indices_tensor.cuda()
    ctx.attn_metadata["a"].non_spec_state_indices_tensor = slot
    kv_slot = torch.full((1,), -1, dtype=torch.int64, device="cuda")
    ctx.slot_mapping["c"] = kv_slot
    cos_sin = torch.empty(0, device="cuda")
    positions = torch.zeros((3, 1), dtype=torch.int64, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        batch.hybrid_step(ctx, positions, layers, cos_sin)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _, (gdn, _) = batch.hybrid_step(ctx, positions, layers, cos_sin)
        for kv, index, position in [(-1, 1, 0), (6, 1, 5), (7, 3, 3), (2, 2, 1)]:
            kv_slot.fill_(kv)
            slot.fill_(index)
            positions.fill_(position)
            graph.replay()
            assert gdn.state_slots.item() == (-1 if kv < 0 else index)
            assert gdn.has_initial_state.item() == (position > 0)
            assert (backing[0] == 7).all()
            assert (backing[1] == 9).all()
    stream.synchronize()


def test_invalid_prefill_slot_is_refused(pools):
    layers, _ = pools
    ctx = _ctx(0, 2)
    ctx.attn_metadata["a"].non_spec_state_indices_tensor.fill_(-1)
    with pytest.raises(ValueError, match="slot"):
        batch.hybrid_step(ctx, _positions(0, 2), layers, torch.empty(0))


def test_head_major_kv_cache_is_refused(pools):
    layers, _ = pools
    # LBHNC packs [pages, heads, page_size, 2 * head_dim] in head-major order.
    layers["c"].kv_cache = layers["c"].kv_cache.contiguous()
    with pytest.raises(ValueError, match="Expected BF16 FlashAttention LBNHC cache"):
        batch.hybrid_step(_ctx(0, 2), _positions(0, 2), layers, torch.empty(0))


def test_warmup_has_no_writable_slots(pools):
    layers, pages = pools
    ctx = _ctx(0, 1)
    ctx.slot_mapping["c"].fill_(-1)
    ctx.attn_metadata = {"c": ctx.attn_metadata["c"]}
    assert batch.hybrid_step(ctx, _positions(0, 1), layers, torch.empty(0)) is None
    assert (layers["a"].kv_cache[1] == 9).all()
    assert not pages.count_nonzero()


def test_padded_prefill_preserves_gdn_state(pools):
    layers, pages = pools
    ctx = _ctx(0, 2)
    ctx.slot_mapping["c"].fill_(-1)

    assert batch.hybrid_step(ctx, _positions(0, 2), layers, torch.empty(0)) is None
    for name in ("a", "b"):
        conv, ssm = layers[name].kv_cache
        assert (conv == 7).all()
        assert (ssm == 9).all()
    assert not pages.count_nonzero()


def test_page_padding_is_not_a_token(pools):
    layers, _ = pools
    storage = torch.full((4, 3, 2, 6), -1, dtype=torch.bfloat16)
    layers["c"].kv_cache = storage[:, :2].transpose(1, 2)
    _, (_, _, attn) = batch.hybrid_step(_ctx(0, 3), _positions(0, 3), layers, torch.empty(0))
    assert attn.k_cache.data_ptr() == storage.data_ptr()
    assert attn.k_cache.stride(0) == storage.stride(0)
    assert attn.v_cache.stride(0) == storage.stride(0)


@pytest.mark.cuda_only("cuda-kernel")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashAttention scatter")
def test_writer_skips_padding_slots_and_page_gaps():
    # Keep a guard page before the cache to catch a write through slot -1.
    storage = torch.full((5, 17, 4, 512), -1, device="cuda", dtype=torch.bfloat16)
    k_cache, v_cache = storage[1:, :16].chunk(2, dim=-1)
    slots = torch.tensor([48, -1, 17], device="cuda", dtype=torch.int64)
    k = storage.new_full((3, 4, 256), 3)
    v = torch.full_like(k, 5)
    expected = storage.clone()
    expected[4, 0, :, :256], expected[4, 0, :, 256:] = k[0], v[0]
    expected[2, 1, :, :256], expected[2, 1, :, 256:] = k[2], v[2]
    batch.make_kv_writer(k.device)(k, v, k_cache, v_cache, slots)
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)
