"""``hybrid_step`` and ``witness_step`` over stub SGLang pools."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from tileops_sglang import batch as batch_module
from tileops_sglang.batch import hybrid_step, witness_step

_LAYERS = ("linear_attention", "full_attention")


@pytest.fixture
def pools(monkeypatch):
    k = torch.zeros(32, 2, 4, dtype=torch.bfloat16)
    cache = SimpleNamespace(
        conv=[torch.zeros(4, 6, 3, dtype=torch.bfloat16)],
        temporal=torch.zeros(4, 2, 4, 4, dtype=torch.float32),
    )
    kv_pool = SimpleNamespace(page_size=1, get_key_buffer=lambda i: k, get_value_buffer=lambda i: k)
    req_pool = SimpleNamespace(
        req_to_token=torch.arange(32, dtype=torch.int32).view(4, 8),
        get_mamba_indices=lambda rows: rows + 1,
        mamba_map={0: 0},
        mamba_pool=SimpleNamespace(mamba2_layer_cache=lambda i: cache),
    )
    monkeypatch.setattr(batch_module, "get_token_to_kv_pool", lambda: kv_pool)
    monkeypatch.setattr(batch_module, "get_req_to_token_pool", lambda: req_pool)
    return kv_pool, req_pool


def _batch(mode, positions, seq_lens, rows, **extend):
    tokens = len(positions)
    return SimpleNamespace(
        forward_mode=mode,
        bidir_blocks=None,
        input_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.tensor(positions),
        # A decode graph's buffer, not filled for a text batch.
        mrope_positions=torch.zeros(3, tokens, dtype=torch.int64),
        batch_size=len(rows),
        seq_lens=torch.tensor(seq_lens),
        req_pool_indices=torch.tensor(rows),
        out_cache_loc=torch.arange(tokens, dtype=torch.int32) + 20,
        **{name: torch.tensor(v) for name, v in extend.items()},
    )


@pytest.mark.parametrize("prefix, continues", [(0, False), (3, True)])
def test_an_extend_continues_the_states_only_after_a_prefix(pools, prefix, continues):
    positions = list(range(prefix, prefix + 4))
    batch = _batch(
        ForwardMode.EXTEND,
        positions,
        [prefix + 4],
        [2],
        extend_start_loc=[0],
        extend_prefix_lens=[prefix],
    )
    step, (gdn, attn) = hybrid_step(batch, _LAYERS, torch.zeros(1))
    assert not step.decode
    assert step.positions.tolist() == [positions] * 3
    assert step.cu_seqlens.tolist() == [0, 4]
    assert step.cache_seqlens.tolist() == [prefix + 4]
    assert gdn.state_slots.tolist() == [3]
    assert gdn.has_initial_state.tolist() == [continues]
    assert attn.k_cache.shape == (32, 1, 2, 4)
    assert attn.block_table.tolist() == [list(range(16, 24))]
    assert attn.kv_slots.tolist() == [20, 21, 22, 23]


def test_a_decode_takes_one_token_per_request_and_continues_its_states(pools):
    step, (gdn, attn) = hybrid_step(
        _batch(ForwardMode.DECODE, [5, 9], [6, 10], [0, 3]), _LAYERS, torch.zeros(1)
    )
    assert step.decode
    assert step.positions.tolist() == [[5, 9]] * 3
    assert step.cu_seqlens.tolist() == [0, 1, 2]
    assert step.cache_seqlens.tolist() == [6, 10]
    assert gdn.state_slots.tolist() == [1, 4]
    assert gdn.has_initial_state.tolist() == [True, True]
    assert attn.block_table.shape == (2, 8)


def test_a_speculative_verification_is_refused():
    batch = _batch(ForwardMode.TARGET_VERIFY, [5], [6], [0])
    with pytest.raises(ValueError, match="TARGET_VERIFY"):
        hybrid_step(batch, _LAYERS, torch.zeros(1))


@pytest.mark.parametrize("tokens, decode", [(3, False), (1, True)])
def test_a_witness_runs_a_new_request_or_a_decode_over_the_first_slot(pools, tokens, decode):
    ids, step, (gdn, attn) = witness_step(*pools, _LAYERS, torch.zeros(1), tokens, decode)
    assert ids.shape == (tokens,) and step.decode == decode
    assert step.cache_seqlens.tolist() == [tokens]
    assert gdn.has_initial_state.tolist() == [decode]
    assert attn.block_table.shape == (1, 8)
