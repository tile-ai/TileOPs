"""``hybrid_step`` over stub SGLang pools."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from tileops_sglang import batch as batch_module
from tileops_sglang.batch import hybrid_step

_LAYERS = ("linear_attention", "full_attention")
_PAGE = 4
# Each request row's pages, in SGLang's layout: scattered physical pages, page 0 reserved.
_PAGES = [[0, 0, 0], [4, 0, 0], [5, 2, 7], [3, 6, 1]]


def _req_to_token():
    # Ten positions a row, not a whole number of pages: the last page is partly filled.
    slots = [[pages[i // _PAGE] * _PAGE + i % _PAGE for i in range(10)] for pages in _PAGES]
    return torch.tensor(slots, dtype=torch.int32)


@pytest.fixture
def pools(monkeypatch):
    # Eight pages of rows: page 0 plus the seven of SGLang's usable capacity.
    k = torch.zeros(8 * _PAGE, 2, 4, dtype=torch.bfloat16)
    v = torch.zeros(8 * _PAGE, 2, 4, dtype=torch.bfloat16)
    cache = SimpleNamespace(
        conv=[torch.zeros(4, 6, 3, dtype=torch.bfloat16)],
        temporal=torch.zeros(4, 2, 4, 4, dtype=torch.float32),
    )
    kv_pool = SimpleNamespace(
        page_size=_PAGE, get_key_buffer=lambda i: k, get_value_buffer=lambda i: v
    )
    req_pool = SimpleNamespace(
        req_to_token=_req_to_token(),
        get_mamba_indices=lambda rows: rows + 1,
        mamba_map={0: 0},
        mamba_pool=SimpleNamespace(mamba2_layer_cache=lambda i: cache),
    )
    monkeypatch.setattr(batch_module, "get_token_to_kv_pool", lambda: kv_pool)
    monkeypatch.setattr(batch_module, "get_req_to_token_pool", lambda: req_pool)
    return k, v


def _batch(mode, positions, seq_lens, rows, **extend):
    tokens = len(positions)
    # Each token's write slot is the one SGLang's table holds for its request and position.
    owners = rows * tokens if mode == ForwardMode.EXTEND else rows
    slots = _req_to_token()[owners, positions]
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
        out_cache_loc=slots,
        **{name: torch.tensor(v) for name, v in extend.items()},
    )


# Row 2's pages are 5, 2, 7: positions 3 to 6 cross from page 5 into page 2.
@pytest.mark.parametrize(
    "prefix, continues, slots", [(0, False, [20, 21, 22, 23]), (3, True, [23, 8, 9, 10])]
)
def test_an_extend_continues_the_states_only_after_a_prefix(pools, prefix, continues, slots):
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
    assert attn.block_table.tolist() == [_PAGES[2]]
    assert attn.kv_slots.tolist() == slots


def test_the_attention_state_views_sglangs_pages_in_place(pools):
    k, v = pools
    batch = _batch(ForwardMode.EXTEND, [0], [1], [2], extend_start_loc=[0], extend_prefix_lens=[0])
    _, (_, attn) = hybrid_step(batch, _LAYERS, torch.zeros(1))
    for cache, pool in ((attn.k_cache, k), (attn.v_cache, v)):
        assert cache.shape == (8, _PAGE, 2, 4)
        cache[5, 1] = 1
        assert pool[5 * _PAGE + 1].eq(1).all()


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
    assert attn.block_table.tolist() == [_PAGES[0], _PAGES[3]]
    assert attn.kv_slots.tolist() == [1, 5]


def test_a_speculative_verification_is_refused():
    batch = _batch(ForwardMode.TARGET_VERIFY, [5], [6], [0])
    with pytest.raises(ValueError, match="TARGET_VERIFY"):
        hybrid_step(batch, _LAYERS, torch.zeros(1))
