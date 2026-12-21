"""Tests for the rotary position embedding ops.

Each op rotates ``query`` and ``key`` at the cache rows ``positions`` names, as vLLM's
``RotaryEmbedding.forward_native(positions, query, key)`` does. The ops are checked against
an independent reference of the vLLM formulas, and against vLLM itself at positions that do
not start at 0.
"""

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph, check_replay
from tests.workload_test_base import check, misaligned
from tileops.rope import RoPECosSinFwdOp
from workloads.device import run_device
from workloads.numerics import compare_outputs
from workloads.rope import (
    RoPECosSinCall,
    RoPECosSinViewCall,
    rope_reference,
    rope_tables,
    rope_verification,
)
from workloads.workload_base import manifest_call

_SMOKE, _FULL = pytest.mark.smoke, pytest.mark.full

# Each op's parameters for a small cache, and its class name.
_PARAMS = {
    "RoPEFwdOp": {
        "head_size": 64,
        "rotary_dim": 64,
        "max_position_embeddings": 4096,
        "base": 10000.0,
        "is_neox_style": True,
    },
    "RoPELlama31FwdOp": {
        "head_size": 128,
        "rotary_dim": 128,
        "max_position_embeddings": 16384,
        "base": 500000.0,
        "is_neox_style": True,
        "scaling_factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "orig_max_position": 8192,
    },
    "YaRNFwdOp": {
        "head_size": 128,
        "rotary_dim": 128,
        "max_position_embeddings": 4096,
        "base": 10000.0,
        "is_neox_style": True,
        "scaling_factor": 4.0,
    },
    "LongRoPEFwdOp": {
        "head_size": 96,
        "rotary_dim": 96,
        "max_position_embeddings": 16384,
        "original_max_position_embeddings": 4096,
        "base": 10000.0,
        "is_neox_style": True,
        "rescale_factors": [1.0 + i / 16 for i in range(48)],
    },
}
_YARN_DEFAULTS = {
    "extrapolation_factor": 1,
    "attn_factor": 1,
    "beta_fast": 32,
    "beta_slow": 1,
    "apply_yarn_scaling": True,
    "truncate": True,
}


def _op(name: str, dtype: torch.dtype, **changes):
    """Op *name* built from :data:`_PARAMS` with *changes*, and its full parameters."""
    import tileops._ops.rope as rope

    params = {**_PARAMS[name], **changes, "dtype": dtype}
    full = dict(params)
    if name == "YaRNFwdOp":
        full = {**_YARN_DEFAULTS, **full}
    if name == "LongRoPEFwdOp":
        full.setdefault("mscale", None)
    return getattr(rope, name)(**params), full


def _inputs(params, tokens, q_heads, k_heads, dtype, first=0):
    """Positions from *first* on, and a query and key of *tokens* rows."""
    hs = params["head_size"]
    positions = torch.arange(first, first + tokens, device=run_device())
    query = torch.randn(tokens, q_heads * hs, device=run_device(), dtype=dtype)
    key = (
        None
        if k_heads is None
        else torch.randn(tokens, k_heads * hs, device=run_device(), dtype=dtype)
    )
    return positions, query, key


def _reference(name, params, positions, query, key, offsets=None):
    cos, sin = rope_tables(name, params, query)
    return rope_reference(params, cos, sin, positions, query, key, offsets)


@pytest.mark.packaging(family="rope")
@pytest.mark.parametrize(
    ("name", "dtype"),
    # The ops differ only in the cache they compute, so one dtype covers each; RoPEFwdOp
    # covers the other dtypes.
    [
        pytest.param("RoPEFwdOp", torch.float16, marks=_SMOKE, id="RoPEFwdOp-dtype1"),
        pytest.param("RoPEFwdOp", torch.bfloat16, marks=_SMOKE, id="RoPEFwdOp-dtype4"),
        pytest.param("RoPEFwdOp", torch.float32, marks=_SMOKE, id="RoPEFwdOp-dtype5"),
        pytest.param("LongRoPEFwdOp", torch.float16, marks=_FULL, id="LongRoPEFwdOp-dtype0"),
        pytest.param("RoPELlama31FwdOp", torch.float16, marks=_FULL, id="RoPELlama31FwdOp-dtype2"),
        pytest.param("YaRNFwdOp", torch.float16, marks=_FULL, id="YaRNFwdOp-dtype3"),
    ],
)
def test_rope_matches_the_reference_at_positions_past_0(name, dtype) -> None:
    op, params = _op(name, dtype)
    positions, query, key = _inputs(params, 37, 4, 2, dtype, first=1000)
    got_q, got_k = op(positions, query, key)
    ref_q, ref_k = _reference(name, params, positions, query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.parametrize("neox", [True, False], ids=["neox", "gptj"])
@pytest.mark.parametrize(
    ("head_size", "rotary_dim"),
    [
        pytest.param(64, 64, marks=pytest.mark.smoke, id="full"),
        pytest.param(64, 32, marks=pytest.mark.full, id="partial"),
        pytest.param(65, 32, marks=pytest.mark.full, id="odd-head"),
    ],
)
def test_rope_rotates_the_leading_columns_in_either_convention(neox, head_size, rotary_dim) -> None:
    """An odd head size leaves no column offset on a vector boundary: scalar accesses."""
    dtype = torch.float16
    op, params = _op(
        "RoPEFwdOp", dtype, head_size=head_size, rotary_dim=rotary_dim, is_neox_style=neox
    )
    positions, query, key = _inputs(params, 64, 8, 2, dtype, first=4000)
    got_q, got_k = op(positions.flip(0), query, key)
    ref_q, ref_k = _reference("RoPEFwdOp", params, positions.flip(0), query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(True, marks=pytest.mark.smoke, id="tune-first"),
        pytest.param(False, marks=pytest.mark.full, id="tune-after"),
    ],
)
def test_rope_runs_after_a_tuning_request(first) -> None:
    """The kernel tunes nothing: a request before or after the first call leaves the call
    running."""
    dtype = torch.bfloat16
    op, params = _op("RoPEFwdOp", dtype)
    positions = torch.randint(0, 4096, (16,), device=run_device())
    query = torch.randn(16, 3 * 64, device=run_device(), dtype=dtype)
    if first:
        op.request_tune()
    op(positions, query)
    if not first:
        op.request_tune()
    got_q, _ = op(positions, query)
    ref_q, _ = _reference("RoPEFwdOp", params, positions, query, None)
    compare_outputs(got_q, ref_q, rope_verification())


@pytest.mark.smoke
@pytest.mark.parametrize("key_heads", [None, 1], ids=["query-only", "with-key"])
def test_rope_zero_tokens(key_heads) -> None:
    dtype = torch.bfloat16
    op, params = _op("RoPEFwdOp", dtype, head_size=80, rotary_dim=32)
    positions, query, key = _inputs(params, 0, 2, key_heads, dtype)
    ref = _reference("RoPEFwdOp", params, positions, query, key)
    compare_outputs(ref, (query, key), rope_verification())
    compare_outputs(op(positions, query, key), ref, rope_verification())


@pytest.mark.parametrize(
    ("neox", "rotary_dim", "dtype", "tokens", "spare", "heads"),
    [
        # Rows a whole number of 16-byte vectors apart.
        pytest.param(False, 32, torch.float16, (37,), 64, (4, 2), marks=_SMOKE, id="gptj-partial"),
        pytest.param(
            True, 64, torch.bfloat16, (37,), 0, (4, 2), marks=_SMOKE, id="neox-contiguous"
        ),
        # Rows an odd number of elements apart: one column a vector.
        pytest.param(
            True, 32, torch.float32, (37,), 3, (4, None), marks=_SMOKE, id="neox-odd-stride"
        ),
        pytest.param(
            False, 64, torch.float16, (2, 5), 3, (4, 2), marks=_FULL, id="gptj-batched-odd"
        ),
        pytest.param(
            False, 32, torch.float16, (2, 5), 8, (4, 0), marks=_FULL, id="key-of-no-heads"
        ),
        # More units than half the resident threads, and than a block's threads in a token:
        # the program of several units a thread.
        pytest.param(True, 64, torch.bfloat16, (1024,), 8, (32, 8), marks=_FULL, id="many-units"),
    ],
)
def test_rope_inplace_rewrites_only_the_rotary_columns_of_strided_rows(
    neox, rotary_dim, dtype, tokens, spare, heads
) -> None:
    """``inplace`` returns query and key, views of wider rows, with the reference's values in
    their rotary columns and every other column of the wider rows as it was."""
    changes = {"rotary_dim": rotary_dim, "is_neox_style": neox}
    op, params = _op("RoPEFwdOp", dtype, **changes, inplace=True)
    hs = params["head_size"]
    positions = torch.randint(0, 4096, tokens, device=run_device())
    widths = [(h or 0) * hs for h in heads]
    rows = [torch.randn(*tokens, w + spare, device=run_device(), dtype=dtype) for w in widths]
    query = rows[0][..., : widths[0]]
    key = None if heads[1] is None else rows[1][..., : widths[1]]
    before = [r.clone() for r in rows]
    copies = (query.clone(), None if key is None else key.clone())
    want = _reference("RoPEFwdOp", params, positions, *copies)
    got = op(positions, query, key)
    assert got[0] is query and got[1] is key
    for out, ref in zip(got, want, strict=True):
        if out is not None:
            compare_outputs(out, ref, rope_verification())
    for row, old, w in zip(rows, before, widths, strict=True):
        untouched = torch.ones_like(row, dtype=torch.bool)
        untouched[..., :w].unflatten(-1, (w // hs, hs))[..., :rotary_dim] = False
        assert torch.equal(row[untouched], old[untouched])


@pytest.mark.parametrize("start", [0, 1], ids=["aligned", "off-a-vector"])
@pytest.mark.smoke
def test_rope_inplace_rotates_query_and_key_sliced_from_one_qkv_buffer(start) -> None:
    """vLLM's layout: query, key and value are column slices of one qkv row. Query and key are
    rotated in place; every other column, the value's included, keeps its value. Starting one
    column in, every slice starts off a 16-byte boundary while its rows, padded to 8 columns,
    stay 16 bytes apart, so the kernel's 16-byte vectors are legal only on the executor's
    aligned copy."""
    dtype, q_heads, kv_heads, tokens = torch.float16, 4, 2, 37
    op, params = _op("RoPEFwdOp", dtype, rotary_dim=32, is_neox_style=False, inplace=True)
    hs = params["head_size"]
    q_end, k_end = start + q_heads * hs, start + (q_heads + kv_heads) * hs
    width = -(-(k_end + kv_heads * hs) // 8) * 8
    qkv = torch.randn(tokens, width, device=run_device(), dtype=dtype)
    query, key = qkv[:, start:q_end], qkv[:, q_end:k_end]
    positions = torch.randint(0, 4096, (tokens,), device=run_device())
    before = qkv.clone()
    want = _reference("RoPEFwdOp", params, positions, query.clone(), key.clone())
    got = op(positions, query, key)
    assert got[0] is query and got[1] is key
    compare_outputs(got, want, rope_verification())
    untouched = torch.ones_like(qkv, dtype=torch.bool)
    untouched[:, start:k_end].unflatten(-1, (q_heads + kv_heads, hs))[..., :32] = False
    assert torch.equal(qkv[untouched], before[untouched])


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("shape", "view"),
    [
        # Every other column, starting on a 16-byte boundary and one column past it.
        ((8, 256), (slice(None), slice(0, None, 2))),
        ((8, 256), (slice(None), slice(1, None, 2))),
        # Tokens 0..4 of each of 2 sequences of 8: no one stride steps from row to row.
        ((2, 8, 128), (slice(None), slice(0, 5))),
    ],
    ids=["strided-columns", "strided-columns-off-a-vector", "uncollapsible-tokens"],
)
def test_rope_inplace_writes_a_layout_the_kernel_cannot_address_back(shape, view) -> None:
    """A query whose columns are strided, or whose token dimensions do not collapse to one row
    stride, is rotated in place all the same, wherever it starts: the reference's values in
    its rotary columns, every other element of its storage as it was."""
    dtype = torch.float16
    op, params = _op("RoPEFwdOp", dtype, rotary_dim=32, inplace=True)
    base = torch.randn(shape, device=run_device(), dtype=dtype)
    query = base[view]
    positions = torch.randint(0, 4096, query.shape[:-1], device=run_device())
    before = base.clone()
    (want, _), rotated = (
        _reference("RoPEFwdOp", params, positions, query.clone(), None),
        base.clone(),
    )
    rotated[view] = want
    got, _ = op(positions, query)
    assert got is query
    compare_outputs(base, rotated, rope_verification())
    untouched = torch.ones_like(base, dtype=torch.bool)
    untouched[view] = False
    assert torch.equal(base[untouched], before[untouched])


@pytest.mark.smoke
def test_rope_takes_batched_positions_and_a_query_alone() -> None:
    dtype = torch.bfloat16
    op, params = _op("RoPEFwdOp", dtype)
    positions = torch.randint(0, 4096, (2, 16), device=run_device())
    query = torch.randn(2, 16, 3 * 64, device=run_device(), dtype=dtype)
    got_q, got_k = op(positions, query)
    ref_q, _ = _reference("RoPEFwdOp", params, positions, query, None)
    assert got_k is None
    compare_outputs(got_q, ref_q, rope_verification())


@pytest.mark.smoke
def test_longrope_reads_the_row_positions_plus_offsets_name() -> None:
    dtype = torch.float16
    op, params = _op("LongRoPEFwdOp", dtype)
    positions, query, key = _inputs(params, 32, 4, 4, dtype, first=10)
    offsets = torch.full_like(positions, 4096)
    got_q, got_k = op(positions, query, key, offsets)
    ref_q, ref_k = _reference("LongRoPEFwdOp", params, positions, query, key, offsets)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("dtype", "bad"),
    [(torch.int32, 8), (torch.int64, 2**32 + 1), (torch.int64, -(2**32) + 1)],
    ids=["int32", "int64-past-int32", "int64-negative"],
)
def test_rope_validate_inputs_rejects_a_position_outside_the_cache(dtype, bad) -> None:
    # The check runs before either rotation convention's kernel, so one convention covers it.
    op, params = _op("RoPEFwdOp", torch.float16, max_position_embeddings=8, validate_inputs=True)
    positions = torch.zeros(2, device=run_device(), dtype=dtype)
    positions[-1] = bad
    query = torch.randn(2, 64, device=run_device(), dtype=torch.float16)
    with pytest.raises(ValueError, match=r"^positions must be in \[0, 8\)"):
        op(positions, query)


@pytest.mark.smoke
def test_rope_partial_neox_query_reads_both_table_edges() -> None:
    """Positions -1 and P on heads that copy columns read rows 0 and P - 1; no key comes back."""
    op, params = _op(
        "RoPEFwdOp", torch.bfloat16, head_size=80, rotary_dim=32, max_position_embeddings=64
    )
    positions = torch.tensor([-1, 0, 63, 64], device=run_device(), dtype=torch.int32)
    query = torch.randn(4, 32 * 80, device=run_device(), dtype=torch.bfloat16)
    got, key = op(positions, query)
    expected, _ = _reference("RoPEFwdOp", params, positions.clamp(0, 63), query, None)
    compare_outputs(got, expected, rope_verification())
    assert key is None


@pytest.mark.smoke
@pytest.mark.parametrize("neox", [True], ids=["neox"])
def test_rope_unchecked_position_outside_the_cache_reads_its_nearest_row(neox) -> None:
    dtype = torch.float16
    op, params = _op("RoPEFwdOp", dtype, max_position_embeddings=8, is_neox_style=neox)
    positions = torch.tensor([-1, 8, 3], device=run_device())
    query = torch.randn(3, 2 * 64, device=run_device(), dtype=dtype)
    key = torch.randn(3, 64, device=run_device(), dtype=dtype)
    got_q, got_k = op(positions, query, key)
    ref_q, ref_k = _reference("RoPEFwdOp", params, positions.clamp(0, 7), query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="RoPEFwdOp")
@pytest.mark.parametrize(
    "neox",
    [pytest.param(True, marks=_SMOKE, id="neox"), pytest.param(False, marks=_FULL, id="gptj")],
)
def test_rope_graph_replay(neox) -> None:
    """Replay rotates changed positions, query and key into the captured outputs."""
    dtype = torch.bfloat16
    op, params = _op("RoPEFwdOp", dtype, is_neox_style=neox)
    inputs = _inputs(params, 64, 8, 2, dtype, first=100)
    graph = CapturedGraph((op, inputs))
    got_q, got_k = graph.outputs[0]
    for first in (1100, 2100):
        graph.renew(_inputs(params, 64, 8, 2, dtype, first=first))
        graph.replay()
        ref_q, ref_k = _reference("RoPEFwdOp", params, *inputs)
        compare_outputs(got_q, ref_q, rope_verification())
        compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.parametrize(
    ("name", "neox", "dtype", "head_size", "rotary_dim", "heads", "tokens"),
    [
        pytest.param(
            "RoPEFwdOp", False, torch.float16, 64, 24, (32, 8), 16384, marks=_SMOKE, id="gptj"
        ),
        pytest.param(
            "LongRoPEFwdOp",
            True,
            torch.float32,
            64,
            24,
            (8, 8),
            16384,
            marks=_SMOKE,
            id="longrope-offsets-float32",
        ),
        pytest.param(
            "RoPEFwdOp", False, torch.float16, 65, 32, (3, 1), 16384, marks=_FULL, id="scalar-gptj"
        ),
        pytest.param(
            "RoPEFwdOp", True, torch.float16, 64, 24, (1100, 8), 512, marks=_FULL, id="block-limit"
        ),
        pytest.param(
            "RoPEFwdOp",
            False,
            torch.float16,
            64,
            24,
            (1, 1),
            65537,
            marks=_FULL,
            id="tokens-past-grid-y",
        ),
    ],
)
def test_rope_stages_each_row_where_heads_copy_columns(
    name, neox, dtype, head_size, rotary_dim, heads, tokens
) -> None:
    """Heads with copied columns, each token's query row and key row staged in shared memory.

    Each call's rows outnumber the staged blocks any supported device holds at once, so the
    rows are staged: rotated in shared memory and written back whole. A 65-column head moves
    single columns, and its 3-head query row of 390 bytes is no whole number of 16-byte
    vectors; its key row is shorter than its query row. LongRoPE's offsets move each token's
    table row. A 140800-byte query row takes more threads than a block has, so its block holds
    1024. 65537 tokens are more than a grid's second or third dimension holds. The first two
    tokens read before and past the table, and read its nearest rows.
    """
    changes = {"head_size": head_size, "rotary_dim": rotary_dim, "is_neox_style": neox}
    if name == "LongRoPEFwdOp":
        changes["rescale_factors"] = [1.0 + i / 16 for i in range(rotary_dim // 2)]
    op, params = _op(name, dtype, **changes)
    positions, query, key = _inputs(params, tokens, *heads, dtype)
    positions = positions.flip(0) % 4096
    positions[:2] = torch.tensor([-(1 << 20), 1 << 20])
    rows = rope_tables(name, params, query)[0].shape[0]
    (got_q, got_k), read = _call_with_offsets(name, op, positions, query, key)
    ref_q, ref_k = _reference(name, params, read.clamp(0, rows - 1), query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.smoke
def test_rope_stages_a_query_alone() -> None:
    """A NeoX query of 80-column heads rotating 32, alone, at int32 positions: one staged block
    a token."""
    dtype = torch.bfloat16
    op, params = _op("RoPEFwdOp", dtype, head_size=80, rotary_dim=32)
    positions, query, _ = _inputs(params, 16384, 32, None, dtype)
    positions = positions.int() % params["max_position_embeddings"]
    got_q, got_k = op(positions.flip(0), query)
    assert got_k is None
    compare_outputs(
        got_q,
        _reference("RoPEFwdOp", params, positions.flip(0), query, None)[0],
        rope_verification(),
    )


@pytest.mark.parametrize(
    ("neox", "head_size", "rotary_dim", "heads"),
    [
        pytest.param(False, 64, 24, 1824, marks=_SMOKE, id="vector-gptj"),
        pytest.param(True, 64, 24, 1824, marks=_FULL, id="vector-neox"),
        pytest.param(False, 65, 32, 1800, marks=_FULL, id="scalar-gptj"),
    ],
)
def test_rope_rotates_several_units_a_thread_where_a_row_passes_shared_memory(
    neox, head_size, rotary_dim, heads
) -> None:
    """A query row past a block's shared memory on any supported device (233472 and 234000
    bytes), so each thread loads several units of it before it stores any, though its 256
    tokens outnumber one wave of such rows. A NeoX head of 64 columns rotating 24 copies
    8-column runs past 4-column rotating units, so a copied run is wider than a rotating unit;
    a 65-column head moves single columns."""
    dtype = torch.float16
    op, params = _op(
        "RoPEFwdOp", dtype, head_size=head_size, rotary_dim=rotary_dim, is_neox_style=neox
    )
    positions, query, key = _inputs(params, 256, heads, 8, dtype)
    got_q, got_k = op(positions, query, key)
    ref_q, ref_k = _reference("RoPEFwdOp", params, positions, query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


def _call_with_offsets(name, op, positions, query, key):
    """*op*'s outputs, LongRoPE's at offsets of 4096, and the positions they read."""
    if name != "LongRoPEFwdOp":
        return op(positions, query, key), positions
    offsets = torch.full_like(positions, 4096)
    return op(positions, query, key, offsets), positions + offsets


@pytest.mark.parametrize(
    ("name", "neox", "dtype"),
    [
        pytest.param("RoPEFwdOp", False, torch.float32, marks=pytest.mark.smoke, id="gptj-float32"),
        pytest.param(
            "LongRoPEFwdOp", True, torch.float16, marks=pytest.mark.smoke, id="longrope-offsets"
        ),
    ],
)
def test_rope_rotates_one_unit_a_thread_where_heads_copy_columns(name, neox, dtype) -> None:
    """A small call whose heads copy columns: one unit a thread, its columns loaded before the
    token's position.

    5 tokens of 64 query heads and one key head, 64 columns a head and 24 rotating. In float32
    a GPT-J token has 1040 units, more than the 1024-thread block limit, so no block holds all
    its heads. Positions outside the cache read its nearest row; LongRoPE's offsets move each
    row.
    """
    changes = {"head_size": 64, "rotary_dim": 24, "is_neox_style": neox}
    if name == "LongRoPEFwdOp":
        changes["rescale_factors"] = [1.0 + i / 16 for i in range(12)]
    op, params = _op(name, dtype, **changes)
    _, query, key = _inputs(params, 5, 64, 1, dtype)
    rows = rope_tables(name, params, query)[0].shape[0]
    positions = torch.tensor([-1, rows, 3, rows - 1, 1000], device=run_device())
    (got_q, got_k), read = _call_with_offsets(name, op, positions, query, key)
    ref_q, ref_k = _reference(name, params, read.clamp(0, rows - 1), query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.parametrize(
    ("name", "neox", "dtype", "head_size", "rotary_dim", "heads", "tokens"),
    [
        pytest.param(
            "RoPEFwdOp", True, torch.bfloat16, 96, 96, (7, 5), 20, marks=_SMOKE, id="neox"
        ),
        pytest.param(
            "LongRoPEFwdOp",
            True,
            torch.float32,
            96,
            96,
            (7, 5),
            20,
            marks=_SMOKE,
            id="longrope-offsets-float32",
        ),
        pytest.param(
            "RoPEFwdOp",
            True,
            torch.float16,
            2050,
            2050,
            (1, 1),
            20,
            marks=_SMOKE,
            id="head-past-a-block",
        ),
        pytest.param(
            "RoPEFwdOp", True, torch.bfloat16, 96, 96, (7, 5), 1, marks=_FULL, id="one-token"
        ),
        pytest.param(
            "RoPEFwdOp",
            False,
            torch.float32,
            64,
            24,
            (64, 1),
            30,
            marks=_FULL,
            id="fewest-parts-past-the-sms",
        ),
        pytest.param(
            "RoPEFwdOp",
            True,
            torch.float16,
            2,
            2,
            (65536, 1),
            1,
            marks=_FULL,
            id="parts-past-the-grid",
        ),
    ],
)
def test_rope_spreads_a_small_call_over_blocks_of_whole_heads(
    name, neox, dtype, head_size, rotary_dim, heads, tokens
) -> None:
    """Calls of few enough tokens that each takes several blocks of whole heads.

    7 query and 5 key heads split into 2, 3, 4 or 6 parts, so every split puts the last query
    head and the first key head in one block; 20 tokens give 4 or 6 parts on any device of 80
    to 239 SMs, and one token a block a head. 65 float32 GPT-J heads of 16 units fill more than
    a block, so a token takes at least 5 parts; at 30 tokens no split leaves every block an SM
    of its own below 150 SMs, and the token takes those 5. A 2050-column head of single columns
    has more units than a block has threads, so the call takes the program that is not wide;
    so does a token of 65537 one-unit heads, a prime count whose one split into blocks needs
    more parts than a grid dimension holds.
    """
    changes = {"head_size": head_size, "rotary_dim": rotary_dim, "is_neox_style": neox}
    if name == "LongRoPEFwdOp":
        changes["rescale_factors"] = [1.0 + i / 16 for i in range(rotary_dim // 2)]
    op, params = _op(name, dtype, **changes)
    positions, query, key = _inputs(params, tokens, *heads, dtype, first=10)
    (got_q, got_k), read = _call_with_offsets(name, op, positions.flip(0), query, key)
    ref_q, ref_k = _reference(name, params, read, query, key)
    compare_outputs(got_q, ref_q, rope_verification())
    compare_outputs(got_k, ref_k, rope_verification())


@pytest.mark.parametrize(
    ("name", "changes", "tokens"),
    [
        pytest.param("RoPEFwdOp", {}, 5, marks=_SMOKE, id="rope"),
        pytest.param("LongRoPEFwdOp", {}, 5, marks=_FULL, id="longrope-offsets"),
        pytest.param(
            "LongRoPEFwdOp",
            {"head_size": 64, "rotary_dim": 24, "rescale_factors": [1.0] * 12},
            16384,
            marks=_FULL,
            id="longrope-offsets-staged",
        ),
    ],
)
def test_rope_takes_a_key_of_no_heads(name, changes, tokens) -> None:
    """A key of no heads comes back empty, shaped as the key, and the query rotates. 16384
    tokens of heads with copied columns take the staged program."""
    dtype = torch.float16
    op, params = _op(name, dtype, **changes)
    positions, query, key = _inputs(params, tokens, 3, 0, dtype)
    positions = positions % 4096
    (got_q, got_k), read = _call_with_offsets(name, op, positions, query, key)
    assert got_k.shape == key.shape
    compare_outputs(got_q, _reference(name, params, read, query, None)[0], rope_verification())


@pytest.mark.smoke
@pytest.mark.parametrize("neox", [True, False], ids=["neox", "gptj"])
def test_rope_query_off_a_vector_boundary(neox) -> None:
    """A contiguous query starting one element past a 16-byte boundary matches the reference.

    8192 tokens of 8 heads fill more than half of any device's resident threads, so each
    thread rotates several units.
    """
    dtype = torch.float16
    op, params = _op("RoPEFwdOp", dtype, is_neox_style=neox)
    positions, aligned, _ = _inputs(params, 8192, 8, None, dtype)
    positions = positions % params["max_position_embeddings"]
    got_q, _ = op(positions, misaligned(aligned))
    compare_outputs(
        got_q, _reference("RoPEFwdOp", params, positions, aligned, None)[0], rope_verification()
    )


@pytest.mark.smoke
def test_rope_longrope_rejects_a_zero_rescale_factor() -> None:
    with pytest.raises(ValueError, match="rescale_factors"):
        _op("LongRoPEFwdOp", torch.float16, rescale_factors=[1.0, 0.0] * 24)


@pytest.mark.smoke
def test_rope_longrope_rescale_factors_edited_in_place_recompute_its_cache() -> None:
    """An edit in place to the factors list, and one back, is seen by the next call."""
    dtype = torch.float16
    rescale = [1.0] * 48
    op, params = _op("LongRoPEFwdOp", dtype, rescale_factors=rescale)
    positions, query, key = _inputs(params, 8, 1, 1, dtype, first=100)
    op(positions, query, key)
    for value in (2.0, 1.0):
        rescale[:] = [value] * 48
        got_q, _ = op(positions, query, key)
        ref_q, _ = _reference(
            "LongRoPEFwdOp", {**params, "rescale_factors": rescale}, positions, query, key
        )
        compare_outputs(got_q, ref_q, rope_verification())


# ---------------------------------------------------------------- regression against vLLM


def _vllm_rope(name: str, params: dict):
    """The vLLM rotary embedding op *name* follows, built from *params*."""
    vllm_rope = pytest.importorskip("vllm.model_executor.layers.rotary_embedding")
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    # Named, because vLLM cannot infer a device type on a host without one of its platforms.
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        return _vllm_class(vllm_rope, name, params)


def _vllm_class(vllm_rope, name: str, params: dict):
    common = [params[k] for k in ("head_size", "rotary_dim", "max_position_embeddings")]
    if name == "RoPEFwdOp":
        return vllm_rope.base.RotaryEmbedding(
            *common, params["base"], params["is_neox_style"], params["dtype"]
        )
    if name == "RoPELlama31FwdOp":
        return vllm_rope.llama3_rope.Llama3RotaryEmbedding(
            *common,
            params["base"],
            params["is_neox_style"],
            params["dtype"],
            params["scaling_factor"],
            params["low_freq_factor"],
            params["high_freq_factor"],
            params["orig_max_position"],
        )
    if name == "YaRNFwdOp":
        return vllm_rope.yarn_scaling_rope.YaRNScalingRotaryEmbedding(
            *common,
            params["base"],
            params["is_neox_style"],
            params["scaling_factor"],
            params["dtype"],
        )
    raise AssertionError(name)


@pytest.mark.parametrize(
    ("name", "neox"),
    # The ops differ only in the cache they compute, so one convention covers each; RoPEFwdOp
    # covers the other convention.
    [
        pytest.param("RoPEFwdOp", True, marks=_SMOKE, id="RoPEFwdOp-neox"),
        pytest.param("RoPELlama31FwdOp", True, marks=_SMOKE, id="RoPELlama31FwdOp-neox"),
        pytest.param("YaRNFwdOp", True, marks=_SMOKE, id="YaRNFwdOp-neox"),
        pytest.param("RoPEFwdOp", False, marks=_FULL, id="RoPEFwdOp-gptj"),
    ],
)
def test_rope_matches_vllm_at_positions_past_0(name, neox) -> None:
    """Decode at position p > 0: the rows vLLM reads for each token, not rows 0..S-1."""
    dtype = torch.bfloat16
    op, params = _op(name, dtype, is_neox_style=neox)
    reference = _vllm_rope(name, params).to(run_device())
    positions, query, key = _inputs(params, 64, 8, 2, dtype, first=3000)
    got_q, got_k = op(positions, query, key)
    want_q, want_k = reference.forward_native(positions, query.clone(), key.clone())
    # vLLM rounds each product and sum in the input dtype, the op once from float32.
    torch.testing.assert_close(got_q, want_q, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(got_k, want_k, atol=3e-2, rtol=2e-2)


@pytest.mark.smoke
@pytest.mark.parametrize("long_context", [True, False], ids=["long-factors", "short-factors"])
def test_longrope_matches_phi3_at_positions_past_0(long_context, monkeypatch) -> None:
    """The chosen Phi-3 factors and magnitude, passed in, give Phi-3's rotation."""
    phi3 = pytest.importorskip(
        "vllm.model_executor.layers.rotary_embedding.phi3_long_rope_scaled_rope"
    )
    from types import SimpleNamespace

    dtype = torch.bfloat16
    original, extended = 4096, 16384
    short = [1.0 + i / 64 for i in range(48)]
    long = [1.0 + i / 4 for i in range(48)]
    max_model_len = extended if long_context else original
    config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_model_len))
    monkeypatch.setattr(phi3, "get_current_vllm_config", lambda: config)
    reference = phi3.Phi3LongRoPEScaledRotaryEmbedding(
        96, 96, extended, original, 10000.0, True, dtype, short, long
    ).to(run_device())
    chosen, mscale = (
        (long, reference.long_mscale) if long_context else (short, reference.short_mscale)
    )
    op, params = _op("LongRoPEFwdOp", dtype, rescale_factors=chosen, mscale=mscale)
    # With the long factors Phi-3 skips its short cache: the contract's row is Phi-3's row
    # less original_max_position_embeddings.
    first = 9000 if long_context else 2000
    positions, query, key = _inputs(params, 64, 4, 4, dtype, first=first)
    got_q, got_k = op(positions, query, key)
    want_q, want_k = reference(positions, query.clone(), key.clone())
    torch.testing.assert_close(got_q, want_q, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(got_k, want_k, atol=3e-2, rtol=2e-2)


# ---------------------------------------------------------------- caller-given cos and sin


_F32_TABLES = {"C": "float32", "Cs": "float32"}


def _dense(B, S, H, D, Rh, P=None, **row):
    return {"B": B, "S": S, "H": H, "D": D, "Rh": Rh, "P": P or S, **row}


def _packed(seq_lens, H, D, Rh, P, **row):
    some = row.pop("some", [])
    return {
        "Tt": sum(seq_lens),
        "seq_lens": seq_lens,
        "max_seqlen": max(seq_lens),
        "H": H,
        "D": D,
        "Rh": Rh,
        "P": P,
        "some": ["cu_seqlens", *some],
        **row,
    }


_COS_SIN_CASES = (
    # Qwen3.6 vision: a full 72-wide NeoX head, float32 tables.
    pytest.param(
        _dense(1, 37, 4, 72, 36), {"T": "bfloat16", **_F32_TABLES}, marks=_SMOKE, id="bf16"
    ),
    pytest.param(
        _dense(2, 19, 3, 128, 64, P=32),
        {"T": "float16", "C": "float16", "Cs": "float16"},
        marks=_SMOKE,
        id="fp16",
    ),
    pytest.param(
        _dense(2, 19, 3, 64, 32), {"T": "float32", **_F32_TABLES}, marks=_SMOKE, id="fp32"
    ),
    # Each table converts from its own dtype.
    pytest.param(
        _dense(1, 21, 2, 64, 32),
        {"T": "bfloat16", "C": "float16", "Cs": "float32"},
        marks=_FULL,
        id="mixed-tables",
    ),
    pytest.param(
        _dense(2, 17, 3, 128, 32, P=40, interleaved=True, seqlen_offsets=9),
        {"T": "bfloat16", **_F32_TABLES},
        marks=_FULL,
        id="interleaved-partial-offset",
    ),
    # Decode: one token per sequence, each at its own offset.
    pytest.param(
        _dense(6, 1, 4, 128, 64, P=64, some=["seqlen_offsets"]),
        {"T": "bfloat16", **_F32_TABLES, "O": "int32"},
        marks=_FULL,
        id="decode-offsets",
    ),
    # A token's 256 units fill two whole blocks: the grid holds exactly the units.
    pytest.param(
        _dense(3, 1, 32, 128, 64, P=16, some=["seqlen_offsets"]),
        {"T": "bfloat16", **_F32_TABLES, "O": "int64"},
        marks=_FULL,
        id="decode-whole-blocks",
    ),
    # An empty sequence among packed ones, each sequence at its own offset.
    pytest.param(
        _packed([5, 0, 9], 3, 64, 32, P=24, some=["seqlen_offsets"]),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16", "I": "int32", "O": "int64"},
        marks=_FULL,
        id="packed-offsets",
    ),
    # An odd head leaves no column offset on a vector boundary: scalar accesses.
    pytest.param(
        _dense(1, 9, 3, 65, 16), {"T": "float16", **_F32_TABLES}, marks=_FULL, id="odd-head"
    ),
    pytest.param(
        _dense(1, 9, 3, 65, 16, interleaved=True),
        {"T": "float16", **_F32_TABLES},
        marks=_FULL,
        id="odd-head-interleaved",
    ),
    pytest.param(
        _packed([3, 8], 2, 72, 36, P=16, seqlen_offsets=4, interleaved=True),
        {"T": "float16", **_F32_TABLES, "I": "int64"},
        marks=_FULL,
        id="packed-int-offset",
    ),
    # In place with unrotated columns: the head stride exceeds the rotated width.
    pytest.param(
        _dense(1, 37, 4, 136, 16, inplace=True),
        {"T": "bfloat16", **_F32_TABLES},
        marks=_FULL,
        id="inplace-unrotated-columns",
    ),
    # Calls whose work fills more than half the device's resident threads give each thread
    # several heads, an odd head count leaving the last thread of a token one.
    pytest.param(
        _dense(1, 4096, 5, 128, 32),
        {"T": "bfloat16", **_F32_TABLES},
        marks=_FULL,
        id="many-units-partial",
    ),
    # A dense call of full-width units past the resident threads gives each thread one head,
    # with strides known at compile time across two sequences; 4095 tokens of 33 heads of 4
    # units end each sequence's grid row inside a block.
    pytest.param(
        _dense(2, 4095, 33, 64, 32),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16"},
        marks=_FULL,
        id="many-units-one-head",
    ),
    # Dense tiles of 8 tokens x 2 heads of several head tiles with int32 offsets, the last tile
    # 1 token deep; a sequence of 5 tokens takes tiles of 4 tokens x 4 heads; tiles of 8 tokens
    # x 4 heads of two heads a thread in place, the last tile 7 positions past the sequence.
    pytest.param(
        _dense(1, 4097, 32, 128, 64),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16"},
        marks=_FULL,
        id="tiled",
    ),
    pytest.param(
        _dense(2, 5, 8, 128, 64),
        {"T": "bfloat16", **_F32_TABLES},
        marks=_FULL,
        id="tiled-short-sequences",
    ),
    pytest.param(
        _dense(1, 8193, 8, 36, 16, inplace=True),
        {"T": "bfloat16", **_F32_TABLES},
        marks=_FULL,
        id="tiled-two-heads-a-thread",
    ),
    # A warp searches its token's sequence together where its 32 units are one token's: 8 heads
    # of 8 units make 32 or 64 units a token. 40 sequences, some empty, take two levels of 32
    # probes, each at its own offset; 2729 tokens leave whole warps past the units in the last
    # block where a thread holds two heads.
    pytest.param(
        _packed(
            [0, 3, 180, 1, 0, 300, 97, 5, 96, 0] * 3 + [0, 3, 180, 1, 0, 300, 97, 5, 96, 1],
            8,
            128,
            64,
            P=512,
            some=["seqlen_offsets"],
        ),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16", "I": "int32", "O": "int32"},
        marks=_FULL,
        id="packed-warp-search",
    ),
    # 1100 sequences, some empty, take three levels of 32 probes; the last token is in the
    # last sequence.
    pytest.param(
        _packed([1, 0, 2, 1] * 275, 32, 128, 64, P=16, some=["seqlen_offsets"]),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16", "I": "int32", "O": "int32"},
        marks=_FULL,
        id="packed-warp-search-three-levels",
    ),
    # One sequence: the search's single level runs before an empty level loop.
    pytest.param(
        _packed([37], 32, 128, 64, P=64, some=["seqlen_offsets"]),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16", "I": "int32", "O": "int32"},
        marks=_FULL,
        id="packed-warp-search-one-sequence",
    ),
    # One level of probes, int64 starts and offsets, in place.
    pytest.param(
        _packed([5, 0, 9, 1], 32, 128, 64, P=24, inplace=True, some=["seqlen_offsets"]),
        {"T": "bfloat16", "C": "bfloat16", "Cs": "bfloat16", "I": "int64", "O": "int64"},
        marks=_FULL,
        id="packed-warp-search-one-level",
    ),
    # Regression: more dense sequences than CUDA's grid has rows, each at its own offset.
    pytest.param(
        _dense(65537, 1, 1, 2, 1, P=4, some=["seqlen_offsets"]),
        {"T": "bfloat16", **_F32_TABLES, "O": "int64"},
        marks=_FULL,
        id="more-sequences-than-grid-rows",
    ),
)


@pytest.mark.parametrize("row, dtype_case", _COS_SIN_CASES)
def test_rope_cos_sin_matches_the_reference(row, dtype_case) -> None:
    workload = RoPECosSinCall(manifest_call("RoPECosSinFwdOp", dtype_case, **row))
    check(workload, RoPECosSinFwdOp(**workload.arguments()), *workload.gen_inputs())


def _strided_view_call(interleaved, inplace, columns, width):
    """The op and its inputs on a column view of heads *width* columns wide."""
    row = _dense(1, 37, 4, len(range(width)[columns]), 16, interleaved=interleaved, inplace=inplace)
    call = manifest_call("RoPECosSinFwdOp", {"T": "bfloat16", **_F32_TABLES}, **row)
    workload = RoPECosSinViewCall(call, width, columns)
    return workload, RoPECosSinFwdOp(**workload.arguments()), workload.gen_inputs()


# The trailing columns of NeoX heads are the smoke case; the other pairing and a
# column stride other than 1 are full.
_VIEWS = pytest.mark.parametrize(
    "interleaved, columns",
    [
        pytest.param(False, slice(64, 136), marks=_SMOKE, id="neox-tail"),
        pytest.param(True, slice(64, 136), marks=_FULL, id="interleaved-tail"),
        pytest.param(False, slice(8, 136, 2), marks=_FULL, id="neox-every-2nd"),
        pytest.param(True, slice(8, 136, 2), marks=_FULL, id="interleaved-every-2nd"),
    ],
)


@_VIEWS
def test_rope_cos_sin_rotates_a_strided_view_in_place(interleaved, columns) -> None:
    """A column view of wider heads rotated in place, as DeepSeek-V4-Flash rotates the
    trailing columns of each head: x is returned, and only the view's columns change."""
    workload, op, inputs = _strided_view_call(interleaved, True, columns, 136)
    check(workload, op, *inputs)
    x, wide = inputs[0], inputs[0]._base
    before = wide.clone()
    assert op(*inputs) is x
    kept = torch.ones_like(wide, dtype=torch.bool)
    kept[..., columns] = False
    assert torch.equal(wide[kept], before[kept])


# NeoX only: the pairing on strided views is the in-place test's, and interleaved out of
# place is the interleaved-partial-offset case.
@pytest.mark.parametrize(
    "columns",
    [
        pytest.param(slice(64, 136), marks=_SMOKE, id="neox-tail"),
        pytest.param(slice(8, 136, 2), marks=_FULL, id="neox-every-2nd"),
    ],
)
def test_rope_cos_sin_rotates_a_strided_view_into_a_new_tensor(columns) -> None:
    """A column view of wider heads read out of place: the wider heads are left as they were."""
    workload, op, inputs = _strided_view_call(False, False, columns, 136)
    check(workload, op, *inputs)
    wide = inputs[0]._base
    before = wide.clone()
    op(*inputs)
    assert torch.equal(wide, before)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="RoPECosSinFwdOp")
@pytest.mark.parametrize(
    "heads, width, P",
    [
        pytest.param(64, 512, 4096, marks=_SMOKE, id="deepseek-v4-flash-query"),
        pytest.param(1, 512, 4128, marks=_FULL, id="deepseek-v4-flash-key-4128"),
    ],
)
def test_rope_cos_sin_graph_replay(heads, width, P) -> None:
    """DeepSeek-V4-Flash's decode rotation of the trailing columns of a token's query or key
    heads at an int32 device offset into the tables of
    max_seq_len 4096 or 4128. The replay rotates at the table's last position, which no draw
    of the offset reaches."""
    workload = RoPECosSinViewCall(
        manifest_call(
            "RoPECosSinFwdOp",
            {"T": "bfloat16", **_F32_TABLES, "O": "int32"},
            **_dense(
                1, 1, heads, 64, 32, P=P, interleaved=True, inplace=True, some=["seqlen_offsets"]
            ),
        ),
        width,
        slice(-64, None),
    )
    inputs = workload.gen_inputs()
    inputs[4].fill_(inputs[1].shape[0] - 1)
    check_replay(workload, RoPECosSinFwdOp(**workload.arguments()), inputs)


_OFFSETS = _dense(2, 19, 3, 128, 64, P=32, some=["seqlen_offsets"])


@pytest.mark.parametrize(
    "row, dtypes, offsets",
    [
        pytest.param(_OFFSETS, {"O": "int64"}, [20, -3], marks=_SMOKE, id="int64"),
        # An int32 offset at its extremes, widened before it is added to a position, reads
        # the nearest row.
        pytest.param(
            _OFFSETS,
            {"O": "int32"},
            [2**31 - 1, -(2**31)],
            marks=_SMOKE,
            id="int32-extremes",
        ),
        pytest.param(
            _packed([5, 0, 9], 3, 64, 32, P=24, some=["seqlen_offsets"]),
            {"I": "int32", "O": "int32"},
            [2**31 - 1, 0, -(2**31)],
            marks=_FULL,
            id="packed-int32-extremes",
        ),
        # A position plus an offset capped at the last of 2**31 - 1 rows passes 2**31.
        pytest.param(
            _dense(1, 4, 1, 8, 1, P=2**31 - 1, some=["seqlen_offsets"]),
            {"O": "int32", "C": "float16", "Cs": "float16"},
            [2**31 - 2],
            marks=_FULL,
            id="row-past-int32",
        ),
    ],
)
def test_rope_cos_sin_unchecked_row_outside_the_tables_reads_its_nearest_row(
    row, dtypes, offsets
) -> None:
    call = manifest_call("RoPECosSinFwdOp", {"T": "float16", **_F32_TABLES, **dtypes}, **row)
    workload = RoPECosSinCall(call)
    x, cos, sin, cu_seqlens, seqlen_offsets = workload.gen_inputs()
    seqlen_offsets.copy_(torch.tensor(offsets))
    check(
        workload, RoPECosSinFwdOp(**workload.arguments()), x, cos, sin, cu_seqlens, seqlen_offsets
    )


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_OFFSETS, marks=_SMOKE, id="one-head"),
        # Units past half the resident threads, copied columns among them: two heads a thread.
        pytest.param(
            _dense(2, 2048, 8, 128, 32, P=4096, some=["seqlen_offsets"]),
            marks=_FULL,
            id="two-heads",
        ),
    ],
)
def test_rope_cos_sin_int64_offset_at_its_maximum_reads_the_last_row(row) -> None:
    """Offset 2**63 - 1 plus a position past 0 would wrap below row 0 before its clamp. The op
    on the int64 extremes reads the rows the reference reads on P - 1 and -S, which reach the
    same rows without the wrapping sum the reference makes on the extremes."""
    call = manifest_call("RoPECosSinFwdOp", {"T": "float16", **_F32_TABLES, "O": "int64"}, **row)
    workload = RoPECosSinCall(call)
    x, cos, sin, cu_seqlens, _ = workload.gen_inputs()
    op = RoPECosSinFwdOp(**workload.arguments())
    extreme = torch.tensor([2**63 - 1, -(2**63)], device=x.device)
    nearest = torch.tensor([cos.shape[0] - 1, -x.shape[1]], device=x.device)

    def on_extremes(x, cos, sin, cu_seqlens=None, seqlen_offsets=0):
        return op(x, cos, sin, cu_seqlens, extreme)

    check(workload, op, x, cos, sin, cu_seqlens, nearest, runs=on_extremes)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "extreme",
    [
        pytest.param(2**63 - 1, marks=_SMOKE, id="max"),
        pytest.param(-(2**63), marks=_FULL, id="min"),
        # P - S + 1: the last token alone reads past the tables, so its row P is clamped to P - 1.
        pytest.param(1, marks=_FULL, id="one-past"),
    ],
)
def test_rope_cos_sin_kernel_int_offset_at_its_extremes_reads_the_end_rows(extreme) -> None:
    """The op takes an int offset in [0, P - S]; the kernel clamps the row of any other to the
    nearest table row, and an int64 extreme reaches those rows without a wrapping sum."""
    row = _dense(1, 37, 4, 72, 36)
    call = manifest_call("RoPECosSinFwdOp", {"T": "float16", **_F32_TABLES}, **row)
    workload = RoPECosSinCall(call)
    x, cos, sin, cu_seqlens, seqlen_offsets = workload.gen_inputs()
    op = RoPECosSinFwdOp(**workload.arguments())
    op(x, cos, sin, cu_seqlens, seqlen_offsets)
    (kernel,) = op.iter_kernels()
    inputs = (x, cos, sin, cu_seqlens, extreme)
    got = kernel.forward(*inputs)
    result = compare_outputs(got, workload.ref_program(*inputs), workload.verification(*inputs))
    assert result.checked_outputs


@pytest.mark.parametrize(
    "S, H, D, Rh",
    [
        # Token order: the 1332 units of 37 tokens fill 52 threads of the last block.
        pytest.param(37, 4, 72, 36, marks=_SMOKE, id="token-order"),
        # Tiles of 8 tokens x 4 heads of two heads a thread: the last tile holds 7 positions
        # past the sequence.
        pytest.param(8193, 8, 36, 16, marks=_FULL, id="tiled-two-heads-a-thread"),
    ],
)
def test_rope_cos_sin_in_place_leaves_the_memory_past_x_untouched(S, H, D, Rh) -> None:
    """The threads of the last block past x's tokens touch nothing, here the part of the
    buffer past x."""
    row = _dense(1, S, H, D, Rh, inplace=True)
    call = manifest_call("RoPECosSinFwdOp", {"T": "bfloat16", **_F32_TABLES}, **row)
    workload = RoPECosSinCall(call)
    x, cos, sin, cu_seqlens, seqlen_offsets = workload.gen_inputs()
    op = RoPECosSinFwdOp(**workload.arguments())
    buffer = torch.randn(x.numel() + 128 * 4 * D, dtype=x.dtype, device=x.device)
    head = buffer[: x.numel()].view(x.shape)
    rest = buffer[x.numel() :].clone()
    assert op(head, cos, sin, cu_seqlens, seqlen_offsets) is head
    assert torch.equal(buffer[x.numel() :], rest)


@pytest.mark.parametrize(
    "apart",
    [
        pytest.param(19 * 3 * 256, marks=_SMOKE, id="adjacent"),
        # Element offsets past int32: the program takes 64-bit indexes.
        pytest.param(2**31, marks=_FULL, id="past-int32"),
    ],
)
def test_rope_cos_sin_rotates_sequences_far_apart(apart) -> None:
    """Two sequences *apart* elements apart, every second column of 256-column heads:
    one-column accesses."""
    row = _dense(2, 19, 3, 128, 64, P=32)
    call = manifest_call(
        "RoPECosSinFwdOp", {"T": "float16", "C": "float16", "Cs": "float16"}, **row
    )
    workload = RoPECosSinCall(call)
    x, cos, sin, cu_seqlens, seqlen_offsets = workload.gen_inputs()
    storage = torch.zeros(apart + 19 * 3 * 256, dtype=x.dtype, device=x.device)
    view = storage.as_strided(x.shape, (apart, 3 * 256, 256, 2))
    view.copy_(x)
    check(workload, RoPECosSinFwdOp(), view, cos, sin, cu_seqlens, seqlen_offsets)
