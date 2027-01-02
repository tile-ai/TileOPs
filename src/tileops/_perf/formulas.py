"""Roofline cost-model functions for Tier 2 ops (attention, conv, MoE, etc.).

Each function returns a ``(flops, bytes)`` tuple of ints, the shape of
``Op.eval_roofline(self) -> tuple[int, int]``. A manifest ``roofline.func`` takes the checked
call (``docs/design/roofline.md`` § Formula Modes).

These are referenced from ``src/tileops/manifest/`` via the ``roofline.func``
field.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

from tileops.manifest._dtype_rules import FLOAT8_DTYPES
from tileops.manifest.primitives import flat

if TYPE_CHECKING:
    from tileops.manifest._workload import CallView

__all__ = [
    "adaptive_pool2d_roofline",
    "block_index_prepare_roofline",
    "block_index_prepare_writes",
    "causal_conv1d_roofline",
    "causal_conv1d_update_roofline",
    "causal_conv1d_update_writes",
    "causal_conv1d_writes",
    "conv_roofline",
    "delta_rule_writes",
    "dsa_decode_roofline",
    "dsa_distinct_kv_rows",
    "dsa_paged_fwd_roofline",
    "dsa_selected_keys",
    "embedding_roofline",
    "embedding_writes",
    "fft_c2c_roofline",
    "fp8_lightning_index_query_roofline",
    "fp8_lightning_indexer_roofline",
    "fused_moe_active_experts",
    "fused_moe_fwd_roofline",
    "fused_moe_shared_expert_fwd_roofline",
    "fused_qk_norm_rope_roofline",
    "fused_qk_norm_rope_writes",
    "fused_rms_norm_rope_roofline",
    "gated_pool_compress_roofline",
    "gated_pool_compress_writes",
    "gdn_fwd_roofline",
    "gqa_dense_fwd_roofline",
    "gqa_paged_fwd_roofline",
    "gqa_paged_read_terms",
    "gqa_varlen_fwd_roofline",
    "gqa_visible_kv_rows",
    "grouped_gemm_active_groups",
    "grouped_gemm_roofline",
    "hadamard_roofline",
    "indexed_attention_decode_roofline",
    "indexed_expert_down_fp8_roofline",
    "indexed_expert_gate_up_fp8_roofline",
    "kda_fwd_roofline",
    "lightning_indexer_read_keys",
    "lightning_indexer_scored_keys",
    "mla_dense_bwd_roofline",
    "mla_kv_cache_write_roofline",
    "mla_kv_cache_write_writes",
    "mla_paged_fwd_roofline",
    "mla_varlen_bwd_roofline",
    "mla_varlen_fwd_roofline",
    "moe_grouped_gate_up_fp8_roofline",
    "moe_grouped_gemm_block_scaled_roofline",
    "moe_grouped_gemm_roofline",
    "moe_layout_rows",
    "moe_post_permute_roofline",
    "moe_slab_bytes",
    "ngram_hash_roofline",
    "ngram_hash_writes",
    "nsa_closed_chunk_pairs",
    "nsa_compressed_fwd_varlen_roofline",
    "nsa_fwd_varlen_roofline",
    "nsa_selected_rows",
    "nsa_topk_scored_pairs",
    "nsa_topk_varlen_roofline",
    "paged_decode_cache_rows",
    "paged_decode_roofline",
    "paged_kv_cache_gather_roofline",
    "paged_kv_cache_write_roofline",
    "paged_kv_cache_write_writes",
    "pool_roofline",
    "relu_index_scores_roofline",
    "rope_cos_sin_roofline",
    "rope_cos_sin_writes",
    "rope_positions_roofline",
    "rope_positions_writes",
    "routed_active_experts",
    "routed_expert_mlp_roofline",
    "top_k_top_p_mask_roofline",
    "topk_select_roofline",
    "topk_select_window_scores",
    "visible_scores",
]


# Flops per gated element, read by every roofline that prices a gated activation. silu_and_mul
# and gelu_and_mul: the activation (5) and the multiply by up. swigluoai: two clamps, the
# multiply by alpha, the sigmoid (4), the multiply by the gate, the add of 1 and the multiply.
_GATED_ACTIVATION = {"silu_and_mul": 6, "gelu_and_mul": 6, "swigluoai": 10}


def _call_bytes(call: CallView) -> int:
    """Each tensor the call binds moved once; a derived input moves nothing."""
    return sum(call.bytes(t) for t in call.tensors if not call.derived(t))


def _elem_bytes(call: CallView, name: str) -> int:
    """Bytes of one element of tensor *name*."""
    return call.bytes(name) // max(1, prod(call.tensors[name][0]))


def moe_post_permute_roofline(call) -> tuple[int, int]:
    """One multiply-add per route and hidden element, a scale per output element when the
    routing epilogue carries a factor other than one, and an add per output element with a
    residual; each tensor moves once."""
    t, k, h = call.indices["T"], call.indices["K"], call.indices["H"]
    epilogue = call.indices["epilogue"]
    scaled = epilogue is not None and epilogue.routed_scaling_factor != 1.0
    flops = 2 * t * k * h + (t * h if scaled else 0) + (t * h if call.present("residual") else 0)
    return flops, _call_bytes(call)


def routed_active_experts(call) -> int:
    """The distinct experts a routed-experts call's ``topk_ids`` selects."""
    return len({e for row in call.metadata_values("topk_ids") for e in row})


def _expert_weight_bytes(call) -> int:
    """One expert's gate/up and down weights, and the biases the call passes."""
    biases = tuple(b for b in ("b_gate_up", "b_down") if call.present(b))
    return sum(call.bytes(name) for name in ("w_gate_up", "w_down", *biases)) // call.indices["E"]


def _expert_mlp_flops(call, ffn: int, hidden: int) -> int:
    """One route through an expert MLP: the gate/up and down GEMMs, the gated activation and
    the bias adds the call passes."""
    activation = call.indices.get("activation", "silu_and_mul")
    flops = 6 * ffn * hidden + _GATED_ACTIVATION[activation] * ffn
    flops += 2 * ffn if call.present("b_gate_up") else 0
    return flops + (hidden if call.present("b_down") else 0)


def _routing_flops(call) -> int:
    """Routing as FusedTopKFwdOp prices it, per token: scoring (sigmoid 4 per logit; softmax 3,
    plus the row sum and a divide per kept weight unless renormalizing), top_k
    compare-and-selects per logit, the bias add, and 2 * top_k to renormalize. Grouping adds
    the group scores (2 compare-and-selects per logit and an add per group with a bias, a max
    per logit without), topk_group compare-and-selects per group and a select per logit.

    The routing a composite runs keeps a scaling factor of one: the experts' epilogue applies
    the factor, and :func:`_routed_flops` prices it there."""
    indices = call.indices
    experts, top_k, renormalize = indices["E"], indices["top_k"], indices["renormalize"]
    biased = call.present("correction_bias")
    if indices["scoring_func"] == "sigmoid":
        scoring = 4 * experts
    else:
        scoring = 3 * experts + (0 if renormalize else experts + top_k)
    per_token = scoring + top_k * experts + (2 * top_k if renormalize else 0)
    per_token += experts if biased else 0
    groups = indices["num_expert_group"]
    if groups > 1:
        group_scores = 2 * experts + groups if biased else experts
        per_token += group_scores + indices["topk_group"] * groups + experts
    return indices["T"] * per_token


def _routed_flops(call, tokens: int, routes: int, ffn: int, hidden: int, scaled: bool) -> int:
    """The routed experts over ``routes`` (token, expert) pairs: the expert MLP of each route
    (:func:`_expert_mlp_flops`), the weighted combine into each token (a multiply and an add
    per route and hidden element, as MoEPostPermuteFwdOp prices it) and the scale per output
    element when the scaling factor is not one."""
    flops = routes * (_expert_mlp_flops(call, ffn, hidden) + 2 * hidden)
    return flops + (tokens * hidden if scaled else 0)


def routed_expert_mlp_roofline(call) -> tuple[int, int]:
    """The expert MLP of a call handed its routing: the experts ``topk_ids`` selects are read.

    FLOPs are :func:`_routed_flops` over every route, independent of which experts the
    routes land on.
    """
    t, k, f, h = call.indices["T"], call.indices["K"], call.indices["F"], call.indices["H"]
    flops = _routed_flops(call, t, t * k, f, h, call.indices["routed_scaling_factor"] != 1.0)
    nbytes = routed_active_experts(call) * _expert_weight_bytes(call)
    nbytes += 2 * call.bytes("hidden_states")  # the tokens read, the output written
    nbytes += call.bytes("topk_ids") + call.bytes("topk_weights")
    return flops, nbytes


def _indexed_expert_bytes(call, *weights: str) -> int:
    """Each tensor moved once, of *weights* only the experts ``topk_ids`` selects."""
    stored = sum(call.bytes(name) for name in weights)
    return _call_bytes(call) - stored + stored // call.indices["E"] * routed_active_experts(call)


def _swiglu_fp8_quant_flops(width: int, swiglu_limit: float) -> int:
    """A row's SiLUAndMulFwdOp gated activation (two clamps more under a limit) and
    FP8QuantPerTokenGroupFwdOp's 4 per element and 2 per 128-column group, over ``width``
    output columns."""
    per_element = _GATED_ACTIVATION["silu_and_mul"] + (2 if swiglu_limit > 0 else 0)
    return (per_element + 4) * width + 2 * (width // 128)


def indexed_expert_gate_up_fp8_roofline(call) -> tuple[int, int]:
    """Per route: the gate/up GEMM, then ``_swiglu_fp8_quant_flops`` over its F columns."""
    f, h = call.indices["F"], call.indices["H"]
    flops = 4 * f * h + _swiglu_fp8_quant_flops(f, call.indices["swiglu_limit"])
    routes = call.indices["T"] * call.indices["K"]
    return routes * flops, _indexed_expert_bytes(call, "w_gate_up", "w_gate_up_scale")


def indexed_expert_down_fp8_roofline(call) -> tuple[int, int]:
    """Per route the down GEMM and a multiply-add per hidden element; per output element an add
    with a residual."""
    t, k, f, h = (call.indices[name] for name in "TKFH")
    flops = t * k * (2 * f * h + 2 * h) + (t * h if call.present("residual") else 0)
    return flops, _indexed_expert_bytes(call, "w_down", "w_down_scale")


def fused_moe_active_experts(call) -> int:
    """The experts a router's call reads: those its routed-experts stage was handed, from that
    stage's checked call, or the data-independent lower bound ``top_k`` where none exists."""
    stage_calls = (call.stages or {}).get("routed_experts") or ()
    if not stage_calls:
        return call.indices["top_k"]
    return len({e for c in stage_calls for row in c.metadata_values("topk_ids") for e in row})


def fused_moe_fwd_roofline(call) -> tuple[int, int]:
    """A router with its experts: routing and the routed experts (:func:`_routed_flops`); the
    experts the routed-experts stage was handed are read.

    The routing is that stage's metadata input, read from its checked call in ``stages``
    (docs/design/roofline.md §4.7). Where no such call exists, the price takes the
    data-independent lower bound: each token selects ``top_k`` distinct experts.
    """
    indices = call.indices
    t, f, h, top_k = indices["T"], indices["F"], indices["H"], indices["top_k"]
    flops = _routing_flops(call)
    flops += _routed_flops(call, t, t * top_k, f, h, indices["routed_scaling_factor"] != 1.0)
    nbytes = fused_moe_active_experts(call) * _expert_weight_bytes(call)
    nbytes += 2 * call.bytes("hidden_states")
    nbytes += call.bytes("gating_output")
    if call.present("correction_bias"):
        nbytes += call.bytes("correction_bias")
    return flops, nbytes


def fused_moe_shared_expert_fwd_roofline(call) -> tuple[int, int]:
    """The routed cost of :func:`fused_moe_fwd_roofline`, plus the shared expert's two GEMMs and
    gated activation on this rank's shard, its weights and its write of ``shared_output``; the
    hidden states the routed path reads are the same storage."""
    flops, nbytes = fused_moe_fwd_roofline(call)
    if not call.present("shared_w_gate_up"):
        return flops, nbytes
    t, h = call.indices["T"], call.indices["H"]
    shard = call.indices["S"] // call.indices["tp_size"]
    elem = _elem_bytes(call, "hidden_states")
    weights = 3 * shard * h
    flops += 2 * t * weights + _GATED_ACTIVATION["silu_and_mul"] * t * shard
    nbytes += (weights + t * h) * elem  # the shard's weights and shared_output
    return flops, nbytes


def moe_layout_rows(call: CallView) -> int:
    """Expert rows a grouped layout's ``layout_metadata`` marks valid; padding rows are none.

    Masked metadata counts each expert's rows; tight contiguous rows are all valid; aligned
    physical-psum metadata ends each expert's run, which starts at the previous end rounded
    up to the alignment; aligned per-row metadata marks a padding row with ``E``.
    """
    layout, meta, experts = (
        call.indices["layout"],
        call.metadata_values("layout_metadata"),
        call.indices["E"],
    )
    if layout.kind == "masked":
        return sum(meta)
    if layout.packing.value == "tight":
        return call.indices["R"]
    if layout.metadata_kind.value == "per_row":
        return sum(1 for e in meta if e < experts)
    a, ends = layout.alignment, [0, *meta]
    return sum(end - -(-start // a) * a for start, end in zip(ends, ends[1:], strict=False))


def moe_layout_active_experts(call: CallView) -> int:
    """Experts a grouped layout's ``layout_metadata`` gives at least one valid row, by the
    rules of :func:`moe_layout_rows`."""
    layout, meta, experts = (
        call.indices["layout"],
        call.metadata_values("layout_metadata"),
        call.indices["E"],
    )
    if layout.kind == "masked":
        return sum(1 for n in meta if n > 0)
    if layout.metadata_kind.value == "per_row":
        return len({e for e in meta if e < experts})
    a, ends = layout.alignment, [0, *meta]
    return sum(1 for start, end in zip(ends, ends[1:], strict=False) if end > -(-start // a) * a)


def moe_slab_bytes(call: CallView, name: str) -> int:
    """Bytes the call moves of *name*, a tensor with one row per layout row.

    A masked layout's ``[E, max_m, ...]`` slab moves only the rows ``layout_metadata`` marks
    valid; a contiguous layout materializes every row, so the whole tensor moves. A slab with
    no rows (``max_m = 0``) moves nothing.
    """
    layout = call.indices["layout"]
    if layout.kind != "masked":
        return call.bytes(name)
    slab_rows = call.indices["E"] * layout.max_m
    if slab_rows == 0:
        return 0
    return call.bytes(name) // slab_rows * moe_layout_rows(call)


def _moe_layout_bytes(call: CallView, rows: tuple[str, ...], weights: tuple[str, ...]) -> int:
    """Each tensor moved once, the row-shaped *rows* by :func:`moe_slab_bytes`, and the
    per-expert *weights* only for the experts with a valid row."""
    active, experts = moe_layout_active_experts(call), call.indices["E"]
    moved = _call_bytes(call)
    for name in rows:
        moved += moe_slab_bytes(call, name) - call.bytes(name)
    for name in weights:
        moved += call.bytes(name) * active // experts - call.bytes(name)
    return moved


def grouped_gemm_active_groups(call: CallView) -> int:
    """Groups ``batch_sizes`` gives a row."""
    return sum(1 for n in call.metadata_values("batch_sizes") if n > 0)


def grouped_gemm_roofline(call: CallView) -> tuple[int, int]:
    """Grouped GEMM: one multiply-add per row, output column and contraction element; when
    the groups split the rows, an empty group reads none of ``b``."""
    indices = call.indices
    flops = 2 * indices["M"] * indices["N"] * indices["K"]
    moved = _call_bytes(call)
    if not indices["trans_a"]:
        moved += _rows_read(call, ("b",), grouped_gemm_active_groups(call), indices["G"])
    return flops, moved


def moe_grouped_gemm_roofline(call: CallView) -> tuple[int, int]:
    """Grouped expert GEMM over the valid rows, the bias add when a bias is passed, and the
    gated activation when fused; a masked slab moves only its valid rows of ``a`` and
    ``output``, an expert with no valid row reads no weight or bias, and every other tensor
    moves once."""
    indices = call.indices
    activation = indices["activation"]
    rows = moe_layout_rows(call)
    width = indices["N"] if activation is None else 2 * indices["N"]
    biased = call.present("bias")
    flops = 2 * rows * width * indices["K"] + (rows * width if biased else 0)
    flops += 0 if activation is None else _GATED_ACTIVATION[activation] * rows * indices["N"]
    weights = ("b", *(("bias",) if biased else ()))
    return flops, _moe_layout_bytes(call, rows=("a", "output"), weights=weights)


def moe_grouped_gemm_block_scaled_roofline(call: CallView) -> tuple[int, int]:
    """Grouped expert GEMM over the valid rows, with no fused activation; a masked slab moves
    only its valid rows of ``a``, ``a_scale`` and ``output``, and an expert with no valid row
    reads neither its weight nor that weight's scale."""
    indices = call.indices
    flops = 2 * moe_layout_rows(call) * indices["N"] * indices["K"]
    return flops, _moe_layout_bytes(call, rows=("a", "a_scale", "output"), weights=("b", "b_scale"))


def moe_grouped_gate_up_fp8_roofline(call: CallView) -> tuple[int, int]:
    """Grouped expert gate/up GEMM over the valid rows, then ``_swiglu_fp8_quant_flops`` over
    each row's N / 2 output columns; an expert with no valid row reads neither its weight nor
    that weight's scale."""
    indices = call.indices
    rows, n = moe_layout_rows(call), indices["N"]
    epilogue = _swiglu_fp8_quant_flops(n // 2, indices["swiglu_limit"])
    flops = rows * (2 * n * indices["K"] + epilogue)
    return flops, _moe_layout_bytes(call, rows=(), weights=("b", "b_scale"))


def hadamard_roofline(call: CallView) -> tuple[int, int]:
    """Fast Walsh-Hadamard transform along the last axis.

    The radix-2 stages are one add or subtract per element each, and there are
    ``log2(n // base_order)`` of them. A ``base_order`` above 1 ends with one dense
    ``base_order x base_order`` Hadamard product per group, two FLOPs per element-column.
    The ``1 / sqrt(n)`` scaling is one multiply per element. Each tensor moves once.
    """
    indices = call.indices
    n, order = indices["n"], indices["base_order"]
    radix2 = (n // order).bit_length() - 1
    flops = prod(indices["B"]) * n * (radix2 + 1 + (2 * order if order > 1 else 0))
    return flops, _call_bytes(call)


def fft_c2c_roofline(call: CallView) -> tuple[int, int]:
    """1D complex FFT: ``5 * n * log2(n)`` FLOPs per transform, each tensor moved once."""
    n = call.indices["n"]
    flops = prod(call.indices["B"]) * 5 * n * (n.bit_length() - 1)
    return flops, _call_bytes(call)


def _adaptive_scan(extent: int, out: int) -> int:
    """Rows an adaptive pool reads along one axis of *extent* pooled to *out* bins.

    Bin ``o`` covers ``[floor(o * extent / out), ceil((o + 1) * extent / out))``, so two
    adjacent bins share one row unless ``out`` divides ``j * extent``.
    """
    return extent + sum(1 for j in range(1, out) if (j * extent) % out)


def _window_taps(
    extent: int, out: int, kernel: int, stride: int, padding: int, dilation: int
) -> int:
    """Taps inside the input, summed over the windows of one pooled axis; padded taps are none."""
    return sum(
        1
        for o in range(out)
        for j in range(kernel)
        if 0 <= o * stride - padding + j * dilation < extent
    )


def _window_reads(
    extent: int, out: int, kernel: int, stride: int, padding: int, dilation: int
) -> int:
    """Distinct input positions the windows of one pooled axis read."""
    return len(
        {
            p
            for o in range(out)
            for j in range(kernel)
            if 0 <= (p := o * stride - padding + j * dilation) < extent
        }
    )


def _windowed_bytes(call: CallView, axes: list[tuple]) -> int:
    """Each tensor moved once, ``input`` at the positions some window reads.

    *axes* holds ``(extent, out, kernel, stride, padding, dilation)`` per windowed axis, the
    trailing axes of ``input``.
    """
    whole = prod(axis[0] for axis in axes)
    read = prod(_window_reads(*axis) for axis in axes)
    return _call_bytes(call) - call.bytes("input") + call.bytes("input") * read // whole


def pool_roofline(call: CallView) -> tuple[int, int]:
    """Fixed-window pooling: one add or comparison per input tap a window covers, and an
    average's division per output; ``input`` is read where some window reads it."""
    indices = call.indices
    if "L_in" in indices:
        axes = (("L", "W"),)
    elif "D_in" in indices:
        axes = (("D", "D"), ("H", "H"), ("W", "W"))
    else:
        axes = (("H", "H"), ("W", "W"))
    geometry = [
        (
            indices[f"{axis}_in"],
            indices[f"{axis}_out"],
            indices[f"k{k}"],
            indices[f"s{k}"],
            indices[f"p{k}"],
            indices.get(f"d{k}", 1),
        )
        for axis, k in axes
    ]
    taps = prod(_window_taps(*g) for g in geometry)
    flops = indices["N"] * indices["C"] * taps
    if "count_include_pad" in indices:  # an average divides each window's sum once
        flops += indices["N"] * indices["C"] * prod(indices[f"{axis}_out"] for axis, _ in axes)
    return flops, _windowed_bytes(call, geometry)


def conv_roofline(call: CallView) -> tuple[int, int]:
    """Direct convolution: a multiply-add per input channel of the group and in-range tap of
    each output element, padded taps being none, and the bias add when present; ``input`` is
    read where some window reads it, every other tensor moves once."""
    indices = call.indices
    if "L_in" in indices:
        axes = (("L_in", "L_out", "W"),)
    elif "kD" in indices:
        axes = (("D", "out_D", "D"), ("H", "out_H", "H"), ("W", "out_W", "W"))
    else:
        axes = (("H", "out_H", "H"), ("W", "out_W", "W"))
    same = indices["padding"] == "same"
    geometry = []
    for extent, out, k in axes:
        kernel, dilation = indices[f"k{k}"], indices[f"d{k}"]
        # "same" pads the left side by half the dilated kernel span, rounded down.
        pad = dilation * (kernel - 1) // 2 if same else indices[f"p{k}"]
        geometry.append((indices[extent], indices[out], kernel, indices[f"s{k}"], pad, dilation))
    taps = prod(_window_taps(*g) for g in geometry)
    outputs = prod(g[1] for g in geometry)
    flops = 2 * indices["N"] * indices["C_out"] * indices["C_in_g"] * taps
    if call.present("bias"):
        flops += indices["N"] * indices["C_out"] * outputs
    return flops, _windowed_bytes(call, geometry)


def adaptive_pool2d_roofline(call: CallView) -> tuple[int, int]:
    """Adaptive 2D pooling: one add or comparison per element each bin reads."""
    indices = call.indices
    scan = _adaptive_scan(indices["H_in"], indices["H_out"]) * _adaptive_scan(
        indices["W_in"], indices["W_out"]
    )
    return prod(indices["B"]) * indices["C"] * scan, _call_bytes(call)


# ---------------------------------------------------------------- attention


def _segments(call: CallView, name: str) -> list[int]:
    """Per-request lengths of the packed batch whose bounds are metadata tensor *name*."""
    bounds = call.metadata_values(name)
    return [end - start for start, end in zip(bounds, bounds[1:], strict=False)]


def visible_score_rows(
    q_len: int, kv_len: int, is_causal: bool, left: int, right: int
) -> tuple[int, int]:
    """``(scores, rows)`` of one request under bottom-right alignment: the keys its queries see,
    summed, and the queries that see at least one.

    Query ``i`` sits at key position ``i + kv_len - q_len``; ``left`` and ``right`` bound the
    window around it, ``-1`` meaning unlimited.
    """
    if left < 0 and right < 0:
        if kv_len <= 0:
            return 0, 0
        if not is_causal:
            return q_len * kv_len, q_len
        rows = min(q_len, kv_len)
        return rows * kv_len - rows * (rows - 1) // 2, rows
    total = rows = 0
    for lo, hi in _query_windows(q_len, kv_len, is_causal, left, right):
        total += hi - lo + 1
        rows += 1
    return total, rows


def _query_windows(q_len: int, kv_len: int, is_causal: bool, left: int, right: int):
    """The key range ``[lo, hi]`` of each query that sees a key, in query order."""
    offset = kv_len - q_len
    for i in range(q_len):
        position = i + offset
        if is_causal:
            hi = min(position, kv_len - 1)
        else:
            hi = min(position + right, kv_len - 1) if right >= 0 else kv_len - 1
        lo = max(0, position - left) if left >= 0 else 0
        if hi >= lo:
            yield lo, hi


def _visible_key_span(
    q_len: int, kv_len: int, is_causal: bool, left: int, right: int
) -> tuple[int, int] | None:
    """The first and last key some query of one request sees, or ``None``.

    Consecutive queries' key ranges overlap or touch, so they form one span; it also holds
    every visible query's RoPE position, which the kernels clamp to ``0``.
    """
    if left < 0 and right < 0:
        visible = visible_score_rows(q_len, kv_len, is_causal, left, right)[1]
        return (0, kv_len - 1) if visible else None
    lo = hi = None
    for window in _query_windows(q_len, kv_len, is_causal, left, right):
        if lo is None:
            lo = window[0]
        hi = window[1]
    return None if lo is None else (lo, hi)


def _span_rows(span: tuple[int, int] | None) -> int:
    return 0 if span is None else span[1] - span[0] + 1


def _visible_totals(pairs) -> tuple[int, int]:
    """``(scores, rows)`` summed over the requests' :func:`visible_score_rows`."""
    scores = rows = 0
    for s, r in pairs:
        scores += s
        rows += r
    return scores, rows


def _covered_positions(spans: list) -> int:
    """Distinct positions the inclusive ranges in *spans* cover."""
    covered, reach = 0, -1
    for lo, hi in sorted(s for s in spans if s is not None):
        if hi > reach:
            covered += hi - max(lo, reach + 1) + 1
            reach = hi
    return covered


def _rope_positions(call: CallView, spans: list) -> int:
    """Distinct RoPE table rows a GQA call reads: the positions its requests' key *spans*
    cover, clamped to the last row."""
    table = call.tensors["rope_cos"][0][0]
    return _covered_positions(
        [
            None if span is None else (min(span[0], table - 1), min(span[1], table - 1))
            for span in spans
        ]
    )


def _request_table_reads(call: CallView, spans: list) -> int:
    """Bytes a GQA call reads of its RoPE tables and FP8 scales, less the whole of them.

    The tables are read at the positions each request's key *spans* cover, clamped to the
    last row; a per-request scale for the requests that see a key.
    """
    moved = 0
    if call.present("rope_cos"):
        table = call.tensors["rope_cos"][0][0]
        moved += _rows_read(call, ("rope_cos", "rope_sin"), _rope_positions(call, spans), table)
    active = sum(span is not None for span in spans)
    for name in ("q_scale", "k_scale", "v_scale"):
        if not call.present(name):
            continue
        shape = call.tensors[name][0]
        if len(shape) == 2 and shape[0] == len(spans):
            moved += _rows_read(call, (name,), active, len(spans))
        else:
            moved += _rows_read(call, (name,), min(active, 1), 1)
    return moved


def _rows_read(call: CallView, names: tuple[str, ...], rows: int, stored: int | None = None) -> int:
    """Bytes of *rows* of the *stored* rows of each tensor in *names*, less the whole tensors.
    *stored* defaults to the leading axes of ``[.., heads, D]``."""
    if stored is None:
        stored = prod(call.tensors[names[0]][0][:-2])
    whole = sum(call.bytes(name) for name in names)
    return (rows * whole // stored if stored else 0) - whole


def _q_groups_read(call: CallView, groups: int) -> int:
    """:func:`_rows_read` of ``q`` in units of one token's query heads sharing a KV head."""
    stored = prod(call.tensors["q"][0][:-2]) * call.indices["H_kv"]
    return _rows_read(call, ("q",), groups, stored)


def _attention_bytes(call: CallView, q_rows: int, kv_rows: int) -> int:
    """``bytes`` with ``q`` at *q_rows* rows, ``k`` and ``v`` at *kv_rows* rows."""
    moved = _call_bytes(call) + _rows_read(call, ("q",), q_rows)
    return moved + _rows_read(call, ("k", "v"), kv_rows)


def visible_scores(q_len: int, kv_len: int, is_causal: bool, left: int, right: int) -> int:
    """Keys each query of one request sees under bottom-right alignment, summed over its queries."""
    return visible_score_rows(q_len, kv_len, is_causal, left, right)[0]


def attention_flops(
    heads: int, scores: int, rows: int, qk_dim: int, v_dim: int, softcap: bool = False
) -> int:
    """Attention arithmetic of ``heads`` query heads over ``scores`` scores and ``rows`` query rows.

    Per score, a QK contraction over ``qk_dim`` and a PV contraction over ``v_dim`` (2 per
    multiply-add), the softmax and, when present, the softcap; per output element, the
    softmax's normalizing divide.
    """
    # Per score: the scale, the running max, the subtraction, the exp and the sum of a softmax.
    softmax = 5
    # Per score: the divide, tanh and multiply of a logit softcap.
    cap = 3 if softcap else 0
    per_score = 2 * qk_dim + 2 * v_dim + softmax + cap
    return heads * (scores * per_score + rows * v_dim)


def attention_bwd_flops(heads: int, scores: int, rows: int, qk_dim: int, v_dim: int) -> int:
    """Attention backward from the saved log-sum-exp, of ``heads`` query heads over ``scores``
    scores and ``rows`` query rows.

    Per score, five contractions (2 per multiply-add): the scores again, ``dQ`` and ``dK`` over
    ``qk_dim``, ``dP`` and ``dV`` over ``v_dim``; then the probability and ``P * (dP - delta)``.
    Per query row, ``delta = rowsum(o * do)`` over ``v_dim``.
    """
    # Per score: the scale, the subtraction and the exp of P; the subtraction and multiply of dS.
    elementwise = 5
    per_score = 2 * (3 * qk_dim + 2 * v_dim) + elementwise
    return heads * (scores * per_score + rows * 2 * v_dim)


def _softcap(call: CallView) -> bool:
    """Whether the call caps its logits; an op may bind the absent cap as ``0.0``."""
    return bool(call.indices.get("softcap"))


def _sink_flops(heads: int, rows: int) -> int:
    """The attention sinks' part of the softmax over *rows* query rows that see some key: each
    subtracts the maximum, exponentiates and adds to the denominator. A row that sees none is
    zero and needs no normalization."""
    return 3 * heads * rows


def gqa_dense_fwd_roofline(call: CallView) -> tuple[int, int]:
    """Dense GQA forward: the attention arithmetic of the visible scores; each tensor moves
    the part some visible score needs."""
    indices = call.indices
    scores, rows = visible_score_rows(
        indices["S_q"],
        indices["S_kv"],
        indices["is_causal"],
        indices["window_size_left"],
        indices["window_size_right"],
    )
    flops = indices["B"] * attention_flops(
        indices["H"], scores, rows, indices["D"], indices["D"], _softcap(call)
    )
    if call.present("sinks"):
        flops += indices["B"] * _sink_flops(indices["H"], rows)
    span = _visible_key_span(
        indices["S_q"],
        indices["S_kv"],
        indices["is_causal"],
        indices["window_size_left"],
        indices["window_size_right"],
    )
    moved = _attention_bytes(call, indices["B"] * rows, indices["B"] * _span_rows(span))
    return flops, moved + _request_table_reads(call, [span] * indices["B"])


def _gqa_spans(call: CallView, kv_lens: list) -> list:
    """The key span some query of each packed GQA request sees, or ``None``."""
    indices = call.indices
    return [
        _visible_key_span(
            q, kv, indices["is_causal"], indices["window_size_left"], indices["window_size_right"]
        )
        for q, kv in zip(_segments(call, "cu_seqlens_q"), kv_lens, strict=True)
    ]


def _gqa_fwd_flops(call: CallView, kv_lens: list) -> tuple[int, int]:
    """The forward attention arithmetic of a packed GQA call and its visible query rows."""
    indices = call.indices
    scores, rows = _visible_totals(
        visible_score_rows(
            q, kv, indices["is_causal"], indices["window_size_left"], indices["window_size_right"]
        )
        for q, kv in zip(_segments(call, "cu_seqlens_q"), kv_lens, strict=True)
    )
    flops = attention_flops(indices["H"], scores, rows, indices["D"], indices["D"], _softcap(call))
    if call.present("sinks"):
        flops += _sink_flops(indices["H"], rows)
    return flops, rows


def gqa_visible_kv_rows(call: CallView) -> int:
    """Packed key rows some query of their own request sees, summed over the requests."""
    return sum(_span_rows(s) for s in _gqa_spans(call, _segments(call, "cu_seqlens_kv")))


def gqa_varlen_fwd_roofline(call: CallView) -> tuple[int, int]:
    """Packed GQA forward: the attention arithmetic of the scores each request sees under its
    mask and window, summed over the requests the offsets carry; each tensor moves the part
    some visible score needs."""
    kv_lens = _segments(call, "cu_seqlens_kv")
    flops, rows = _gqa_fwd_flops(call, kv_lens)
    moved = _attention_bytes(call, rows, gqa_visible_kv_rows(call))
    return flops, moved + _request_table_reads(call, _gqa_spans(call, kv_lens))


def paged_rows(table: list, lengths: list, page_size: int, starts: list | None = None):
    """Distinct pool rows a paged read covers, and the block-table entries it consults.

    Request ``b`` reads its rows ``[starts[b], lengths[b])``; row ``r`` lives at offset
    ``r % page_size`` of page ``table[b][r // page_size]``. Two requests naming one page
    read its shared rows once.
    """
    rows: dict = {}
    consulted = 0
    for b, end in enumerate(lengths):
        start = starts[b] if starts else 0
        if end <= start:
            continue
        first, last = start // page_size, (end - 1) // page_size
        consulted += last - first + 1
        for p in range(first, last + 1):
            lo = max(start - p * page_size, 0)
            hi = min(end - p * page_size, page_size)
            rows.setdefault(table[b][p], set()).update(range(lo, hi))
    return sum(len(r) for r in rows.values()), consulted


def _paged_kv_bytes(call: CallView, k: str, v: str, table: str, lengths, page_size, starts=None):
    """``bytes`` with the key and value pools and the block table priced at what the call reads."""
    rows, consulted = paged_rows(call.metadata_values(table), lengths, page_size, starts)
    moved = _call_bytes(call) - call.bytes(table) + _rows_read(call, (k, v), rows)
    return moved + consulted * _elem_bytes(call, table)


def _gqa_paged_read_starts(call: CallView) -> list:
    """The first cache row each paged GQA request reads.

    The earliest query sits at key ``c - q``; a left window cuts the rows before it, and a
    request with no query reads none.
    """
    left = call.indices["window_size_left"]
    return [
        c if q == 0 else max(0, c - q - left) if left >= 0 else 0
        for q, c in zip(
            _segments(call, "cu_seqlens_q"), call.metadata_values("cache_seqlens"), strict=True
        )
    ]


def gqa_paged_read_terms(call: CallView) -> dict[str, int]:
    """The counts that decide a paged GQA call's bytes: the distinct pool rows and the
    block-table entries its reads reach, the requests that see a key, and, with RoPE, the
    table rows their key spans cover."""
    page_size = call.tensors["k_cache"][0][1]
    lengths = call.metadata_values("cache_seqlens")
    rows, entries = paged_rows(
        call.metadata_values("block_table"), lengths, page_size, _gqa_paged_read_starts(call)
    )
    spans = _gqa_spans(call, lengths)
    terms = {
        "cache_rows": rows,
        "table_entries": entries,
        "active_requests": sum(span is not None for span in spans),
    }
    if call.present("rope_cos"):
        terms["rope_positions"] = _rope_positions(call, spans)
    return terms


def gqa_paged_fwd_roofline(call: CallView) -> tuple[int, int]:
    """Read-only paged GQA: two contractions per visible score.

    The cache is read as far as some query of each request sees, from the pages its block
    table names; the RoPE tables and FP8 scales move the part some visible score needs, every
    other tensor once. ``q_len <= cache_seqlens`` makes every query see a key.
    """
    cache_lens = call.metadata_values("cache_seqlens")
    flops = _gqa_fwd_flops(call, cache_lens)[0]
    page_size = call.tensors["k_cache"][0][1]
    moved = _paged_kv_bytes(
        call,
        "k_cache",
        "v_cache",
        "block_table",
        cache_lens,
        page_size,
        _gqa_paged_read_starts(call),
    )
    moved += _request_table_reads(call, _gqa_spans(call, cache_lens))
    return flops, moved


def _paged_decode_read_lengths(call: CallView) -> list:
    """Each request's cached length, or ``0`` where no query row sees a key."""
    s_q, causal = call.indices.get("S_q", 1), call.indices.get("is_causal", False)
    return [
        n if visible_score_rows(s_q, n, causal, -1, -1)[1] else 0
        for n in call.metadata_values("cache_seqlens")
    ]


def paged_decode_cache_rows(call: CallView) -> int:
    """Distinct pool rows a paged decode call reads through its block table."""
    lengths = _paged_decode_read_lengths(call)
    return paged_rows(call.metadata_values("block_table"), lengths, call.indices["page_size"])[0]


def paged_decode_roofline(call: CallView) -> tuple[int, int]:
    """Paged decode against the cached lengths the call carries.

    Each query row sees its request's ``cache_seqlens`` keys, causally aligned to the end
    when it carries several; the pool is read as far as those lengths reach through the
    block table, and only requests and query rows that see a key are read.
    """
    indices = call.indices
    lengths = call.metadata_values("cache_seqlens")
    s_q = indices.get("S_q", 1)
    causal = indices.get("is_causal", False)
    scores, rows = _visible_totals(visible_score_rows(s_q, n, causal, -1, -1) for n in lengths)
    moved = _paged_kv_bytes(
        call,
        "k_cache",
        "v_cache",
        "block_table",
        _paged_decode_read_lengths(call),
        indices["page_size"],
    )
    moved += _rows_read(call, ("q",), rows)
    return attention_flops(
        indices["H"], scores, rows, indices["D"], indices["D"], _softcap(call)
    ), moved


def _closed_chunks(length: int, block_size: int) -> int:
    """``sum(t // block_size for t in range(length))``, in closed form."""
    full, rest = divmod(length, block_size)
    return block_size * full * (full - 1) // 2 + rest * full


def nsa_closed_chunk_pairs(call: CallView) -> int:
    """(token, chunk) pairs the NSA compression scores: ``(t + 1) // bs`` chunks at position ``t``."""
    return sum(
        _closed_chunks(n + 1, call.indices["block_size"]) for n in _segments(call, "cu_seqlens")
    )


def nsa_compressed_fwd_varlen_roofline(call: CallView) -> tuple[int, int]:
    """NSA compression forward: the attention arithmetic of each scored (token, chunk) pair,
    over the tokens that close at least one chunk; ``q`` moves those tokens' rows,
    ``k_cmp`` and ``v_cmp`` the closed chunks, every other tensor once."""
    indices = call.indices
    bs = indices["block_size"]
    lengths = _segments(call, "cu_seqlens")
    rows = sum(max(0, n - bs + 1) for n in lengths)
    flops = attention_flops(
        indices["H"], nsa_closed_chunk_pairs(call), rows, indices["DK"], indices["DV"]
    )
    moved = _call_bytes(call) + _rows_read(call, ("q",), rows)
    return flops, moved + _rows_read(call, ("k_cmp", "v_cmp"), sum(n // bs for n in lengths))


def nsa_topk_scored_pairs(call: CallView) -> int:
    """(token, chunk) pairs the NSA selection scores over its two QK passes.

    The lse pass scores ``(t + 1) // bs`` chunks at position ``t``, the selection pass
    ``t // bs + 1``.
    """
    bs = call.indices["block_size"]
    return sum(
        _closed_chunks(n + 1, bs) + _closed_chunks(n, bs) + n for n in _segments(call, "cu_seqlens")
    )


def nsa_topk_varlen_roofline(call: CallView) -> tuple[int, int]:
    """NSA block selection: one QK contraction per scored pair, no PV."""
    indices = call.indices
    flops = 2 * nsa_topk_scored_pairs(call) * indices["H"] * indices["D"]
    return flops, _call_bytes(call)


def nsa_selected_rows(call: CallView) -> tuple[int, int, int]:
    """``(scored, distinct, rows)`` key rows of the NSA sparse forward, over tokens and KV heads.

    Token ``t`` scores the first ``block_counts`` blocks of its selection, each clipped at ``t``
    when causal and at the sequence end otherwise; a block starting past that bound scores nothing.
    With ``cu_seqlens_k`` a request's tokens are the last of its keys. ``scored`` counts a row once
    per token that scores it, ``distinct`` once per KV head, which is what is read; ``rows`` counts
    the (token, KV head) pairs that score at least one key.
    """
    counts, picks = call.metadata_values("block_counts"), call.metadata_values("block_indices")
    tokens, offsets = call.metadata_values("token_indices"), call.metadata_values("cu_seqlens")
    keys = call.metadata_values("cu_seqlens_k") if call.present("cu_seqlens_k") else offsets
    block_size, is_causal = call.indices["block_size"], call.indices["is_causal"]
    scored = rows = 0
    distinct: set = set()
    for (request, position), row_counts, row_picks in zip(tokens, counts, picks, strict=True):
        bos, length = keys[request], keys[request + 1] - keys[request]
        queries = offsets[request + 1] - offsets[request]
        end = length - queries + position + 1 if is_causal else length
        for head, (n, blocks) in enumerate(zip(row_counts, row_picks, strict=True)):
            before = scored
            for start in blocks[:n]:
                lo = start * block_size
                if 0 <= lo < end:
                    hi = min(lo + block_size, end)
                    scored += hi - lo
                    distinct.update((head, bos + r) for r in range(lo, hi))
            rows += scored > before
    return scored, len(distinct), rows


def indexed_attention_decode_roofline(call: CallView) -> tuple[int, int]:
    """Count repeated scores, distinct past cache rows and one KV update per request."""
    dims = call.indices
    scored = past = rows = 0
    for ids, pos in zip(
        call.metadata_values("blocks"), call.metadata_values("position"), strict=True
    ):
        lengths = [min(4, pos + 1 - 4 * idx) for idx in ids if 0 <= idx <= pos // 4]
        scored += sum(lengths)
        rows += bool(lengths)
        past += sum(min(4, pos - 4 * idx) for idx in set(ids) if 0 <= idx <= pos // 4)
    flops = attention_flops(dims["H"], scored, rows, dims["D"], dims["D"])
    flops += 5 * dims["B"] * dims["H"] * dims["D"]
    # The new row comes from k and v, so only earlier rows require cache reads.
    moved = sum(call.bytes(t) for t in ("blocks", "position", "gate", "output"))
    moved += call.bytes("q") * rows // dims["B"]
    moved += (call.bytes("k") + call.bytes("v")) * (2 * dims["B"] + past) // dims["B"]
    return flops, moved


def nsa_fwd_varlen_roofline(call: CallView) -> tuple[int, int]:
    """NSA sparse forward over the key rows the selection keeps.

    The attention arithmetic of each scored (token, key) pair per query head. In: the q heads
    that score some key, the distinct k/v rows the selection reaches, the slots
    ``block_counts`` names and the selection metadata. Out: the output.
    """
    indices = call.indices
    scored, distinct, rows = nsa_selected_rows(call)
    elem = _elem_bytes(call, "q")
    flops = attention_flops(
        indices["H"] // indices["H_kv"], scored, rows, indices["D"], indices["D"]
    )
    moved = call.bytes("q") + _q_groups_read(call, rows)
    moved += call.bytes("o") + 2 * distinct * indices["D"] * elem
    consulted = sum(sum(row) for row in call.metadata_values("block_counts"))
    moved += consulted * _elem_bytes(call, "block_indices") + call.bytes("block_counts")
    metadata = ("cu_seqlens", "token_indices", "cu_seqlens_k")
    moved += sum(call.bytes(t) for t in metadata if call.present(t) and not call.derived(t))
    return flops, moved


def _dsa_selections(call: CallView) -> list[tuple[int, int, set]]:
    """``(batch, kv head, selected keys)`` of every query row the DeepSeek sparse decode scores.

    A top-k slot selects key ``j`` when ``0 <= j < S_kv`` and, when causal, the key's last
    compressed position ``(j + 1) * stride_kv - 1`` is at or before the query's
    ``q_start_index_s + s``; padded and repeated slots select nothing more.
    """
    indices = call.indices
    stride, first, extent = indices["stride_kv"], indices["q_start_index_s"], indices["S_kv"]
    causal = indices["is_causal"]

    def selects(j: int, s: int) -> bool:
        return 0 <= j < extent and (not causal or (j + 1) * stride - 1 <= first + s)

    return [
        (b, g, {j for j in slots if selects(j, s)})
        for b, batch in enumerate(call.metadata_values("indices"))
        for s, heads in enumerate(batch)
        for g, slots in enumerate(heads)
    ]


def dsa_selected_keys(call: CallView) -> int:
    """(query, key) pairs the DeepSeek sparse decode scores, over batch, tokens and KV heads."""
    return sum(len(keys) for _b, _g, keys in _dsa_selections(call))


def dsa_distinct_kv_rows(call: CallView) -> int:
    """The ``kv`` rows some query of the DeepSeek sparse decode selects, per batch and KV head."""
    return len({(b, g, j) for b, g, keys in _dsa_selections(call) for j in keys})


def dsa_decode_roofline(call: CallView) -> tuple[int, int]:
    """DeepSeek sparse decode: the attention arithmetic of each selected key per query head, QK
    over ``D + dim_tail`` and PV over ``D``, and with ``attn_sink`` its denominator term per
    head of a row that selects a key. ``kv`` and ``q`` are read where some key is selected;
    every other tensor moves once."""
    indices = call.indices
    selections = _dsa_selections(call)
    scores = sum(len(keys) for _b, _g, keys in selections)
    rows = sum(1 for _b, _g, keys in selections if keys)
    group = indices["H"] // indices["H_kv"]
    flops = attention_flops(group, scores, rows, indices["D"] + indices["dim_tail"], indices["D"])
    if call.present("attn_sink"):
        # Subtract the max, exponentiate and add to the denominator.
        flops += 3 * group * rows
    kv_row = call.bytes("kv") // max(1, prod(call.tensors["kv"][0][:-1]))
    distinct = len({(b, g, j) for b, g, keys in selections for j in keys})
    moved = _call_bytes(call) - call.bytes("kv") + distinct * kv_row
    return flops, moved + _q_groups_read(call, rows)


def _window_scores(starts: list, ends: list) -> int:
    """Keys the windows ``[starts[s], ends[s])`` cover, summed over the windows."""
    return sum(max(0, e - s) for s, e in zip(starts, ends, strict=True))


def relu_index_scores_roofline(call: CallView) -> tuple[int, int]:
    """Windowed dot products, ReLU, head weights and head sum; distinct operands and all
    output slots."""
    c = call.indices
    pairs, queries, keys = 0, 0, 0
    for starts, ends in zip(
        call.metadata_values("starts"), call.metadata_values("ends"), strict=True
    ):
        windows = [(s, e - 1) for s, e in zip(starts, ends, strict=True) if e > s]
        pairs += sum(e - s + 1 for s, e in windows)
        queries += len(windows)
        keys += _covered_positions(windows)
    weighted = int(call.present("head_weights"))
    flops = pairs * (2 * c["D"] * c["H"] + (2 + weighted) * c["H"] - 1)
    moved = call.bytes("starts") + call.bytes("ends") + call.bytes("scores")
    moved += c["D"] * (queries * c["H"] * _elem_bytes(call, "q") + keys * _elem_bytes(call, "k"))
    if weighted:
        moved += queries * c["H"] * _elem_bytes(call, "head_weights")
    return flops, moved


def lightning_indexer_scored_keys(call: CallView) -> int:
    """Keys the lightning indexer scores per batch row: query ``s`` scores its window
    ``[starts[s], ends[s])``."""
    return _window_scores(call.metadata_values("starts"), call.metadata_values("ends"))


def lightning_indexer_read_keys(call: CallView) -> int:
    """Distinct keys some query's window ``[starts[s], ends[s])`` covers, per batch row."""
    windows = zip(call.metadata_values("starts"), call.metadata_values("ends"), strict=True)
    return _covered_positions([(s, e - 1) for s, e in windows if e > s])


def fp8_lightning_indexer_roofline(call: CallView) -> tuple[int, int]:
    """Lightning indexer: per query head and windowed key, a D-long contraction and the relu,
    weight and head-sum epilogue. Keys and queries move where some window covers them;
    ``logits`` is written whole."""
    indices = call.indices
    # Per head score: the relu, the weight multiply and the add into the sum over heads.
    epilogue = 3
    per_score = 2 * indices["D"] + epilogue
    flops = indices["B"] * indices["H"] * per_score * lightning_indexer_scored_keys(call)
    windows = zip(call.metadata_values("starts"), call.metadata_values("ends"), strict=True)
    queries = sum(e > s for s, e in windows)
    keys = indices["B"] * lightning_indexer_read_keys(call)
    scale = ("index_k_scale",) if call.present("index_k_scale") else ()
    moved = _call_bytes(call) + _rows_read(call, ("index_k", *scale), keys)
    moved += _rows_read(call, ("index_q",), indices["B"] * queries)
    return flops, moved + _rows_read(call, ("weights",), queries, indices["S"])


def fp8_lightning_index_query_roofline(call: CallView) -> tuple[int, int]:
    """Per head row: 3 per rotated value; the Hadamard transform's ``log2(D)`` adds or
    subtracts and one scale per value; the FP4 fake quantization's 5 per value and 5 per
    32-column block; the e4m3 quantization's 4 per value and 2 a row; and the weight's
    multiply. cos and sin are read on the rows the tokens reach; every other tensor moves
    once."""
    indices = call.indices
    d, rh = indices["D"], indices["Rh"]
    rows = indices["S"] * indices["H"]
    reached = indices["S"] if rows else 0
    per_row = 6 * rh + d * d.bit_length() + 5 * d + 5 * (d // 32) + 4 * d + 3
    unread = (indices["P"] - reached) * rh * (_elem_bytes(call, "cos") + _elem_bytes(call, "sin"))
    return rows * per_row, _call_bytes(call) - unread


def _pool_windows(call: CallView) -> list[tuple[int, int, list[int]]]:
    """``(start, tokens, closing positions)`` of each request of a gated pooling call."""
    ratio, bounds = call.indices["ratio"], call.metadata_values("cu_seqlens")
    out = []
    for a, e, first in zip(bounds[:-1], bounds[1:], call.metadata_values("start_pos"), strict=True):
        closing = [p for p in range(first, first + e - a) if (p + 1) % ratio == 0]
        out.append((first, e - a, closing))
    return out


def gated_pool_compress_roofline(call: CallView) -> tuple[int, int]:
    """Gated pooling: per token and channel the ``ape`` add; per closing window and output
    channel, over each slot it pools, the max, subtract, exponential, sum, the divide that
    normalizes its weight (rounded before the product), multiply and add. With ``overlap`` a
    window after the first pools twice ``ratio`` slots.

    ``kv`` and ``score`` are read whole and ``ape`` at the slots the tokens take. The state is
    read at the earlier positions the windows pool, ``D`` channels per role a position plays
    (the previous window's first half, the current window's last half), and written at the
    tokens among each request's last ``C * ratio`` positions. ``entries`` is written at the
    closing tokens and ``valid`` whole.
    """
    indices = call.indices
    ratio, d, overlap = indices["ratio"], indices["D"], indices["overlap"]
    c = 2 if overlap else 1
    windows = _pool_windows(call)
    slots = sum(
        ratio * (2 if overlap and p >= ratio else 1) for _f, _n, closing in windows for p in closing
    )
    tokens = sum(n for _f, n, _c in windows)
    flops = tokens * c * d + 7 * d * slots
    state_reads = 0
    for first, _n, closing in windows:
        roles = set()
        for p in closing:
            roles.update((q, 1) for q in range(p - ratio + 1, p + 1) if q < first)
            if overlap:
                roles.update((q, 0) for q in range(p - 2 * ratio + 1, p - ratio + 1))
        state_reads += sum(1 for q, _role in roles if 0 <= q < first)
    ape_rows = {(f + j) % ratio for f, n, _c in windows for j in range(min(n, ratio))}
    written = gated_pool_compress_writes(call)
    moved = _call_bytes(call) - sum(call.bytes(t) for t in written)
    moved += _rows_read(call, ("ape",), len(ape_rows), ratio)
    moved += 2 * state_reads * d * _elem_bytes(call, "kv_state") + sum(written.values())
    return flops, moved


def gated_pool_compress_writes(call: CallView) -> dict[str, int]:
    """The rows of each state the tokens among a request's last ``C * ratio`` positions
    take, and the ``entries`` rows of the closing tokens."""
    indices = call.indices
    ratio, d = indices["ratio"], indices["D"]
    c = 2 if indices["overlap"] else 1
    windows = _pool_windows(call)
    rows = sum(min(n, c * ratio) for _f, n, _c in windows)
    emitted = sum(len(closing) for _f, _n, closing in windows)
    state = rows * c * d * _elem_bytes(call, "kv_state")
    return {
        "kv_state": state,
        "score_state": state,
        "entries": emitted * d * _elem_bytes(call, "entries"),
    }


def topk_select_window_scores(call: CallView) -> int:
    """Scores in the windows ``[starts, ends)`` of every row ``(b, s)``, per group."""
    return sum(
        _window_scores(srow, erow)
        for srow, erow in zip(
            call.metadata_values("starts"), call.metadata_values("ends"), strict=True
        )
    )


def topk_select_roofline(call: CallView) -> tuple[int, int]:
    """Top-k selection: one comparison per score in a row's window, per group; only those
    scores are read."""
    indices = call.indices
    widths = topk_select_window_scores(call)
    shape = call.tensors["logits"][0]
    read = widths * indices["G"] * call.bytes("logits") // max(1, prod(shape))
    return indices["G"] * widths, _call_bytes(call) - call.bytes("logits") + read


# ---------------------------------------------------------------- paged caches and MLA


def _paged_cache_read_bytes(
    call: CallView, cache: str, table: str, ends: list, starts: list | None = None
) -> int:
    """Bytes of the distinct rows of the paged *cache* ``[NP, PS, ...]`` that the requests'
    ranges ``[starts[b], ends[b])`` reach through *table*, plus the table entries consulted."""
    shape = call.tensors[cache][0]
    rows, consulted = paged_rows(call.metadata_values(table), ends, shape[1], starts)
    row_bytes = call.bytes(cache) // max(1, shape[0] * shape[1])
    return rows * row_bytes + consulted * _elem_bytes(call, table)


def mla_paged_fwd_roofline(call: CallView) -> tuple[int, int]:
    """Paged MLA decode: QK over the whole latent row, PV over its first ``kv_lora_rank``
    columns, for the scores each query row sees in its request's cache.

    An FP8 cache's per-tensor scale folds into the score scale and, once per query row and
    head, into the softmax denominator. The cache is read at the rows the block table reaches;
    every other tensor moves once.
    """
    indices = call.indices
    lengths = call.metadata_values("cache_seqlens")
    scores, rows = _visible_totals(
        visible_score_rows(indices["S_q"], c, indices["is_causal"], -1, -1) for c in lengths
    )
    flops = attention_flops(indices["H"], scores, rows, indices["DK"], indices["kv_lora_rank"])
    if call.tensors["kv_cache"][1] in FLOAT8_DTYPES:
        flops += indices["H"] * rows
    moved = _call_bytes(call) - call.bytes("kv_cache") - call.bytes("block_table")
    moved += _paged_cache_read_bytes(call, "kv_cache", "block_table", lengths)
    return flops, moved


def mla_varlen_fwd_roofline(call: CallView) -> tuple[int, int]:
    """Packed MLA prefill: QK over ``DN + PE``, PV over ``DV``, for the scores each request
    sees under its mask; every tensor moves once."""
    indices = call.indices
    scores, rows = _visible_totals(
        visible_score_rows(n, n, indices["is_causal"], -1, -1)
        for n in _segments(call, "cu_seqlens")
    )
    flops = attention_flops(
        indices["H"], scores, rows, indices["DN"] + indices["PE"], indices["DV"]
    )
    return flops, _call_bytes(call)


def mla_dense_bwd_roofline(call: CallView) -> tuple[int, int]:
    """Fixed-length MLA backward: the backward arithmetic of the scores each query row sees
    under bottom-right alignment and the causal mask; every tensor moves once."""
    indices = call.indices
    scores, rows = visible_score_rows(indices["S_q"], indices["S_kv"], indices["is_causal"], -1, -1)
    flops = indices["B"] * attention_bwd_flops(
        indices["H"], scores, rows, indices["D_qk"], indices["D_v"]
    )
    return flops, _call_bytes(call)


def mla_varlen_bwd_roofline(call: CallView) -> tuple[int, int]:
    """Packed MLA backward: the backward arithmetic of the scores each request sees under its
    mask, summed over the requests the offsets carry; every tensor moves once."""
    indices = call.indices
    scores, rows = _visible_totals(
        visible_score_rows(q, kv, indices["is_causal"], -1, -1)
        for q, kv in zip(
            _segments(call, "cu_seqlens_q"), _segments(call, "cu_seqlens_kv"), strict=True
        )
    )
    flops = attention_bwd_flops(indices["H"], scores, rows, indices["D_qk"], indices["D_v"])
    return flops, _call_bytes(call)


def dsa_paged_fwd_roofline(call: CallView) -> tuple[int, int]:
    """Paged DeepSeek Sparse Attention (DSA) over a latent cache.

    Every index slot ``0 <= j < cache_seqlens[b]`` is a score, a repeated slot once per
    occurrence, and with ``attn_sink`` each head of a query row with a score adds its
    denominator term. Each distinct cache row is read once, and an FP8 row's latent is
    dequantized once (a multiply per value); the block table is read at the pages the slots
    resolve to; ``q`` is read at the query rows with a score; every other tensor moves once.
    """
    indices = call.indices
    lengths, table = call.metadata_values("cache_seqlens"), call.metadata_values("block_table")
    page_size = call.tensors["kv_cache"][0][1]
    # QK runs over the whole latent row of q, PV over the value width o carries.
    qk_dim, v_dim = call.tensors["q"][0][-1], call.tensors["o"][0][-1]
    scores = rows = 0
    distinct: set = set()
    pages: set = set()
    for b, per_query in enumerate(call.metadata_values("indices")):
        for slots in per_query:
            valid = [j for j in slots if 0 <= j < lengths[b]]
            scores += len(valid)
            rows += bool(valid)
            for j in valid:
                pages.add((b, j // page_size))
                distinct.add((table[b][j // page_size], j % page_size))
    flops = attention_flops(indices["H"], scores, rows, qk_dim, v_dim)
    shape, cache_dtype = call.tensors["kv_cache"]
    if cache_dtype == "uint8":
        flops += v_dim * len(distinct)
    if call.present("attn_sink"):
        # Subtract the max, exponentiate and add to the denominator.
        flops += 3 * indices["H"] * rows
    moved = _call_bytes(call) - call.bytes("q") - call.bytes("kv_cache")
    moved -= call.bytes("block_table")
    moved += rows * indices["H"] * qk_dim * _elem_bytes(call, "q")
    moved += len(distinct) * shape[2] * _elem_bytes(call, "kv_cache")
    return flops, moved + len(pages) * _elem_bytes(call, "block_table")


def _written_slots(call: CallView) -> int:
    """Tokens a cache write stores: the ``slot_mapping`` entries other than -1."""
    return sum(1 for s in call.metadata_values("slot_mapping") if s >= 0)


def paged_kv_cache_write_roofline(call: CallView) -> tuple[int, int]:
    """Paged K/V cache write: each token with a slot reads its k and v rows and writes them
    into both caches; an FP8 cache scales and saturates each value (2 per value)."""
    shape = call.tensors["k"][0]
    tokens, row = _written_slots(call), prod(shape[1:])
    flops = 4 * tokens * row if call.tensors["k_cache"][1] in FLOAT8_DTYPES else 0
    moved = 2 * tokens * row * _elem_bytes(call, "k")
    moved += sum(paged_kv_cache_write_writes(call).values()) + call.bytes("slot_mapping")
    if tokens * row:
        moved += sum(call.bytes(s) for s in ("k_scale", "v_scale") if call.present(s))
    return flops, moved


def paged_kv_cache_write_writes(call: CallView) -> dict[str, int]:
    """The rows the tokens with a slot store in each cache."""
    stored = _written_slots(call) * prod(call.tensors["k"][0][1:])
    return dict.fromkeys(("k_cache", "v_cache"), stored * _elem_bytes(call, "k_cache"))


def mla_kv_cache_write_writes(call: CallView) -> dict[str, int]:
    """The rows the tokens with a slot store in the cache."""
    width = call.indices["DC"] + call.indices["PE"]
    return {"kv_cache": _written_slots(call) * width * _elem_bytes(call, "kv_cache")}


def mla_kv_cache_write_roofline(call: CallView) -> tuple[int, int]:
    """MLA latent-cache write: each token with a slot reads kv_c and k_pe and writes the
    concatenated row; an FP8 cache scales and saturates each value (2 per value), and a fused
    RoPE rotates k_pe (3 per value) from the cos/sin rows the tokens' positions name."""
    indices = call.indices
    width, pe = indices["DC"] + indices["PE"], indices["PE"]
    slots = call.metadata_values("slot_mapping")
    tokens = _written_slots(call)
    flops = 2 * tokens * width if call.tensors["kv_cache"][1] in FLOAT8_DTYPES else 0
    moved = tokens * width * _elem_bytes(call, "kv_c") + mla_kv_cache_write_writes(call)["kv_cache"]
    moved += call.bytes("slot_mapping")
    moved += call.bytes("kv_scale") if tokens * width and call.present("kv_scale") else 0
    if indices["fuse_rope"]:
        flops += 3 * tokens * pe
        positions = [
            p for p, s in zip(call.metadata_values("positions"), slots, strict=True) if s >= 0
        ]
        moved += len(positions) * _elem_bytes(call, "positions")
        moved += len(set(positions)) * pe * _elem_bytes(call, "cos_sin_cache")
    return flops, moved


def paged_kv_cache_gather_roofline(call: CallView) -> tuple[int, int]:
    """Paged cache gather: the cache rows each request's range reaches are read once and
    written to ``out``; an FP8 cache is dequantized with a multiply per value."""
    lengths = _segments(call, "cu_seqlens")
    starts = (
        call.metadata_values("seq_starts") if call.present("seq_starts") else [0] * len(lengths)
    )
    ends = [s + n for s, n in zip(starts, lengths, strict=True)]
    fp8 = call.tensors["kv_cache"][1] in FLOAT8_DTYPES
    flops = prod(call.tensors["out"][0]) if fp8 else 0
    # `output` is the `out` buffer, counted once through `out`.
    moved = _call_bytes(call) - call.bytes("output")
    moved -= call.bytes("kv_cache") + call.bytes("block_table")
    moved += _paged_cache_read_bytes(call, "kv_cache", "block_table", ends, starts)
    if call.present("kv_scale") and not prod(call.tensors["out"][0]):
        moved -= call.bytes("kv_scale")  # nothing is dequantized
    return flops, moved


def fused_qk_norm_rope_writes(call: CallView) -> dict[str, int]:
    """The q and k columns of ``qkv``."""
    indices = call.indices
    values = indices["N"] * (indices["num_heads"] + indices["num_kv_heads"]) * indices["D"]
    return {"qkv": values * _elem_bytes(call, "qkv")}


def fused_qk_norm_rope_roofline(call: CallView) -> tuple[int, int]:
    """Q/K RMSNorm and RoPE in place: per q and k value, RMSNorm with its weight (4), and 3
    per rotated value; once per weight value, the 1 + weight of a zero-centered weight. The
    q and k columns are read and written, the v columns untouched, and the cos/sin rows the
    positions name read once. With MRoPE sections, each of the temporal, height and width
    positions names rows of which only its section's cos and sin columns are read."""
    indices = call.indices
    heads = indices["num_heads"] + indices["num_kv_heads"]
    flops = indices["N"] * heads * (4 * indices["D"] + 3 * indices["R"])
    if indices["zero_centered"]:
        flops += 2 * indices["D"]
    moved = 2 * fused_qk_norm_rope_writes(call)["qkv"]
    moved += sum(call.bytes(t) for t in ("q_weight", "k_weight", "positions"))
    positions = call.metadata_values("positions")
    sections = indices["mrope_section"]
    if sections is None:
        columns = len(set(positions)) * indices["R"]
    else:
        widths = _mrope_widths(sections, indices["R"] // 2, indices["mrope_interleaved"])
        columns = sum(len(set(p)) * 2 * w for p, w in zip(positions, widths, strict=True))
    moved += columns * _elem_bytes(call, "cos_sin_cache")
    return flops, moved


def _mrope_widths(sections: list, half: int, interleaved: bool) -> tuple[int, int, int]:
    """The rotary frequencies the temporal, height and width positions each take: consecutive
    sections, or interleaved, frequency ``i < half`` going to height where ``i % 3 == 1`` and
    ``i < 3 * sections[1]``, to width where ``i % 3 == 2`` and ``i < 3 * sections[2]``, and
    to temporal otherwise."""
    if not interleaved:
        return tuple(sections)
    height = len(range(1, min(half, 3 * sections[1]), 3))
    width = len(range(2, min(half, 3 * sections[2]), 3))
    return half - height - width, height, width


# ---------------------------------------------------------------- indexing and rope


def embedding_writes(call: CallView) -> dict[str, int]:
    """Nothing of ``weight``: ``max_norm`` is priced where no row is written back."""
    return {"weight": 0}


def embedding_roofline(call: CallView) -> tuple[int, int]:
    """Row lookup: the indices, each distinct row they name once, and the output. With
    ``max_norm``, the ``norm_type`` norm of each distinct row and a compare, priced at the
    cheaper outcome where no row exceeds it and none is written back: per value 2 (abs or
    square, accumulate), 3 for a general p (abs, power, accumulate); a root per row except
    for p = 1 and p = inf."""
    d, p = call.indices["D"], call.indices["norm_type"]
    rows = len(set(flat(call.metadata_values("input"))))
    flops = 0
    if call.indices["max_norm"] is not None:
        per_value = 2 if p in (1.0, 2.0, float("inf")) else 3
        per_row = 1 + (0 if p in (1.0, float("inf")) else 1)
        flops = rows * (per_value * d + per_row)
    moved = call.bytes("input") + rows * d * _elem_bytes(call, "weight") + call.bytes("output")
    return flops, moved


def rope_positions_roofline(call: CallView) -> tuple[int, int]:
    """3 per rotated value of query and key. Both are read and written whole, in place only
    their rotary columns; positions (and offsets) are read, and the cache rows they name read
    once, cos and sin in the query's dtype."""
    indices = call.indices
    index = call.metadata_values("positions")
    if call.present("offsets"):
        offsets = call.metadata_values("offsets")
        index = [p + o for p, o in zip(index, offsets, strict=True)]
    flat_index = flat(index)
    rows, tokens = set(flat_index), len(flat_index)
    rotated, moved = 0, 0
    written = rope_positions_writes(call)
    for name in ("query", "key"):
        if call.present(name):
            heads = prod(call.tensors[name][0]) // max(tokens * indices["head_size"], 1)
            rotated += tokens * heads * indices["rotary_dim"]
            moved += 2 * written.get(name, call.bytes(name))
    for name in ("positions", "offsets"):
        if call.present(name):
            moved += call.bytes(name)
    moved += len(rows) * indices["rotary_dim"] * _elem_bytes(call, "query")
    return 3 * rotated, moved


def rope_positions_writes(call: CallView) -> dict[str, int]:
    """In place, the rotary columns of query and key; out of place, nothing in part."""
    indices = call.indices
    if not indices.get("inplace", False):
        return {}
    return {
        name: call.bytes(name) // indices["head_size"] * indices["rotary_dim"]
        for name in ("query", "key")
        if call.present(name)
    }


def rope_cos_sin_writes(call: CallView) -> dict[str, int]:
    """In place, the rotated columns of ``x``; out of place, nothing in part."""
    indices = call.indices
    if not indices["inplace"]:
        return {}
    return {"x": call.bytes("x") // indices["D"] * 2 * indices["Rh"]}


def fused_rms_norm_rope_roofline(call: CallView) -> tuple[int, int]:
    """Per row: RMSNorm's 3 per value, 4 with a weight; 3 per rotated value; and the e4m3 fake
    quantization's 5 per quantized value and 2 a group. cos and sin are read on the rows the
    tokens reach; every other tensor moves once."""
    indices = call.indices
    d, rh, group = indices["D"], indices["Rh"], indices["quant_group_size"]
    rows = indices["S"] * indices["H"]
    per_row = (4 if call.present("weight") else 3) * d + 6 * rh
    if group is not None:
        quantized = d - 2 * rh
        per_row += 5 * quantized + 2 * (quantized // group)
    reached = indices["S"] if rows else 0
    unread = (indices["P"] - reached) * rh * (_elem_bytes(call, "cos") + _elem_bytes(call, "sin"))
    return rows * per_row, _call_bytes(call) - unread


def rope_cos_sin_roofline(call: CallView) -> tuple[int, int]:
    """3 per rotated value. Out of place every value of x is read and written; in place only
    the rotated columns. cos and sin are read on the distinct rows the sequences reach: each
    sequence's rows from its offset, none when there is nothing to rotate."""
    indices = call.indices
    rotated = 2 * indices["Rh"]
    if call.present("cu_seqlens"):
        tokens = indices["Tt"]
        lengths = _segments(call, "cu_seqlens")
    else:
        tokens, lengths = indices["B"] * indices["S"], [indices["S"]] * indices["B"]
    if call.member("seqlen_offsets") == "Tensor":
        offsets = call.metadata_values("seqlen_offsets")
    else:
        offsets = [0] * len(lengths)
    reached = set()
    for start, length in zip(offsets, lengths, strict=True):
        reached.update(range(start, start + length))
    rows = len(reached) if tokens * indices["H"] else 0
    moved = 2 * rope_cos_sin_writes(call).get("x", call.bytes("x"))
    moved += rows * indices["Rh"] * (_elem_bytes(call, "cos") + _elem_bytes(call, "sin"))
    for metadata in ("cu_seqlens", "seqlen_offsets"):
        if call.member(metadata) == "Tensor":
            moved += call.bytes(metadata)
    return 3 * tokens * indices["H"] * rotated, moved


def ngram_hash_roofline(call: CallView) -> tuple[int, int]:
    """Integer hashing only. The context row of each sequence with tokens is read at its N - 1
    history columns and written at the columns the call rewrites: N - 1, or with
    ``num_accepted_tokens`` N - 2 plus the sequence's tokens. Every other tensor moves once."""
    sequences, _tokens = _ngram_sequences(call)
    moved = sum(call.bytes(t) for t in call.tensors if t != "context")
    moved += sequences * (call.indices["N"] - 1) * _elem_bytes(call, "context")
    return 0, moved + ngram_hash_writes(call)["context"]


def _ngram_sequences(call: CallView) -> tuple[int, int]:
    """The sequences with tokens and their tokens."""
    if call.present("cu_seqlens"):
        bounds = call.metadata_values("cu_seqlens")
        sequences = sum(1 for a, b in zip(bounds, bounds[1:], strict=False) if b > a)
        return sequences, call.indices["Tt"]
    sequences = call.indices["B"] if call.indices["L"] > 0 else 0
    return sequences, sequences * call.indices["L"]


def ngram_hash_writes(call: CallView) -> dict[str, int]:
    """The context columns the call rewrites."""
    n = call.indices["N"]
    sequences, tokens = _ngram_sequences(call)
    if call.present("num_accepted_tokens"):
        columns = sequences * (n - 2) + tokens
    else:
        columns = sequences * (n - 1)
    return {"context": columns * _elem_bytes(call, "context")}


# ---------------------------------------------------------------- linear attention


def _delta_rule_bytes(call: CallView) -> int:
    """Each tensor moved once but the recurrent state. Batch-order states are read where
    passed and written whole; on a pool, only continuing sequences read a slot. Each writes one, or
    one a token where it keeps the state after each of them."""
    indices = call.indices
    states = ("initial_state", "final_state")
    moved = sum(call.bytes(t) for t in call.tensors if t not in states)
    if not call.present("state_indices"):
        return moved + sum(call.bytes(t) for t in states if call.present(t))
    reads = indices["Ns"]
    if call.present("has_initial_state"):
        reads = sum(call.metadata_values("has_initial_state"))
    return moved + _delta_rule_slot(call) * reads + delta_rule_writes(call)["initial_state"]


def _delta_rule_slot(call: CallView) -> int:
    """Bytes of one pool slot's state."""
    indices = call.indices
    return _elem_bytes(call, "initial_state") * indices["HV"] * indices["K"] * indices["V"]


def delta_rule_writes(call: CallView) -> dict[str, int]:
    """On a pool, one slot a sequence, or one a token where it keeps the state after each of
    them; batch-order states are written whole."""
    if not call.present("state_indices"):
        return {}
    indices = call.indices
    kept = indices["B"] * indices["S"] if call.present("num_accepted_tokens") else indices["Ns"]
    return {"initial_state": _delta_rule_slot(call) * kept}


def gdn_fwd_roofline(call: CallView) -> tuple[int, int]:
    """The gated delta rule: 7 per state value a token and value head. Each transform the op
    may leave to the kernel: normalizing one head vector is its sum of squares, the epsilon,
    the reciprocal square root and the scale; the gate is a bias, a softplus and a rate per
    token plus the rate's own exponential and negation per head; the step size is a sigmoid,
    and one multiply more where the eigenvalue may go negative. Bytes as
    ``_delta_rule_bytes``."""
    i = call.indices
    steps = i["B"] * i["S"]
    flops = steps * i["HV"] * 7 * i["K"] * i["V"]
    if i["use_qk_l2norm_in_kernel"]:
        flops += 2 * steps * i["H"] * (3 * i["K"] + 2)
    if i["use_gate_in_kernel"]:
        flops += steps * i["HV"] * 5 + 2 * i["HV"]
    if i["use_beta_sigmoid_in_kernel"]:
        flops += steps * i["HV"] * (5 if i["allow_neg_eigval"] else 4)
    return flops, _delta_rule_bytes(call)


def kda_fwd_roofline(call: CallView) -> tuple[int, int]:
    """The per-token recurrence (the signature carries no chunk size). Per token and value
    head: exp(g), the decay, k^T S, v - k^T S and beta, the rank-1 update and the q^T S
    readout; per query head the q scale, shared by its value heads. Flag terms: the q/k l2
    norms; the in-kernel gate per channel (softplus form 3, sigmoid form 6, the bias add 1)
    and its per-head factor (-exp(A_log) 2, exp(A_log) 1); the beta sigmoid and its
    doubling. Bytes as ``_delta_rule_bytes``."""
    i = call.indices
    bounded = i["lower_bound"] is not None
    per_step = i["HV"] * (7 * i["K"] * i["V"] + i["K"] + 2 * i["V"]) + i["H"] * i["K"]
    if i["use_qk_l2norm_in_kernel"]:
        per_step += i["H"] * (6 * i["K"] + 4)
    if i["use_gate_in_kernel"]:
        per_step += i["HV"] * i["K"] * ((6 if bounded else 3) + call.present("dt_bias"))
    if i["use_beta_sigmoid_in_kernel"]:
        per_step += i["HV"] * (4 + i["allow_neg_eigval"])
    flops = i["B"] * i["S"] * per_step
    if i["use_gate_in_kernel"]:
        flops += (1 if bounded else 2) * i["HV"]
    return flops, _delta_rule_bytes(call)


# ---------------------------------------------------------------- sampling


def top_k_top_p_mask_roofline(call: CallView) -> tuple[int, int]:
    """Top-k then top-p logit mask; every tensor moves once. Per row, ``top_k`` alone: a
    threshold selection (1 per logit) and the mask (1 per logit) where it restricts the row,
    none where ``top_k >= V``. ``top_p`` alone: the softmax numerator (max, subtract, exp,
    sum), the weighted threshold selection (compare, accumulate) and the mask per logit, and
    ``top_p`` times the sum. Both: the top-k threshold (1 per logit) where ``top_k`` restricts
    the row; over the ``min(top_k, V)`` survivors the softmax numerator and the weighted
    threshold selection; ``top_p`` times the sum; the final mask (1 per logit). Neither: a
    copy."""
    vocab = call.indices["V"]
    ks = call.metadata_values("top_k") if call.present("top_k") else ()
    if not call.present("top_p"):
        flops = 2 * vocab * sum(1 for k in ks if k < vocab)
    elif not call.present("top_k"):
        flops = call.indices["B"] * (7 * vocab + 1)
    else:
        flops = sum((vocab if k < vocab else 0) + 6 * min(k, vocab) + 1 + vocab for k in ks)
    return flops, _call_bytes(call)


def block_index_prepare_roofline(call: CallView) -> tuple[int, int]:
    """Count active norm/rotary rows and only cache/table rows this token reaches.

    Per normalized row: square, sum, reciprocal scale, epsilon, rsqrt, two multiplies,
    and the zero-centered weight addition. RoPE costs three operations per rotated value.
    Each closing block also sums and scales C raw keys. Metadata integer math is excluded.
    """
    i = call.indices
    b, h, d, c, r = (i[k] for k in ("B", "H", "D", "C", "R"))
    pos = call.metadata_values("positions")
    closing = sum((p + 1) % c == 0 for p in pos)
    rows = b * h + closing
    flops = rows * (5 * d + 2 + 3 * r) + closing * c * d
    table_rows = set(pos) | {p - c + 1 for p in pos if (p + 1) % c == 0}
    read = ["q", "raw_key", "q_weight", "positions"] + ["k_weight"] * bool(closing)
    moved = sum(call.bytes(t) for t in (*read, "query", "starts", "ends", "tail"))
    moved += closing * (c - 1) * d * _elem_bytes(call, "raw_ring")
    moved += _elem_bytes(call, "cos_sin") * len(table_rows) * r
    return flops, moved + sum(block_index_prepare_writes(call).values())


def block_index_prepare_writes(call: CallView) -> dict[str, int]:
    """One raw-key ring slot a request and one key a completed block."""
    row = call.indices["D"] * _elem_bytes(call, "raw_ring")
    c = call.indices["C"]
    closing = sum((p + 1) % c == 0 for p in call.metadata_values("positions"))
    return {"raw_ring": call.indices["B"] * row, "block_keys": closing * row}


def _conv_state_token(call: CallView, slots: str) -> int:
    """Bytes of one token of a sequence's convolution state, a pool's when *slots* is passed."""
    indices = call.indices
    states = indices["P"] if call.present(slots) else indices["B"]
    return call.bytes("conv_state") // (states * indices["L"])


def _conv_flops(call: CallView, tokens: int) -> int:
    """2 per tap and output value of *tokens* tokens, and SiLU's 5 per output value."""
    indices = call.indices
    activation = 5 if indices["activation"] == "silu" else 0
    return tokens * indices["D"] * (2 * indices["W"] + activation)


def causal_conv1d_writes(call: CallView) -> dict[str, int]:
    """The (W - 1) * dilation state tokens each sequence leaves."""
    indices = call.indices
    tokens = indices["B"] * (indices["W"] - 1) * indices["dilation"]
    return {"conv_state": tokens * _conv_state_token(call, "cache_indices")}


def causal_conv1d_roofline(call: CallView) -> tuple[int, int]:
    """``_conv_flops`` of every token. A sequence with an initial state reads its
    (W - 1) * dilation state tokens; every sequence writes as many. Every other tensor moves
    once."""
    written = causal_conv1d_writes(call)["conv_state"]
    moved = sum(call.bytes(t) for t in call.tensors if t != "conv_state") + written
    if call.present("has_initial_state"):
        moved += written // call.indices["B"] * sum(call.metadata_values("has_initial_state"))
    return _conv_flops(call, call.indices["Tt"]), moved


def causal_conv1d_update_writes(call: CallView) -> dict[str, int]:
    """The (W - 1) * dilation state tokens each sequence leaves, or, rolling back drafts,
    (W - 1) * dilation + q - 1 for its q tokens."""
    indices = call.indices
    tokens = indices["B"] * (indices["W"] - 1) * indices["dilation"]
    if call.present("num_accepted_tokens") and call.present("query_start_loc"):
        tokens += indices["Tt"] - indices["B"]
    return {"conv_state": tokens * _conv_state_token(call, "conv_state_indices")}


def causal_conv1d_update_roofline(call: CallView) -> tuple[int, int]:
    """``_conv_flops`` of every new token. Each sequence reads its (W - 1) * dilation state tokens
    and writes those ``causal_conv1d_update_writes`` counts. Every other tensor moves once."""
    indices = call.indices
    rows = indices["Tt"] if call.present("query_start_loc") else indices["B"]
    read = indices["B"] * (indices["W"] - 1) * indices["dilation"]
    moved = sum(call.bytes(t) for t in call.tensors if t != "conv_state")
    moved += read * _conv_state_token(call, "conv_state_indices")
    return _conv_flops(call, rows), moved + causal_conv1d_update_writes(call)["conv_state"]
