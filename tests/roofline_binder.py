"""Build a bytes-oracle case for each workload row of an op from its manifest entry alone.

Each row's op is constructed (a spec-only entry's from a class carrying only its generated
signature) and its call checked on meta tensors. The oracle counts the minimum traffic that
call implies independently of the ``roofline`` block, which it never reads; the caller
requires the formula to equal it. The count reads each bound input once (a sequence over
its elements, an input a determining predicate fixes not at all) and writes each output once;
an empty expert or group reads no weights, a masked slab moves only its valid rows, and
attention moves only the rows some score needs.
"""

from __future__ import annotations

import dataclasses
from math import prod

import torch

from tileops._ops._signature_codegen import install
from tileops._ops.moe.staged import MoELayoutRowsRoofline
from tileops._ops.op_base import Op
from tileops.manifest import entry_plan, instantiate, load_adts, load_manifest, op_class

__all__ = ["manifest_cases", "signature_class"]

# Keyed by the entry object: a caller may pass an edited copy of a manifest entry. The entry is
# held so its id is not reused.
_SIGNATURE_CLASSES: dict[tuple[str, int], tuple[dict, type]] = {}


def signature_class(op_name: str, entry: dict) -> type:
    """An `Op` subclass with *entry*'s generated methods and no kernel."""
    key = (op_name, id(entry))
    if key in _SIGNATURE_CLASSES:
        return _SIGNATURE_CLASSES[key][1]

    def construct(self, **params):
        vars(self).update(params)
        Op.__init__(self)

    body = {"__init__": construct, "forward": lambda self, *args: None}
    if "output" in _SLAB_ROWS.get(op_name, ()):
        body["roofline_written_bytes"] = MoELayoutRowsRoofline.roofline_written_bytes
    cls = type(f"Signature{op_name}", (Op,), body)
    if not install(cls, entry):
        raise ValueError(f"{op_name}: the signature does not generate")
    _SIGNATURE_CLASSES[key] = (entry, cls)
    return cls


# The tensors with one row per slab row, of the grouped MoE ops.
_SLAB_ROWS = {
    "MoEGroupedGEMMFwdOp": ("a", "output"),
    "MoEGroupedGEMMFP8FwdOp": ("a", "a_scale", "output"),
    "MoEGroupedGEMMMXFP4FwdOp": ("a", "a_scale", "output"),
}


def _unused_expert_weights(op_name: str, call) -> int:
    """Bytes of the weights of experts that receive no rows."""
    if op_name == "IndexedMoEResidualFwdOp":
        # The last expert is shared and runs even though it never appears in ids.
        experts = call.indices["E"]
        routed = {expert for row in call.metadata_values("ids") for expert in row}
        return sum(_unread(call, name, len(routed) + 1, experts) for name in ("gate_up", "down"))
    indexed = {
        "IndexedExpertGateUpFP8FwdOp": ("w_gate_up", "w_gate_up_scale"),
        "IndexedExpertDownFP8FwdOp": ("w_down", "w_down_scale"),
    }.get(op_name)
    if indexed is not None:
        experts = call.indices["E"]
        routed = {expert for row in call.metadata_values("topk_ids") for expert in row}
        return sum(_unread(call, name, len(routed), experts) for name in indexed)
    weights = {
        "MoEGroupedGEMMFwdOp": ("b", "bias"),
        "MoEGroupedGEMMFP8FwdOp": ("b", "b_scale"),
        "MoEGroupedGEMMMXFP4FwdOp": ("b", "b_scale"),
        "MoEGroupedGateUpFP8FwdOp": ("b", "b_scale"),
    }.get(op_name)
    if weights is None:
        return 0
    layout, experts = call.indices["layout"], call.indices["E"]
    metadata = call.metadata_values("layout_metadata")
    if layout.kind == "masked":
        unused = sum(count == 0 for count in metadata)
    elif layout.metadata_kind == "per_row":
        unused = len(set(range(experts)) - set(metadata))
    else:
        # Reconstruct each expert's physical start independently of the formula.
        start, unused = 0, 0
        for end in metadata:
            unused += end == start
            start = end + (-end % layout.alignment)
    # An expert's optional bias is read with its weights, where the call passes one.
    return sum(call.bytes(name) // experts * unused for name in weights if call.present(name))


def _unused_group_matrices(op_name: str, call) -> int:
    """Bytes of the per-group matrices of ``b`` that a group with no row leaves unread."""
    if op_name != "GroupedGEMMFwdOp" or call.indices["trans_a"]:
        return 0
    sizes = call.metadata_values("batch_sizes")
    return call.bytes("b") // len(sizes) * sum(n == 0 for n in sizes)


def _unread(call, name: str, read: int, stored: int) -> int:
    """Bytes of tensor *name* outside *read* of its *stored* equal rows."""
    return call.bytes(name) - (call.bytes(name) // stored * read if stored else 0)


def _lengths(call, name: str) -> list[int]:
    bounds = call.metadata_values(name)
    return [end - start for start, end in zip(bounds, bounds[1:], strict=False)]


def _dense_requests(call) -> list[tuple[int, int]]:
    return [(call.indices["S_q"], call.indices["S_kv"])] * call.indices["B"]


# Per-request query and key lengths of the attention ops whose mask can leave rows unread.
_KV_REQUESTS = {
    "GQADenseFwdOp": _dense_requests,
    "GQADenseWithLSEFwdOp": _dense_requests,
    "GQAVarlenFwdOp": lambda call: list(
        zip(_lengths(call, "cu_seqlens_q"), _lengths(call, "cu_seqlens_kv"), strict=True)
    ),
}


def _unseen_attention_rows(op_name: str, call) -> dict[str, int]:
    """Unread bytes of ``q``, ``k``, ``v``, the RoPE tables and per-request FP8 scales.

    Each query marks the keys it sees: query ``i`` sits at key ``i + kv - q`` and sees at
    most ``left`` keys before it and, when not causal, ``right`` after it.
    """
    requests = _KV_REQUESTS.get(op_name)
    if requests is None:
        return {}
    causal = call.indices["is_causal"]
    left, right = call.indices["window_size_left"], call.indices["window_size_right"]
    seen_keys = seen_queries = active = 0
    positions = bytearray(call.tensors["rope_cos"][0][0] if call.present("rope_cos") else 0)
    for q, kv in requests(call):
        seen = bytearray(kv)
        for i in range(q):
            position = i + kv - q
            first = max(position - left, 0) if left >= 0 else 0
            if causal:
                last = min(position, kv - 1)
            else:
                last = min(position + right, kv - 1) if right >= 0 else kv - 1
            if last >= first:
                seen[first : last + 1] = bytes([1]) * (last + 1 - first)
                seen_queries += 1
                if positions:
                    # The kernels clamp a RoPE position to the table's last row.
                    top = len(positions) - 1
                    lo, hi = min(first, top), min(last, top)
                    positions[lo : hi + 1] = bytes([1]) * (hi + 1 - lo)
        seen_keys += sum(seen)
        active += any(seen)
    unseen = {"q": _unread(call, "q", seen_queries, prod(call.tensors["q"][0][:-2]))}
    for t in ("k", "v"):
        unseen[t] = _unread(call, t, seen_keys, prod(call.tensors[t][0][:-2]))
    if positions:
        for t in ("rope_cos", "rope_sin"):
            unseen[t] = _unread(call, t, sum(positions), len(positions))
    for t in ("q_scale", "k_scale", "v_scale"):
        if call.present(t):
            unseen[t] = _unread(call, t, active, len(requests(call)))
    return unseen


def _nsa_compressed_unread(op_name: str, call) -> dict[str, int]:
    """Unread bytes of ``q`` and of ``k_cmp`` and ``v_cmp``: token ``t`` of a request scores
    its chunks ``0 .. (t + 1) // block_size - 1``."""
    if op_name != "NSACompressedVarlenFwdOp":
        return {}
    block = call.indices["block_size"]
    idle_tokens = closed_chunks = 0
    for n in _lengths(call, "cu_seqlens"):
        scored = set()
        for t in range(n):
            chunks = range((t + 1) // block)
            idle_tokens += not chunks
            scored.update(chunks)
        closed_chunks += len(scored)
    tokens, chunks = call.tensors["q"][0][0], call.tensors["k_cmp"][0][0]
    return {
        "q": _unread(call, "q", tokens - idle_tokens, tokens),
        "k_cmp": _unread(call, "k_cmp", closed_chunks, chunks),
        "v_cmp": _unread(call, "v_cmp", closed_chunks, chunks),
    }


def _lightning_indexer_unread(op_name: str, call) -> dict[str, int]:
    """Unread bytes of the keys no window ``[starts[s], ends[s])`` covers and of the queries
    whose window is empty."""
    if op_name != "FP8LightningIndexerFwdOp":
        return {}
    starts, ends = call.metadata_values("starts"), call.metadata_values("ends")
    keys, queries = call.indices["S_kv"], len(starts)
    covered = bytearray(keys)
    for s, e in zip(starts, ends, strict=True):
        if e > s:
            covered[s:e] = bytes([1]) * (e - s)
    busy = sum(e > s for s, e in zip(starts, ends, strict=True))
    unread = {t: _unread(call, t, busy, queries) for t in ("index_q", "weights")}
    for t in ("index_k", "index_k_scale"):
        if call.present(t):
            unread[t] = _unread(call, t, sum(covered), keys)
    return unread


def _relu_index_scores_unread(op_name: str, call) -> dict[str, int]:
    """Recount the queried rows and union of visible keys separately for each batch."""
    if op_name != "ReLUIndexScoresFwdOp":
        return {}
    busy, seen = 0, 0
    for starts, ends in zip(
        call.metadata_values("starts"), call.metadata_values("ends"), strict=True
    ):
        covered = set()
        for lo, hi in zip(starts, ends, strict=True):
            busy += hi > lo
            covered.update(range(lo, hi))
        seen += len(covered)
    c = call.indices
    unread = {
        "q": _unread(call, "q", busy, c["B"] * c["S"]),
        "k": _unread(call, "k", seen, c["B"] * c["N"]),
    }
    if call.present("head_weights"):
        unread["head_weights"] = _unread(call, "head_weights", busy, c["B"] * c["S"])
    return unread


def _unused_slab_rows(op_name: str, call) -> dict[str, int]:
    """Bytes of each row-shaped tensor in a masked slab's rows past its expert's count."""
    if op_name not in _SLAB_ROWS:
        return {}
    layout = call.indices["layout"]
    if layout.kind != "masked":
        return {}
    metadata = call.metadata_values("layout_metadata")
    padding = sum(layout.max_m - count for count in metadata)
    slab_rows = len(metadata) * layout.max_m
    return {name: call.bytes(name) // slab_rows * padding for name in _SLAB_ROWS[op_name]}


def manifest_cases(op_name: str):
    """Yield ``(label, dtype case, op, oracle bytes, oracle read bytes)`` per row and dtype case."""
    entry = load_manifest()[op_name]
    plan = entry_plan(op_name, entry, load_adts())
    cls = (
        op_class(op_name, entry)
        if entry["status"] == "implemented"
        else signature_class(op_name, entry)
    )
    # The inputs whose contents a determining predicate fixes from other inputs: a kernel
    # recomputes them, so the call reads none. Kept apart from the manifest's predicate set,
    # so a wrong entry there makes the two counts differ.
    determined = {
        "NSACompressedVarlenFwdOp": ("chunk_offsets", "token_indices"),
        "NSATopKVarlenFwdOp": ("chunk_offsets", "token_indices"),
        "NSAVarlenFwdOp": ("token_indices",),
        "GroupedGEMMFwdOp": ("batch_offsets",),
    }.get(op_name, ())
    for row in entry["workloads"]:
        for case in row.get("dtype_cases") or [{}]:
            call = instantiate(plan, row, case)
            tensors = call.materialize("meta")
            op = cls(**call.arguments())
            checked = type(op)._signature.check(op, {t: tensors[t] for t in plan.sig.inputs})
            # Meta tensors hold no values; the metadata a formula reads carries the row's own.
            metadata = {n: torch.tensor(call.metadata_values(n)) for n in checked.metadata}
            # The formula prices the op's last completed call; this one is that call.
            op._last_call = dataclasses.replace(checked, metadata=metadata)
            unused = (
                _unused_slab_rows(op_name, call)
                | _unseen_attention_rows(op_name, call)
                | _nsa_compressed_unread(op_name, call)
                | _lightning_indexer_unread(op_name, call)
                | _relu_index_scores_unread(op_name, call)
            )
            reads = sum(
                (
                    sum(x.numel() * x.element_size() for x in tensors[t.name])
                    if t.sequence
                    else call.bytes(t.name)
                )
                - unused.get(t.name, 0)
                for t in plan.sig.inputs.values()
                if t.name in call.tensors and not t.write_only and t.name not in determined
            )
            reads -= _unused_expert_weights(op_name, call) + _unused_group_matrices(op_name, call)
            writes = sum((call.bytes(t) - unused.get(t, 0)) * w for t, _, w in checked.traffic)
            dtypes = (".".join(d) if isinstance(d, list) else d for d in case.values())
            yield row["label"], "-".join(dtypes), op, reads + writes, reads
