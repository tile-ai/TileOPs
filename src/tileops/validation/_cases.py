"""How a benchmark calls each manifest op on its case.

``ENTRIES`` holds the ops whose case needs more than the default. The workload of an op's call
comes from ``tileops.validation.workloads.calls``.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import torch

from tileops.validation.api import Implementation, private_inputs, private_written
from tileops.validation.workloads.linear_attention.deltanet import DeltaNetChunkwiseCall
from tileops.validation.workloads.linear_attention.gla import GLAChunkwiseCall
from tileops.validation.workloads.norm import batch_norm_forward_result
from tileops.validation.workloads.workload_base import with_written_inputs

__all__ = ["Entry", "default_binder", "entry", "static_weight"]


def default_binder(op: Any, case: Any) -> Implementation:
    """The op called on the case's inputs, receiving a ``kw_only`` one by name as its
    ``forward`` takes it. An input the call writes is a private copy, and one no output
    returns follows the op's result."""
    signature = case._call.signature
    written = case._call.written
    observed = with_written_inputs(op, inputs=case.inputs) if written else op

    def run(*inputs: Any) -> Any:
        args, keywords = signature.forward_arguments(inputs)
        return observed(*args, **keywords)

    return private_written(run, case) if written else Implementation(run=run)


@dataclasses.dataclass(frozen=True)
class Entry:
    """How a benchmark calls one op on its case.

    ``inputs`` is for an op whose inputs are not the workload's ``gen_inputs()``. ``binder``
    turns the op into the implementation recorded as ``tileops``.
    """

    count_copies: bool = False
    binder: Callable[[Any, Any], Implementation] = default_binder
    inputs: Callable[[Any], tuple] | None = None


def entry(name: str) -> Entry:
    """How a benchmark calls manifest op *name*: its registry entry, else the default."""
    return ENTRIES.get(name, Entry())


def static_weight(fn: Callable, case) -> Implementation:
    """*fn* called on ``x`` alone, the weight and bias bound across calls; *fn* is the op or a
    baseline taking ``(x, weight, bias)``."""
    x, weight, bias = case.inputs

    def run(x_i):
        return fn(x_i, weight, bias)

    return Implementation(run=run, args=(x,))


def _prepacked_weight(op, case) -> Implementation:
    """The op called on its own repack of the case's row-major weight and group scales, made
    once, untimed."""
    activation, packed_weight, group_scale, *scales = case.inputs
    weight = op.repack(packed_weight, weight_group_scale=group_scale)
    return Implementation(run=op, args=(activation, weight, group_scale, *scales))


def _deltanet_bwd_inputs(workload: DeltaNetChunkwiseCall) -> tuple:
    """The backward's inputs with the saved tensors a forward run produces for them."""
    from tileops.linear_attention import DeltaNetChunkFwdOp

    do, q, k, v, beta, *_saved = workload.gen_inputs()
    fwd_op = DeltaNetChunkFwdOp(workload.arguments()["chunk_size"])
    _o, h, Aw, Au, w, u = fwd_op(q, k, v, beta)
    return do, q, k, v, beta, h, Aw, Au, w, u


def _gla_bwd_inputs(workload: GLAChunkwiseCall) -> tuple:
    """The backward's inputs with the chunk states a forward run produces and a zero final-state
    gradient; the forward starts from a random state when the backward has one."""
    from tileops.linear_attention import GLAChunkFwdOp

    do, _dfinal_state, q, k, v, g, _h = workload.gen_inputs()
    arguments = workload.arguments()
    fwd_op = GLAChunkFwdOp(arguments["chunk_size"], arguments["scale"])
    initial_state = (
        torch.randn_like(_dfinal_state) * 0.1 if arguments["has_initial_state"] else None
    )
    _o, _final_state, h = fwd_op(q, k, v, g, initial_state)
    dfinal_state = torch.zeros_like(_dfinal_state)
    return do, dfinal_state, q, k, v, g, h


def _private_output(op, case) -> Implementation:
    """The op writing a private ``out`` buffer, which it overwrites whole, so no reset."""
    output = torch.empty_like(case.inputs[0])

    def run(*args):
        return op(*args, out=output)

    return Implementation(run=run, args=case.inputs)


def _topk_inputs(workload) -> tuple:
    """The router logits, the correction bias only where the call passes one or given experts,
    and the given experts only where the call passes them."""
    gating_output, correction_bias, expert_ids = workload.gen_inputs()
    if expert_ids is not None:
        return gating_output, correction_bias, expert_ids
    return (gating_output,) if correction_bias is None else (gating_output, correction_bias)


def _batch_norm_fwd(op, case) -> Implementation:
    """The op on private running statistics, exposing them beside its output."""
    return private_inputs(lambda *a: batch_norm_forward_result(op, *a), case.inputs, 1, 2)


def _instance_norm_fwd(op, case) -> Implementation:
    """The op on private running statistics, which it updates when it uses input statistics."""
    return private_inputs(op, case.inputs, 1, 2)


ENTRIES = {
    # attention
    "PagedKVCacheGatherFwdOp": Entry(count_copies=True),
    "MergeAttentionStatesFwdOp": Entry(count_copies=True),
    "GQADenseFwdOp": Entry(count_copies=True),
    "MLADenseDecodeFwdOp": Entry(count_copies=True),
    "FP8LightningIndexerFwdOp": Entry(count_copies=True),
    # convolution
    "Conv1dFwdOp": Entry(binder=static_weight),
    # elementwise: the reference clones then fills in place; the clone is a device copy and counts.
    "MaskedFillFwdOp": Entry(count_copies=True),
    # gemm
    "GEMMFP8FwdOp": Entry(count_copies=True),
    "GEMMW4A8FwdOp": Entry(binder=_prepacked_weight),
    # linear attention
    "DeltaNetChunkBwdOp": Entry(inputs=_deltanet_bwd_inputs),
    "GLAChunkBwdOp": Entry(inputs=_gla_bwd_inputs),
    # moe
    "FusedTopKFwdOp": Entry(inputs=_topk_inputs),
    "FusedMoEExpertsFwdOp": Entry(count_copies=True, binder=_private_output),
    "IndexedExpertMLPFwdOp": Entry(count_copies=True, binder=_private_output),
    "FusedMoEFwdOp": Entry(count_copies=True),
    "FusedMoESharedExpertFwdOp": Entry(count_copies=True),
    "SharedExpertMLPFwdOp": Entry(count_copies=True),
    # norm
    "BatchNormFwdOp": Entry(binder=_batch_norm_fwd),
    "InstanceNormFwdOp": Entry(binder=_instance_norm_fwd),
    # pool
    "MeanPoolingFwdOp": Entry(count_copies=True),
}
