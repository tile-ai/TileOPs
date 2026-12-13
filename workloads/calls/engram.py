"""Call workloads of the engram family."""

from workloads.sequence_modeling.engram import (
    EngramGateConvFwdWorkload,
)
from workloads.workload_base import call_dtype


def _extents(call, *names: str) -> dict:
    return {name: call.indices[name] for name in names}


def _gate_conv_fwd(call) -> EngramGateConvFwdWorkload:
    return EngramGateConvFwdWorkload(
        **_extents(call, "M", "seq_len", "d"), **call.arguments(), dtype=call_dtype(call, "H")
    )


WORKLOADS = {
    "EngramGateConvFwdOp": _gate_conv_fwd,
}
