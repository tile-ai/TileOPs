"""Call workloads of the engram family."""

from workloads.sequence_modeling.engram import (
    EngramDecodeWorkload,
    EngramGateConvBwdWorkload,
    EngramGateConvFwdWorkload,
)
from workloads.workload_base import call_dtype


def _extents(call, *names: str) -> dict:
    return {name: call.indices[name] for name in names}


def _gate_conv_fwd(call) -> EngramGateConvFwdWorkload:
    return EngramGateConvFwdWorkload(
        **_extents(call, "M", "seq_len", "d"), **call.arguments(), dtype=call_dtype(call, "H")
    )


def _gate_conv_bwd(call) -> EngramGateConvBwdWorkload:
    return EngramGateConvBwdWorkload(
        **_extents(call, "M", "seq_len", "d"), **call.arguments(), dtype=call_dtype(call, "dY")
    )


def _decode(call) -> EngramDecodeWorkload:
    return EngramDecodeWorkload(
        **_extents(call, "batch", "d_mem", "d"),
        **call.arguments(),
        dtype=call_dtype(call, "e_t"),
        conv_len=call.indices["L"],
    )


WORKLOADS = {
    "EngramGateConvFwdOp": _gate_conv_fwd,
    "EngramGateConvBwdOp": _gate_conv_bwd,
    "EngramDecodeFwdOp": _decode,
}
