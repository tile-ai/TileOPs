"""The dispatch entry every grouped-GEMM kernel has."""

from tileops._kernels.kernel_base import Entry
from tileops.contracts.gemm import GroupedGEMMCall

__all__ = ["grouped_gemm_entry"]


def grouped_gemm_entry(cls: type, call: GroupedGEMMCall) -> Entry:
    """The entry for a grouped-GEMM candidate: both take the same construction arguments.

    The device index is in the identity because the kernel is compiled for the
    architecture it is built on.
    """
    index = call.device_index
    identity = (
        call.numel,
        call.num_experts,
        call.n,
        call.k,
        call.dtype,
        call.transpose_a,
        call.transpose_b,
        index,
    )
    return identity, lambda: cls(
        call.numel,
        call.num_experts,
        call.n,
        call.k,
        call.dtype,
        transpose_a=call.transpose_a,
        transpose_b=call.transpose_b,
        device_index=index,
    )
