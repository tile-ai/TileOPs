"""The dispatch entry every grouped-GEMM kernel has."""

from tileops._kernels.kernel_base import Entry
from tileops.contracts.gemm import GroupedGEMMCall

__all__ = ["grouped_gemm_entry"]


def grouped_gemm_entry(cls: type, call: GroupedGEMMCall) -> Entry:
    """The entry for a grouped-GEMM candidate: all take the same construction arguments."""
    args = (call.numel, call.num_experts, call.n, call.k, call.dtype)
    options = {
        "transpose_a": call.transpose_a,
        "transpose_b": call.transpose_b,
        "device_index": call.device_index,
    }
    return (*args, *options.values()), lambda: cls(*args, **options)
