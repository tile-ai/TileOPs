"""The transform kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.transform.hadamard_transform_register import (
    HadamardBaseExchangeKernel,
    HadamardExchangeKernel,
    HadamardWarpRowsKernel,
)
from tileops_nvidia_h200.transform.hadamard_transform_shared_memory import (
    HadamardMultiPassKernel,
    HadamardSharedRowsKernel,
)

__all__ = ["KERNELS"]

KERNELS = {
    "HadamardTransformFwdOp": {
        "hadamard_warp_rows": HadamardWarpRowsKernel,
        "hadamard_exchange": HadamardExchangeKernel,
        "hadamard_base_exchange": HadamardBaseExchangeKernel,
        "hadamard_shared_rows": HadamardSharedRowsKernel,
        "hadamard_multi_pass": HadamardMultiPassKernel,
    },
}
