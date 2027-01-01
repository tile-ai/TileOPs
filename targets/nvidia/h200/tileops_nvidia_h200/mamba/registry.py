"""The mamba kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.mamba.causal_conv1d import (
    CausalConv1dKernel,
    CausalConv1dUpdateKernel,
    CausalConv1dUpdateRegisterKernel,
)
from tileops_nvidia_h200.mamba.selective_scan import (
    SelectiveScanChunkKernel,
    SelectiveScanStepKernel,
)
from tileops_nvidia_h200.mamba.ssd_chunk_coupling import SSDChunkCouplingKernel
from tileops_nvidia_h200.mamba.ssd_chunk_cumsum import SSDChunkCumsumFwdKernel
from tileops_nvidia_h200.mamba.ssd_chunk_scan import SSDChunkScanFwdKernel
from tileops_nvidia_h200.mamba.ssd_chunk_state import SSDChunkStateFwdKernel
from tileops_nvidia_h200.mamba.ssd_recurrent import SSDDecodeKernel
from tileops_nvidia_h200.mamba.ssd_state_passing import SSDStatePassingFwdKernel

__all__ = ["KERNELS"]

KERNELS = {
    "CausalConv1dFwdOp": {"causal_conv1d": CausalConv1dKernel},
    "CausalConv1dUpdateFwdOp": {
        "causal_conv1d_update": CausalConv1dUpdateKernel,
        "causal_conv1d_update_register": CausalConv1dUpdateRegisterKernel,
    },
    "Mamba2FwdOp": {
        "ssd_chunk_cumsum_fwd": SSDChunkCumsumFwdKernel,
        "ssd_chunk_coupling": SSDChunkCouplingKernel,
        "ssd_chunk_state_fwd": SSDChunkStateFwdKernel,
        "ssd_state_passing_fwd": SSDStatePassingFwdKernel,
        "ssd_chunk_scan_fwd": SSDChunkScanFwdKernel,
    },
    "SSDRecurrentFwdOp": {"ssd_decode": SSDDecodeKernel},
    "SelectiveScanFwdOp": {
        "selective_scan_chunk": SelectiveScanChunkKernel,
        "selective_scan_step": SelectiveScanStepKernel,
    },
}
