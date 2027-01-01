"""The linear attention kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.linear_attention.deltanet.chunk_bwd import DeltaNetChunkBwdKernel
from tileops_nvidia_h200.linear_attention.deltanet.chunk_fwd import DeltaNetChunkFwdKernel
from tileops_nvidia_h200.linear_attention.deltanet.chunk_prefill import (
    DeltaNetChunkPrefillFwdKernel,
)
from tileops_nvidia_h200.linear_attention.deltanet.dense_decode import DeltaNetDenseDecodeFwdKernel
from tileops_nvidia_h200.linear_attention.deltanet.dense_prefill import (
    DeltaNetDensePrefillFwdKernel,
)
from tileops_nvidia_h200.linear_attention.deltanet.recurrent import (
    DeltaNetDecodeColumnKernel,
    DeltaNetDecodeFP32Kernel,
    DeltaNetDecodeKernel,
    DeltaNetDecodeWarpKernel,
)
from tileops_nvidia_h200.linear_attention.gdn.chunk_prefill import (
    GDNChunkPrefillFwdKernel,
    GDNSplitPrefillFwdKernel,
)
from tileops_nvidia_h200.linear_attention.gdn.decode import (
    GDNColumnDecodeKernel,
    GDNDenseDecodeFwdKernel,
)
from tileops_nvidia_h200.linear_attention.gdn.prefill import GDNDensePrefillFwdKernel
from tileops_nvidia_h200.linear_attention.gla.chunk_bwd import GLAChunkBwdKernel
from tileops_nvidia_h200.linear_attention.gla.chunk_fwd import GLAChunkFwdKernel
from tileops_nvidia_h200.linear_attention.gla.dense_decode import GLADenseDecodeFwdKernel
from tileops_nvidia_h200.linear_attention.gla.dense_prefill_partitioned import (
    GLADensePrefillPartitionedKernel,
)
from tileops_nvidia_h200.linear_attention.gla.dense_prefill_subchunk import (
    GLADensePrefillSubchunkKernel,
)
from tileops_nvidia_h200.linear_attention.gla.recurrent import GLADecodeFP32Kernel, GLADecodeKernel
from tileops_nvidia_h200.linear_attention.gla.varlen_prefill import GLAVarlenPrefillFwdKernel
from tileops_nvidia_h200.linear_attention.gla.varlen_prefill_partitioned import (
    GLAVarlenPrefillPartitionedFwdKernel,
)
from tileops_nvidia_h200.linear_attention.kda.decode import KDARecurrentDecodeFwdKernel
from tileops_nvidia_h200.linear_attention.kda.prefill import KDAChunkPrefillFwdKernel
from tileops_nvidia_h200.linear_attention.kda.prefill_fused import KDAFusedPrefillFwdKernel

__all__ = ["KERNELS"]

KERNELS = {
    "DeltaNetChunkBwdOp": {"deltanet_chunk_bwd": DeltaNetChunkBwdKernel},
    "DeltaNetChunkFwdOp": {"deltanet_chunk_fwd": DeltaNetChunkFwdKernel},
    "DeltaNetFwdOp": {
        "deltanet_dense_decode": DeltaNetDenseDecodeFwdKernel,
        "deltanet_dense_prefill": DeltaNetDensePrefillFwdKernel,
        "deltanet_chunk_prefill": DeltaNetChunkPrefillFwdKernel,
    },
    "DeltaNetRecurrentFwdOp": {
        "deltanet_decode": DeltaNetDecodeKernel,
        "deltanet_decode_columns": DeltaNetDecodeColumnKernel,
        "deltanet_decode_fp32": DeltaNetDecodeFP32Kernel,
        "deltanet_decode_warp": DeltaNetDecodeWarpKernel,
    },
    "GDNFwdOp": {
        "gdn_dense_decode": GDNDenseDecodeFwdKernel,
        "gdn_column_decode": GDNColumnDecodeKernel,
        "gdn_dense_prefill": GDNDensePrefillFwdKernel,
        "gdn_chunk_prefill": GDNChunkPrefillFwdKernel,
        "gdn_split_prefill": GDNSplitPrefillFwdKernel,
    },
    "GLAChunkBwdOp": {"gla_chunk_bwd": GLAChunkBwdKernel},
    "GLAChunkFwdOp": {"gla_chunk_fwd": GLAChunkFwdKernel},
    "GLAFwdOp": {
        "gla_dense_decode": GLADenseDecodeFwdKernel,
        "gla_dense_prefill_partitioned": GLADensePrefillPartitionedKernel,
        "gla_dense_prefill_subchunk": GLADensePrefillSubchunkKernel,
        "gla_varlen_prefill": GLAVarlenPrefillFwdKernel,
        "gla_varlen_prefill_partitioned": GLAVarlenPrefillPartitionedFwdKernel,
    },
    "GLARecurrentFwdOp": {
        "gla_decode": GLADecodeKernel,
        "gla_decode_fp32": GLADecodeFP32Kernel,
    },
    "KDAFwdOp": {
        "kda_chunk_prefill": KDAChunkPrefillFwdKernel,
        "kda_fused_prefill": KDAFusedPrefillFwdKernel,
        "kda_recurrent_decode": KDARecurrentDecodeFwdKernel,
    },
}
