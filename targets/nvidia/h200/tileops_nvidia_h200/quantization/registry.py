"""The quantization kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.quantization.fp4_quant_per_group import FP4QuantKernel
from tileops_nvidia_h200.quantization.fp8_quant_per_block import (
    FP8QuantPerBlockFwdKernel,
    FP8QuantPerBlockUnalignedFwdKernel,
)
from tileops_nvidia_h200.quantization.fp8_quant_per_token_group import FP8QuantKernel
from tileops_nvidia_h200.quantization.int4_quant_per_group import (
    INT4QuantPerGroupFwdKernel,
    INT4QuantPerGroupRowFwdKernel,
)
from tileops_nvidia_h200.quantization.int8_dequant import (
    INT8DequantPerBlockFwdKernel,
    INT8DequantPerBlockSmallFwdKernel,
    INT8DequantPerChannelFwdKernel,
    INT8DequantPerTensorFwdKernel,
    INT8DequantPerTensorSmallFwdKernel,
)
from tileops_nvidia_h200.quantization.int8_quant_per_channel import (
    INT8QuantPerChannelFwdKernel,
    SmoothQuantFwdKernel,
)
from tileops_nvidia_h200.quantization.int8_quant_per_tensor import INT8QuantPerTensorFwdKernel
from tileops_nvidia_h200.quantization.int8_quant_per_token_group import (
    INT8QuantPerBlockFwdKernel,
    INT8QuantPerBlockShiftedFwdKernel,
)

__all__ = ["KERNELS"]

KERNELS = {
    "FP4QuantPerGroupFwdOp": {"fp4_quant": FP4QuantKernel},
    "FP8QuantPerBlockFwdOp": {
        "fp8_quant_per_block_fwd": FP8QuantPerBlockFwdKernel,
        "fp8_quant_per_block_unaligned_fwd": FP8QuantPerBlockUnalignedFwdKernel,
    },
    "FP8QuantPerTokenGroupFwdOp": {"fp8_quant_kernel": FP8QuantKernel},
    "INT4QuantPerGroupFwdOp": {
        "int4_quant_per_group_fwd": INT4QuantPerGroupFwdKernel,
        "int4_quant_per_group_row_fwd": INT4QuantPerGroupRowFwdKernel,
    },
    "INT8DequantPerBlockFwdOp": {
        "int8_dequant_per_block": INT8DequantPerBlockFwdKernel,
        "int8_dequant_per_block_small": INT8DequantPerBlockSmallFwdKernel,
    },
    "INT8DequantPerChannelFwdOp": {"int8_dequant_per_channel": INT8DequantPerChannelFwdKernel},
    "INT8DequantPerTensorFwdOp": {
        "int8_dequant_per_tensor": INT8DequantPerTensorFwdKernel,
        "int8_dequant_per_tensor_small": INT8DequantPerTensorSmallFwdKernel,
    },
    "INT8QuantPerChannelFwdOp": {"int8_quant_per_channel_fwd": INT8QuantPerChannelFwdKernel},
    "INT8QuantPerTensorFwdOp": {"int8_quant_per_tensor_fwd": INT8QuantPerTensorFwdKernel},
    "INT8QuantPerTokenGroupFwdOp": {
        "int8_quant_per_block_fwd": INT8QuantPerBlockFwdKernel,
        "int8_quant_per_block_shifted_fwd": INT8QuantPerBlockShiftedFwdKernel,
    },
    "SmoothQuantFwdOp": {"smooth_quant_fwd": SmoothQuantFwdKernel},
}
