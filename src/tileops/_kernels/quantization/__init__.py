"""Quantization and dequantization kernels and their call records."""

from tileops._kernels.quantization.call_spec import (
    DequantizeCall,
    FP4QuantCall,
    FP4QuantFwdInterface,
    FP8QuantCall,
    FP8QuantFwdInterface,
    FP8QuantPerBlockFwdInterface,
    INT4QuantPerGroupFwdInterface,
    INT8DequantPerBlockFwdInterface,
    INT8DequantPerChannelFwdInterface,
    INT8DequantPerTensorFwdInterface,
    INT8QuantPerBlockFwdInterface,
    INT8QuantPerChannelFwdInterface,
    INT8QuantPerTensorFwdInterface,
    QuantizeCall,
    SmoothQuantFwdInterface,
)
from tileops._kernels.quantization.fp4_quant import FP4QuantKernel
from tileops._kernels.quantization.fp8_quant import FP8QuantKernel
from tileops._kernels.quantization.fp8_quant_per_block import (
    FP8QuantPerBlockFwdKernel,
    FP8QuantPerBlockUnalignedFwdKernel,
)
from tileops._kernels.quantization.group_quant import (
    e2m1_scale_exponent,
    e2m1_value,
    exponent_scale,
    ue8m0_scale_exponent,
)
from tileops._kernels.quantization.int4_quant_per_group import (
    INT4QuantPerGroupFwdKernel,
    INT4QuantPerGroupRowFwdKernel,
)
from tileops._kernels.quantization.int8_dequant import (
    INT8DequantPerBlockFwdKernel,
    INT8DequantPerBlockSmallFwdKernel,
    INT8DequantPerChannelFwdKernel,
    INT8DequantPerTensorFwdKernel,
    INT8DequantPerTensorSmallFwdKernel,
)
from tileops._kernels.quantization.int8_quant_per_block import (
    INT8QuantPerBlockFwdKernel,
    INT8QuantPerBlockShiftedFwdKernel,
)
from tileops._kernels.quantization.int8_quant_per_channel import (
    INT8QuantPerChannelFwdKernel,
    SmoothQuantFwdKernel,
)
from tileops._kernels.quantization.int8_quant_per_tensor import INT8QuantPerTensorFwdKernel

__all__ = [
    "DequantizeCall",
    "FP4QuantCall",
    "FP4QuantFwdInterface",
    "FP4QuantKernel",
    "FP8QuantCall",
    "FP8QuantFwdInterface",
    "FP8QuantKernel",
    "FP8QuantPerBlockFwdInterface",
    "FP8QuantPerBlockFwdKernel",
    "FP8QuantPerBlockUnalignedFwdKernel",
    "INT4QuantPerGroupFwdInterface",
    "INT4QuantPerGroupFwdKernel",
    "INT4QuantPerGroupRowFwdKernel",
    "INT8DequantPerBlockFwdInterface",
    "INT8DequantPerBlockFwdKernel",
    "INT8DequantPerBlockSmallFwdKernel",
    "INT8DequantPerChannelFwdInterface",
    "INT8DequantPerChannelFwdKernel",
    "INT8DequantPerTensorFwdInterface",
    "INT8DequantPerTensorFwdKernel",
    "INT8DequantPerTensorSmallFwdKernel",
    "INT8QuantPerBlockFwdInterface",
    "INT8QuantPerBlockFwdKernel",
    "INT8QuantPerBlockShiftedFwdKernel",
    "INT8QuantPerChannelFwdInterface",
    "INT8QuantPerChannelFwdKernel",
    "INT8QuantPerTensorFwdInterface",
    "INT8QuantPerTensorFwdKernel",
    "QuantizeCall",
    "SmoothQuantFwdInterface",
    "SmoothQuantFwdKernel",
    "e2m1_scale_exponent",
    "e2m1_value",
    "exponent_scale",
    "ue8m0_scale_exponent",
]
