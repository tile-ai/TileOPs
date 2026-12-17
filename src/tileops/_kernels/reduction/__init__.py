# Copyright (c) Tile-AI. All rights reserved.
"""Reduction kernels, one module per sub-category."""

from tileops._kernels.reduction.argreduce import (
    ArgreduceClusterKernel,
    ArgreduceKernel,
    ArgreduceSplitKernel,
    ArgreduceStridedKernel,
)
from tileops._kernels.reduction.cumulative import (
    CumsumClusterScanKernel,
    CumulativeKernel,
    CumulativeParallelScanKernel,
    CumulativeRowScanKernel,
)
from tileops._kernels.reduction.logical_reduce import (
    CountNonzeroEdgeTwoPassKernel,
    LogicalReduceEdgeFusedKernel,
    LogicalReduceEdgeTwoPassKernel,
    LogicalReduceKernel,
)
from tileops._kernels.reduction.logsumexp import (
    LogSumExpEdgeSplitKernel,
    LogSumExpKernel,
    LogSumExpSplitKernel,
    LogSumExpStreamingKernel,
)
from tileops._kernels.reduction.reduce import (
    ReduceEdgeKernel,
    ReduceFoldKernel,
    ReduceKernel,
    ReduceLeadingKernel,
    ReduceMiddleMeanKernel,
    ReduceProdKernel,
    WelfordEdgeKernel,
    WelfordReduceKernel,
)
from tileops._kernels.reduction.softmax import (
    SoftmaxKernel,
    SoftmaxSplitKernel,
    SoftmaxStreamingKernel,
)
from tileops._kernels.reduction.softmax_on_chip import (
    SoftmaxClusterSplitKernel,
    SoftmaxOnChipKernel,
)
from tileops._kernels.reduction.softmax_warp_rows import SoftmaxWarpRowsKernel
from tileops._kernels.reduction.vector_norm import VectorNormEdgeKernel, VectorNormKernel

__all__: list[str] = [
    "ArgreduceClusterKernel",
    "ArgreduceKernel",
    "ArgreduceSplitKernel",
    "ArgreduceStridedKernel",
    "CountNonzeroEdgeTwoPassKernel",
    "CumsumClusterScanKernel",
    "CumulativeKernel",
    "CumulativeParallelScanKernel",
    "CumulativeRowScanKernel",
    "LogSumExpEdgeSplitKernel",
    "LogSumExpKernel",
    "LogSumExpSplitKernel",
    "LogSumExpStreamingKernel",
    "LogicalReduceEdgeFusedKernel",
    "LogicalReduceEdgeTwoPassKernel",
    "LogicalReduceKernel",
    "ReduceEdgeKernel",
    "ReduceFoldKernel",
    "ReduceKernel",
    "ReduceLeadingKernel",
    "ReduceMiddleMeanKernel",
    "ReduceProdKernel",
    "SoftmaxClusterSplitKernel",
    "SoftmaxKernel",
    "SoftmaxOnChipKernel",
    "SoftmaxSplitKernel",
    "SoftmaxStreamingKernel",
    "SoftmaxWarpRowsKernel",
    "VectorNormEdgeKernel",
    "VectorNormKernel",
    "WelfordEdgeKernel",
    "WelfordReduceKernel",
]
