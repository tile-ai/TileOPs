"""The reduction kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.reduction.argreduce import (
    ArgreduceClusterKernel,
    ArgreduceKernel,
    ArgreduceSplitKernel,
    ArgreduceStridedKernel,
)
from tileops_nvidia_h200.reduction.cumulative import (
    CumsumClusterScanKernel,
    CumulativeKernel,
    CumulativeParallelScanKernel,
    CumulativeRowScanKernel,
)
from tileops_nvidia_h200.reduction.logical_reduce import (
    CountNonzeroEdgeTwoPassKernel,
    LogicalReduceEdgeFusedKernel,
    LogicalReduceEdgeTwoPassKernel,
    LogicalReduceKernel,
)
from tileops_nvidia_h200.reduction.logsumexp import (
    LogSumExpEdgeSplitKernel,
    LogSumExpKernel,
    LogSumExpSplitKernel,
    LogSumExpStreamingKernel,
)
from tileops_nvidia_h200.reduction.reduce import (
    ReduceEdgeKernel,
    ReduceFoldKernel,
    ReduceKernel,
    ReduceLeadingKernel,
    ReduceMiddleMeanKernel,
    ReduceProdKernel,
    WelfordEdgeKernel,
    WelfordReduceKernel,
)
from tileops_nvidia_h200.reduction.softmax import (
    SoftmaxKernel,
    SoftmaxSplitKernel,
    SoftmaxStreamingKernel,
)
from tileops_nvidia_h200.reduction.softmax_on_chip import (
    SoftmaxClusterSplitKernel,
    SoftmaxOnChipKernel,
)
from tileops_nvidia_h200.reduction.softmax_warp_rows import SoftmaxWarpRowsKernel
from tileops_nvidia_h200.reduction.vector_norm import VectorNormEdgeKernel, VectorNormKernel

__all__ = ["KERNELS"]

REDUCE = {
    "reduce_fold": ReduceFoldKernel,
    "reduce": ReduceKernel,
    "reduce_leading": ReduceLeadingKernel,
    "reduce_edge": ReduceEdgeKernel,
}

ARGREDUCE = {
    "argreduce": ArgreduceKernel,
    "argreduce_cluster": ArgreduceClusterKernel,
    "argreduce_split": ArgreduceSplitKernel,
    "argreduce_strided": ArgreduceStridedKernel,
}

LOGICAL_REDUCE = {
    "logical_reduce_edge_fused": LogicalReduceEdgeFusedKernel,
    "logical_reduce_edge_two_pass": LogicalReduceEdgeTwoPassKernel,
    "logical_reduce": LogicalReduceKernel,
}

SOFTMAX = {
    "softmax_split": SoftmaxSplitKernel,
    "softmax_cluster_split": SoftmaxClusterSplitKernel,
    "softmax_streaming": SoftmaxStreamingKernel,
    "softmax_on_chip": SoftmaxOnChipKernel,
    "softmax_warp_rows": SoftmaxWarpRowsKernel,
    "softmax_fwd": SoftmaxKernel,
}

WELFORD_REDUCE = {
    "reduce_welford": WelfordReduceKernel,
    "reduce_welford_edge": WelfordEdgeKernel,
}

KERNELS = {
    "AllFwdOp": LOGICAL_REDUCE,
    "AmaxFwdOp": REDUCE,
    "AminFwdOp": REDUCE,
    "AnyFwdOp": LOGICAL_REDUCE,
    "ArgmaxFwdOp": ARGREDUCE,
    "ArgminFwdOp": ARGREDUCE,
    "CountNonzeroFwdOp": {
        "logical_reduce_edge_fused": LogicalReduceEdgeFusedKernel,
        "logical_reduce_edge_two_pass": CountNonzeroEdgeTwoPassKernel,
        "logical_reduce": LogicalReduceKernel,
    },
    "CumprodFwdOp": {
        "cumulative_row_scan": CumulativeRowScanKernel,
        "cumulative_parallel_scan": CumulativeParallelScanKernel,
        "cumulative_fwd": CumulativeKernel,
    },
    "CumsumFwdOp": {
        "cumsum_cluster_scan": CumsumClusterScanKernel,
        "cumulative_row_scan": CumulativeRowScanKernel,
        "cumulative_parallel_scan": CumulativeParallelScanKernel,
        "cumulative_fwd": CumulativeKernel,
    },
    "LogSoftmaxFwdOp": SOFTMAX,
    "LogSumExpFwdOp": {
        "logsumexp_edge_split": LogSumExpEdgeSplitKernel,
        "logsumexp_streaming": LogSumExpStreamingKernel,
        "logsumexp_split": LogSumExpSplitKernel,
        "logsumexp_fwd": LogSumExpKernel,
    },
    "MeanFwdOp": {
        **REDUCE,
        "reduce_middle_mean": ReduceMiddleMeanKernel,
    },
    "ProdFwdOp": {
        "reduce_fold": ReduceFoldKernel,
        "reduce_prod": ReduceProdKernel,
        "reduce_leading": ReduceLeadingKernel,
    },
    "SoftmaxFwdOp": SOFTMAX,
    "StdFwdOp": WELFORD_REDUCE,
    "SumFwdOp": REDUCE,
    "VarFwdOp": WELFORD_REDUCE,
    "VarMeanFwdOp": WELFORD_REDUCE,
    "VectorNormFwdOp": {
        "vector_norm_fold": ReduceFoldKernel,
        "vector_norm": VectorNormKernel,
        "vector_norm_edge": VectorNormEdgeKernel,
    },
}
