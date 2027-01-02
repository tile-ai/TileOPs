"""Call workloads of the reduction family."""

import functools

from tileops.validation.workloads.reduction import (
    CumulativeCall,
    LogicalCall,
    ProdCall,
    ReductionCall,
)

WORKLOADS = {
    **dict.fromkeys(
        (
            "ArgmaxFwdOp",
            "ArgminFwdOp",
            "SumFwdOp",
            "MeanFwdOp",
            "AmaxFwdOp",
            "AminFwdOp",
            "StdFwdOp",
            "VarFwdOp",
            "VarMeanFwdOp",
            "SoftmaxFwdOp",
            "LogSoftmaxFwdOp",
            "LogSumExpFwdOp",
            "VectorNormFwdOp",
        ),
        ReductionCall,
    ),
    "ProdFwdOp": ProdCall,
    **dict.fromkeys(("AnyFwdOp", "AllFwdOp", "CountNonzeroFwdOp"), LogicalCall),
    "CumsumFwdOp": functools.partial(CumulativeCall, op_kind="cumsum"),
    "CumprodFwdOp": functools.partial(CumulativeCall, op_kind="cumprod"),
}
