"""Call workloads of the sampling family."""

from tileops.validation.workloads.sampling import (
    ChainSpeculativeSamplingWorkload,
    MinPMaskWorkload,
    SamplingFromProbsWorkload,
    TopKTopPMaskWorkload,
)

WORKLOADS = {
    "ChainSpeculativeSamplingFwdOp": ChainSpeculativeSamplingWorkload,
    "MinPMaskFwdOp": MinPMaskWorkload,
    "SamplingFromProbsFwdOp": SamplingFromProbsWorkload,
    "TopKTopPMaskFwdOp": TopKTopPMaskWorkload,
}
