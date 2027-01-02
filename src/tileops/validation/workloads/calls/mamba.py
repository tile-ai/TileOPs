"""Call workloads of the mamba family."""

from tileops.validation.workloads.mamba import (
    CausalConv1dFwdCall,
    CausalConv1dUpdateFwdCall,
    Mamba2FwdCall,
    SelectiveScanFwdCall,
    SSDDecodeFwdCall,
)

WORKLOADS = {
    "CausalConv1dFwdOp": CausalConv1dFwdCall,
    "CausalConv1dUpdateFwdOp": CausalConv1dUpdateFwdCall,
    "SSDRecurrentFwdOp": SSDDecodeFwdCall,
    "Mamba2FwdOp": Mamba2FwdCall,
    "SelectiveScanFwdOp": SelectiveScanFwdCall,
}
