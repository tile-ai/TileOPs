"""Call workloads of the linear_attention family."""

from workloads.linear_attention.deltanet import (
    DeltaNetChunkwiseCall,
    DeltaNetDecodeCall,
    DeltaNetFwdCall,
)
from workloads.linear_attention.gdn import GDNFwdCall
from workloads.linear_attention.gla import GLAChunkwiseCall, GLADecodeCall, GLAFwdCall
from workloads.linear_attention.kda import KDAFwdCall

WORKLOADS = {
    "DeltaNetFwdOp": DeltaNetFwdCall,
    "DeltaNetChunkFwdOp": DeltaNetChunkwiseCall,
    "DeltaNetChunkBwdOp": DeltaNetChunkwiseCall,
    "DeltaNetRecurrentFwdOp": DeltaNetDecodeCall,
    "GDNFwdOp": GDNFwdCall,
    "GLAChunkFwdOp": GLAChunkwiseCall,
    "GLAChunkBwdOp": GLAChunkwiseCall,
    "GLAFwdOp": GLAFwdCall,
    "GLARecurrentFwdOp": GLADecodeCall,
    "KDAFwdOp": KDAFwdCall,
}
