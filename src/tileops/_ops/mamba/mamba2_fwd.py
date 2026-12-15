"""Mamba-2 end-to-end SSD forward operator.

Runs five kernels in order:
  1. SSDChunkCumsumFwdKernel     — dt preprocessing + dA cumulative sum
  2. SSDChunkCouplingKernel      — causal C@B coupling matrix per chunk and group
  3. SSDChunkStateFwdKernel      — per-chunk SSM state computation
  4. SSDStatePassingFwdKernel    — inter-chunk recurrent state scan
  5. SSDChunkScanFwdKernel       — final output scan

SSDStatePassingFwdKernel scans the chunk states flattened to (B, C, H, P*N). cb holds only the
C@B term; SSDChunkScanFwdKernel applies the decay exp(dA[l] - dA[s]) * dt[s] itself.
"""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.mamba import (
    SSDChunkCouplingCall,
    SSDChunkCouplingFwdInterface,
    SSDChunkCouplingKernel,
    SSDChunkCumsumCall,
    SSDChunkCumsumFwdInterface,
    SSDChunkCumsumFwdKernel,
    SSDChunkScanCall,
    SSDChunkScanFwdInterface,
    SSDChunkScanFwdKernel,
    SSDChunkStateCall,
    SSDChunkStateFwdInterface,
    SSDChunkStateFwdKernel,
    SSDStatePassingCall,
    SSDStatePassingFwdInterface,
    SSDStatePassingFwdKernel,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["Mamba2FwdOp"]


class Mamba2FwdOp(Op):
    """Mamba-2 State-Space Dual (SSD) full forward pass operator.

    Runs SSDChunkCumsum → SSDChunkCoupling → SSDChunkState → SSDStatePassing → SSDChunkScan
    as a single callable whose interface matches mamba_chunk_scan_combined from
    the official mamba_ssm library, except that ``final_states`` is always returned.
    """

    contraction_dtype_from = "x"

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "ssd_chunk_cumsum_fwd": SSDChunkCumsumFwdKernel,
        "ssd_chunk_coupling": SSDChunkCouplingKernel,
        "ssd_chunk_state_fwd": SSDChunkStateFwdKernel,
        "ssd_state_passing_fwd": SSDStatePassingFwdKernel,
        "ssd_chunk_scan_fwd": SSDChunkScanFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "ssd_chunk_cumsum_fwd": SSDChunkCumsumFwdInterface,
        "ssd_chunk_coupling": SSDChunkCouplingFwdInterface,
        "ssd_chunk_state_fwd": SSDChunkStateFwdInterface,
        "ssd_state_passing_fwd": SSDStatePassingFwdInterface,
        "ssd_chunk_scan_fwd": SSDChunkScanFwdInterface,
    }

    def __init__(
        self,
        chunk_size: int = 256,
        dt_softplus: bool = True,
        dt_limit: tuple[float, float] = (0.0, float("inf")),
        *,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            chunk_size:         Tokens per chunk (default 256).
            dt_softplus:        Apply softplus to (dt + dt_bias) before use.
            dt_limit:           (min, max) clamp of the transformed dt.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.chunk_size = chunk_size
        self.dt_softplus = dt_softplus
        self.dt_limit = dt_limit
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        dt_bias: torch.Tensor | None = None,
        initial_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the full Mamba-2 SSD forward pass.

        Args:
            x:               (batch, seqlen, n_heads, d_head)          dtype
            dt:              (batch, seqlen, n_heads)                   float32
            A:               (n_heads,)                                 float32  (log-space, ≤ 0)
            B:               (batch, seqlen, n_groups, d_state)         dtype
            C:               (batch, seqlen, n_groups, d_state)         dtype
            dt_bias:         (n_heads,) float32, optional
            initial_states:  (batch, n_heads, d_head, d_state) float32, optional

        Returns:
            y:            (batch, seqlen, n_heads, d_head)   float32
            final_states: (batch, n_heads, d_head, d_state)  float32
        """
        batch, seqlen, n_heads, d_head = x.shape
        n_groups, d_state = B.shape[2], B.shape[3]
        chunk_size = self.chunk_size
        num_chunks = seqlen // chunk_size
        x = x.contiguous()
        B = B.contiguous()
        C = C.contiguous()

        # dt_out: (B, H, C, Q) in x's dtype; dA_cumsum: (B, H, C, Q) float32.
        cumsum = self.kernel_for(
            "ssd_chunk_cumsum_fwd",
            lambda: SSDChunkCumsumCall(
                batch=batch,
                seq_len=seqlen,
                n_heads=n_heads,
                chunk_len=chunk_size,
                has_dt_bias=dt_bias is not None,
                dt_softplus=self.dt_softplus,
                dt_min=self.dt_limit[0],
                dt_max=self.dt_limit[1],
                out_dtype=x.dtype,
                device=x.device,
            ),
        )
        dt_out, dA_cumsum = cumsum(dt.contiguous(), A.contiguous(), dt_bias)

        # cb[b,c,g,l,s] = C[b,c*Q+l,g,:] @ B[b,c*Q+s,g,:]^T for s <= l, else 0.
        coupling = self.kernel_for(
            "ssd_chunk_coupling",
            lambda: SSDChunkCouplingCall(
                batch=batch,
                seq_len=seqlen,
                n_groups=n_groups,
                d_state=d_state,
                chunk_len=chunk_size,
                dtype=C.dtype,
                device=C.device,
            ),
        )
        cb = coupling(C, B)

        chunk_state = self.kernel_for(
            "ssd_chunk_state_fwd",
            lambda: SSDChunkStateCall(
                batch=batch,
                num_chunks=num_chunks,
                chunk_len=chunk_size,
                n_heads=n_heads,
                d_head=d_head,
                d_state=d_state,
                n_groups=n_groups,
                dtype=x.dtype,
                device=x.device,
            ),
        )
        chunk_states = chunk_state(x, B, dt_out, dA_cumsum)  # (B, C, H, P, N) float32

        # The state scan runs over the flattened P * N state.
        chunk_states_flat = chunk_states.reshape(batch, num_chunks, n_heads, d_head * d_state)
        # Last dA value per chunk.
        dA_chunk_cumsum = dA_cumsum[..., chunk_size - 1].contiguous()  # (B, H, C)
        init_flat = (
            None
            if initial_states is None
            else initial_states.reshape(batch, n_heads, d_head * d_state).contiguous()
        )
        state_passing = self.kernel_for(
            "ssd_state_passing_fwd",
            lambda: SSDStatePassingCall(
                batch=batch,
                num_chunks=num_chunks,
                n_heads=n_heads,
                d_state=d_head * d_state,
                has_initial_states=initial_states is not None,
                device=x.device,
            ),
        )
        prev_states_flat, final_states_flat = state_passing(
            chunk_states_flat, dA_chunk_cumsum, init_flat
        )
        prev_states = prev_states_flat.reshape(batch, num_chunks, n_heads, d_head, d_state)

        chunk_scan = self.kernel_for(
            "ssd_chunk_scan_fwd",
            lambda: SSDChunkScanCall(
                batch=batch,
                num_chunks=num_chunks,
                chunk_len=chunk_size,
                n_heads=n_heads,
                d_head=d_head,
                d_state=d_state,
                n_groups=n_groups,
                dtype=x.dtype,
                device=x.device,
            ),
        )
        y = chunk_scan(x, cb, dA_cumsum, C, prev_states, dt_out)  # (B, S, H, P) float32
        return y, final_states_flat.reshape(batch, n_heads, d_head, d_state)
