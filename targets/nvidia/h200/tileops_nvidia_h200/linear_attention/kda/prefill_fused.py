"""Kimi Delta Attention (KDA) prefill with the chunk step and the scan in one CTA."""

import torch

from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.linear_attention import (
    KDACall,
    KDAFwdInterface,
)
from tileops_nvidia_h200.linear_attention.chunk_plan import CHUNK_SIZE, packed_offsets
from tileops_nvidia_h200.linear_attention.chunk_prefill import referenced_form
from tileops_nvidia_h200.linear_attention.kda.fused_program import fused_chunk_program
from tileops_nvidia_h200.linear_attention.kda.prefill import (
    KDAChunkPrefillFwdKernel,
    prefill_refusal,
)

__all__ = ["KDAFusedPrefillFwdKernel"]


class KDAFusedPrefillFwdKernel(Kernel, KDAFwdInterface):
    """Prefill that keeps a chunk's whole step inside one CTA.

    The chunk-local work and the recurrence share a block, so the WY vectors,
    the gated query and key and the intra-chunk attention never reach global
    memory. The launch is one block per (sequence, value head). ``q``, ``k``, ``v``, ``g``
    and ``beta`` are read packed.
    """

    supported_archs: list[int] = [89, 90]
    preferred_over = frozenset({"kda_chunk_prefill"})

    @classmethod
    def refusal(cls, call: KDACall) -> str | None:
        """Why this kernel does not serve *call*, or ``None`` when it does."""
        reason = prefill_refusal(call)
        if reason is not None:
            return reason
        if call.gate_in_kernel:
            return "raw gates use chunk-parallel preparation"
        # This CTA prepares each of its sequence's chunks on the walk's serial chain, which the
        # SM90 chunk-parallel path prepares at once. Outside FP32's exponent range that path
        # takes several launches, so this one launch is shorter only at about one chunk a
        # sequence in one wave. The average is the only length a packed call states here.
        if call.arch == 90 and KDAChunkPrefillFwdKernel.refusal(call) is None:
            if referenced_form(call):
                return "on SM90 serves only given gates outside FP32's exponent range"
            one_chunk = call.batch * call.seq_len <= call.sequences * CHUNK_SIZE
            one_wave = call.sequences * call.value_heads <= call.sm_count
            if not (one_chunk and one_wave):
                return (
                    f"on SM90 serves at most {CHUNK_SIZE} tokens a sequence on average in at "
                    f"most {call.sm_count} (sequence, value head) blocks"
                )
        # A CTA per (sequence, value head) pays off only while those cover most SMs; a
        # compact 128-wide SM89 CTA fills one SM's shared memory.
        blocks = call.sequences * call.value_heads
        wanted = call.sm_count if call.arch == 89 and call.dim_k == 128 else call.sm_count * 3 // 4
        if blocks < wanted:
            return f"fuses the scan into {blocks} blocks, fewer than the {wanted} it needs"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: KDACall) -> Entry:
        identity = (
            call.batch,
            call.seq_len,
            call.sequences,
            call.heads,
            call.value_heads,
            call.dim_k,
            call.dim_v,
            call.scale,
            call.l2norm,
            call.dtype,
            call.device_index,
            call.arch == 89 and call.dim_k == 128,
            call.state_v_first,
            call.pooled,
        )
        return identity, lambda: cls(call)

    def __init__(self, call: KDACall) -> None:
        """Hold the call facts the fused program is built from."""
        super().__init__(device_index=call.device_index)
        # A compact 128-wide SM89 CTA fills one SM's shared memory.
        self.compact = call.arch == 89 and call.dim_k == 128
        self.scale = call.scale
        self.l2norm = call.l2norm
        self.dtype = call.dtype
        self.state_v_first = call.state_v_first
        self.pooled = call.pooled

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run every chunk inside its own CTA; see the interface for the tensors."""
        del cu_seqlens_cpu, A_log, dt_bias, num_accepted_tokens
        self._require_devices(q=q, k=k, v=v, g=g, beta=beta)
        q, k, v, g, beta = (tensor.contiguous() for tensor in (q, k, v, g, beta))
        batch, seq_len = q.shape[:2]
        H, K = q.shape[2], q.shape[3]
        HV, V = v.shape[2], v.shape[3]
        total = batch * seq_len
        offsets = packed_offsets(batch, seq_len, cu_seqlens, q.device)
        num_seqs = offsets.numel() - 1

        qf = q.reshape(1, total, H, K)
        kf = k.reshape(1, total, H, K)
        vf = v.reshape(1, total, HV, V)
        gf = g.reshape(1, total, HV, K)
        bf = beta.reshape(1, total, HV)
        # A square state: the zero state is the same in either layout.
        state = (
            torch.zeros(num_seqs, HV, K, V, dtype=torch.float32, device=q.device)
            if initial_state is None
            else initial_state
        )
        program = self.program(self._launcher, H, HV, K, V, total, num_seqs)
        if self.pooled:
            # The pool is advanced in place and returned as the final state.
            o = program(qf, kf, vf, gf, bf, state, offsets, state_indices)
            return o.reshape(batch, seq_len, HV, V), state
        o, final_state = program(qf, kf, vf, gf, bf, state, offsets)
        return o.reshape(batch, seq_len, HV, V), final_state

    def _launcher(self, cfg: dict, H: int, HV: int, K: int, V: int, total: int, num_seqs: int):
        """The fused program of one launch over *total* packed tokens in *num_seqs* sequences."""
        return fused_chunk_program(
            H,
            HV,
            K,
            V,
            CHUNK_SIZE,
            self.dtype_str,
            self.scale,
            self.l2norm,
            total,
            num_seqs,
            compact=self.compact,
            pooled=self.pooled,
            state_v_first=self.state_v_first,
        )
