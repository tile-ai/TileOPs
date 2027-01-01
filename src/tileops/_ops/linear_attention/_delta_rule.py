"""Shared forward of the gated delta-rule inference ops (GDN, KDA)."""

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._ops.op_base import Op


class _GatedDeltaRuleFwdOp(Op):
    """Prefill-or-decode forward over a state pool; a subclass names its call record."""

    contraction_dtype_from = "q"

    def roofline_written_bytes(self) -> dict[str, int]:
        from tileops._perf.formulas import delta_rule_writes

        return delta_rule_writes(self.last_call)

    def _delta_call(
        self, sequences: int, dt_bias: torch.Tensor | None, **facts: object
    ) -> CallSpec:
        """The call record from the facts both ops share, the sequence count and ``dt_bias``."""
        raise NotImplementedError

    def _run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        state_indices: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
        *,
        slot_stride: int = 0,
        has_initial_state: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = initial_state
        if state is not None and not slot_stride:
            state = state.contiguous()
        inputs = (q, k, v, g, beta, state) + tuple(
            tensor.contiguous() if tensor is not None else None
            for tensor in (
                cu_seqlens,
                cu_seqlens_cpu,
                A_log,
                dt_bias,
                state_indices,
                num_accepted_tokens,
            )
        )
        if out is not None or has_initial_state is not None:
            inputs += (out,)
        if has_initial_state is not None:
            inputs += (has_initial_state.contiguous(),)
        kernel = self._delta_kernel(
            q,
            v,
            initial_state,
            cu_seqlens,
            dt_bias,
            state_indices,
            num_accepted_tokens,
            slot_stride,
        )
        o, final_state = kernel(*inputs)
        if state_indices is not None and final_state is not initial_state:
            # A strided pool was advanced as a contiguous copy; the call updates the caller's.
            initial_state.copy_(final_state)
            final_state = initial_state
        return o, final_state

    def _delta_kernel(
        self,
        q,
        v,
        initial_state,
        cu_seqlens,
        dt_bias,
        state_indices,
        num_accepted_tokens,
        slot_stride,
    ):
        """Resolve the same kernel for a single call and for each half of a mixed call."""
        batch, seq_len, heads, dim_k = q.shape
        value_heads, dim_v = v.shape[2:]
        (interface,) = self.interfaces
        return self.kernel_for(
            interface,
            lambda: self._delta_call(
                batch if cu_seqlens is None else cu_seqlens.numel() - 1,
                dt_bias,
                batch=batch,
                seq_len=seq_len,
                heads=heads,
                value_heads=value_heads,
                dim_k=dim_k,
                dim_v=dim_v,
                dtype=q.dtype,
                scale=self.scale if self.scale is not None else dim_k**-0.5,
                has_initial_state=initial_state is not None,
                varlen=cu_seqlens is not None,
                state_v_first=self.state_v_first,
                l2norm=self.use_qk_l2norm_in_kernel,
                gate_in_kernel=self.use_gate_in_kernel,
                beta_sigmoid=self.use_beta_sigmoid_in_kernel,
                allow_neg_eigval=self.allow_neg_eigval,
                pooled=state_indices is not None,
                rollback=num_accepted_tokens is not None,
                drafts=0 if num_accepted_tokens is None else state_indices.shape[1],
                device=q.device,
                **({"slot_stride": slot_stride} if slot_stride else {}),
            ),
        )
