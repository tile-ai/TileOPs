"""Shared forward of the ungated-state inference ops (DeltaNet, GLA)."""

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._ops._scale import attention_scale
from tileops._ops.op_base import Op


class StateFwdBase(Op):
    """Prefill-or-decode forward with caller-owned state; a subclass names its call record."""

    scale: float | None

    def _call(self, **facts: object) -> CallSpec:
        """The call record from the facts every subclass shares."""
        raise NotImplementedError

    def _run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the one interface the subclass declares on contiguous inputs; *gate* is the
        per-token tensor following ``v``."""
        inputs = tuple(
            None if tensor is None else tensor.contiguous()
            for tensor in (q, k, v, gate, initial_state, cu_seqlens, cu_seqlens_cpu)
        )
        batch, seq_len, heads, dim_k = q.shape
        (interface,) = self.interfaces
        return self.kernel_for(
            interface,
            lambda: self._call(
                batch=batch,
                seq_len=seq_len,
                heads=heads,
                dim_k=dim_k,
                dim_v=v.shape[-1],
                dtype=q.dtype,
                scale=attention_scale(dim_k, self.scale),
                varlen=cu_seqlens is not None,
                has_initial_state=initial_state is not None,
                num_sequences=batch if cu_seqlens is None else cu_seqlens.numel() - 1,
                device=q.device,
            ),
        )(*inputs)
