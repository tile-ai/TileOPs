"""Single-token DeltaNet inference decode."""

import torch

from tileops._kernels.kernel_base import Kernel
from tileops.contracts.linear_attention import DeltaNetCall, DeltaNetFwdInterface
from tileops_nvidia_h200.linear_attention._common import (
    StateInput,
    head_count_refusal,
    square_state_refusal,
    unsupported_refusal,
)
from tileops_nvidia_h200.linear_attention.delta_decode import decode_launch, delta_decode_tl

__all__ = ["DeltaNetDenseDecodeFwdKernel"]


class DeltaNetDenseDecodeFwdKernel(StateInput, Kernel, DeltaNetFwdInterface):
    """FP16/BF16 ungated decode with FP32 recurrent state.

    The shared delta-rule decode program is built with its gate left out, so no
    decay is read, exponentiated or multiplied into the state slice. The Q/K L2
    normalization and the starting state are build flags of the same program.
    """

    supported_archs: list[int] = [80, 89, 90]

    @classmethod
    def refusal(cls, call: DeltaNetCall) -> str | None:
        """Why this kernel does not serve *call*, or ``None`` when it does.

        One 16-bit token over a 64- or 128-wide square float32 state.
        """
        return (
            head_count_refusal(call.heads)
            or square_state_refusal(call)
            or unsupported_refusal(
                ("packed varlen", call.varlen),
                ("T other than 1", call.seq_len != 1),
                (
                    "dtype other than float16 or bfloat16",
                    call.dtype not in (torch.float16, torch.bfloat16),
                ),
            )
            or super().refusal(call)
        )

    def __init__(self, call: DeltaNetCall) -> None:
        super().__init__(device_index=call.device_index)
        self.batch = call.batch
        self.heads = call.heads
        self.dim = call.dim_k
        self.scale = call.scale
        self.dtype = call.dtype
        self.has_initial_state = call.has_initial_state
        self.l2norm = call.l2norm
        self.init_config()
        self.program(self._compile)
        device = self._build_device
        # The parameters an ungated build leaves unread are declared one element wide.
        self._unread_gate = torch.empty(1, dtype=self.dtype, device=device)
        self._unread = torch.empty(1, dtype=torch.float32, device=device)

    def _compile(self, cfg: dict):
        """The decode program in the block shape *cfg* states."""
        return delta_decode_tl(
            self.batch,
            self.heads,
            self.heads,
            self.dim,
            self.scale,
            self.dtype_str,
            gated=False,
            gate_in_kernel=False,
            beta_sigmoid=False,
            allow_neg_eigval=False,
            l2norm=self.l2norm,
            has_initial_state=self.has_initial_state,
            state_v_first=False,
            threads=cfg["threads"],
            lane_group=cfg["lane_group"],
        )()

    @property
    def default_config(self) -> dict:
        """The block shape this call's grid calls for, over a key-major state."""
        return decode_launch(self.batch, self.heads, self.dim, False, self.build_target.sm_count)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cu_seqlens, cu_seqlens_cpu
        self._require_devices(q=q, k=k, v=v, beta=beta)
        state = self._state_in(initial_state)
        return self.program(self._compile)(
            q, k, v, self._unread_gate, beta, self._unread, self._unread, state
        )
