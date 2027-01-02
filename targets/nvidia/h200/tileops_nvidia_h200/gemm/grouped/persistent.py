"""The persistent kernel behind ``GroupedGEMMFwdOp``'s four layouts."""

import torch

from tileops._kernels.kernel_base import Entry
from tileops.contracts.gemm import (
    GroupedGEMMCall,
    GroupedGEMMFwdInterface,
)
from tileops_nvidia_h200.gemm.grouped.general import grouped_gemm_entry
from tileops_nvidia_h200.gemm.persistent.heuristics import GEMMType
from tileops_nvidia_h200.gemm.persistent.template import GEMMTemplate
from tileops_nvidia_h200.gemm.persistent.wrapper import TemplateKernel

__all__ = ["GroupedGEMMPersistentKernel"]


class GroupedGEMMPersistentKernel(TemplateKernel, GroupedGEMMFwdInterface):
    """``GroupedGEMMFwdOp``'s NT / NN / TN / TT on the SM90 GEMM template.

    NT / NN run ``M_GROUPED_TIGHT_PSUM`` with ``batch_offsets`` as group starts; TN / TT
    run ``K_GROUPED_CONTIGUOUS`` with ``batch_sizes``.

    Claims bf16 or fp16 operands whose TMA-addressed extents are multiples of 8;
    ``GroupedGEMMKernel`` covers the rest.
    """

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: GroupedGEMMCall) -> str | None:
        if call.dtype not in (torch.bfloat16, torch.float16):
            return f"requires float16 or bfloat16, got {call.dtype}"
        # ``call.n`` is a's non-group extent, ``call.k`` b's; TT also strides b by numel.
        extents = [call.n, call.k]
        if call.transpose_a and call.transpose_b:
            extents.append(call.numel)
        if any(extent % 8 for extent in extents):
            return f"requires extents {extents} multiples of 8"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GroupedGEMMCall) -> Entry:
        return grouped_gemm_entry(cls, call)

    def __init__(
        self,
        batch_sum: int,
        batch_count: int,
        n: int,
        k: int,
        dtype: torch.dtype = torch.float16,
        transpose_a: bool = False,
        transpose_b: bool = True,
        *,
        device_index: int | None = None,
    ) -> None:
        """Bind the layout and the extents; the template's tile comes from the config."""
        super().__init__(device_index=device_index)
        self.batch_sum, self.batch_count, self.n, self.k = batch_sum, batch_count, n, k
        self.dtype = dtype
        self.transpose_a = transpose_a
        self.transpose_b = transpose_b
        self.init_config()
        self.program(self._template)

    def _template(self, cfg: dict) -> GEMMTemplate:
        """The template of config *cfg* for this layout."""
        gemm_type = (
            GEMMType.K_GROUPED_CONTIGUOUS if self.transpose_a else GEMMType.M_GROUPED_TIGHT_PSUM
        )
        # A K-grouped call's M is ``n``, fixed here: compiling it in turns the tile
        # decode's divisions by the M-tile count into multiplies.
        return GEMMTemplate(
            gemm_type,
            num_groups=self.batch_count,
            device_index=self.device_index,
            static_dims="mnk" if self.transpose_a else "nk",
            group_starts=not self.transpose_a,
            config=cfg,
        )

    def _template_call(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        batch_sizes: torch.Tensor,
        batch_offsets: torch.Tensor,
    ) -> tuple[tuple, dict]:
        if self.transpose_a:
            # a [batch_sum, M] and b [batch_sum, N] or [N, batch_sum]: the groups split K.
            b_logical = b if self.transpose_b else b.transpose(0, 1)
            return (a.transpose(0, 1), b_logical), {"grouped_layout": batch_sizes}
        b_logical = b if self.transpose_b else b.transpose(1, 2)
        return (a, b_logical), {"grouped_layout": batch_offsets}

    def _tuning_call(self, device: "torch.device | str | None") -> tuple[tuple, dict]:
        """Rows split as evenly as the groups allow."""
        sizes = [
            self.batch_sum // self.batch_count + (g < self.batch_sum % self.batch_count)
            for g in range(self.batch_count)
        ]
        offsets = [sum(sizes[:g]) for g in range(self.batch_count)]
        if self.transpose_a:
            a_shape = (self.batch_sum, self.n)
            b_shape = (self.k, self.batch_sum) if self.transpose_b else (self.batch_sum, self.k)
        else:
            a_shape = (self.batch_sum, self.k)
            b_shape = (self.batch_count, self.n, self.k)
            if not self.transpose_b:
                b_shape = (self.batch_count, self.k, self.n)
        a = torch.randn(a_shape, dtype=self.dtype, device=device)
        b = torch.randn(b_shape, dtype=self.dtype, device=device)
        layout = [torch.tensor(v, dtype=torch.int32, device=device) for v in (sizes, offsets)]
        return (a, b, *layout), {}

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        batch_sizes: torch.Tensor,
        batch_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """One GEMM per group, packed along rows (NT / NN) or along K (TN / TT)."""
        return self._launch(a, b, batch_sizes, batch_offsets)
