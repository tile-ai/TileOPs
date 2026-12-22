"""Shared skeleton of the M-grouped GEMMs whose operands carry block scales."""

from typing import ClassVar

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._ops.moe.contracts import ContiguousLayoutSpec, MaskedLayoutSpec, layout_call_fields
from tileops._ops.moe.staged import MoELayoutRowsRoofline
from tileops._ops.op_base import Op
from tileops.backend import Target


class _ScaledGroupedGEMMOp(MoELayoutRowsRoofline, Op):
    """One block-scaled GEMM per expert over its rows; a subclass names its call record."""

    # FLOPs are contractions on the fp8 activations, priced on tensor cores.
    contraction_dtype_from: ClassVar[str] = "a"

    def __init__(
        self,
        layout: ContiguousLayoutSpec | MaskedLayoutSpec,
        *,
        target: Target = None,
    ) -> None:
        """Fix the expert layout.

        Args:
            layout: The masked slab capacity ``max_m`` each expert's rows are padded to, or
                the packing and metadata of contiguous expert rows.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.layout = layout
        super().__init__(target=target)

    def _grouped_call(
        self, a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor
    ) -> dict[str, object]:
        """The fields of the call record beyond the device and the layout."""
        raise NotImplementedError

    def _run(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
        **kernel_args: object,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run the kernel of this call on the operands, its scales contiguous, passing it
        *kernel_args*."""
        a_scale, b_scale = a_scale.contiguous(), b_scale.contiguous()
        ((interface, contract),) = self.interfaces.items()
        call_type: type[CallSpec] = contract.request
        kernel = self.kernel_for(
            interface,
            lambda: call_type(
                device=a.device,
                **layout_call_fields(self.layout),
                **self._grouped_call(a, a_scale, b, b_scale),
            ),
        )
        return kernel(a, a_scale, b, b_scale, layout_metadata, **kernel_args)
