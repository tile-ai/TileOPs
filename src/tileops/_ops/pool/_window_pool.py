"""Shared forward of the sliding-window pooling ops (average and max)."""

from typing import ClassVar

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._ops._spatial import per_axis_values
from tileops._ops.op_base import Op


class _WindowPoolFwdOpBase(Op):
    """Pools ``ndim`` spatial axes with a window; a subclass names its call record and the
    fields its window adds."""

    ndim: ClassVar[int]
    _call_type: ClassVar[type[CallSpec]]

    def _window_fields(self, ndim: int) -> dict[str, object]:
        """The call fields beyond the extents, window, stride and padding."""
        raise NotImplementedError

    def _pool(self, input: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        input = input.contiguous()
        n, c_in, *in_dims = input.shape
        (interface,) = self.interfaces

        def call() -> CallSpec:
            nd = self.ndim
            window = per_axis_values(self.kernel_size, nd)
            return self._call_type(
                n=n,
                c_in=c_in,
                size=tuple(in_dims),
                window=window,
                stride=window if self.stride is None else per_axis_values(self.stride, nd),
                pad=per_axis_values(self.padding, nd),
                dtype=input.dtype,
                device=input.device,
                **self._window_fields(nd),
            )

        return self.kernel_for(interface, call)(input)
