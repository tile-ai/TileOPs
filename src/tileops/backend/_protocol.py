"""What crosses the boundary between TileOPs and a backend. Types only."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Final, Union

import torch

# One call's result. A purely mutating op returns ``None``: ``torch.library.custom_op``
# cannot express a return value aliasing an input.
KernelResult = Union[torch.Tensor, tuple[torch.Tensor, ...], None]  # noqa: UP007 -- released alias kind
# Called ``build_kernel(*inputs, **params)`` as the ``tileops.backend`` docstring states.
# Both lists are per-op, which the type system cannot express, hence ``...``.
BuildKernel = Callable[..., Callable[..., KernelResult]]
# A kernel package's kernels for one op, by key, as ``register_kernels`` states.
LoadKernels = Callable[[], Mapping[str, type]]
# Whether the target's kernels are written for this kind of device; returns ``False``, never
# raises. ``build_kernel`` decides per call.
DetectFn = Callable[[torch.device], bool]


@dataclasses.dataclass(frozen=True, kw_only=True)
class DeviceFacts:
    """What kernel selection reads about one device. A backend's ``ReadDeviceFacts`` returns it."""

    # Compared with ``supported_archs`` of the same device type. CUDA: ``major * 10 + minor``;
    # another device type: as its backend documents.
    arch: int
    # Compute units: streaming multiprocessors on CUDA.
    sm_count: int
    # Shared memory one block may take after opting in, in bytes.
    smem_budget: int


# Called with a device of the type it was registered for, its index filled in where torch
# numbers that type's devices; a ``cpu`` device may carry none. Read on a dispatch miss,
# when selection first reads a fact of a call on that device.
ReadDeviceFacts = Callable[[torch.device], DeviceFacts]


@dataclasses.dataclass(frozen=True, kw_only=True)
class TensorSpec:
    """What one tensor is, without the tensor. Handed to ``build_kernel``."""

    device: torch.device
    dtype: torch.dtype
    shape: tuple[int, ...]

    @staticmethod
    def of(tensor: torch.Tensor) -> TensorSpec:
        """Describe *tensor*."""
        return TensorSpec(device=tensor.device, dtype=tensor.dtype, shape=tuple(tensor.shape))


class _Builtin:
    """The type of :data:`BUILTIN`. One instance, compared by identity."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "BUILTIN"


# Selects the default kernel package whatever is installed; not a target name.
BUILTIN: Final = _Builtin()

# What ``target=`` and the process default accept.
Target = Union[str, _Builtin, None]  # noqa: UP007 -- released alias kind
