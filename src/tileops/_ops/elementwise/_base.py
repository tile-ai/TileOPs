"""Elementwise op infrastructure: umbrella bases and the shared construction parameters.

Three umbrella Op base classes, one per shape the family's kernels take:

- ``UnaryOp`` — one tensor in, the same shape out
- ``BinaryOp`` — two tensors broadcast against each other
- ``FusedGatedOp`` — one ``(M, 2N)`` tensor split into gate and value

The checks, output shapes and roofline are generated from each op's manifest
signature, which also registers its compile-boundary operators. An op normalizes
contiguity and hands the *manifest-declared* shapes to its kernel; flattening,
broadcasting and restoring the output shape are the kernel's own business. Element
type is not a construction parameter: an instance serves whichever dtype its caller
passes, one specialization per element type, built on first use.
"""

import dataclasses
from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.elementwise.call_spec import (
    BinaryElementwiseFwdInterface,
    BinaryPredicateFwdInterface,
    BroadcastCall,
    ElementwiseCall,
    FusedGatedCall,
    FusedGatedFwdInterface,
    UnaryElementwiseFwdInterface,
    UnaryPredicateFwdInterface,
)
from tileops._kernels.kernel_base import KernelInterface
from tileops._ops._signature_codegen import tensorless_device
from tileops._ops.op_base import Op
from tileops.backend import Target

# The one name every elementwise op calls its kernel through.
ELEMENTWISE = "elementwise"


def _call_with_params(op: Op, base: type, **facts: object) -> object:
    """``op._call_type`` from the call's *facts* and the manifest params ``base`` lacks."""
    own = {f.name for f in dataclasses.fields(op._call_type)} - {
        f.name for f in dataclasses.fields(base)
    }
    params = {name: value for name, value in op._manifest_params().items() if name in own}
    return op._call_type(**facts, **params)


class UnaryOp(Op):
    """Template base class for unary elementwise ops.

    A subclass sets ``kernel_types``, its dispatch keys. The element count arrives
    with the tensor, so nothing about shape is a construction parameter.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: UnaryElementwiseFwdInterface
    }
    # A subclass with construction parameters names the call record that carries them.
    _call_type: ClassVar[type[ElementwiseCall]] = ElementwiseCall

    def _call_spec(self, input: torch.Tensor) -> ElementwiseCall:
        """The call record for *input*, with the op's parameters ``_call_type`` declares."""
        return _call_with_params(
            self, ElementwiseCall, device=input.device, n_total=input.numel(), dtype=input.dtype
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Run the op on ``input``.

        Args:
            input: Input tensor of any shape.

        Returns:
            A new tensor of the shape and dtype of ``input``.
        """
        input = input.contiguous()
        return self.kernel_for(ELEMENTWISE, lambda: self._call_spec(input))(input)


class BinaryOp(Op):
    """Template base class for binary elementwise ops with broadcast.

    A subclass sets ``kernel_types``, its dispatch keys. Both operand shapes arrive
    with the tensors; the broadcast *lowering* — dim coalescing and stride synthesis —
    is the kernel's, so this class only hands the two shapes down.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: BinaryElementwiseFwdInterface
    }
    # A subclass with construction parameters names the call record that carries them.
    _call_type: ClassVar[type[BroadcastCall]] = BroadcastCall

    def _call_spec(self, input: torch.Tensor, other: torch.Tensor) -> BroadcastCall:
        """The call record for the two operands, with the op's parameters ``_call_type``
        declares."""
        return _call_with_params(
            self,
            BroadcastCall,
            device=input.device,
            a_shape=tuple(input.shape),
            b_shape=tuple(other.shape),
            dtype=input.dtype,
        )

    def forward(self, input: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        """Run the op on ``input`` and ``other``.

        Args:
            input: First operand.
            other: Second operand, broadcastable with ``input``.

        Returns:
            A new tensor of the broadcast shape of ``input`` and ``other``.
        """
        input = input.contiguous()
        other = other.contiguous()
        return self.kernel_for(ELEMENTWISE, lambda: self._call_spec(input, other))(input, other)


class FusedGatedOp(Op):
    """Template base class for fused gated elementwise ops.

    Input: ``input`` of shape (M, 2*N). gate = input[:, :N], value = input[:, N:].
    Output: y = activation(gate) * value, shape (M, N).

    A subclass sets ``kernel_types``, its one dispatch key. Both dimensions arrive with
    the tensor.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: FusedGatedFwdInterface
    }
    # A subclass with construction parameters names the call record that carries them.
    _call_type: ClassVar[type[FusedGatedCall]] = FusedGatedCall

    def _call_spec(self, input: torch.Tensor) -> FusedGatedCall:
        """The call record for *input*, with the op's parameters ``_call_type`` declares."""
        return _call_with_params(
            self,
            FusedGatedCall,
            device=input.device,
            m=input.shape[0],
            n=input.shape[1] // 2,
            dtype=input.dtype,
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Run the op on ``input``.

        Args:
            input: $[M \\times 2N]$: the gate in the first ``N`` columns, the value in the rest.

        Returns:
            A new tensor $[M \\times N]$ in the dtype of ``input``.
        """
        input = input.contiguous()
        return self.kernel_for(ELEMENTWISE, lambda: self._call_spec(input))(input)


class _GeneratorOp(Op):
    """Template base class for ops with no tensor input, whose output the params fix.

    A subclass sets ``kernel_types``, ``interfaces`` with one interface, ``_call_type`` and
    ``out_dtype``, and passes its extents to ``_generate``.
    """

    _call_type: ClassVar[type]

    def _generate(self, **extents: int) -> torch.Tensor:
        """The tensor of *extents*, in ``out_dtype`` whatever storage the kernel computes in."""
        (interface,) = self.interfaces
        kernel = self.kernel_for(
            interface,
            lambda: self._call_type(
                device=tensorless_device(self), dtype=self.out_dtype, **extents
            ),
        )
        out = kernel()
        return out if out.dtype == self.out_dtype else out.to(self.out_dtype)


# Intermediate (private) base classes shared by leaf op modules


class _UnaryPredicateOp(UnaryOp):
    """Shared base for the unary ops with a bool result; each leaf declares ``kernel_types``."""

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: UnaryPredicateFwdInterface
    }


class _BinaryPredicateOp(BinaryOp):
    """Shared base for the broadcasting binary ops with a bool result; each leaf declares
    ``kernel_types``."""

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: BinaryPredicateFwdInterface
    }


class _UnaryActivationMixin:
    """The ``inplace`` switch of a unary activation.

    The kernel writes a fresh buffer; with ``inplace`` set the result is copied back into
    ``input`` and ``input`` is returned, so callers see ``y is x``. The manifest marks
    ``input`` written exactly when ``inplace`` holds, which selects the operator that
    carries the write in a traced graph.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Run the activation on ``input``, into ``input`` itself when ``inplace`` is set.

        Args:
            input: Input tensor of any shape.

        Returns:
            ``input`` when ``inplace`` is set, else a new tensor of its shape and dtype.
        """
        result = super().forward(input)
        if not self.inplace:
            return result
        input.copy_(result)
        return input


class _ParamFreeActivationOp(_UnaryActivationMixin, UnaryOp):
    """Shared base for the activations whose only parameter is ``inplace``.

    ReLU, SiLU, HardSwish, HardSigmoid, Mish and SELU: each leaf declares only its
    ``kernel_types`` and docstring.
    """

    def __init__(
        self,
        *,
        inplace: bool = False,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            inplace: When True, write the result into ``input`` and return ``input``.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.inplace = inplace
        super().__init__(target=target)
