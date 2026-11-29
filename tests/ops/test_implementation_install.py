"""Installing an op's implementations at construction resolves classes only and probes no
device; an implementation that cannot run is refused when a kernel is first selected.
"""

import pytest
import torch

from tests.workload_test_base import check
from tileops._ops.elementwise import AlibiFwdOp, SinusoidalFwdOp
from tileops._ops.elementwise._base import ELEMENTWISE
from tileops._utils import forget_device_properties
from tileops.backend import BUILTIN
from tileops.backend._registry import register_kernel_type
from workloads.device import run_device, run_device_available
from workloads.elementwise import ElementwiseWorkload

pytestmark = [
    pytest.mark.in_tree_kernels,
    pytest.mark.usefixtures("isolated_registry"),
    pytest.mark.skipif(
        not run_device_available(),
        reason="implementation install tests build kernels on the current device",
    ),
]


@pytest.mark.smoke
def test_construction_succeeds_where_the_device_cannot_be_queried() -> None:
    """An op constructs where every device query raises."""
    import tileops._ops.elementwise as mod
    from tileops.gemm import GEMMFwdOp

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no device to query")

    # The properties are cached per device, so a probe that already succeeded
    # would never reach the failing one.
    forget_device_properties()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda, "get_device_capability", unavailable)
            patch.setattr(torch.cuda, "get_device_name", unavailable)
            patch.setattr(torch.cuda, "is_available", lambda: False)
            mod.ReLUFwdOp()
            GEMMFwdOp()
    finally:
        # After the patches are undone, so no answer read under them stays cached.
        forget_device_properties()


# Which implementation serves an element type is the key's own applicability, and the
# storage it computes in is its own ``entry_for``; the op passes the semantic dtype.


@pytest.mark.smoke
def test_a_bool_call_takes_the_key_preferred_over_the_general_one():
    """The bool sibling wins the bool call and builds in the storage it names."""
    from tileops._kernels.elementwise import BitwiseAndBoolStorageFwdKernel
    from tileops._ops.elementwise import BitwiseAndFwdOp

    class NativeBoolAnd(BitwiseAndBoolStorageFwdKernel):
        # Preferred over the bool key it stands in for, and so over the general one too.
        preferred_over = frozenset({"bitwise_and_bool"})

        @classmethod
        def entry_for(cls, call):
            return call, lambda: cls(call.a_shape, call.b_shape, call.dtype)

        def __init__(self, a_shape, b_shape, dtype, config=None):
            self.ctor_dtype = dtype

        def forward(self, a, b):
            return a & b

    register_kernel_type("BitwiseAndFwdOp", "native_bool_and", NativeBoolAnd)
    op = BitwiseAndFwdOp(target=BUILTIN)
    x = torch.tensor([True, False] * 32, device=run_device())

    check(ElementwiseWorkload("BitwiseAndFwdOp", (x, ~x)), op, x, ~x)
    ((built,),) = [tuple(op._entries_built(ELEMENTWISE).values())]
    assert isinstance(built, NativeBoolAnd)
    assert built.ctor_dtype == torch.bool, "the op imposed a storage dtype"


@pytest.mark.smoke
def test_an_integral_call_takes_the_key_that_states_it_serves_integers():
    """The float program and the integral answer are two keys with disjoint regions."""
    from tileops._ops.elementwise import FloorFwdOp

    op = FloorFwdOp(target=BUILTIN)
    ints = torch.arange(1, 65, device=run_device(), dtype=torch.int32)
    floats = torch.randn(64, device=run_device(), dtype=torch.float32)

    check(ElementwiseWorkload("FloorFwdOp", (ints,)), op, ints)
    check(ElementwiseWorkload("FloorFwdOp", (floats,)), op, floats)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "op_cls,kwargs",
    [
        (AlibiFwdOp, {"seq_len": 8, "num_heads": 4}),
        (SinusoidalFwdOp, {"seq_len": 8, "d_model": 8}),
    ],
    ids=["AlibiFwdOp", "SinusoidalFwdOp"],
)
def test_a_generative_op_delivers_the_dtype_it_declared(op_cls, kwargs):
    """Whatever storage the implementation computes in, the op returns ``out_dtype``."""
    assert op_cls(out_dtype=torch.float16, **kwargs)().dtype == torch.float16
