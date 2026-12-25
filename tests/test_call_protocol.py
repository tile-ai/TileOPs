"""The eager call protocol (docs/design/ops-design.md § Call protocol).

Probe ops run on the CPU. A test that walks several cases runs each under ``_case``, so a
failure names its case.
"""

import collections
import contextlib
import dataclasses
import functools
import gc
import itertools
import threading
import time
import types
import unittest.mock
import weakref
from abc import abstractmethod

import pytest
import torch
import torch._functorch.config
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops._signature_codegen import (
    PARAM_NAMES_ATTRIBUTE,
    install,
)
from tileops._ops.compile_boundary import get_instance, install_compile_boundary
from tileops._ops.op_base import Op

pytestmark = pytest.mark.smoke

_T = {"dtype": "T", "shape": "[M]"}
_ONE = {"y": _T}
_TWO = {"y": _T, "z": _T}
_OUT = {"y": {**_T, "buffer": "out"}}
_IDS = itertools.count()


class _Passthrough(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def _probe(forward, *, name=None, boundary=True, attributes=None, **signature):
    """An `Op` class running *forward*, whose signature is a unary float32 one updated by
    *signature*; with *boundary* False, a composite."""
    signature = {"forall": {"M": "Dim", "T": "DType[float32]"}, "inputs": {"x": _T}, **signature}
    signature.setdefault("outputs", _ONE)
    entry = {"family": "probe", "status": "implemented", "signature": signature}
    entry["roofline"] = {"flops": "1"}
    if not boundary:
        entry["composition"] = {"kind": "composite", "stages": []}

    def construct(self, **params):
        vars(self).update(params)
        Op.__init__(self)

    # Inside tileops, as the in-tree ops these stand in for are: a target serves only those.
    body = {"__module__": "tileops._probe", "__init__": construct, "forward": forward}
    body.update(attributes or {})
    cls = type(name or f"Probe{next(_IDS)}FwdOp", (Op,), body)
    install(cls, entry)
    install_compile_boundary(cls, entry)
    return cls


def _counted_checks(cls) -> list:
    """A list that grows by one each time *cls*'s generated call checks run."""
    ran, check = [], cls._signature.check
    cls._signature.check = lambda op, tensors: ran.append(True) or check(op, tensors)
    return ran


@contextlib.contextmanager
def _case(name: str):
    """Name the case *name* in the failure of whatever the block raises."""
    try:
        yield
    except (Exception, pytest.fail.Exception) as exc:
        raise AssertionError(f"case {name!r} failed: {exc}") from exc


_SPECIALIZED = {
    "forall": {"M": "Dim", "N": "Dim", "T": "DType[float16 | float32]"},
    "params": {
        "scale": {"type": "float"},
        "dims": {"type": "list[int]"},
    },
    "inputs": {
        "x": {"dtype": "T", "shape": "[M, N]", "contiguous": True},
        "bias": {"dtype": "T", "shape": "[N]", "type": "Tensor | None", "default": None},
    },
    "outputs": {"y": {"dtype": "T", "shape": "[M, N]"}},
}


def _scaled(self, x, bias=None, mode: int = 0):
    return x * self.scale + mode


def _x(rows=3, dtype=torch.float32):
    return torch.ones(rows, 4, dtype=dtype)


def _after(effect, args):
    """*args*, once *effect*, the change a call makes before it, has run."""
    return args


# Each dependency of a specialization: how a call changes it after warming, given the op and
# the warming call's arguments (x, bias, mode), returning the changed call's arguments.
_CHANGES = {
    "shape": lambda op, a: (_x(5), *a[1:]),
    "strides": lambda op, a: (torch.ones(3, 8)[:, :4], *a[1:]),
    "dtype": lambda op, a: (_x(dtype=torch.float16), None, a[2]),
    "presence": lambda op, a: (a[0], torch.ones(4), a[2]),
    "param": lambda op, a: _after(setattr(op, "scale", 3.0), a),
    "nested param": lambda op, a: _after(op.dims.append(7), a),
    # Equal to the warmed value, of a type the checks refuse.
    "param type": lambda op, a: _after(setattr(op, "scale", True), a),
    "nested param type": lambda op, a: _after(op.dims.__setitem__(0, 1.0), a),
    "execution argument": lambda op, a: (*a[:2], a[2] + 1),
}

# The changes the checks refuse: what they raise, and whether the call checks run, or the
# construction checks refuse first.
_REFUSED = {
    "strides": ("x must be contiguous", True),
    "param type": ("is not a float", False),
    "nested param type": (r"is not a list\[int\]", False),
}


def test_a_changed_dependency_resolves_its_own_plan_and_a_return_reuses_the_first(monkeypatch):
    """The checks run once per specialization, keyed on every dependency of the call."""
    for dependency, change in _CHANGES.items():
        with _case(dependency):
            cls = _probe(_scaled, **_SPECIALIZED)
            checks = _counted_checks(cls)
            args = (_x(), None, 0)
            op = cls(scale=1.0, dims=[1])
            op(*args)
            op(*args)
            changed = change(op, args)
            refused, call_checked = _REFUSED.get(dependency, (None, True))
            if refused:
                with pytest.raises(ValueError, match=refused):
                    op(*changed)
            else:
                y = op(*changed)
                assert (y.shape, y.dtype) == (changed[0].shape, changed[0].dtype)
                assert op.last_call.indices["M"] == changed[0].shape[0]
            assert len(checks) == 1 + call_checked
            vars(op).update(scale=1.0, dims=[1])
            op(*args)
            assert len(checks) == 1 + call_checked, "a return resolved the first plan again"


def test_a_specialization_evicted_by_newer_ones_is_resolved_again():
    """An op holds a bounded number of plans: past it the oldest is dropped, and its next
    call is checked again rather than served stale."""
    cls = _probe(_scaled, **_SPECIALIZED)
    checks = _counted_checks(cls)
    op = cls(scale=2.0, dims=[1])
    for rows in range(1, 300):
        op(_x(rows))
    resolved = len(checks)
    assert op(_x(299)).shape == (299, 4) and len(checks) == resolved
    assert op(_x(1)).tolist() == [[2.0] * 4] and len(checks) == resolved + 1


def test_a_param_changed_after_construction_is_solved_again():
    """What construction solved from a param is solved again for the new specialization,
    and for a meta call after a return to the first one."""
    op = _probe(
        lambda self, x: x.new_zeros(self.n),
        params={"n": {"type": "int"}},
        outputs={"y": {"dtype": "T", "shape": "[n]"}},
    )(n=2)
    op(torch.ones(3))
    op.n = 4
    assert op(torch.ones(3)).shape == (4,) and op.last_call.indices["n"] == 4
    op.n = 2
    op(torch.ones(3))
    assert op(torch.ones(3, device="meta")).shape == (2,) and op.last_call.indices["n"] == 2
    op.n = 5
    assert op._infer_output_shapes((3,))["y"] == (5,)


@pytest.mark.usefixtures("isolated_registry")
def test_a_target_kernel_is_built_again_for_a_changed_param():
    """A changed or in-place edited param builds another target kernel; a return to earlier
    params runs the kernel built from them."""
    from tileops.backend import _registry as registry

    built = []

    def build(x, *, scale, factors):
        built.append(scale)
        # Read when built, as a builder may: a later edit in place must build again.
        weight = factors[0]
        return lambda x: x * scale * weight

    registry.register_detector("acme", lambda device: True)
    # A probe op has no manifest entry, which `register_kernel_builder` requires.
    registry.BUILDERS[("ProbeTargetParamFwdOp", "acme")] = build
    params = {"scale": {"type": "float"}, "factors": {"type": "list[float]"}}
    cls = _probe(lambda self, x: x, name="ProbeTargetParamFwdOp", params=params)
    setattr(cls, PARAM_NAMES_ATTRIBUTE, ("scale", "factors"))
    op, x = cls(scale=2.0, factors=[1.0]), torch.ones(2)
    op(x)
    op.scale = 3.0
    assert op(x).tolist() == [3.0, 3.0]
    op.factors[0] = 5.0
    assert op(x).tolist() == [15.0, 15.0] and built == [2.0, 3.0, 3.0]
    op.factors = [1.0]
    assert op(x).tolist() == [3.0, 3.0]
    op.scale = 2.0
    assert op(x).tolist() == [2.0, 2.0] and built == [2.0, 3.0, 3.0]


class _Functioning(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _Subclass(torch.Tensor):
    pass


def _within(context):
    """A run that calls the op inside *context*."""

    def run(op, x):
        with context():
            return op(x)

    return run


def _fake(op, x):
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        return op(mode.from_tensor(x))


def _dual(op, x):
    import torch.autograd.forward_ad as fwad

    with fwad.dual_level():
        return op(fwad.make_dual(x, torch.ones_like(x)))


# Each state the dispatcher does more for than run the body: how a call enters it.
_STATES = {
    "fake": _fake,
    "subclass": lambda op, x: op(x.as_subclass(_Subclass)),
    "dispatch mode": _within(_Passthrough),
    "function mode": _within(_Functioning),
    "autocast": _within(lambda: torch.autocast("cpu", dtype=torch.bfloat16)),
    "profiler": _within(torch.autograd.profiler.profile),
    "requires grad": lambda op, x: op(x.clone().requires_grad_()),
    "forward AD": _dual,
    "vmap": lambda op, x: torch.func.vmap(op)(x.unsqueeze(0)),
    "meta": lambda op, x: op(x.to("meta")),
    "negative view": lambda op, x: op(torch._neg_view(x)),
}


def _outcome(run, op):
    """What *run* returns for *op* on a fixed input, comparable across ops."""
    result = run(op, torch.arange(3.0))
    if result.device.type == "meta" or type(result).__name__ == "FakeTensor":
        return type(result), result.shape, result.dtype
    return type(result), torch.Tensor.tolist(result), result.requires_grad


def test_a_state_entered_after_warming_takes_the_registered_operator():
    """A warm plan does not decide the route: a call the dispatcher would do more for reaches
    the operator, and returns what the same state returns for the plain function."""
    for state, run in _STATES.items():
        with _case(state):
            cls = _probe(lambda self, x: x * 2)
            expected = _outcome(run, lambda x: x * 2)
            assert _outcome(run, cls()) == expected
            warm = cls()
            warm(torch.arange(3.0))
            boundary = type(warm)._call_boundary.__globals__["_boundary"]
            ((effect, branch),) = boundary.branches.items()
            reached = []

            def operator(*args, b=branch[0], r=reached):
                r.append(1)
                return b(*args)

            boundary.branches[effect] = (operator, *branch[1:])
            try:
                assert _outcome(run, warm) == expected and reached
            finally:
                boundary.branches[effect] = branch


def test_a_compiled_call_after_warming_traces_the_registered_operator():
    """A compiled graph of a warm op calls its registered operator and returns what the plain
    function returns."""
    graphed = []

    def backend(gm, inputs):
        graphed.extend(str(node.target) for node in gm.graph.nodes)
        return gm

    def compiled(op, x):
        torch._dynamo.reset()
        return torch.compile(op, fullgraph=True, backend=backend)(x)

    cls = _probe(lambda self, x: x * 2)
    expected = _outcome(compiled, lambda x: x * 2)
    assert _outcome(compiled, cls()) == expected
    warm = cls()
    warm(torch.arange(3.0))
    graphed.clear()
    assert _outcome(compiled, warm) == expected
    assert any(target.startswith("tileops.") for target in graphed), graphed


def _replying(replies: list):
    """A ``forward(x, e, *, out=None)`` answering each call with the next of *replies*, given the
    call as ``c`` with ``c.op``, ``c.x``, ``c.e`` and ``c.out``."""

    def forward(self, x, e, *, out=None):
        return replies.pop(0)(types.SimpleNamespace(op=self, x=x, e=e, out=out))

    return forward


def _spread(t: torch.Tensor) -> torch.Tensor:
    """Three elements read from where *t*'s storage starts, an empty *t*'s included."""
    return t.as_strided((3,), (1,))


def _doubled(c):
    return c.x * 2


def _twice(c):
    return c.x * 2, c.x * 3


_E = {"dtype": "T", "shape": "[0]"}
_NULLABLE = {"outputs": {"y": {**_T, "nullable": "emit"}}}
_CONTIGUOUS = {"outputs": {"y": {**_T, "contiguous": True}}}
_WRITTEN = {
    "inputs": {"x": {**_T, "mutated": True}, "e": _E},
    "outputs": {"y": {**_T, "alias": "x"}},
}

# Each fault a warm call may return: the probe's signature overrides, a correct reply, the
# faulty one, and the error naming it. x views the first half of a storage; e is empty
# unless the overrides declare it of x's shape.
_FAULTS = {
    "count": ({"outputs": _TWO}, _twice, lambda c: (c.x,), "returns 1 outputs"),
    "type": ({}, _doubled, lambda c: [c.x * 2], "is not a tensor"),
    "presence": (_NULLABLE, _doubled, lambda c: None, "is not a tensor"),
    "shape": ({}, _doubled, lambda c: (c.x * 2)[:1], "has shape"),
    "dtype": ({}, _doubled, lambda c: c.x.double(), "has dtype"),
    "device": ({}, _doubled, lambda c: c.x.to("meta"), "call device"),
    "layout": (_CONTIGUOUS, _doubled, lambda c: torch.ones(6)[::2], "must be contiguous"),
    "another out": ({"outputs": _OUT}, lambda c: c.out.copy_(c.x), lambda c: c.x * 2, "`out`"),
    "another written input": (_WRITTEN, lambda c: c.x.add_(1), lambda c: c.x + 1, "input x"),
    "an input": ({}, _doubled, lambda c: c.x, "storage"),
    "a disjoint view of an input's storage": ({}, _doubled, lambda c: c.x._base[3:], "storage"),
    # Another storage object owning bytes of the input's storage.
    "an imported input": ({}, _doubled, lambda c: torch.from_dlpack(c.x._base[1:4]), "storage"),
    "an empty input": ({}, _doubled, lambda c: _spread(c.e), "alias"),
    "another output": ({"outputs": _TWO}, _twice, lambda c: (c.x * 2,) * 2, "storage"),
    # The checks of a second output, which the short path reads in its own loop.
    "a second output's dtype": (
        {"outputs": _TWO},
        _twice,
        lambda c: (c.x * 2, c.x.double()),
        "z has dtype",
    ),
    "a second output's device": (
        {"outputs": _TWO},
        _twice,
        lambda c: (c.x * 2, c.x.to("meta")),
        "z is not on the call device",
    ),
    "a second output's layout": (
        {"outputs": {"y": _T, "z": {**_T, "contiguous": True}}},
        _twice,
        lambda c: (c.x * 2, torch.ones(6)[::2]),
        "z must be contiguous",
    ),
    "an absent output": (
        {"outputs": {"y": _T, "z": {**_T, "nullable": "not emit"}}},
        lambda c: (c.x * 2, None),
        _twice,
        "z is returned where it is absent",
    ),
    # With no empty input, only the empty fresh output sends the check to torch's aliasing.
    "an empty view of an input beside a correct output": (
        {"inputs": {"x": _T, "e": _T}, "outputs": {"y": _T, "z": {"dtype": "T", "shape": "[0]"}}},
        lambda c: (c.x * 2, torch.empty(0)),
        lambda c: (c.x * 2, c.x[:0]),
        "alias",
    ),
    "an input after a correct output": (
        {"outputs": _TWO},
        _twice,
        lambda c: (c.x * 2, c.x._base[3:]),
        "storage",
    ),
    "an empty input after a correct output": (
        {"outputs": _TWO},
        _twice,
        lambda c: (c.x * 2, _spread(c.e)),
        "alias",
    ),
    "the `out` beside it": (
        {"outputs": {"y": _OUT["y"], "z": _T}},
        lambda c: (c.out.copy_(c.x), c.x * 2),
        lambda c: (c.out.copy_(c.x), c.out[:]),
        "storage",
    ),
}


def test_a_warm_call_returning_a_faulty_result_fails_and_keeps_the_last_record():
    """On the direct and the dispatched route, a faulty result after a correct call is
    rejected before the call completes."""
    for fault, (overrides, correct, faulty, message) in _FAULTS.items():
        with _case(fault):
            signature = {"inputs": {"x": _T, "e": _E}, "params": {"emit": {"type": "bool"}}}
            signature.update(overrides)
            cls = _probe(_replying([correct, faulty, faulty]), **signature)
            op = cls(emit=True)
            e = torch.zeros(3)[:0] if signature["inputs"]["e"] is _E else torch.zeros(3)
            args = (torch.zeros(6)[:3], e)
            buffered = any(o.get("buffer") for o in overrides.get("outputs", {}).values())
            kwargs = {"out": torch.empty(3)} if buffered else {}
            op(*args, **kwargs)
            kept = op.last_call
            with pytest.raises((ValueError, RuntimeError), match=message):
                op(*args, **kwargs)
            with _Passthrough(), pytest.raises((ValueError, RuntimeError), match=message):
                op(*args, **kwargs)
            assert op.last_call is kept


def _bumped(op, x, out, raises=None) -> int:
    """How many versions a call of *op* writing *out* adds to it, raising *raises* if given."""
    before = out._version
    with pytest.raises(RuntimeError, match=raises) if raises else contextlib.nullcontext():
        op(x, out=out)
    return out._version - before


def test_a_direct_call_versions_what_it_writes_as_the_dispatcher_does():
    """A direct call runs below the in-place bookkeeping: a fresh output filled with ``copy_``
    is returned unversioned, and a written `out` is bumped once, also when the body raises
    after writing."""
    copied = _probe(lambda self, x: torch.empty_like(x).copy_(x))()
    x, out = torch.arange(3.0), torch.empty(3)
    with _Passthrough():
        dispatched = copied(x)._version
    copied(x)
    assert copied(x)._version == dispatched == 0

    def forward(self, x, *, out=None):
        out.copy_(x)
        if self.fail:
            raise RuntimeError("failed after writing")
        return out

    op = _probe(forward, outputs=_OUT)(fail=False)
    with _Passthrough():
        dispatched = _bumped(op, x, out)
    op(x, out=out)
    assert _bumped(op, x, out) == dispatched == 1
    op.fail = True
    assert _bumped(op, x, out, raises="after writing") == 1


def test_an_empty_call_returns_the_out_passed_and_allocates_nothing(monkeypatch):
    """A call writing no element runs no implementation and returns the `out` it was
    handed, so the executor builds nothing for it."""
    import tileops._ops.op_base as op_base

    def refuse(*args, **kwargs):
        raise AssertionError("an empty call ran its implementation or allocated")

    op = _probe(lambda self, x, *, out=None: refuse(), outputs=_OUT)()
    x, out = torch.zeros(0), torch.empty(0)
    op(x, out=out)
    monkeypatch.setattr(op_base.torch, "empty", refuse)
    assert op(x, out=out) is out


def test_a_record_holds_its_own_call():
    """A record holds the params, indices and metadata tensors of its own call: a later call,
    a param edited after the call or an edit to the record reaches no other record, and the
    plan holds no tensor of the call."""
    ids = {"dtype": "int64", "shape": "[M]", "values": "sample_indices(M, M)"}
    op = _probe(
        lambda self, x, ids: x * 2,
        params={"dims": {"type": "list[int]"}},
        inputs={"x": _T, "ids": ids},
    )(dims=[1])
    ids = torch.arange(3)
    op(torch.ones(3), ids)
    op.dims.append(2)  # before the record is first read
    first = op.last_call
    assert first.indices["dims"] == [1] and op.last_call is first
    op.dims.pop()
    first.indices["M"] = 99
    first.indices["dims"].append(5)
    other = torch.zeros(3, dtype=torch.int64)
    op(torch.ones(3), other)
    second = op.last_call
    assert second is not first and (second.indices["M"], second.indices["dims"]) == (3, [1])
    assert first.metadata["ids"] is ids and second.metadata["ids"] is other
    other.fill_(2)
    assert second.metadata_values("ids") == [2, 2, 2]

    # A meta call completes with no plan; its record holds its own params too.
    op(torch.ones(3, device="meta"), torch.arange(3, device="meta"))
    op.dims.append(2)
    assert op.last_call.indices["dims"] == [1]
    op.dims.pop()

    # A new specialization, whose plan the first of these calls resolves.
    x, ids = torch.ones(5), torch.arange(5)
    y = op(x, ids)
    op(torch.ones(5), torch.arange(5))
    refs = [weakref.ref(t) for t in (x, ids, y)]
    del x, ids, y
    gc.collect()
    assert all(ref() is None for ref in refs), "the plan holds a tensor of its call"


def test_a_composite_record_holds_the_stage_calls_of_its_own_call():
    """A parent's record keeps the records its sub-ops completed inside it, so a sub-op's later
    call reaches neither the parent's stages nor their count or order."""

    def forward(self, x):
        leaf = self.delegate_for("leaf", None)
        for rows in range(1, self.calls + 1):
            leaf(x[:rows].contiguous())
        return x * 2

    leaf = {"leaf": _probe(lambda self, x: x * 2)}
    parent = _probe(forward, boundary=False, attributes={"delegate_types": leaf})(calls=1)
    parent(torch.ones(4))
    parent.calls = 3
    parent(torch.ones(4))
    parent._held_delegates()[0](torch.ones(2))
    assert [c.indices["M"] for c in parent.last_call.stages["leaf"]] == [1, 2, 3]
    parent.calls = 0
    parent(torch.ones(4))
    assert parent.last_call.stages == {"leaf": ()}


def test_an_empty_composite_call_runs_no_sub_op():
    """An op without a compile boundary decides an empty call in its own call, before its
    sub-ops."""
    leaf = {"leaf": _probe(lambda self, x: x * 2)}
    parent = _probe(
        lambda self, x: self.delegate_for("leaf", None)(x),
        boundary=False,
        attributes={"delegate_types": leaf},
    )()
    x = torch.ones(0)
    y = parent(x)
    assert (y.shape, y.dtype, y.device) == (x.shape, x.dtype, x.device)
    assert not any(parent.last_call.stages.values())


def _weighted_init(self, **params):
    """A sub-op ``__init__`` that reads its list param ``table`` into a tensor when built."""
    vars(self).update(params)
    Op.__init__(self)
    self.weight = torch.tensor(self.table)


def test_a_composite_runs_the_sub_op_built_for_its_specialization():
    """A sub-op held under no identity belongs to the composite's specialization: a change
    of its params builds another, a return runs the first again, and
    a warm composite compiles whole."""
    scale = {"scale": {"type": "float"}}
    leaf = {"leaf": _probe(lambda self, x: x * self.scale, params=scale)}
    parent = _probe(
        lambda self, x: self.delegate_for("leaf", None, scale=self.scale)(x),
        params=scale,
        boundary=False,
        attributes={"delegate_types": leaf},
    )(scale=2.0)
    x = torch.ones(2)
    assert parent(x).tolist() == [2.0, 2.0]
    (first,) = parent._held_delegates()
    parent.scale = 3.0
    assert parent(x).tolist() == [3.0, 3.0]
    assert [stage.indices["scale"] for stage in parent.last_call.stages["leaf"]] == [3.0]
    parent.scale = 2.0
    assert parent(x).tolist() == [2.0, 2.0]
    assert len(parent._held_delegates()) == 2 and parent._held_delegates()[0] is first
    # A list param replaced, or edited in place, builds a sub-op holding it.
    table = {"table": {"type": "list[float]"}}
    launched = []

    def weighted(self, x):
        launched.append(self)
        return x * self.weight

    leaf_table = {"leaf": _probe(weighted, params=table, attributes={"__init__": _weighted_init})}
    holder = _probe(
        lambda self, x: self.delegate_for("leaf", None, table=self.table)(x),
        params=table,
        boundary=False,
        attributes={"delegate_types": leaf_table},
    )(table=[2.0, 2.0])
    for value in (2.0, 3.0):
        holder(x)
        holder.table = [value, value]
        assert holder(x).tolist() == [value, value]
    holder.table[:] = [4.0, 4.0]
    assert holder(x).tolist() == [4.0, 4.0]
    # A return to an earlier list under another plan runs a sub-op the composite holds.
    earlier, strided = holder.table, torch.ones(2, 2)[:, 0]
    holder.table = [5.0, 5.0]
    assert holder(strided).tolist() == [5.0, 5.0]
    holder.table = earlier
    assert holder(x).tolist() == [4.0, 4.0]
    assert launched[-1] in holder._held_delegates(), "a plan ran a sub-op tuning cannot reach"
    torch._dynamo.reset()
    compiled = torch.compile(parent, fullgraph=True, backend="eager")
    assert compiled(x).tolist() == parent(x).tolist()
    # Requests of one stage with other arguments in one call pass their own identities.
    both = _probe(
        lambda self, x: sum(self.delegate_for("leaf", s, scale=s)(x) for s in (2.0, 3.0)),
        params=scale,
        boundary=False,
        attributes={"delegate_types": leaf},
    )(scale=1.0)
    assert both(x).tolist() == both(x).tolist() == [5.0, 5.0]


def test_a_call_records_its_sub_op_however_many_times_another_thread_replaces_it():
    """A replaced sub-op keeps its stage while a call still runs on it."""
    table = {"table": {"type": "list[float]"}}
    leaf = {
        "leaf": _probe(
            lambda self, x: x * self.weight, params=table, attributes={"__init__": _weighted_init}
        )
    }
    ran, resume = threading.Event(), threading.Event()

    def pausing(self, x):
        sub_op = self.delegate_for("leaf", None, table=self.table)
        if threading.current_thread().name == "paused":
            ran.set()
            resume.wait()
        return sub_op(x)

    pauser = _probe(pausing, params=table, boundary=False, attributes={"delegate_types": leaf})(
        table=[2.0, 2.0]
    )
    x = torch.ones(2)
    pauser(x)
    results = []
    paused = threading.Thread(target=lambda: results.append(pauser(x).tolist()), name="paused")
    paused.start()
    ran.wait()
    for value in (6.0, 7.0):
        pauser.table = [value, value]
        assert pauser(x).tolist() == [value, value]
    resume.set()
    paused.join()
    assert results == [[2.0, 2.0]]
    assert [c.indices["M"] for c in pauser.last_call.stages["leaf"]] == [2]


def test_calls_resolving_one_plan_together_hold_each_request_once():
    """Threads making the first calls of one specialization together resolve its plan once,
    and leave it one request per position, so each request keeps its own call spec."""

    @dataclasses.dataclass(frozen=True)
    class Scale(CallSpec):
        scale: float = 1.0

    built = []

    def slowly(scale):
        time.sleep(0.01)
        built.append(scale)
        return Scale(scale=scale)

    def forward(self, x):
        return sum(x * self.call_spec("scale", lambda s=s: slowly(s)).scale for s in (2.0, 3.0))

    for _ in range(3):
        cls = _probe(forward)
        checks, check = _counted_checks(cls), cls._signature.check
        # Slow checks, so cold calls overlap while the plan is resolved.
        cls._signature.check = lambda op, tensors, check=check: time.sleep(0.01) or check(
            op, tensors
        )
        op = cls()
        start, results = threading.Barrier(4), []
        built.clear()

        def call(op=op, start=start, results=results):
            start.wait()
            results.append(op(torch.ones(2)).tolist())

        threads = [threading.Thread(target=call) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results == [[5.0, 5.0]] * 4
        assert (len(checks), built) == (1, [2.0, 3.0]), "the plan was resolved more than once"


def test_only_a_call_holding_a_scalar_member_builds_its_spec_on_every_request():
    """The plan holds the spec of a call whose union argument holds a tensor; a scalar
    member's value is in no plan key, so that call builds its spec on each request."""
    built = []

    def forward(self, x, off=0):
        self.call_spec("shift", lambda: built.append(off) or CallSpec())
        return x + off

    inputs = {"x": _T, "off": {**_T, "type": "int | Tensor", "default": 0}}
    op, x = _probe(forward, inputs=inputs)(), torch.zeros(2)
    for _ in range(3):
        op(x, x)
    assert len(built) == 1
    op(x, 1)
    op(x, 2)
    assert built[1:] == [1, 2]


def test_calls_missing_one_entry_together_build_the_entry_tuning_reaches():
    """Threads whose first calls miss one entry together build it once, so the entry every
    call launches is the one the op holds and tuning reaches."""

    @dataclasses.dataclass(frozen=True)
    class Rows(CallSpec):
        rows: int = 0

    class Doubling(KernelInterface):
        """Double *x*."""

        request = Rows

        @abstractmethod
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return a new tensor."""

    built = []

    class Doubler(Kernel, Doubling):
        devices = frozenset({"cpu"})

        @classmethod
        def entry_for(cls, call):
            def build():
                time.sleep(0.01)
                built.append(cls())
                return built[-1]

            return call.rows, build

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2

    def forward(self, x):
        kernel = self.kernel_for("double", lambda: Rows(device=x.device, rows=x.shape[0]))
        launched.append(kernel)
        return kernel(x)

    launched = []
    attributes = {"kernel_types": {"double": Doubler}, "interfaces": {"double": Doubling}}
    op = _probe(forward, attributes=attributes)()
    start = threading.Barrier(4)

    def call():
        start.wait()
        op(torch.ones(2))

    threads = [threading.Thread(target=call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    op(torch.ones(2))
    assert len(built) == 1 and all(kernel is built[0] for kernel in launched)
    assert list(op.iter_kernels()) == built


def test_calls_of_several_plans_missing_one_sub_op_together_build_it_once():
    """Threads whose calls resolve different plans of a composite and miss one sub-op
    together build it once, the one the composite holds and tuning reaches."""
    built = []

    def construct(self, **params):
        time.sleep(0.01)
        vars(self).update(params)
        Op.__init__(self)
        built.append(self)

    leaf = {"leaf": _probe(lambda self, x: x * 2, attributes={"__init__": construct})}
    parent = _probe(
        lambda self, x: self.delegate_for("leaf", "shared")(x),
        boundary=False,
        attributes={"delegate_types": leaf},
    )()
    start, results = threading.Barrier(4), []

    def call(rows):
        start.wait()
        results.append(parent(torch.ones(rows)).tolist())

    threads = [threading.Thread(target=call, args=(rows,)) for rows in (1, 2, 3, 4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [[2.0] * rows for rows in (1, 2, 3, 4)]
    assert len(built) == 1 and parent._held_delegates() == tuple(built)


def test_a_compiled_call_whose_op_was_collected_says_the_op_must_outlive_it():
    op = _probe(lambda self, x: x.clone())()
    key = op._instance_key
    assert get_instance(key) is op
    del op
    gc.collect()
    with pytest.raises(RuntimeError, match="keep the op instance alive"):
        get_instance(key)


def test_a_compiled_call_keys_on_the_params_the_op_holds():
    """An assigned param retraces with the new key; one edited in place is refused at the trace,
    whose fake would otherwise be cached under the old param's key."""
    seen = []

    def backend(gm, inputs):
        seen.extend(a for n in gm.graph.nodes for a in n.args if isinstance(a, str))
        return gm

    op = _probe(lambda self, x: x * len(self.dims), params={"dims": {"type": "list[int]"}})(
        dims=[1]
    )
    torch._dynamo.reset()
    compiled = torch.compile(op, fullgraph=True, backend=backend)
    assert compiled(torch.ones(3)).tolist() == [1.0] * 3
    op.dims = [1, 2]
    assert compiled(torch.ones(3)).tolist() == [2.0] * 3
    assert len(set(seen)) == 2 and op._instance_key in seen
    op.dims.append(3)
    with FakeTensorMode():
        assert op(torch.empty(3)).shape == (3,)
    torch._dynamo.reset()
    with pytest.raises(Exception, match="changed in place"):
        torch.compile(op, fullgraph=True, backend=backend)(torch.ones(3))


def _offset(values: list, at: int = 1) -> torch.Tensor:
    """*values* in a float32 view starting *at* elements, 4 * *at* bytes, past a 16-byte
    boundary."""
    storage = torch.zeros(len(values) + at + 4)
    view = storage[at : at + len(values)]
    view.copy_(torch.tensor(values))
    return view


def test_an_implementation_receives_call_tensors_on_a_16_byte_boundary():
    """The direct, dispatched and composite routes hand the implementation aligned copies of
    misaligned tensors, copy the written ones back, keep what the implementation leaves
    unwritten and return the caller's `out` and written inputs."""
    seen = []

    def into_out(self, x, *, out=None):
        seen.extend(t.data_ptr() % 16 for t in (x, out))
        out[:2] = x[:2] * 2
        return out

    def in_place(self, x, e):
        seen.append(x.data_ptr() % 16)
        return x.mul_(2)

    for route, boundary, mode in (
        ("direct", True, contextlib.nullcontext),
        ("dispatched", True, _Passthrough),
        ("composite", False, contextlib.nullcontext),
    ):
        with _case(route):
            seen.clear()
            x, out = _offset([1.0, 2.0, 3.0]), _offset([7.0, 7.0, 7.0], at=3)
            op = _probe(into_out, boundary=boundary, outputs=_OUT)()
            with mode():
                assert op(x, out=out) is out
            assert out.tolist() == [2.0, 4.0, 7.0]
            x = _offset([1.0, 2.0, 3.0])
            op = _probe(in_place, boundary=boundary, **_WRITTEN)()
            with mode():
                assert op(x, torch.zeros(0)) is x
            assert x.tolist() == [2.0, 4.0, 6.0]
            assert seen == [0, 0, 0]


_READ_AND_WRITTEN = {
    "inputs": {"x": {**_T, "mutated": True}, "w": _T},
    "outputs": {"y": {**_T, "alias": "x"}},
}
_BOTH_WRITTEN = {
    "inputs": {"x": {**_T, "mutated": True}, "w": {**_T, "mutated": True}},
    "outputs": {},
}


def _into_out(self, x, *, out=None):
    return out.copy_(x)


def _add_into_x(self, x, w):
    return x.add_(w)


def _add_into_both(self, x, w):
    x.add_(1)
    w.add_(1)


# Each pair of call tensors one of which is written: the probe's signature and forward, the
# two tensors' (start, step) in one 16-element storage, and the written slot, then the other.
# Tensors hold 3 elements.
_WRITTEN_PAIRS = {
    "out on x": ({"outputs": _OUT}, _into_out, (0, 1), (2, 1), "out", "x"),
    "out exactly x": ({"outputs": _OUT}, _into_out, (4, 1), (4, 1), "out", "x"),
    "out on x, both off a 16-byte boundary": (
        {"outputs": _OUT},
        _into_out,
        (3, 1),
        (1, 1),
        "out",
        "x",
    ),
    "written x on read w": (_READ_AND_WRITTEN, _add_into_x, (0, 1), (2, 1), "x", "w"),
    "written x on written w": (_BOTH_WRITTEN, _add_into_both, (2, 1), (0, 1), "x", "w"),
}

# How a call reaches the executor: the probe's boundary, the context it runs in, and how a
# tensor is passed.
_ROUTES = {
    "direct": (True, contextlib.nullcontext, lambda t: t),
    "dispatched": (True, _Passthrough, lambda t: t),
    "composite": (False, contextlib.nullcontext, lambda t: t),
    "subclass": (False, contextlib.nullcontext, lambda t: t.as_subclass(_Subclass)),
    "imported": (True, contextlib.nullcontext, torch.from_dlpack),
}


def _recording(forward, ran: list):
    """*forward*, with its signature, appending to *ran* each time it runs."""

    @functools.wraps(forward)
    def run(*args, **kwargs):
        ran.append(True)
        return forward(*args, **kwargs)

    return run


def _pair_call(op, signature, storage, first, second, wrap):
    """Call *op* with its two tensors viewing *storage* at *first* and *second*."""
    x, other = (wrap(storage[start : start + 3 * step : step]) for start, step in (first, second))
    if signature.get("outputs") is _OUT:
        return op(x, out=other)
    return op(x, other)


def test_a_written_tensor_sharing_a_byte_with_another_call_tensor_is_rejected_before_the_call():
    """On every route, a written tensor sharing a byte with another call tensor raises naming
    both before the implementation runs, also between disjoint calls of one specialization."""
    cases = itertools.product(_WRITTEN_PAIRS.items(), _ROUTES.items())
    for (pair, (signature, forward, first, second, written, other)), (route, route_spec) in cases:
        boundary, mode, wrap = route_spec
        with _case(f"{pair}, {route}"):
            ran = []
            op = _probe(_recording(forward, ran), boundary=boundary, **signature)()
            storage = torch.arange(24.0)
            # The second tensor 32 bytes on: the same specialization, sharing no byte.
            disjoint = (first, (second[0] + 8, second[1]))
            with mode():
                _pair_call(op, signature, storage, *disjoint, wrap)
            before = storage.clone()
            for _ in range(2):
                with mode(), pytest.raises(ValueError, match=f"{written} must not overlap {other}"):
                    _pair_call(op, signature, storage, first, second, wrap)
            assert len(ran) == 1 and torch.equal(storage, before)
            with mode():
                _pair_call(op, signature, storage, *disjoint, wrap)
            assert len(ran) == 2


def test_a_written_tensor_overlapping_itself_is_rejected_before_the_call():
    """A written input whose elements share an address raises before the implementation
    runs: an expanded view, and one with more elements than the addresses it spans. A strided
    view with holes runs, as does one whose strides interleave without sharing an address,
    and an empty expanded view returns as passed."""
    matrix = {"dtype": "T", "shape": "[A, M]"}
    signature = {
        "forall": {"A": "Dim", "M": "Dim", "T": "DType[float32]"},
        "inputs": {"x": {**matrix, "mutated": True}, "w": matrix},
        "outputs": {"y": {**matrix, "alias": "x"}},
    }
    ran = []
    op = _probe(_recording(_add_into_x, ran), **signature)()
    w = torch.ones(2, 2)
    # The second view's 4 elements span 3 addresses: elements (0, 1) and (1, 0) share one.
    for x, other in (
        (torch.zeros(1, 1).expand(2, 2), w),
        (torch.zeros(3).as_strided((2, 2), (1, 1)), w),
    ):
        with pytest.raises(ValueError, match="x must not overlap itself in memory"):
            op(x, other)
    assert not ran
    storage = torch.zeros(2, 4)
    op(storage[:, ::2], w)
    assert storage.tolist() == [[1.0, 0.0, 1.0, 0.0]] * 2
    # Offsets 0, 3, 2, 5, 4, 7: the stride-3 dimension steps inside the stride-2 one's reach.
    storage = torch.zeros(8)
    op(storage.as_strided((3, 2), (2, 3)), torch.ones(3, 2))
    assert storage.tolist() == [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    empty = torch.zeros(0, 1).expand(0, 2)
    assert op(empty, torch.ones(0, 2)) is empty


def test_written_views_interleaving_without_a_shared_byte_are_written():
    """Views whose spans meet run where their bytes interleave apart: alternate elements of one
    storage, and column slices of one matrix, as vLLM's query and key are slices of one qkv
    buffer. Column slices sharing a column still raise before the call."""
    storage = torch.arange(8.0)
    op = _probe(_into_out, outputs=_OUT)()
    op(storage[1:7:2], out=storage[0:6:2])
    assert storage.tolist() == [1.0, 1.0, 3.0, 3.0, 5.0, 5.0, 6.0, 7.0]
    matrix = {"dtype": "T", "shape": "[A, M]"}
    both = _probe(
        _add_into_both,
        forall={"A": "Dim", "M": "Dim", "T": "DType[float32]"},
        inputs={"x": {**matrix, "mutated": True}, "w": {**matrix, "mutated": True}},
        outputs={},
    )()
    qkv = torch.zeros(4, 7)
    both(qkv[:, :3], qkv[:, 3:6])
    assert qkv[:, :6].eq(1).all() and qkv[:, 6].eq(0).all()
    with pytest.raises(ValueError, match="x must not overlap w"):
        both(qkv[:, :3], qkv[:, 2:5])
    assert qkv[:, :6].eq(1).all()


def test_a_written_tensor_ending_where_another_call_tensor_starts_is_written():
    """An `out` ending where `x` starts, or starting where it ends, runs and is written."""
    op = _probe(_into_out, outputs=_OUT)()
    storage, expected = torch.arange(16.0), torch.arange(16.0)
    for x, out in ((3, 0), (6, 9)):
        op(storage[x : x + 3], out=storage[out : out + 3])
        expected[out : out + 3] = expected[x : x + 3]
    assert storage.tolist() == expected.tolist()


def test_overlap_is_judged_in_bytes_and_only_between_tensors_holding_elements():
    """A float16 input overlaps a float32 `out` from its first byte inside it; an empty or
    absent input overlaps nothing. Every view starts on a 16-byte boundary."""
    signature = {
        "forall": {"M": "Dim"},
        "inputs": {
            "x": {"dtype": "float16", "shape": "[M]"},
            "e": {"dtype": "float16", "shape": "[0]", "type": "Tensor | None", "default": None},
        },
        "outputs": {"y": {"dtype": "float32", "shape": "[M]", "buffer": "out"}},
    }
    op = _probe(lambda self, x, e=None, *, out=None: out.copy_(x), **signature)()
    storage = torch.zeros(64, dtype=torch.uint8)
    out = storage[:32].view(torch.float32)
    for at, overlaps in ((16, True), (32, False)):
        x = storage[at : at + 16].view(torch.float16)
        with (
            pytest.raises(ValueError, match="out must not overlap x")
            if overlaps
            else (contextlib.nullcontext())
        ):
            op(x, out=out)
    assert op(x, storage[16:16].view(torch.float16), out=out) is out


@pytest.mark.parametrize("offset, overlaps", [(4, True), (8, False)])
def test_imported_device_views_are_checked_by_address(dlpack_device, offset, overlaps):
    """Distinct DLPack storages still overlap when their call tensors share bytes."""
    storage = torch.arange(24.0, device=dlpack_device)
    x = torch.from_dlpack(storage[:8])
    out = torch.from_dlpack(storage[offset : offset + 8])
    assert x.untyped_storage().data_ptr() != out.untyped_storage().data_ptr()
    op = _probe(_into_out, outputs=_OUT)()
    if overlaps:
        with pytest.raises(ValueError, match="out must not overlap x"):
            op(x, out=out)
    else:
        assert op(x, out=out) is out
        torch.testing.assert_close(out, x)


def test_equal_addresses_on_different_devices_do_not_overlap(device_beside_cpu):
    """Equal addresses on different devices do not overlap. The device view borrows a host
    pointer, so the test never reads its storage."""
    metadata = torch.zeros(8)
    storage = torch._C._construct_storage_from_data_pointer(
        metadata.data_ptr(), device_beside_cpu, metadata.nbytes
    )
    x = torch.empty(0, device=device_beside_cpu).set_(storage, 0, metadata.shape, metadata.stride())
    assert x.data_ptr() == metadata.data_ptr()
    ran = []

    def forward(self, x, metadata):
        ran.append(True)
        return x

    op = _probe(
        forward,
        boundary=False,
        inputs={"x": {**_T, "mutated": True}, "metadata": {**_T, "device": "cpu"}},
        outputs={"y": {**_T, "alias": "x"}},
    )()
    assert op(x, metadata) is x
    assert ran == [True]


_DECLARED = {
    "inputs": {"x": _T, "w": _T},
    "outputs": {"y": {**_T, "buffer": "out", "overlaps": ["x"]}},
}


def test_out_may_share_bytes_with_the_inputs_its_entry_lists_and_no_other():
    """An `out` overlapping an input its entry lists in `overlaps` runs and gives the
    reference result; overlapping another input is still rejected."""
    op = _probe(lambda self, x, w, *, out=None: out.copy_(x + w), **_DECLARED)()
    storage = torch.arange(8.0)
    x, w, out = storage[:3], torch.ones(3), storage[1:4]
    expected = x + w
    assert op(x, w, out=out) is out
    assert out.tolist() == expected.tolist()
    with pytest.raises(ValueError, match="out must not overlap w"):
        op(torch.ones(3), storage[4:7], out=storage[5:8])


def test_an_input_written_only_on_a_branch_overlaps_freely_off_it():
    """A conditionally written input is checked on the branch that writes it only."""
    signature = {
        "params": {"inplace": {"type": "bool"}},
        "inputs": {"x": {**_T, "mutated": "inplace"}, "w": _T},
        "outputs": {"y": {**_T, "alias": "x"}},
    }
    op = _probe(lambda self, x, w: x.add_(w) if self.inplace else x + w, **signature)(inplace=False)
    # Both views start on a 16-byte boundary.
    storage = torch.arange(12.0)
    x, w = storage[:8], storage[4:12]
    assert op(x, w).tolist() == (x + w).tolist()
    op.inplace = True
    with pytest.raises(ValueError, match="x must not overlap w"):
        op(x, w)
    assert storage.tolist() == list(range(12))


@pytest.mark.parametrize(
    "outputs, match",
    [
        ({"y": {**_T, "overlaps": ["x"]}}, "needs a written input or `buffer: out`"),
        ({"y": {**_T, "buffer": "out", "overlaps": ["v"]}}, "names other inputs, once each"),
        ({"y": {**_T, "buffer": "out", "overlaps": ["x", "x"]}}, "names other inputs, once each"),
    ],
)
def test_overlaps_sits_on_a_written_tensor_and_names_other_inputs_once(outputs, match):
    spec = {"family": "probe", "signature": {"forall": {"M": "Dim", "T": "DType[float32]"}}}
    spec["signature"].update(inputs={"x": _T}, outputs=outputs)
    with pytest.raises(ValueError, match=match):
        type("_OverlapsSpecFwdOp", (Op,), {"spec": spec})


def test_a_copied_call_records_and_returns_the_callers_tensors():
    """Copying is invisible past the implementation: the record holds the caller's metadata
    tensor and a named tuple result keeps its type."""
    ids = {"dtype": "int64", "shape": "[M]", "values": "sample_indices(M, M)"}
    op = _probe(lambda self, x, ids: x * 2, inputs={"x": _T, "ids": ids})()
    index = torch.zeros(5, dtype=torch.int64)[1:4].copy_(torch.arange(3))
    op(torch.ones(3), index)
    assert op.last_call.metadata["ids"] is index

    pair = collections.namedtuple("Pair", "y z")
    outputs = {"y": {**_T, "buffer": "out"}, "z": _T}
    op = _probe(lambda self, x, *, out=None: pair(out.copy_(x), x * 2), outputs=outputs)()
    out = _offset([0.0, 0.0, 0.0])
    result = op(torch.ones(3), out=out)
    assert type(result) is pair and result.y is out and out.tolist() == [1.0, 1.0, 1.0]


def test_a_subclass_is_copied_unless_its_storage_has_no_address():
    """A tensor subclass with real storage is aligned as a plain tensor is; a fake tensor,
    whose storage has no address to read, reaches the implementation as it was passed."""
    received = []
    op = _probe(lambda self, x: received.append(x) or x * 2, boundary=False)()
    x = _offset([1.0, 2.0, 3.0]).as_subclass(_Subclass)
    op(x)
    assert type(received[-1]) is _Subclass and received[-1].data_ptr() % 16 == 0
    with (
        unittest.mock.patch.object(
            torch._functorch.config, "fake_tensor_allow_unsafe_data_ptr_access", False
        ),
        FakeTensorMode(),
    ):
        x = torch.empty(4)[1:]
        op(x)
    assert received[-1] is x


@contextlib.contextmanager
def _strict_fake_mode():
    with (
        unittest.mock.patch.object(
            torch._functorch.config, "fake_tensor_allow_unsafe_data_ptr_access", False
        ),
        FakeTensorMode(),
    ):
        yield


def test_nonempty_meta_and_fake_view_aliases_are_rejected():
    """Fresh outputs without storage bytes — nonempty meta tensors and fake tensors — cannot
    alias an input, an `out` buffer, or an earlier fresh output, on cold or warm calls."""
    fresh = lambda c: torch.empty_like(c.x)  # noqa: E731
    two_fresh = lambda c: (torch.empty_like(c.x), torch.empty_like(c.x))  # noqa: E731
    out_and_fresh = lambda c: (c.out, torch.empty_like(c.x))  # noqa: E731
    view_cases = {
        "input view": ({}, fresh, lambda c: c.x.view_as(c.x)),
        "disjoint storage view of input": ({}, fresh, lambda c: c.x._base[3:]),
        "alias of earlier fresh output": (
            {"outputs": _TWO},
            two_fresh,
            lambda c: (y := torch.empty_like(c.x), y.view_as(y)),
        ),
        "view of out buffer": (
            {"outputs": {"y": _OUT["y"], "z": _T}},
            out_and_fresh,
            lambda c: (c.out, c.out.view_as(c.out)),
        ),
    }

    def _reply_single(replies: list):
        def forward(self, x, *, out=None):
            return replies.pop(0)(types.SimpleNamespace(op=self, x=x, out=out))

        return forward

    def _run(mode_name, make_storage, ctx):
        for case_name, (overrides, good, bad) in view_cases.items():
            with _case(f"{mode_name}, {case_name}"):
                buffered = any(o.get("buffer") for o in overrides.get("outputs", {}).values())
                cold_op = _probe(_reply_single([bad]), boundary=False, **overrides)()
                warm_op = _probe(_reply_single([good, bad]), boundary=False, **overrides)()
                with ctx():
                    storage = make_storage()
                    x = storage[:3]
                    kwargs = {"out": torch.empty_like(x)} if buffered else {}
                    with pytest.raises(RuntimeError, match="alias"):
                        cold_op(x, **kwargs)
                    warm_op(x, **kwargs)
                    kept = warm_op.last_call
                    with pytest.raises(RuntimeError, match="alias"):
                        warm_op(x, **kwargs)
                    assert warm_op.last_call is kept

    _run("meta", lambda: torch.empty(6, device="meta"), contextlib.nullcontext)
    _run("fake", lambda: torch.empty(6), _strict_fake_mode)


def test_fake_tensor_outside_fake_mode_does_not_read_data_ptr():
    """Fresh fake tensors checked outside FakeTensorMode do not read ``data_ptr()``, while a
    fake view alias is still rejected."""
    with _strict_fake_mode():
        x = torch.empty(4)
        fresh_y = torch.empty(4)
        alias_y = x.view_as(x)
    op_ok = _probe(lambda self, x: fresh_y, boundary=False)()
    assert op_ok(x) is fresh_y
    op_bad = _probe(lambda self, x: alias_y, boundary=False)()
    with pytest.raises(RuntimeError, match="alias"):
        op_bad(x)


def test_traced_check_rejects_real_tensor_view_alias(monkeypatch):
    """When ``_traced`` skips byte-extent comparison, ``_check_no_alias(..., traced=True)``
    still rejects a view alias of a nonempty real tensor while accepting a fresh output."""
    from tileops._ops import _aliasing

    monkeypatch.setattr(_aliasing, "_traced", lambda tensors: True)
    x = torch.ones(4)
    op_alias = _probe(lambda self, x: x.view_as(x), boundary=False)()
    with pytest.raises(RuntimeError, match="alias"):
        op_alias(x)
    # A subclass forces the full `_check` path so `_check_no_alias(..., traced=True)` also runs
    # for a non-aliasing fresh output.
    op_fresh = _probe(lambda self, x: torch.empty_like(x), boundary=False)()
    y = op_fresh(x.as_subclass(_Subclass))
    assert not torch._C._is_alias_of(y, x)
