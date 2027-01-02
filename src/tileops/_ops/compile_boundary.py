"""Resolve an op instance inside a ``torch.compile`` custom-op boundary.

The schema passes a string key because it cannot carry ``self`` and Dynamo keeps string
arguments constant. The registered instance runs outside tracing, keeping kernel
construction out of the graph.

Inductor caches a compiled graph on disk with the fake's output shapes in it, and the key is
one of the graph's constants. A key is ``<class>#<state>-<n>``: the class's qualified name, a
digest of the state the fake reads, and the instance's ordinal among the instances of its class
in this process. The ordinal resolves a key to one instance; the digest makes two processes
agree on a key only when their instances' fakes agree, so a later process reuses an earlier
one's graphs. A class another process may define otherwise is digested with a token of this
process, so graphs holding its key are never reused by another.

Assigning a param re-keys its op, so a compiled callable retraces; a param edited in place
leaves the key stale, which a compile tracing the op refuses. A state holding a value the
encoding does not read keys on a per-process identity: never shared, and never re-keyed.

`install_compile_boundary` registers, when an op's entry has no composition, one
compile-boundary operator per effect branch of the signature
`tileops._ops._signature_codegen.install` gave the class.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import inspect
import itertools
import json
import string
import sys
import uuid
import weakref
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch._guards import TracingContext, detect_fake_mode

from tileops._ops._naming import operator_name
from tileops._ops._signature_codegen import CheckError, in_tree, install, require
from tileops.manifest._signature import member_of
from tileops.manifest._values import ADTValue

if TYPE_CHECKING:
    from tileops._ops._signature_codegen import _SignaturePlan

_OP_REGISTRY: weakref.WeakValueDictionary[str, object] = weakref.WeakValueDictionary()
_ORDINALS: dict[str, itertools.count[int]] = {}
_RUN = uuid.uuid4().hex


def register_instance(op: object) -> str:
    """Register ``op`` and return its identity, ``<class>-<n>``, which `instance_key` extends."""
    name = _qualified_name(type(op))
    identity = f"{name}-{next(_ORDINALS.setdefault(name, itertools.count()))}"
    _OP_REGISTRY[identity] = op
    return identity


def instance_key(identity: str, state: Iterable[object]) -> str:
    """The key of the instance registered as *identity* while it holds *state*."""
    name, _, ordinal = identity.rpartition("-")
    encoder = _Encoder(local=name.startswith("~"))
    try:
        text = "\0".join(encoder.encode(v, 0) for v in state)
    except _OpaqueStateError:
        text = _RUN
    if encoder.local:
        text = f"{_RUN}\0{text}"
    return f"{name}#{hashlib.sha256(text.encode()).hexdigest()[:32]}-{ordinal}"


def get_instance(key: str) -> object:
    """Resolve a key `instance_key` returned.

    Raises:
        RuntimeError: The op instance was garbage-collected while a compiled callable still
            holds its key.
    """
    # The digest and ordinal hold neither `#` nor `-`; a class name may hold both.
    name, _, rest = key.rpartition("#")
    op = _OP_REGISTRY.get(f"{name}-{rest.rpartition('-')[2]}")
    if op is None:
        raise RuntimeError(
            f"the op instance {name.rpartition('.')[2]} that this compiled callable calls no "
            f"longer exists; keep the op instance alive as long as the compiled callable"
        )
    return op


def _qualified_name(cls: type) -> str:
    """``module.qualname`` when that path names *cls*, else that name prefixed with ``~``.

    The ``~`` marks a class another process may give the same name to a different body.
    """
    name = f"{cls.__module__}.{cls.__qualname__}"
    found = sys.modules.get(cls.__module__)
    for part in cls.__qualname__.split("."):
        found = getattr(found, part, None)
    return name if found is cls else f"~{name}"


class _OpaqueStateError(Exception):
    """The state holds a value the encoding does not read."""


class _Encoder:
    """Encodes values as text equal across processes exactly when the values are equal.

    It reads the values a manifest param holds: scalars, dtypes, devices, enum members, types,
    lists, tuples, dicts, ADT literals and dataclasses, nested at most `_MAX_DEPTH` deep. Any
    other value, a subclass of one of these among them, raises `_OpaqueStateError`. A class
    another process may define otherwise sets `local`.
    """

    # Past this nesting the encoding would approach the interpreter's recursion limit.
    _MAX_DEPTH = 64
    # Stands for a dataclass field never set.
    _UNSET = object()

    def __init__(self, local: bool) -> None:
        """Start with `local` already set when the class itself is local."""
        self.local = local
        # The containers being encoded, outermost first; meeting one again is a cycle.
        self._open: list[object] = []

    def encode(self, value: object, depth: int) -> str:
        """*value*, found *depth* levels down, as text.

        Raises:
            _OpaqueStateError: *value* holds a value the encoding does not read.
        """
        if depth > self._MAX_DEPTH:
            raise _OpaqueStateError
        depth += 1
        kind = type(value)
        if kind is int:
            # Hexadecimal has no digit limit, where `repr` refuses a long integer.
            return f"int:{value:x}"
        if value is None or kind in (bool, float, str):
            return f"{kind.__name__}:{value!r}"
        if kind in (torch.dtype, torch.device):
            return f"{kind.__name__}:{value}"
        if isinstance(value, (type, enum.Enum)):
            cls = value if isinstance(value, type) else kind
            name = _qualified_name(cls)
            self.local |= name.startswith("~")
            if isinstance(value, type):
                return name
            # Expressions read a member's value, so it is part of what the fake reads.
            return f"{name}.{value.name}={self.encode(value.value, depth)}"
        if kind not in (list, tuple, dict, ADTValue) and not dataclasses.is_dataclass(value):
            raise _OpaqueStateError
        for index, open_value in enumerate(self._open):
            if open_value is value:
                return f"^{index}"
        self._open.append(value)
        try:
            if kind is dict:
                items = (
                    f"{self.encode(k, depth)}={self.encode(v, depth)}" for k, v in value.items()
                )
                return f"dict({','.join(items)})"
            if kind in (list, tuple):
                return f"{kind.__name__}({','.join(self.encode(v, depth) for v in value)})"
            # An attribute assigned on an ADT literal shadows the field of its name, so all of
            # them count; a dataclass field never set is marked apart from any value.
            items = (
                vars(value).items()
                if kind is ADTValue
                else (
                    (f.name, getattr(value, f.name, self._UNSET)) for f in dataclasses.fields(value)
                )
            )
            fields = ",".join(
                f"{n}=" + ("unset" if v is self._UNSET else self.encode(v, depth)) for n, v in items
            )
            return f"{self.encode(kind, depth)}({fields})"
        finally:
            self._open.pop()


# ---------------------------------------------------------------- compile boundary


class _CompileBoundary:
    """The compile-boundary operators of one class: one per effect branch.

    A branch is the set of inputs a call writes, whether it passes `out`, and the outputs it
    emits; its operator's schema, written arguments and fake follow from the signature there.
    A composite method may also need a checked shared destination before its first write.
    """

    # Where one output of `forward` comes from on a branch: `_branch` records it, `call` reads it.
    _ABSENT, _FROM_INPUT, _FROM_OUT, _FROM_RESULT = 0, 1, 2, 3
    _ONLY_RESULT = ((_FROM_RESULT, 0),)

    def __init__(self, cls: type, plan: _SignaturePlan, family: str):
        """Register one operator per effect branch of *plan*'s signature.

        `forward`'s code-defined execution parameters follow the signature's arguments in every
        schema, typed by their annotations.
        """
        self.plan, self.branches = plan, {}
        # Each input's operator slots, `(schema type, slot name, member)`: one per member that
        # is not None, a tensor member under the input's own name.
        self.slots = {name: t.slots for name, t in plan.sig.inputs.items()}
        prefix = {"self", "out", *plan.sig.inputs}
        parameters = [
            p for p in inspect.signature(cls.forward).parameters.values() if p.name not in prefix
        ]
        self.execution = [(p.name, _schema_type(cls, p)) for p in parameters]
        stem = f"tileops::{operator_name(family, cls.__name__)}"
        if not in_tree(cls):
            # Its own namespace and module, so it never takes an in-tree op's operator name.
            module = cls.__module__.replace(".", "_")
            stem = f"tileops_ext::{module}_{operator_name(family, cls.__name__)}"
        registered = []
        branches = set(plan.effects.values())
        for effect in sorted(branches, key=lambda k: (sorted(k[0]), k[1], sorted(k[2]))):
            written, out, emitted = effect
            suffix = (
                "".join(f"_writes_{w}" for w in sorted(written))
                + ("_out" if out else "")
                + "".join(f"_without_{o}" for o in plan.sig.outputs if o not in emitted)
            )
            self.branches[effect] = self._branch(
                self._register(f"{stem}{suffix}", *effect), *effect
            )
            registered.append(f"{stem}{suffix}")
        if hasattr(cls, "preflight_output"):
            registered.append(f"{stem}_checked_output")
            cls.checked_output = self._checked_output(registered[-1])
        cls.compile_op_names = tuple(registered)
        # Where each presence-keyed axis sits among the operator's tensor arguments: its
        # index in the signature's inputs, or None for `out`.
        order = list(plan.sig.inputs)
        self.presence = tuple(order.index(a) if a in order else None for a in plan.tensor_axes)

    @staticmethod
    def _checked_output(name: str):
        """Keep a composite's dispatch checks on the producer of its shared destination.

        Both launches consume views of this tensor. A separate check returning nothing
        could be dropped or moved past a state update by the compiler. ``preflight_output``
        must not write an input: the operator declares that it mutates none.
        """

        @torch.library.custom_op(name, mutates_args=())
        def allocate(
            like: torch.Tensor, shape: list[int], inputs: list[torch.Tensor | None], key: str
        ) -> torch.Tensor:
            out = like.new_empty(shape)
            get_instance(key).preflight_output(out, *inputs)
            return out

        @allocate.register_fake
        def fake(like, shape, inputs, key):
            return like.new_empty(shape)

        def checked_output(op, like, shape, *inputs):
            if not _eager_state_plain() or type(like) is not torch.Tensor or like.is_meta:
                return allocate(like, list(shape), list(inputs), op._instance_key)
            out = like.new_empty(shape)
            op.preflight_output(out, *inputs)
            return out

        return checked_output

    def _schema(self, written: frozenset, out: bool, emitted: frozenset) -> str:
        """The operator's schema: every input positional in signature order, a `kw_only` one
        included, since `torch.library.custom_op` refuses a keyword-only tensor, then `out`, the
        execution parameters and the instance key."""
        aliases = iter(string.ascii_lowercase)
        args = []
        for name, slots in self.slots.items():
            mark = f"({next(aliases)}!)" if name in written else ""
            for kind, slot, _ in slots:
                if mark:
                    kind = f"Tensor{mark}{kind.removeprefix('Tensor')}"
                args.append(f"{kind} {slot}")
        if out:
            args.append(f"Tensor({next(aliases)}!) out")
        args += [f"{kind} {name}" for name, kind in self.execution]
        args.append("str instance_key")
        returned = self._returned(written, out, emitted)
        if not returned:
            return f"({', '.join(args)}) -> ()"
        kinds = ["Tensor"] * len(returned)
        return f"({', '.join(args)}) -> {kinds[0] if len(kinds) == 1 else '(' + ', '.join(kinds) + ')'}"

    def _returned(self, written: frozenset, out: bool, emitted: frozenset) -> list[str]:
        """The outputs an operator returns: emitted ones that are not an input or the `out`."""
        return [
            o
            for o, t in self.plan.sig.outputs.items()
            if o in emitted and t.alias not in written and not (out and t.buffer)
        ]

    def pack(self, inputs: tuple) -> tuple:
        """*inputs*, one per declared input, as the operator's input slots: an argument with one
        slot in it as passed, any other in the slot of the member it holds and None in its other
        slots."""
        out = []
        for value, slots in zip(inputs, self.slots.values(), strict=True):
            if len(slots) == 1:
                out.append(value)
                continue
            held = None if value is None else member_of(value, tuple(m for _, _, m in slots))
            out += [value if member == held else None for _, _, member in slots]
        return tuple(out)

    def unpack(self, values: tuple) -> tuple:
        """The operator's input slots as one argument per declared input: the one slot passed,
        or None when the input's type holds None and no slot is passed.

        Raises:
            CheckError: Several slots of one input are passed, or none of one that cannot be None.
        """
        out, k = [], 0
        for name, slots in self.slots.items():
            passed = [v for v in values[k : k + len(slots)] if v is not None]
            k += len(slots)
            nullable = "None" in self.plan.sig.inputs[name].members
            if len(passed) > 1 or (not passed and not nullable and len(slots) > 1):
                raise CheckError(f"{self.plan.sig.name}: pass exactly one of the slots of {name}")
            out.append(passed[0] if passed else None)
        return tuple(out)

    def _register(self, name: str, written: frozenset, out: bool, emitted: frozenset):
        sig, count = self.plan.sig, sum(len(s) for s in self.slots.values())
        returned = self._returned(written, out, emitted)
        schema = self._schema(written, out, emitted)

        tail = count + int(out)

        def operator(*args):
            *values, key = args
            op = get_instance(key)
            writes = {"out": values[count]} if out else {}
            execution = (
                dict(zip((n for n, _ in self.execution), values[tail:], strict=True))
                if self.execution
                else {}
            )
            result = op._execute(self.unpack(tuple(values[:count])), writes, written, execution)
            if not returned:
                return None
            if len(sig.outputs) == 1:
                return result
            items = dict(zip(sig.outputs, result, strict=True))
            picked = tuple(items[o] for o in returned)
            return picked[0] if len(picked) == 1 else picked

        def fake(*args):
            *tensors, key = args
            op = get_instance(key)
            tracing = TracingContext.try_get() is not None
            if tracing and key != instance_key(op._instance_identity, op._instance_key_state()):
                raise RuntimeError(
                    f"{sig.name}: a param changed in place since "
                    f"it was assigned; assign the new value to the op, which keys its "
                    f"compiled graphs on it"
                )
            passed = dict(zip(sig.inputs, self.unpack(tuple(tensors[:count])), strict=True))
            # What construction solved, for the params as they are: an eager call that reused
            # a plan solved nothing.
            op._construction_indices = type(op)._check_construction(op)
            call = self.plan.check(op, passed | ({"out": tensors[count]} if out else {}))
            values = self.plan.values.get(call.branch_key)
            if values is not None:
                values(op, passed, call.indices)
            built = tuple(
                torch.empty(
                    call.tensors[o][0], dtype=getattr(torch, call.tensors[o][1]), device=call.device
                )
                for o in returned
            )
            if detect_fake_mode() is None and not torch.compiler.is_compiling():
                # An eager call on meta tensors completes here, not in `operator`; it runs no
                # sub-op, so it completes as soon as it is checked.
                op._complete_unplanned(call)
            return None if not built else built[0] if len(built) == 1 else built

        operator.__name__ = name.replace("::", "_")
        registered = torch.library.custom_op(
            name, mutates_args=tuple(sorted(written)) + (("out",) if out else ()), schema=schema
        )(operator)
        # Registered even for an operator that returns nothing, so its eager call on meta
        # tensors runs the checks and completes like any other.
        registered.register_fake(fake)
        return registered

    def _branch(self, operator, written: frozenset, out: bool, emitted: frozenset) -> tuple:
        """What a call on this effect branch needs beyond its arguments.

        `(operator, out, returns, picks, mutated)`: *mutated* is the indices into the
        operator's tensor arguments it writes. *picks* says where each output of `forward` comes
        from, in declaration order: `(_ABSENT,)`, `(_FROM_INPUT, index into inputs)`,
        `(_FROM_OUT,)`, or `(_FROM_RESULT, index into what the operator returned)`. The branch
        fixes every one of them, so a call reads them instead of deriving them.
        """
        sig, order = self.plan.sig, list(self.plan.sig.inputs)
        returned = self._returned(written, out, emitted)
        picks = []
        for o, t in sig.outputs.items():
            if o not in emitted:
                picks.append((self._ABSENT,))
            elif t.alias in written:
                picks.append((self._FROM_INPUT, order.index(t.alias)))
            elif out and t.buffer:
                picks.append((self._FROM_OUT,))
            else:
                picks.append((self._FROM_RESULT, returned.index(o)))
        mutated = tuple(order.index(w) for w in sorted(written)) + ((len(order),) if out else ())
        return operator, out, len(returned), tuple(picks), mutated

    def call(self, op, inputs: tuple, writes: dict, execution: dict):
        """Run one call on the route the dispatcher would take, and return what `forward` returns.

        A plain eager call runs the op's executor directly, below the in-place bookkeeping as
        the dispatcher runs the body, then does that bookkeeping itself: one version bump per
        mutated argument passed. Any other call enters the operator of its effect branch.
        """
        if writes:
            require(
                all(isinstance(v, torch.Tensor) for v in writes.values()),
                f"{self.plan.sig.name}: 'out' is not a tensor",
            )
        out = writes.get("out")
        # Only a plain eager call with no execution argument runs directly; anything else
        # reaches the operator, whose schema judges it.
        key, addresses = (
            self.plan.observe(op, inputs, writes, execution, True)
            if not self.execution and _eager_state_plain()
            else (None, None)
        )
        if key is not None:
            plan = op._plans.get(key)
            effect = plan.effect if plan is not None else self._effect(op, inputs, writes)
            written = effect[0]
            mutated = self.branches[effect][4]
            try:
                with torch._C._AutoDispatchBelowADInplaceOrView():
                    result = op._execute(inputs, writes, written, execution, key, plan, addresses)
                # The outputs as the operator returns them: several are a tuple.
                return tuple(result) if type(result) is list else result
            finally:
                # An absent optional argument has no version to bump.
                for i in mutated:
                    t = out if i == len(inputs) else inputs[i]
                    if t is not None:
                        torch.autograd.graph.increment_version(t)
        operator, out_passed, returns, picks, _ = self.branches[self._effect(op, inputs, writes)]
        args = (
            *self.pack(inputs),
            *([out] if out_passed else []),
            *(execution[n] for n, _ in self.execution),
            op._instance_key,
        )
        result = operator(*args)
        if picks == self._ONLY_RESULT:
            return result
        items = result if returns > 1 else (result,)
        values = [
            None
            if pick[0] == self._ABSENT
            else inputs[pick[1]]
            if pick[0] == self._FROM_INPUT
            else out
            if pick[0] == self._FROM_OUT
            else items[pick[1]]
            for pick in picks
        ]
        return None if not values else values[0] if len(values) == 1 else tuple(values)

    def _effect(self, op, inputs: tuple, writes: dict) -> tuple:
        """The effect branch of a call that no plan has settled yet."""
        present = tuple(
            self.plan.state(a, writes.get("out") if i is None else inputs[i])
            for a, i in zip(self.plan.tensor_axes, self.presence, strict=True)
        )
        return self.plan.effect_branch(op, present)

    def build_call_boundary(self, cls: type):
        """`_call_boundary` for *cls*: `forward`'s parameters, each of the same kind, bound by
        plain Python arguments."""
        parameters = list(inspect.signature(cls.forward).parameters.values())[1:]
        defaults = {f"_d{i}": p.default for i, p in enumerate(parameters)}
        formal = []
        for i, p in enumerate(parameters):
            if p.kind is inspect.Parameter.KEYWORD_ONLY and "*" not in formal:
                formal.append("*")
            formal.append(p.name if p.default is inspect.Parameter.empty else f"{p.name}=_d{i}")
        inputs = "".join(f"{n}, " for n in self.plan.sig.inputs)
        writes = "{'out': out} if out is not None else {}" if self.plan.sig.has_out else "{}"
        execution = ", ".join(f"{n!r}: {n}" for n, _ in self.execution)
        source = (
            f"def _call_boundary(self, {', '.join(formal)}):\n"
            f"    return _boundary.call(self, ({inputs}), {writes}, {{{execution}}})"
        )
        scope = {**defaults, "_boundary": self}
        exec(compile(source, f"<{cls.__name__} boundary>", "exec"), scope)
        return scope["_call_boundary"]


def _eager_state_plain() -> bool:
    """Whether no compilation, mode, transform, forward-AD level, autocast region or profiler
    would make the dispatcher do more than forward an eager call to its body."""
    return not (
        torch.compiler.is_compiling()
        or torch._C._len_torch_dispatch_stack() > 0
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._functorch.peek_interpreter_stack() is not None
        or torch.autograd.profiler._is_profiler_enabled
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._is_any_autocast_enabled()
    )


def _schema_type(cls: type, parameter: inspect.Parameter) -> str:
    """The operator-schema type of one execution parameter, from its annotation."""
    kinds = {int: "SymInt", float: "float", bool: "bool", str: "str"}
    annotation = parameter.annotation
    if isinstance(annotation, str):
        annotation = {t.__name__: t for t in kinds}.get(annotation)
    if annotation not in kinds:
        raise TypeError(
            f"{cls.__name__}.forward: execution parameter {parameter.name!r} needs an int, "
            "float, bool or str annotation to cross the compile boundary"
        )
    return kinds[annotation]


def install_compile_boundary(cls: type, entry: dict) -> None:
    """Register the compile-boundary operators of `cls`, which :func:`install` gave its
    entry's methods, when the entry has no composition. Such an op must compile cold with
    `fullgraph=True`.

    A class without them names no operator, whatever a base class it inherits names.
    """
    if entry.get("composition"):
        cls.compile_op_names = ()
        cls._instance_key_names = ()
        return
    boundary = _CompileBoundary(cls, cls._signature, entry["family"])
    sig = cls._signature.sig
    cls._instance_key_names = tuple(sig.params)
    cls._instance_key_entry = json.dumps(entry, sort_keys=True, default=repr)
    cls._call_boundary = boundary.build_call_boundary(cls)


def maybe_install_signature(cls: type, entry: dict | None) -> bool:
    """Install :func:`op_entry`'s *entry* and its compile boundary; True if installed."""
    if not isinstance(entry, dict) or not install(cls, entry):
        return False
    install_compile_boundary(cls, entry)
    return True
