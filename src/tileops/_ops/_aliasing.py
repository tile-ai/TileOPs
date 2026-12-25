"""Memory checks of an op call: which call tensors may share bytes, what an implementation's
results may alias, and the aligned copies a call is staged through."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from tileops._ops._signature_codegen import CheckError, eq, leaves, require

if TYPE_CHECKING:
    from tileops._ops._signature_codegen import SignatureCall
    from tileops._ops.op_base import Op, _Plan
    from tileops.manifest._signature import Signature


def address(t: object) -> int | None:
    """The address *t* starts at, or None for an absent value, a scalar, or a tensor whose
    storage has no address: a fake one, or a wrapper refusing the read."""
    if not isinstance(t, torch.Tensor) or isinstance(t, FakeTensor):
        return None
    try:
        return t.data_ptr()
    except RuntimeError:
        return None


def _element_span(t: torch.Tensor) -> int:
    """The elements from the first element of *t*, which holds one, to its last, holes of a
    strided layout included."""
    return sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True)) + 1


def overlaps_itself(t: torch.Tensor) -> bool:
    """Whether two elements of *t*, which holds one, share an address.

    torch decides most layouts. One it cannot is disjoint when, its dimensions of more than
    one element ordered by stride, each stride passes the farthest element the smaller ones
    reach, and overlaps when it holds more elements than the addresses it spans; any other
    is the caller's obligation, since deciding it reads every offset.
    """
    overlap = torch._debug_has_internal_overlap(t)
    if overlap != 2:
        return overlap == 1
    reach = 0
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t.stride(), strict=True) if n > 1):
        if stride <= reach:
            return t.numel() > _element_span(t)
        reach += (size - 1) * stride
    return False


def _byte_layout(t: torch.Tensor) -> tuple:
    """``(dims, element bytes)`` of *t*: each dimension of more than one element as
    ``(elements, stride in bytes)``."""
    size = t.element_size()
    dims = tuple((n, s * size) for n, s in zip(t.shape, t.stride(), strict=True) if n > 1)
    return dims, size


def apart(a: int, first: tuple, b: int, second: tuple) -> bool:
    """Whether tensors of byte layouts *first* and *second* (:func:`_byte_layout`) starting
    at addresses *a* and *b* provably share no byte though their spans meet.

    They do where some period ``p``, one of their strides, divides every stride of either at
    least ``p``: each tensor's bytes then lie, modulo ``p``, on one arc from its start's
    residue, as long as its strides below ``p``, which leave no other trace, span; two arcs
    that do not meet hold no common byte. Column slices of one row-major buffer pass with the
    row as ``p``.
    """
    (dims_a, size_a), (dims_b, size_b) = first, second
    for p in sorted({s for _, s in (*dims_a, *dims_b) if s > 0}):
        arcs = []
        for dims, size in ((dims_a, size_a), (dims_b, size_b)):
            if any(s >= p and s % p for _, s in dims):
                break
            arcs.append(sum((n - 1) * s for n, s in dims if s < p) + size)
        else:
            gap = (b - a) % p
            if arcs[0] <= gap and arcs[1] <= p - gap:
                return True
    return False


def overlap_checks(
    op_name: str, names: tuple, tensors: tuple, written: frozenset, overlaps: Mapping
) -> tuple:
    """The ``(position, other position, span, other span, layout, other layout, message)`` of
    each pair of *tensors*, in slots *names*, that must share no byte: one of the two is in
    *written*, neither names the other in its *overlaps* entry, and both hold elements on one
    device off the meta device. A span is the bytes from a tensor's first element to the end of
    its last; a layout is its :func:`_byte_layout`, which tells interleaved tensors apart.
    """
    if not written:
        return ()
    spans = [
        0
        if not isinstance(t, torch.Tensor) or t.is_meta or not t.numel()
        else _element_span(t) * t.element_size()
        for t in tensors
    ]
    checks = []
    for i, name in enumerate(names):
        if name not in written or not spans[i]:
            continue
        for j, other in enumerate(names):
            # A pair of written slots is checked once, from the earlier one.
            if j == i or not spans[j] or (other in written and j < i):
                continue
            if other in overlaps.get(name, ()) or name in overlaps.get(other, ()):
                continue
            if tensors[i].device == tensors[j].device:
                message = f"{op_name}: {name} must not overlap {other} in memory"
                layouts = (_byte_layout(tensors[i]), _byte_layout(tensors[j]))
                checks.append((i, j, spans[i], spans[j], *layouts, message))
    return tuple(checks)


def aligned(
    op: Op, plan: _Plan, inputs: tuple, writes: dict[str, torch.Tensor], written: frozenset
) -> tuple[tuple, dict, tuple]:
    """*inputs* and *writes* with each tensor at a position in ``plan.copied``, counting
    *inputs* then *writes*, replaced by an aligned copy, and the ``(copy, caller's tensor)``
    pairs to copy back.

    A copy holds the caller's values, so an element the implementation leaves unwritten keeps
    them. *written* names the inputs the implementation writes; every entry of *writes* is
    written. A copy hides no overlap: the call has been checked to write no tensor sharing a
    byte with another.
    """
    passed = leaves((*inputs, *writes.values()))
    back = plan.staging.get(written)
    if back is None:
        names = leaf_names((*type(op)._signature.sig.inputs, *writes), (*inputs, *writes.values()))
        writing = written.union(writes) if writes else written
        back = plan.staging[written] = tuple(i for i in plan.copied if names[i] in writing)
    tensors = list(passed)
    for i in plan.copied:
        tensors[i] = passed[i].clone()
    count = len(leaves(inputs))
    if writes:
        writes = dict(zip(writes, tensors[count:], strict=True))
    back = tuple([(tensors[i], passed[i]) for i in back]) if back else ()
    return _regrouped(inputs, tensors[:count]), writes, back


def leaf_names(names: tuple, slots: tuple) -> tuple:
    """The slot name of each of :func:`leaves` of *slots*, whose names are *names*."""
    return tuple(
        name
        for name, value in zip(names, slots, strict=True)
        for _ in (value if isinstance(value, (list, tuple)) else (value,))
    )


def _regrouped(slots: tuple, flat: list) -> tuple:
    """*slots* with their :func:`leaves` replaced, in order, by *flat*: a tensor sequence keeps
    its list or tuple type."""
    out, k = [], 0
    for value in slots:
        if isinstance(value, (list, tuple)):
            out.append(type(value)(flat[k : k + len(value)]))
            k += len(value)
        else:
            out.append(flat[k])
            k += 1
    return tuple(out)


def restored(result: object, back: tuple) -> object:
    """*result* with each written copy in *back* replaced by the caller's tensor, in the
    sequence type *result* has."""
    callers = {id(copy): caller for copy, caller in back}
    if not isinstance(result, (tuple, list)):
        return callers.get(id(result), result)
    items = [callers.get(id(t), t) for t in result]
    kind = type(result)
    if kind in (tuple, list):
        return kind(items)
    # A named tuple takes its fields one by one; a structseq takes one sequence.
    return kind._make(items) if hasattr(kind, "_make") else kind(items)


class ResultCheck:
    """What one checked call's implementation must return, settled once from the call.

    Each output slot is checked on its own: an absent one is None, a buffered one is the `out`
    passed, one aliasing an input the call writes is that input; each returned tensor then has
    its predicted shape, dtype, device and layout, and a fresh one shares no storage with a
    tensor passed or held or with an output before it.
    """

    # What one output slot must hold.
    _ABSENT, _OUT, _ALIAS, _FRESH = 0, 1, 2, 3

    __slots__ = (
        "name",
        "slots",
        "multiple",
        "device",
        "single",
        "direct",
        "storages",
        "holding",
        "aliased",
    )

    def __init__(self, sig: Signature, call: SignatureCall, inputs: tuple, writes: dict):
        """Settle the slots of *sig*'s outputs at the effect branch *call* took, and what the
        storage check reads of a call passing tensors laid out as *inputs*, in signature order,
        and *writes*, the caller's buffers by name; it holds none of them."""
        self.name, self.device = sig.name, call.device
        self.multiple = len(sig.outputs) > 1
        order = list(sig.inputs)
        slots = []
        for name, decl in sig.outputs.items():
            if name not in call.tensors:
                slots.append((name, self._ABSENT, None, None, None, False))
                continue
            shape, dtype = call.tensors[name]
            if decl.buffer and call.has_out:
                kind, source = self._OUT, None
            elif decl.alias in call.written:
                # The aliased input by its position among the inputs.
                kind, source = self._ALIAS, order.index(decl.alias)
            else:
                kind, source = self._FRESH, None
            slots.append((name, kind, source, shape, getattr(torch, dtype), decl.contiguous))
        self.slots = tuple(slots)
        # The one fresh output of a call that returns nothing else, the common case:
        # `(shape, dtype, contiguous)`.
        fresh = len(slots) == 1 and slots[0][1] == self._FRESH
        self.single = slots[0][3:] if fresh else None
        # What the storage check of a fresh output reads. The specialization fixes each value
        # passed: its type, a tensor's shape and device, a sequence's length. So it fixes
        # which tensors passed hold storage bytes, by position among them, which fresh
        # outputs hold bytes, in slot order, and whether any of either holds none, so that
        # torch is asked of its aliasing; a call reads only the storages. `storages` is None
        # when a value passed is neither a plain tensor, None nor a number: the full check
        # judges every such call. The values passed are the inputs as they are when
        # `direct`, else the inputs' leaves then the caller's buffers.
        self.direct = not writes and not any(isinstance(v, (list, tuple)) for v in inputs)
        storages, aliased = [], False
        for i, t in enumerate((*leaves(inputs), *writes.values())):
            if type(t) is torch.Tensor:
                if t.numel() == 0 or t.is_meta:
                    aliased = True
                else:
                    storages.append(i)
            elif not (t is None or isinstance(t, (bool, int, float))):
                storages = None
                break
        self.storages = None if storages is None else tuple(storages)
        meta = call.device is not None and call.device.type == "meta"
        self.holding = tuple(
            not meta and math.prod(shape) > 0
            for _, kind, _, shape, _, _ in slots
            if kind == self._FRESH
        )
        self.aliased = aliased or not all(self.holding)

    def empty_result(self, inputs: tuple, writes: dict) -> object:
        """What ``forward`` returns for a call that writes nothing: each slot as the call
        predicts it, a fresh output as a new tensor of the checked shape and dtype on the call
        device; *inputs* are in signature order, *writes* the caller's buffers by name.
        """
        values = []
        for _, kind, source, shape, dtype, _ in self.slots:
            if kind == self._ABSENT:
                values.append(None)
            elif kind == self._OUT:
                values.append(writes["out"])
            elif kind == self._ALIAS:
                values.append(inputs[source])
            else:
                values.append(torch.empty(shape, dtype=dtype, device=self.device))
        return None if not values else values[0] if len(values) == 1 else tuple(values)

    def __call__(self, result, inputs: tuple, writes: dict, op) -> None:
        """Check *result*, what the implementation returned for *inputs* in signature order
        and *writes*, the caller's buffers by name, on *op*.

        No fresh output may alias an input or an earlier output, empty ones included, as the
        dispatcher requires of an operator, whether or not the call goes through it.

        A result of plain tensors that holds what the call predicts is accepted by
        :meth:`_accepted` and :meth:`_settled`; anything else, a fault among it, is judged by
        the full check, which names the fault.

        Raises:
            CheckError: A slot holds anything other than what the call predicts for it.
            RuntimeError: A fresh output aliases an input or another output.
        """
        single = self.single
        if single is not None and not writes and type(result) is torch.Tensor:
            shape, dtype, contiguous = single
            if (
                result.shape == shape
                and result.dtype is dtype
                and result.device == self.device
                and (not contiguous or result.is_contiguous())
                and self._settled((result,), inputs, writes)
            ):
                return
        elif (fresh := self._accepted(result, inputs, writes)) is not None and self._settled(
            fresh, inputs, writes
        ):
            return
        traced = self._check(result, inputs, writes, op)
        _check_no_alias(
            self.name, self._fresh(result), (*leaves(inputs), *writes.values()), traced=traced
        )

    def _accepted(self, result, inputs: tuple, writes: dict) -> tuple | None:
        """The fresh outputs of *result* when each slot holds what the call predicts for it
        as a plain tensor, or None when the full check must judge it.

        It accepts only what :meth:`_check` accepts short of the storage extents, which
        :meth:`_settled` compares, and raises nothing: it runs on every call, so it reads each
        output once and leaves every fault to the check that names it.
        """
        slots = self.slots
        if not slots:
            return None
        if self.multiple:
            if not isinstance(result, (tuple, list)) or len(result) != len(slots):
                return None
            items = result
        else:
            items = (result,)
        fresh = []
        device = self.device
        for item, (_, kind, source, shape, dtype, contiguous) in zip(items, slots, strict=True):
            if kind == self._ABSENT:
                if item is not None:
                    return None
                continue
            if (
                (kind == self._OUT and item is not writes.get("out"))
                or (kind == self._ALIAS and item is not inputs[source])
                or type(item) is not torch.Tensor
                or item.shape != shape
                or item.dtype is not dtype
                or item.device != device
                or (contiguous and not item.is_contiguous())
            ):
                return None
            if kind == self._FRESH:
                fresh.append(item)
        return tuple(fresh)

    def _settled(self, fresh: tuple, inputs: tuple, writes: dict) -> bool:
        """Whether the storage check of the *fresh* outputs, plain tensors as the call
        predicts them, is settled: True once no one shares a storage byte with another or with
        a tensor passed, and none aliases one; False when a value passed is not one this check
        reads or two storages meet, so the full check must judge the call. An empty or meta
        tensor has no bytes to compare, so its aliasing is asked of torch, as the full check
        asks it.

        Raises:
            RuntimeError: A fresh output aliases an input or another output.
        """
        # `_overlaps` inlined over the storages the specialization says hold bytes: each extent
        # is read once, and a device only where two extents meet.
        storages = self.storages
        if storages is None:
            return False
        extents = []
        for item, holding in zip(fresh, self.holding, strict=True):
            if not holding:
                continue
            start, end = _bytes(item)
            for first, last, other in extents:
                if first < end and start < last and other.device == item.device:
                    return False
            extents.append((start, end, item))
        if extents:
            passed = inputs if self.direct else (*leaves(inputs), *writes.values())
            for i in storages:
                t = passed[i]
                first, last = _bytes(t)
                for start, end, item in extents:
                    if first < end and start < last and t.device == item.device:
                        return False
        if self.aliased and fresh:
            _check_no_alias(self.name, fresh, (*leaves(inputs), *writes.values()))
        return True

    def _fresh(self, result) -> tuple:
        """The tensors *result*, which this check accepted, holds in its fresh slots."""
        if not self.slots:
            return ()
        items = tuple(result) if self.multiple else (result,)
        return tuple(
            item for item, slot in zip(items, self.slots, strict=True) if slot[1] == self._FRESH
        )

    def _check(self, result, inputs: tuple, writes: dict, op) -> bool:
        name, slots = self.name, self.slots
        if not slots:
            require(result is None, f"{name}: forward returns a value but declares no output")
            return False
        if self.multiple:
            items = tuple(result) if isinstance(result, (tuple, list)) else (result,)
            if len(items) != len(slots):
                raise CheckError(f"{name}: forward returns {len(items)} outputs")
        else:
            items = (result,)
        # Storage a fresh output may not share: every tensor passed or held, and each output
        # before it. Gathered at the first fresh output.
        taken = None
        traced = False
        returned = []
        for item, (slot, kind, source, shape, dtype, contiguous) in zip(items, slots, strict=True):
            if kind == self._ABSENT:
                if item is not None:
                    raise CheckError(f"{name}: {slot} is returned where it is absent")
                continue
            if kind == self._OUT and item is not writes["out"]:
                raise CheckError(f"{name}: {slot} must be the `out` it was given")
            if kind == self._ALIAS and item is not inputs[source]:
                alias = list(type(op)._signature.sig.inputs)[source]
                raise CheckError(f"{name}: {slot} must be the input {alias}")
            if not isinstance(item, torch.Tensor):
                raise CheckError(f"{name}: {slot} is not a tensor")
            got = item.shape
            if got != shape:
                same = eq(tuple(got), shape)
                if same is not True:
                    # A symbolic comparison goes to torch._check; a plain False fails here.
                    require(same, f"{name}: {slot} has shape {tuple(got)}")
            if item.dtype is not dtype:
                raise CheckError(f"{name}: {slot} has dtype {item.dtype}")
            if item.device != self.device:
                raise CheckError(f"{name}: {slot} is not on the call device")
            if contiguous and not item.is_contiguous():
                raise CheckError(f"{name}: {slot} must be contiguous")
            if kind == self._FRESH:
                if taken is None:
                    passed = (*leaves(inputs), *writes.values())
                    taken = [t for t in passed if isinstance(t, torch.Tensor)]
                    traced = _traced((*taken, *items))
                    # Each storage extent read once, the outputs' added as they pass.
                    extents = [] if traced else [_extent(t) for t in (*taken, *returned)]
                if not traced:
                    extent = _extent(item)
                    if _overlaps(extent, extents):
                        raise CheckError(
                            f"{name}: {slot} shares storage with a tensor it does not declare "
                            f"as its alias"
                        )
                    extents.append(extent)
            elif taken is not None and not traced:
                extents.append(_extent(item))
            returned.append(item)
        return traced


def _traced(tensors: tuple) -> bool:
    """Whether *tensors* may be fake, so they carry no storage to compare.

    Plain tensors outside compilation are real, so only a call holding another tensor type
    asks for the fake mode.
    """
    return torch.compiler.is_compiling() or (
        not all(type(t) is torch.Tensor for t in tensors if t is not None)
        and detect_fake_mode() is not None
    )


def _bytes(t: torch.Tensor) -> tuple[int, int]:
    """``(first byte, end byte)`` of *t*'s storage."""
    storage = t.untyped_storage()
    start = storage.data_ptr()
    return start, start + storage.nbytes()


def _no_bytes(t: torch.Tensor) -> bool:
    """Whether *t* carries no real storage bytes for extent comparison."""
    return t.is_meta or isinstance(t, FakeTensor) or t.numel() == 0


def _extent(t: torch.Tensor | None) -> tuple | None:
    """``(device, first byte, end byte)`` of *t*'s storage, or None when it holds no bytes."""
    if t is None or _no_bytes(t):
        return None
    return (t.device, *_bytes(t))


def _overlaps(extent: tuple | None, others: list) -> bool:
    """Whether *extent* shares a byte with any of the extents *others*."""
    if extent is None:
        return False
    device, start, end = extent
    return any(o is not None and o[0] == device and start < o[2] and o[1] < end for o in others)


def _check_no_alias(name: str, results: tuple, inputs: tuple, *, traced: bool = False) -> None:
    """Reject aliases of inputs or earlier outputs, including tensors without storage bytes.

    Raises:
        RuntimeError: A result aliases an input or another output.
    """
    taken = [(t, traced or _no_bytes(t)) for t in inputs if isinstance(t, torch.Tensor)]
    for r in results:
        if isinstance(r, torch.Tensor):
            unbacked = traced or _no_bytes(r)
            for t, t_unbacked in taken:
                # Real nonempty tensors outside tracing have had their storage extents compared.
                if r is t or (
                    (unbacked or t_unbacked)
                    and (torch._C._is_alias_of(r, t) or torch._C._is_alias_of(t, r))
                ):
                    raise RuntimeError(
                        f"{name}: an output may not alias an input or another output"
                    )
            taken.append((r, unbacked))
