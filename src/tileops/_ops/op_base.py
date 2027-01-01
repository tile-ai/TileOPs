import copy
import dataclasses
import functools
import inspect
import math
import threading
import warnings
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import (
    Any,
    ClassVar,
    NamedTuple,
)

import torch

from tileops._kernels.build_target import target_of
from tileops._kernels.call_spec import CallSpec
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops._aliasing import (
    ResultCheck,
    address,
    aligned,
    apart,
    leaf_names,
    overlap_checks,
    overlaps_itself,
    restored,
)
from tileops._ops._signature_codegen import (
    NO_PLACING_TENSOR,
    PARAM_NAMES_ATTRIBUTE,
    CheckError,
    SignatureCall,
    in_tree,
    install_param_names,
    leaves,
    op_entry,
    param_state,
    snapshot,
)
from tileops._ops.compile_boundary import (
    instance_key,
    maybe_install_signature,
    register_instance,
)
from tileops._perf.profile import tensor_core_roof
from tileops._utils.device import current_device, device_context
from tileops.backend import (
    BUILTIN,
    OpNotAvailableError,
    OpNotServedError,
    Target,
    TensorSpec,
    default_target,
    registered_targets,
)
from tileops.backend._dispatch import (
    kernel_package_of,
    registered_kernel_builder,
    select_target,
)
from tileops.backend._registry import DEFAULT_KERNEL_PACKAGE, ensure_loaded, kernels_of


class _Unresolved:
    """The type of :data:`_UNRESOLVED`, so a traceback says what it is."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<not resolved yet>"


# ``Op._target_builder`` before the first call. Distinct from ``None``, the decided answer
# "run the in-tree implementation".
_UNRESOLVED = _Unresolved()


class _OpenCalls(threading.local):
    """The calls in progress on this thread, innermost last: each one's frame."""

    def __init__(self) -> None:
        """Start each thread with no call in progress."""
        self.stack: list = []


_OPEN_CALLS = _OpenCalls()

# ``Op._execute``'s *key* when its caller has not observed the call.
_UNOBSERVED = object()


def _slot_spec(t: object) -> object:
    """What a kernel builder is told of the input *t*: a ``TensorSpec`` for a tensor, a tuple of
    them for a tensor sequence, ``None`` for an absent input, and its type for a call-time
    scalar."""
    if t is None:
        return None
    if isinstance(t, (list, tuple)):
        return tuple(map(TensorSpec.of, t))
    return TensorSpec.of(t) if isinstance(t, torch.Tensor) else type(t)


class _Plan:
    """What one specialization of an op's calls decides, resolved on its first call.

    A specialization is everything the generated checks, the call specs and the plan read:
    each tensor's shape, strides, dtype and device, whether each call tensor starts on a
    16-byte boundary, which members the call-time arguments hold, the op's params, the
    execution arguments. The plan holds the checked call's facts, the call tensors it copies
    to a 16-byte boundary, the pairs of call tensors that must share no byte, its effect
    branch, its result check, whether it writes no element, and each kernel request
    ``forward`` made, in request order. It holds no tensor a call passes, returns or completes.
    """

    __slots__ = (
        "call",
        "copied",
        "overlaps",
        "metadata",
        "contents",
        "values",
        "effect",
        "empty",
        "result_check",
        "stages",
        "staging",
        "positional",
        "requests",
        "delegates",
        "filling",
        "scalar",
    )

    def __init__(
        self,
        signature,
        call,
        copied: tuple,
        overlaps: tuple,
        effect: tuple,
        empty: bool,
        stages,
        result_check: ResultCheck,
    ) -> None:
        """Hold what *signature*'s checks decided for *call*, without its metadata tensors;
        *copied* is the positions of the call tensors, inputs then writes, that do not start
        on a 16-byte boundary; *overlaps* is what ``overlap_checks`` returns for the call;
        *stages* is the op's stage mapping of a call that collected nothing; *result_check*
        is the check of what the call's implementation returns."""
        sig = signature.sig
        order = list(sig.inputs)
        # Its own copy of the indices: a param a call reads can be a list or an ADT, which
        # the op's later edits must not reach.
        self.call = dataclasses.replace(call, indices=copy.deepcopy(call.indices), metadata=None)
        # Each metadata tensor by name, with its position among the inputs.
        self.metadata = tuple((name, order.index(name)) for name in call.metadata)
        # The `validate_inputs` check of the call's tensor contents, and the per-call check of
        # its refinements that read a call-time scalar; each None when it has none.
        self.contents = signature.contents.get(call.branch_key)
        self.values = signature.values.get(call.branch_key)
        self.copied, self.effect, self.empty, self.stages = copied, effect, empty, stages
        self.overlaps = overlaps
        # The copied positions to copy back, by the inputs the implementation writes.
        self.staging: dict = {}
        self.result_check = result_check
        self.positional = signature.positional
        # Each kernel request ``forward`` made, in request order.
        self.requests: list = []
        # Each ``(stage, sub-op)`` ``forward`` held under no identity, in request order.
        self.delegates: list = []
        # Held while a call extends either list, so calls missing together extend it once.
        # Reentrant: a sub-op built under it may resolve its own plan.
        self.filling = threading.RLock()
        # Whether a call-time argument holds a scalar member: its value may decide a call
        # spec and the plan holds no scalar value, so each request builds its spec.
        self.scalar = any(m in sig.inputs[t].scalars for t, m in (call.members or {}).items())


class _KernelLayer(NamedTuple):
    """The kernels an op installs from one source, checked against its interfaces."""

    kernel_types: Mapping[str, type[Kernel]]
    # Each key mapped to the keys its kernel is preferred over, transitively.
    preferred_over: Mapping[str, frozenset[str]]
    # The keys of each interface's kernels.
    keys_by_interface: Mapping[str, tuple[str, ...]]


class _DefaultKernels:
    """``kernel_types`` of an op of tileops: what the default kernel package provides for it."""

    def __get__(self, op: "Op | None", cls: type["Op"]) -> Mapping[str, type[Kernel]]:
        return kernels_of(cls.__name__, DEFAULT_KERNEL_PACKAGE, check=cls._layer)


class _Request:
    """One kernel request a plan holds: its interface, the code of the function that built
    its call spec, the spec, and ``(entry table, entry)`` once the spec resolved."""

    __slots__ = ("interface", "code", "spec", "resolved")

    def __init__(self, interface: str, code: object, spec: object) -> None:
        """Hold a request whose spec has not resolved to an entry yet."""
        self.interface, self.code, self.spec, self.resolved = interface, code, spec, None


class _Frame:
    """One call in progress: its op, its plan, and the calls its sub-ops completed inside it.

    ``request_index`` is the position of ``forward``'s next kernel request in ``plan.requests``,
    and ``delegate_index`` that of its next request of a sub-op held under no identity in
    ``plan.delegates``.
    """

    __slots__ = ("op", "plan", "children", "request_index", "delegate_index")

    def __init__(self, op: "Op", plan: "_Plan | None") -> None:
        """Open a call of *op* under *plan*, before any sub-op call or kernel request."""
        self.op, self.plan, self.children, self.request_index = op, plan, [], 0
        self.delegate_index = 0


class _CallRecord:
    """A completed call: the facts its plan checked, the metadata tensors it passed, and the
    records of the calls its sub-ops completed inside it, by stage in completion order.

    It refers to no op and no plan, so nothing that happens later changes it. Its
    ``SignatureCall`` is built on the first read and the same object on every later one.
    """

    __slots__ = ("template", "metadata", "children", "empty_stages", "built")

    def __init__(self, template, metadata, children: tuple, empty_stages) -> None:
        """Record a call of *template*'s facts, with its *metadata* tensors and *children*,
        ``(stage, record)`` pairs, under the op's *empty_stages* mapping."""
        self.template, self.metadata, self.children = template, metadata, children
        self.empty_stages, self.built = empty_stages, None

    def materialize(self):
        """The completed call as a ``SignatureCall``, built on the first read."""
        built = self.built
        if built is None:
            if self.children:
                stages = {stage: [] for stage in self.empty_stages}
                for stage, record in self.children:
                    stages[stage].append(record.materialize())
                stages = {stage: tuple(done) for stage, done in stages.items()}
            else:
                stages = self.empty_stages
            # Copies: the template's indices and tensors are the plan's, which later records
            # share.
            template = self.template
            built = self.built = dataclasses.replace(
                template,
                indices=copy.deepcopy(template.indices),
                tensors=dict(template.tensors),
                metadata=self.metadata,
                stages=stages,
            )
        return built


class Op(ABC):
    """Base class of every TileOPs op.

    For each call it checks the arguments against the op's manifest signature, selects the target,
    gets or builds the kernels, checks and records the result, and undoes what a failed call
    selected. A class with a manifest entry is given, when it is defined, its signature check,
    output-shape inference, ``eval_roofline`` when the entry has a ``roofline``, and a compile
    boundary when the entry has no composition. A class in ``tileops`` takes the manifest entry of
    its name; a class defined elsewhere states its entry as the class attribute ``spec``, a mapping
    with the fields of one manifest entry (``family``, ``signature``, and optionally ``roofline``
    and ``workloads``), and subclasses ``Op`` itself, never an op of ``tileops``. A subclass
    assigns its manifest parameters, calls ``super().__init__(target=target)``, and writes its
    computation in ``forward``; it builds derived attributes and sub-ops after
    ``super().__init__``. It declares ``interfaces``, ``delegate_types``,
    ``injected_parameters`` and ``launch_parameters``, ``contraction_dtype_from`` when its
    FLOPs are matmul contractions, and ``kernel_types`` when it is defined outside ``tileops``;
    it may override ``dtype``, ``roof_key()``,
    ``eval_roofline_read_bytes()``, ``roofline_written_bytes()`` and
    ``roofline_data_terms()``. Callers call the op as ``op(...)``, never ``forward``. Each member
    states its contract in its own docstring or comment;
    docs/design/ops-design.md states the call protocol and kernel caching.

    An op built with ``pdl=True`` launches the calls its own docstring names as programmatic
    dependent launches (PDL): their kernel may start while the one before it on the stream still
    runs, and lets the next start early. The kernel after such a call must then wait for it, or
    the results are not guaranteed: a TileLang kernel built with ``T.pdl_sync()`` waits, and so
    does any kernel launched without PDL, but TileLang launches every cluster kernel as PDL,
    waiting or not.

    A member whose name starts with an underscore belongs to the base class and its generated
    code; a subclass neither calls nor overrides it.
    """

    # Which set of kernels serves this instance: a target name, ``BUILTIN`` for the in-tree
    # implementation, or None to decide from the input device. Constructor-only: it settles
    # kernel identity, so it must not vary per call.
    target: Target = None
    # The bound builder: ``_UNRESOLVED`` before a call binds one, ``None`` for the in-tree
    # kernels, or a target's build_kernel.
    _target_builder: object = _UNRESOLVED
    # The target bound with it, for ``serving_target``.
    _serving_target: Target = None
    # Whether this instance has warned that a kernel of its target cannot be tuned.
    _tune_warned: bool = False
    # Whether this instance is in tuned mode. Only ``request_tune()`` sets it; every entry and
    # sub-op built while it is set is put in tuned mode too.
    _tune_requested: bool = False

    # The installed kernels, one layer per source, in the order selection asks them: the kernel
    # package ``target`` names, then ``kernel_types``. A composite installs none.
    _layers: "tuple[_KernelLayer, ...]" = ()
    # The kernel package a target names, whose layer is asked first; None where none is named.
    _kernel_package: str | None = None
    # The binding caches, built empty by ``__init__`` and emptied by ``_reset_binding``: resolved
    # entries by ``(interface, call spec)``, built entries by interface and
    # ``(implementation, identity)``, and the kernels a target built by device and inputs.
    _entries_by_call: dict[tuple[str, Hashable], object]
    # The most call specs ``_entries_by_call`` holds; the oldest is evicted past it.
    _MAX_DISPATCHED_CALLS: ClassVar[int] = 256
    _built_entries: dict[str, dict[Hashable, object]]
    _target_kernels: dict[tuple, object]
    # Held sub-ops, ``{stage: {identity: op}}``, and which stage holds each sub-op, by its
    # ``id``. Built empty by ``__init__``; a failed call keeps them.
    _delegates: dict[str, dict[Hashable, "Op"]]
    _delegate_stages: dict[int, str]
    # The effect branch of each presence of the optional inputs, with the param values it
    # was looked up under, filled by the generated compile boundary. Built empty by
    # ``__init__``.
    _effect_branches: dict[tuple, tuple]
    # The plan of each specialization this instance has resolved, by its key
    # (``_observe``). Built empty by ``__init__``.
    _plans: dict
    # The most plans ``_plans`` holds; the oldest is evicted past it. Bounded because calls
    # whose shapes keep changing, such as decode steps over a growing cache, resolve one each.
    _MAX_PLANS: ClassVar[int] = 256
    # The generated signature plan; None for a class without a manifest entry.
    _signature: ClassVar[object] = None
    # The generated check of the manifest parameters, which returns the indices they settle;
    # None for a class without a manifest entry.
    _check_construction: ClassVar[Callable[["Op"], dict] | None] = None
    # The record of the last completed call, which ``last_call`` materializes; None before one.
    _last_call: "_CallRecord | None" = None
    dtype: torch.dtype | None = None
    # Whether a call's tensor contents are checked against their `requires`; set by every op
    # whose signature declares `validate_inputs`.
    validate_inputs: bool

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Install what the subclass's manifest entry generates, and the param names a
        backend's ``build_kernel`` is called with.

        A subclass without an entry gets neither. An entry's ``status`` does not change what
        its signature generates. A class given a compile boundary is called through it
        directly; any other class with an entry through :meth:`__call__`.

        Raises:
            TypeError: A class outside ``tileops`` subclasses an op class of ``tileops``
                other than ``Op``, or its ``spec`` is not a mapping.
            ValueError: A class outside ``tileops`` states a ``spec`` the manifest validator
                rejects.
        """
        super().__init_subclass__(**kwargs)
        if in_tree(cls):
            if cls.interfaces and "kernel_types" not in vars(cls):
                cls.kernel_types = _DefaultKernels()
        else:
            for base in cls.__mro__[1:]:
                if base is not Op and issubclass(base, Op) and in_tree(base):
                    raise TypeError(
                        f"{cls.__name__} subclasses {base.__name__}, an op of tileops; an op "
                        f"defined outside tileops subclasses Op and states its own spec"
                    )
        entry = op_entry(cls)
        if maybe_install_signature(cls, entry):
            cls.__call__ = cls.__dict__.get("_call_boundary", Op.__call__)
        install_param_names(cls, entry)

    # The op's dispatch keys and the kernel class each names. An op defined outside tileops
    # declares them; an op of tileops reads the default kernel package's. An op with no kernel
    # interface (a composite) has none.
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = MappingProxyType({})

    # The places this op calls a kernel, each named and mapped to its kernel interface. An
    # interface's implementations are the keys whose registered class inherits it.
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = MappingProxyType({})

    # The ops this op holds as sub-ops, by stage name in stage order: the sub-op counterpart of
    # ``kernel_types``. Every sub-op is held through ``delegate_for``.
    delegate_types: ClassVar[Mapping[str, type["Op"]]] = MappingProxyType({})

    @property
    def last_call(self) -> SignatureCall:
        """The ``SignatureCall`` of this op's last completed call: its ``indices``, tensors and effects.

        The same object on every read until another call completes.

        Raises:
            RuntimeError: No call has completed yet.
        """
        record = self._last_call
        if record is None:
            raise RuntimeError(f"{type(self).__name__}: no call has completed yet")
        return record.materialize()

    # Operators this op registers on the torch.compile boundary; non-empty exactly when the
    # op has one. The signature generates them for a class whose entry has no composition, and
    # such an op must compile cold with ``fullgraph=True``.
    # Naming them lets a test assert the traced graph holds nothing else, which keeps the
    # graph the same when another target serves the op. A conditional in-place write
    # registers two.
    compile_op_names: ClassVar[tuple[str, ...]] = ()

    # The attributes the compile boundary's fake reads, in key order: the signature's params.
    # Assigning one changes `_instance_key`.
    _instance_key_names: ClassVar[tuple[str, ...]] = ()
    # The manifest entry the fake is generated from, as text.
    _instance_key_entry: ClassVar[str] = ""
    # Serializes the assignments that change an op's compile-boundary key.
    _instance_key_lock: ClassVar[threading.Lock] = threading.Lock()

    # Injected implementation objects ``__init__`` takes beyond ``signature.params`` and the
    # execution-policy parameters every op takes (docs/design/manifest.md § Signature).
    injected_parameters: ClassVar[tuple[str, ...]] = ()

    # Launch-policy parameters ``__init__`` takes beyond those, keyword-only after ``target``:
    # they change how the op's kernels launch, never its results (docs/design/manifest.md
    # § Signature).
    launch_parameters: ClassVar[tuple[str, ...]] = ()

    def __init__(self, *, target: Target = None) -> None:
        """Build the op; shapes and dtypes arrive with each call. A subclass with manifest
        parameters assigns them first and then calls this.

        It selects and builds no kernel and reads no device property: an op constructs
        wherever it is imported, and a device it cannot run on is refused at the first call.

        Args:
            target: Which set of kernels serves this op — a target name, a kernel package
                asked before the in-tree kernels, ``BUILTIN`` for the in-tree kernels, or
                ``None`` to decide from the input device.

        Raises:
            ValueError: A manifest parameter is outside its signature, or an implementation
                breaks its kernel interface's contract.
            TypeError: An implementation breaks its kernel interface's contract.
        """
        self.target = target
        # Before any traced region, which the first call may be inside.
        ensure_loaded()
        check = type(self)._check_construction
        if check is not None:
            self._construction_indices = check(self)
        self._install_kernel_types(
            kernel_package_of(default_target() if target is None else target)
        )
        self._instance_identity = register_instance(self)
        self._instance_key = instance_key(self._instance_identity, self._instance_key_state())
        # The binding caches and the sub-op tables, so no method asks whether they exist;
        # installing built the two entry caches.
        self._target_kernels = {}
        # Held while an entry is built; reentrant, since a build may resolve another entry.
        self._building = threading.RLock()
        self._delegates = {}
        self._delegate_stages = {}
        self._effect_branches = {}
        self._plans = {}

    def __setattr__(self, name: str, value: object) -> None:
        if name not in self._instance_key_names or "_instance_identity" not in self.__dict__:
            object.__setattr__(self, name, value)
            return
        # Keeps a concurrent assignment from publishing the key of a value it replaced.
        with self._instance_key_lock:
            object.__setattr__(self, name, value)
            self._instance_key = instance_key(self._instance_identity, self._instance_key_state())

    def _instance_key_state(self) -> tuple:
        """What the compile boundary's fake reads of this op, in `_instance_key_names` order."""
        return (
            self._instance_key_entry,
            *(getattr(self, n, None) for n in self._instance_key_names),
        )

    def _infer_output_shapes(self, *shapes: tuple[int, ...], dtypes=None) -> dict:
        """Infer output tensor shapes from input shapes, in ``signature.inputs`` order.

        Generated from the op's manifest entry.

        Raises:
            TypeError: The op has no manifest entry.
        """
        raise self._no_entry()

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last completed call.

        Generated from the op's manifest ``roofline`` (docs/design/roofline.md §4.4).

        Raises:
            NotImplementedError: The op's manifest entry has no ``roofline``.
        """
        raise NotImplementedError(
            f"{type(self).__name__}: its manifest entry has no roofline, so eval_roofline "
            f"has no formula"
        )

    def _no_entry(self) -> TypeError:
        """The error a call of an op without a manifest entry raises."""
        name = type(self).__name__
        if in_tree(type(self)):
            return TypeError(f"{name} has no manifest entry, so it cannot be called")
        return TypeError(
            f"{name} states no spec, so it cannot be called; an op defined outside tileops "
            f"states its manifest entry as the class attribute `spec`"
        )

    def eval_roofline_read_bytes(self) -> int | None:
        """The read half of ``eval_roofline()[1]``, for the NCU bytes audit: ``bytes`` minus
        the write half (every output once, plus each written input that is not an output),
        each tensor whole unless ``roofline_written_bytes()`` names it.

        Returns:
            The read half in bytes, or ``None`` from an override whose read half the
            signature cannot settle.
        """
        call = self.last_call
        part = self.roofline_written_bytes()
        write_bytes = sum(part.get(t, call.bytes(t)) * w for t, _, w in call.traffic)
        return int(self.eval_roofline()[1]) - write_bytes

    def roofline_written_bytes(self) -> "dict[str, int]":
        """The bytes this call writes into each tensor it writes only in part, such as the
        rows a cache write stores. Empty unless the op's ``bytes`` charges a partial write."""
        return {}

    def roofline_data_terms(self) -> "dict[str, int]":
        """The input values that decided this call's ``bytes``, such as a routed MoE's selected
        experts, which the benchmark records beside the reading. Empty unless the op's traffic
        follows its inputs' values.
        """
        return {}

    # The signature tensor, or dtype index, that holds the dtype this op's matmul
    # contractions consume; None for an op whose FLOPs run on CUDA cores.
    contraction_dtype_from: ClassVar[str | None] = None

    def roof_key(self) -> str:
        """GPU-profile key of the compute unit whose peak bounds ``eval_roofline()``'s FLOPs
        (docs/design/roofline.md §1.4).

        It names the unit of the optimal implementation, never the running kernel's: the
        tensor cores of the last call's ``contraction_dtype_from`` dtype when the op names
        one, else fp32 CUDA cores. An op whose unit depends on its state overrides it.
        """
        name = self.contraction_dtype_from
        if name is None:
            return "cuda_core.fp32"
        call = self.last_call
        dtype = call.tensors[name][1] if name in call.tensors else call.indices[name]
        return tensor_core_roof(dtype)

    def _install_kernel_types(self, package: str | None = None) -> None:
        """Install the kernels selection chooses from: kernel package *package*'s, where one is
        named, then ``kernel_types``.

        Resolving a kernel *class* needs no device, so installation probes none: a target
        that cannot run the op surfaces when a kernel is first selected, built or called. A
        composite installs nothing; its sub-ops install their own. Installing again drops
        every entry the previous installation built.

        Raises:
            BackendError: The default kernel package cannot be imported.
            ValueError: What :meth:`_layer` raises.
            TypeError: What :meth:`_layer` raises.
        """
        # A package serves only the ops of tileops, which it knows by their manifest keys.
        if not in_tree(type(self)):
            package = None
        sources = [self.kernel_types] if self.interfaces or self.kernel_types else []
        if package not in (None, DEFAULT_KERNEL_PACKAGE):
            # Of a composite too: the check refuses kernels for an op without an interface.
            kernels = kernels_of(type(self).__name__, package, check=self._layer)
            if self.interfaces:
                sources.insert(0, kernels)
        # Replaced together, once every source is loaded and checked.
        self._layers = tuple(self._layer(types) for types in sources)
        self._kernel_package = package
        self._entries_by_call = {}
        self._built_entries = {}

    @classmethod
    def _layer(cls, kernel_types: Mapping[str, type[Kernel]]) -> "_KernelLayer":
        """*kernel_types* as one layer, its preferences closed and each kernel checked.

        Raises:
            ValueError: What :meth:`_check_and_index_keys` raises.
            TypeError: What :meth:`_check_and_index_keys` raises.
        """
        preferred = {}
        for key in kernel_types:
            seen: set[str] = set()
            pending = list(getattr(kernel_types[key], "preferred_over", ()))
            while pending:
                above = pending.pop()
                if above not in seen and above in kernel_types:
                    seen.add(above)
                    pending.extend(getattr(kernel_types[above], "preferred_over", ()))
            preferred[key] = frozenset(seen)
        return _KernelLayer(
            MappingProxyType(dict(kernel_types)),
            MappingProxyType(preferred),
            cls._check_and_index_keys(kernel_types, preferred),
        )

    @classmethod
    def _check_and_index_keys(
        cls,
        kernel_types: Mapping[str, type[Kernel]],
        preferred_over: Mapping[str, frozenset[str]],
    ) -> Mapping[str, tuple[str, ...]]:
        """Return each kernel interface's keys, each implementation checked against it.

        A key belongs to every interface its implementation inherits. The implementation
        must take the interface's ``forward`` arguments and state ``entry_for`` as a
        classmethod.

        Raises:
            TypeError: An implementation breaks its interface's contract, or declares
                ``supported_archs`` for more than one device type.
            ValueError: A key belongs to no interface, an interface has two general
                implementations, or a ``preferred_over`` names no other implementation of
                its interface, is stated by the general one, or is cyclic.
        """
        name = cls.__name__
        interface_keys = {}
        for where, interface in cls.interfaces.items():
            keys = tuple(k for k, runs in kernel_types.items() if issubclass(runs, interface))
            parameters = list(inspect.signature(interface.forward).parameters.values())[1:]
            # Each argument as the interface takes it: by position, or by name after `*`.
            arguments = [p.name for p in parameters if p.kind is not p.KEYWORD_ONLY]
            keywords = {p.name: p.name for p in parameters if p.kind is p.KEYWORD_ONLY}
            for key in keys:
                runs = kernel_types[key]
                if not issubclass(runs, Kernel):
                    raise TypeError(
                        f"{name}.{where} {key!r}: {runs.__name__} does not implement "
                        f"{interface.__name__}; an implementation is a Kernel that inherits "
                        f"{interface.__name__} and is built through its classmethod "
                        f"entry_for(call)"
                    )
                if not isinstance(inspect.getattr_static(runs, "entry_for"), classmethod):
                    raise TypeError(
                        f"{name}.{where} {key!r}: {runs.__name__}.entry_for is not a classmethod"
                    )
                if runs.supported_archs is not None and len(runs.devices) != 1:
                    raise TypeError(
                        f"{name}.{where} {key!r}: {runs.__name__} declares supported_archs "
                        f"for devices {sorted(runs.devices)}; an architecture compares within "
                        f"one device type, so an implementation declaring them names one"
                    )
                try:
                    inspect.signature(runs.forward).bind(None, *arguments, **keywords)
                except TypeError as exc:
                    raise TypeError(
                        f"{name}.{where} {key!r}: {runs.__name__}.forward does not take "
                        f"{interface.__name__}'s arguments: {exc}"
                    ) from None
            general = [k for k in keys if kernel_types[k].general]
            if len(general) > 1:
                raise ValueError(
                    f"{name}.{where} has more than one general implementation: {general}"
                )
            for key in keys:
                preferred = kernel_types[key].preferred_over
                if not preferred <= set(keys) - {key} or (preferred and key in general):
                    raise ValueError(
                        f"{name}.{where} {key!r} is preferred over {sorted(preferred)}; it names "
                        f"other implementations of its interface, and the general one names none"
                    )
                if key in preferred_over[key]:
                    raise ValueError(f"{name}.{where} preferences form a cycle through {key!r}")
            interface_keys[where] = keys
        unassigned = sorted(set(kernel_types) - {k for ks in interface_keys.values() for k in ks})
        if unassigned:
            raise ValueError(f"{name} keys implement none of its kernel interfaces: {unassigned}")
        return MappingProxyType(interface_keys)

    def key_for(self, interface: str, call: CallSpec) -> str:
        """Return the key of the one implementation of *interface* that serves *call*.

        A key is available where its implementation can run, and it applies where the
        implementation's ``refusal`` accepts the call. The first of the op's kernel sources
        with a key that applies decides: the kernel package ``target=`` names, then
        ``kernel_types``. Within one source the answer is the unique key no other is preferred
        over: ``preferred_over`` orders them, transitively, and the general one is below every
        other. Neither the order of the keys nor any numeric priority decides it.

        Raises:
            OpNotAvailableError: No implementation serves the call.
            RuntimeError: Several implementations of one source serve the call and none is
                preferred over the others.
        """
        return self._select(interface, call)[0]

    def _select(self, interface: str, call: CallSpec) -> tuple[str, type[Kernel]]:
        """The key and the class of the implementation :meth:`key_for` names."""
        device = getattr(call, "device", None) or current_device()
        on_device = False
        rejected: list[str] = []
        for layer in self._layers:
            rules: dict[str, type[Kernel]] = {}
            for key in layer.keys_by_interface[interface]:
                rule = layer.kernel_types[key]
                on_device = on_device or (device is not None and device.type in rule.devices)
                reason = rule.unavailable(call) or rule.refusal(call)
                if reason is None:
                    rules[key] = rule
                else:
                    rejected.append(f"{key} ({rule.__name__}: {reason})")
            if not rules:
                continue
            chosen = [
                key
                for key, rule in rules.items()
                if not any(
                    key in layer.preferred_over[other]
                    or (rule.general and not rules[other].general)
                    for other in rules
                    if other != key
                )
            ]
            if len(chosen) == 1:
                return chosen[0], rules[chosen[0]]
            raise RuntimeError(
                f"dispatch is ambiguous: {', '.join(chosen)} all serve this call, and none is "
                f"preferred over the others. Overlapping implementations state which one wins "
                f"through ``preferred_over``, and an interface has at most one general one. "
                f"Call: {call}"
            )
        if not on_device and rejected:
            where = "a call that names no device" if device is None else str(device)
            package = self._kernel_package
            named = f", nor do those of kernel package {package!r}" if package else ""
            raise OpNotAvailableError(
                f"{type(self).__name__}'s in-tree kernels do not run on {where}{named}; known "
                f"targets for this op: {registered_targets(type(self).__name__)}"
            )
        raise OpNotAvailableError(
            "no implementation serves this call: "
            + "; ".join(rejected or ["no implementation is installed"])
            + f". Call: {call}"
        )

    def kernel_for(self, interface: str, call: Callable[[], CallSpec]) -> object:
        """Return the in-tree entry that serves this call for *interface*, built on a miss.

        The one way an op's in-tree implementation reaches a kernel. The plan of the call in
        progress holds each request's call spec, so *call* runs on the specialization's first
        call only; outside a call, such as in a traced ``forward``, it runs every time.

        Args:
            interface: The kernel interface, one of ``interfaces``.
            call: A function of no argument returning the call spec, an instance of the
                interface's ``request``. What it reads is part of the specialization: the
                call's tensors' layouts, the op's params, the execution arguments and the
                call device. An op with a call-time scalar argument runs it on every request,
                since the scalar's value may decide the spec.

        Raises:
            RuntimeError: What :meth:`_get_or_build_entry` raises.
            TypeError: What :meth:`_get_or_build_entry` raises.
            OpNotAvailableError: This op declares no such interface, so it has nothing in
                tree to serve the call; or no implementation runs on the call's device.
        """
        if interface not in self.interfaces:
            raise OpNotAvailableError(
                f"{type(self).__name__} has no in-tree implementation for {interface!r}, "
                f"so it needs a target that registers one; known targets for this "
                f"op: {registered_targets(type(self).__name__)}"
            )
        if not callable(call):
            raise TypeError(
                f"{type(self).__name__}.kernel_for({interface!r}, ...) takes a function "
                f"returning the call spec, not {type(call).__name__}; the call's plan holds "
                f"what it returns"
            )
        calls = _OPEN_CALLS.stack
        frame = calls[-1] if calls else None
        if frame is None or frame.op is not self or frame.plan is None or frame.plan.scalar:
            return self._entry(interface, call())
        request = self._planned_request(frame, interface, call)
        entries = self._entries_by_call
        resolved = request.resolved
        if resolved is not None and resolved[0] is entries:
            return resolved[1]
        spec = request.spec
        entry = self._entry(interface, spec)
        # A spec naming its device resolves to one entry for as long as the op's entry
        # table stands; one without reads the current device on every request.
        if isinstance(spec, CallSpec) and spec.device is not None and not spec.stated_device_facts:
            request.resolved = (entries, entry)
        return entry

    def call_spec(self, interface: str, call: Callable[[], CallSpec]) -> CallSpec:
        """The call spec *call* builds for a request of *interface*, held by the call's plan as
        :meth:`kernel_for` holds it.

        For a ``forward`` that reads the spec's facts itself, such as a buffer size, before
        passing the spec to ``kernel_for``.
        """
        calls = _OPEN_CALLS.stack
        frame = calls[-1] if calls else None
        if frame is None or frame.op is not self or frame.plan is None or frame.plan.scalar:
            return call()
        return self._planned_request(frame, interface, call).spec

    def _entry(self, interface: str, call: CallSpec) -> object:
        """The entry the op's table holds for *call* under *interface*, built on a miss."""
        if isinstance(call, CallSpec) and call.device is None:
            # A call without a device runs on the accelerator's current one, which the cache
            # key must name.
            device = current_device()
            if device is not None:
                call = call._on_device(device)
        dispatched = self._entries_by_call
        try:
            entry = dispatched.get((interface, call))
        except TypeError:
            # The miss path's checks name what makes the call spec unusable.
            self._get_or_build_entry(interface, call)
            raise
        # A stated device fact takes no part in equality, so a hit would accept it.
        if entry is None or call.stated_device_facts:
            entry = self._get_or_build_entry(interface, call)
            # Bound dispatch memoization independently of compiled-entry reuse.
            if len(dispatched) >= self._MAX_DISPATCHED_CALLS:
                dispatched.pop(next(iter(dispatched)), None)
            dispatched[(interface, call)] = entry
        return entry

    @staticmethod
    def _planned_request(frame: _Frame, interface: str, build: Callable[[], CallSpec]) -> _Request:
        """The plan's record of this kernel request.

        A request matches the plan's request at the same position by interface and by the code
        of *build*; a mismatch drops the plan's requests from there on. *build* runs only for a
        request the plan lacks.
        """
        plan, index = frame.plan, frame.request_index
        frame.request_index = index + 1
        code = getattr(build, "__code__", build)
        requests = plan.requests
        if index < len(requests):
            request = requests[index]
            if request.interface == interface and request.code is code:
                return request
        with plan.filling:
            if index < len(requests):
                request = requests[index]
                if request.interface == interface and request.code is code:
                    return request
                del requests[index:]
            request = _Request(interface, code, build())
            requests.append(request)
        return request

    def _get_or_build_entry(self, interface: str, call: CallSpec) -> object:
        """Get the entry serving *call* for *interface*, building it, on a miss of the call cache.

        The device facts are read from the call's device here, by selection and the
        builder, and the builder runs with that device current and compiles for its build
        target. Two call specs whose implementation names one build identity on one build
        target share one entry. Tuning acts on the entry, never through the builder.

        Raises:
            TypeError: *call* is not the interface's ``request`` type, holds a field that
                cannot key the cache, or states a device fact.
            RuntimeError: What :meth:`key_for` raises.
            OpNotAvailableError: What :meth:`key_for` raises.
        """
        request = self.interfaces[interface].request
        if not isinstance(call, request):
            raise TypeError(
                f"{type(self).__name__}.{interface} takes a {request.__name__} call spec, "
                f"not {type(call).__name__}"
            )
        call._refuse_unkeyable()
        if call.stated_device_facts:
            raise TypeError(
                f"{type(self).__name__}.{interface} reads the device facts from the call's "
                f"device; this call spec states {sorted(call.stated_device_facts)}"
            )
        _, cls = self._select(interface, call)
        identity, build = cls.entry_for(call)
        entries = self._built_entries.setdefault(interface, {})
        # Implementation identity alone need not distinguish incompatible targets.
        key = (cls, identity, target_of(call.device))
        entry = entries.get(key)
        with cls.building(call.device):
            if entry is None:
                # Calls missing together build one entry, the one tuning reaches.
                with self._building:
                    entry = entries.get(key)
                    if entry is None:
                        entry = build()
                        entries[key] = entry
            if self._tune_requested:
                # A tuner allocates its candidates' inputs and rebuilds the program, so it
                # runs on the call's device like the build it acts on.
                for kernel in self._entry_kernels(entry):
                    kernel.request_tune()
        return entry

    @classmethod
    @functools.cache
    def _declared_overlaps(cls) -> "Mapping[str, tuple[str, ...]]":
        """The inputs each written slot may share bytes with, by slot: an input's own
        ``overlaps``, and the buffered output's under ``out``."""
        sig = cls._signature.sig
        declared = {n: t.overlaps for n, t in sig.inputs.items() if t.overlaps}
        for t in sig.outputs.values():
            if t.buffer and t.overlaps:
                declared["out"] = t.overlaps
        return MappingProxyType(declared)

    @classmethod
    @functools.cache
    def _forward_io(cls) -> "tuple[tuple[str, ...], frozenset[str]]":
        """The ``forward`` inputs a target is called with, and which of them it writes.

        The names are ``signature.inputs``; the written ones are every input some branch
        writes. A call's own set is ``SignatureCall.written``.
        """
        sig = cls._signature.sig
        written = frozenset(n for n, t in sig.inputs.items() if t.mutated or t.write_only)
        return tuple(sig.inputs), written

    @classmethod
    @functools.cache
    def _forward_parameters(cls) -> inspect.Signature:
        """``forward``'s signature, read once per class: a target call binds it every time."""
        return inspect.signature(cls.forward)

    def _split_forward_args(
        self, args: tuple, kwargs: dict
    ) -> "tuple[tuple, dict[str, torch.Tensor], dict[str, object]]":
        """Split a ``forward`` call into its manifest inputs, written buffers and execution
        arguments.

        The inputs come back in manifest order, an absent optional one as ``None``. A
        tensor ``forward`` takes beyond them is a caller-supplied output buffer, such as
        ``out``; every other argument is an execution argument, by name.
        """
        bound = self._forward_parameters().bind(self, *args, **kwargs)
        bound.apply_defaults()
        names, _ = self._forward_io()
        arguments = bound.arguments
        inputs = tuple(arguments.get(name) for name in names)
        writes, execution = {}, {}
        for name, value in arguments.items():
            if name == "self" or name in names:
                continue
            # The check reports a non-tensor `out` by name.
            if isinstance(value, torch.Tensor) or (name == "out" and value is not None):
                writes[name] = value
            elif name != "out":
                execution[name] = value
        return inputs, writes, execution

    def _observe(
        self,
        inputs: tuple,
        writes: "dict[str, torch.Tensor]",
        execution: "dict[str, object]",
        direct: bool = False,
    ) -> "tuple[tuple | None, list | None]":
        """The pair ``(key, addresses)``.

        *key* is this call's specialization key, or None for a call that keeps no plan; with
        *direct*, None also for a call the dispatcher would do more for than run its body.
        *addresses* holds the address of each call tensor, inputs then writes, or is None when
        the key is None or the op writes no tensor slot."""
        return type(self)._signature.observe(self, inputs, writes, execution, direct)

    def _resolve_plan(self, key: "tuple | None", inputs: tuple, writes: dict) -> _Plan:
        """Run the generated checks on this call and hold what they decide under *key*.

        Construction's checks run again first, for the params as they are now.

        Raises:
            CheckError: The call is outside the signature; nothing is held.
        """
        # Calls resolving one specialization together resolve it once.
        with self._building:
            plan = self._plans.get(key) if key is not None else None
            return plan if plan is not None else self._resolved_plan(key, inputs, writes)

    def _resolved_plan(self, key: "tuple | None", inputs: tuple, writes: dict) -> _Plan:
        """:meth:`_resolve_plan` for a key no plan is held under yet."""
        signature = type(self)._signature
        self._construction_indices = type(self)._check_construction(self)
        tensors = {**dict(zip(signature.sig.inputs, inputs, strict=True)), **writes}
        call = signature.check(self, tensors)
        # Two elements of a written tensor at one address would be written twice. The layout
        # decides it, so the plan, keyed by layout, checks it once.
        for name in sorted(call.written.union(writes)):
            written = tensors[name]
            if isinstance(written, torch.Tensor) and written.numel() and overlaps_itself(written):
                raise CheckError(f"{type(self).__name__}: {name} must not overlap itself in memory")
        present = signature.states(tensors)
        slots = (*inputs, *writes.values())
        passed = leaves(slots)
        plan = _Plan(
            signature,
            call,
            # A tensor whose storage has no address passes as it is.
            tuple(
                i
                for i, t in enumerate(passed)
                if (start := address(t)) is not None and start % VECTOR_ACCESS_BYTES
            ),
            overlap_checks(
                type(self).__name__,
                leaf_names(tuple(tensors), slots),
                passed,
                call.written.union(writes),
                self._declared_overlaps(),
            ),
            signature.effect_branch(self, present),
            self._writes_no_elements(call),
            self._empty_stages(),
            ResultCheck(signature.sig, call, inputs, writes),
        )
        if key is not None:
            plans = self._plans
            if len(plans) >= self._MAX_PLANS:
                plans.pop(next(iter(plans), None), None)
            plans[key] = plan
        return plan

    def preflight(self, select: Callable[..., object], /, *args: object, **kwargs: object) -> None:
        """Check and dispatch one part of a composite call before any part writes state.

        Pass the same arguments as to the op. For an in-tree call, *select* receives
        the manifest inputs in signature order and must only inspect their metadata.
        Staged tensors have the launch layout but uninitialized contents.
        A registered target uses its own builder. No kernel runs and the last
        completed call stays unchanged.
        """
        inputs, writes, execution = self._split_forward_args(args, kwargs)
        self._execute(inputs, writes, execution=execution, preflight=select)

    def _execute(
        self,
        inputs: "tuple[torch.Tensor | None, ...]",
        writes: "dict[str, torch.Tensor]",
        written: "frozenset[str] | None" = None,
        execution: "dict[str, object] | None" = None,
        key: object = _UNOBSERVED,
        plan: "_Plan | None" = None,
        addresses: "tuple | None" = None,
        *,
        preflight: Callable[..., object] | None = None,
    ) -> object:
        """Run one eager call on whichever set of kernels serves this instance.

        Every eager call runs here. ``forward`` gets *inputs* in manifest order, a
        ``kw_only`` one by name, then *writes* and *execution* by name; a target runs the
        whole op. Every call checks its own result and keeps its own record; the plan holds
        only decisions. *written* names the inputs this operator's kernel writes, when that is
        not every input the call writes: an op that registers an inplace companion writes
        nothing through its default operator. A caller that already observed the call passes
        its *key*, *plan* and the *addresses* it observed.

        With *preflight*, run the same checks and resolve the implementation without
        launching it or recording a completed call. The callback selects the in-tree
        kernel from manifest inputs. A registered target uses its usual builder.

        Raises:
            CheckError: A tensor the call writes shares a byte with another call tensor;
                nothing has run.
            OpNotAvailableError: What :meth:`_bind_target` raises.
        """
        if key is _UNOBSERVED:
            key, addresses = self._observe(inputs, writes, execution or {})
            plan = None if key is None else self._plans.get(key)
        frame = _Frame(self, plan)
        calls = _OPEN_CALLS.stack
        calls.append(frame)
        # Whether this call selects the target. Only that call undoes the selection when it
        # fails; a call that fails before selecting leaves an earlier binding, and the sub-ops'
        # bindings, as they are.
        bound_here = False
        try:
            if plan is None:
                plan = frame.plan = self._resolve_plan(key, inputs, writes)
            if plan.overlaps:
                if addresses is None:
                    # A call no observer read.
                    addresses = list(map(address, leaves((*inputs, *writes.values()))))
                for i, j, span, other, layout, other_layout, message in plan.overlaps:
                    a, b = addresses[i], addresses[j]
                    if a is None or b is None or not (a < b + other and b < a + span):
                        continue
                    if not apart(a, layout, b, other_layout):
                        raise CheckError(message)
            values = plan.values
            if values is not None:
                names = type(self)._signature.sig.inputs
                values(self, dict(zip(names, inputs, strict=True)), plan.call.indices)
            if plan.contents is not None and self.validate_inputs:
                plan.contents(plan.call, inputs)
            if plan.empty:
                # An empty call runs no implementation, so none has to be available for it;
                # its result is built here, so no result check runs. A named target must exist.
                if self._target_builder is _UNRESOLVED and self.target is not None:
                    select_target(self.target, plan.call.device)
                if preflight is not None:
                    calls.pop()
                    return None
                result = plan.result_check.empty_result(inputs, writes)
            else:
                caller_inputs = inputs
                kernel_written = plan.call.written if written is None else written
                back = ()
                if plan.copied:
                    inputs, writes, back = aligned(
                        self,
                        plan,
                        inputs,
                        writes,
                        kernel_written,
                        layout_only=preflight is not None,
                    )
                builder = self._target_builder
                if builder is _UNRESOLVED:
                    # Set before selecting, so a selection that fails halfway is undone too.
                    bound_here = True
                    builder = self._bind_target(plan.call.device)
                if preflight is not None:
                    if builder is None:
                        preflight(*inputs)
                    else:
                        self._target_kernel(builder, inputs, plan.call.device)
                    calls.pop()
                    return None
                if builder is not None:
                    result = self._run_on_target(
                        builder, inputs, writes, plan.call.device, kernel_written, execution
                    )
                elif plan.positional and not writes and not execution:
                    result = self.forward(*inputs)
                else:
                    args, keywords = type(self)._signature.sig.forward_arguments(inputs)
                    result = self.forward(*args, **keywords, **writes, **(execution or {}))
                plan.result_check(result, inputs, writes, self)
                if back:
                    result = restored(result, back)
                    for copy, caller in back:
                        caller.copy_(copy)
                inputs = caller_inputs
            calls.pop()
            self._commit(plan, inputs, frame.children, calls)
            return result
        except Exception:
            if calls and calls[-1] is frame:
                calls.pop()
            # The call that bound the target unbinds it. A failure out of a compiled graph
            # reaches no handler of ``__call__``, so this one is the only one.
            if bound_here:
                self._reset_binding()
            raise

    @classmethod
    @functools.cache
    def _empty_stages(cls) -> "Mapping[str, tuple]":
        """The stage mapping of a call that collected nothing: every declared stage, empty."""
        return MappingProxyType(dict.fromkeys(cls.delegate_types, ()))

    def _commit(self, plan: _Plan, inputs: tuple, children: list, calls: list) -> None:
        """Keep a completed call of *plan* as the last one, with the records of the calls its
        sub-ops completed inside it, by stage and in completion order
        (docs/design/roofline.md §2.2), and report it to the innermost of *calls*.

        Raises:
            RuntimeError: A sub-op this op does not hold through :meth:`delegate_for`
                completed a call during it. Its stage is unknown, so ``stages`` would miss
                it and the roofline priced from them would be wrong.
        """
        staged = []
        for op, record in children:
            stage = self._delegate_stages.get(id(op))
            if stage is None:
                raise RuntimeError(
                    f"{type(self).__name__}: {type(op).__name__} completed a call inside "
                    f"this call but is not held through delegate_for, so no stage records "
                    f"it; hold every sub-op with delegate_for(stage, identity, ...)"
                )
            staged.append((stage, record))
        metadata = {name: inputs[i] for name, i in plan.metadata} if plan.metadata else {}
        record = _CallRecord(plan.call, metadata, tuple(staged), plan.stages)
        self._last_call = record
        if calls:
            calls[-1].children.append((self, record))

    def _complete_unplanned(self, call: object) -> None:
        """Keep *call*, which completed with no plan and no sub-op call, as the last one: an
        eager call on meta tensors, which completes in its operator's fake."""
        # Its own copy of the indices, as a plan keeps: the op's later edits must not reach it.
        held = dataclasses.replace(call, indices=copy.deepcopy(call.indices))
        record = _CallRecord(held, call.metadata, (), self._empty_stages())
        self._last_call = record
        calls = _OPEN_CALLS.stack
        if calls:
            calls[-1].children.append((self, record))

    def _run_on_target(
        self,
        builder: object,
        inputs: "tuple[torch.Tensor | None, ...]",
        writes: "dict[str, torch.Tensor]",
        device: torch.device,
        written: "frozenset[str] | None" = None,
        execution: "dict[str, object] | None" = None,
    ) -> object:
        """Run the whole op on the target whose *builder* this call selected.

        Every target is guaranteed: every tensor on one device, every input the call does not
        write contiguous, every call tensor on a 16-byte boundary, and the signature's checks.
        The kernel is built once per builder, *device*, input specs and manifest params.

        Raises:
            OpNotAvailableError: The builder returned something that is not callable.
        """
        names, mutated = self._forward_io()
        written = mutated if written is None else written
        inputs = tuple(
            type(t)(x.contiguous() for x in t)
            if isinstance(t, (list, tuple)) and name not in written
            else t.contiguous()
            if isinstance(t, torch.Tensor) and name not in written
            else t
            for name, t in zip(names, inputs, strict=True)
        )
        kernel = self._target_kernel(builder, inputs, device)
        result = kernel(*inputs, **writes, **(execution or {}))
        # An op whose every output is an input it writes returns nothing, as its forward does.
        outputs = type(self)._signature.sig.outputs
        if outputs and all(name in names for name in outputs):
            return None
        return result

    def _target_kernel(self, builder: object, inputs: tuple, device: torch.device) -> object:
        """Resolve a target by input specs without launching it or copying inputs."""
        params = self._manifest_params()
        # The builder's description of each input keys the kernel: an absent input keeps its
        # slot as ``None``, so two calls differing only in which one they omit key apart, and a
        # call-time scalar keys by its type, never its value. The builder keys too: a kernel
        # serves only the builder that built it.
        specs = tuple(map(_slot_spec, inputs))
        signature = (device, *specs, snapshot(params), builder)
        built = self._target_kernels
        kernel = built.get(signature)
        if kernel is None:
            # Concurrent misses build one kernel, from copies of the params.
            with self._building:
                kernel = built.get(signature)
                if kernel is None:
                    owned = copy.deepcopy(params)
                    kernel = built[signature] = self._build_target_kernel(
                        builder, device, specs, owned
                    )
        return kernel

    def _traced_device(self, args: tuple, kwargs: dict) -> torch.device:
        """The call device of a ``forward`` call no check placed, from its *args* and
        *kwargs*: that of the manifest inputs that declare no `device: cpu`, as the generated
        checks place it. ``forward`` takes its positional inputs first, in manifest order.

        Raises:
            CheckError: No such input holds a tensor.
        """
        declared = type(self)._signature.sig.inputs
        positional = [name for name, t in declared.items() if not t.kw_only]
        # A call may leave out trailing inputs, or pass execution arguments after them.
        given = dict(zip(positional, args, strict=False))
        given |= {n: v for n, v in kwargs.items() if n in declared}
        placing = leaves(tuple(v for n, v in given.items() if not declared[n].cpu))
        devices = {t.device for t in placing if isinstance(t, torch.Tensor)}
        if not devices:
            raise CheckError(f"{type(self).__name__}: {NO_PLACING_TENSOR}")
        return next(iter(devices))

    def _build_target_kernel(
        self,
        builder: object,
        device: torch.device,
        specs: tuple,
        params: "dict[str, object]",
    ) -> object:
        """Ask *builder*, with *device* current, for the kernel serving calls whose inputs
        *specs* describe, one :func:`_slot_spec` each, built with the manifest *params*.

        In tuned mode the kernel is tuned before it is returned, so one whose tuning raised is
        never cached.

        Raises:
            OpNotAvailableError: The builder returned something that is not callable.
        """
        with device_context(device):
            kernel = builder(*specs, **params)
        if not callable(kernel):
            raise OpNotAvailableError(
                f"the kernel builder {builder!r} returned {kernel!r}, which is not "
                f"callable, for {type(self).__name__}; a builder returns something the "
                f"op can call with the tensors it was described"
            )
        if self._tune_requested:
            self._tune_target_kernel(device, kernel)
        return kernel

    def _tune_target_kernel(self, device: torch.device, kernel: object) -> None:
        """Put a kernel this op's target built for *device* in tuned mode, on that device.

        A kernel that defines no ``request_tune`` cannot be tuned, and the op warns once.
        """
        tune = getattr(kernel, "request_tune", None)
        if callable(tune):
            with device_context(device):
                tune()
        elif not self._tune_warned:
            self._tune_warned = True
            warnings.warn(
                f"{type(self).__name__}'s target kernel {kernel!r} defines no request_tune",
                UserWarning,
                stacklevel=3,
            )

    def _manifest_params(self) -> dict[str, object]:
        """The op's manifest params, by name, with the values this instance holds: what
        ``build_kernel`` is called with by keyword.

        Raises:
            AttributeError: The op keeps a manifest param under another name.
        """
        names = getattr(self, PARAM_NAMES_ATTRIBUTE, None)
        if names is None:
            return {}
        values = {}
        for param in names:
            try:
                values[param] = getattr(self, param)
            except AttributeError:
                raise AttributeError(
                    f"{type(self).__name__} declares manifest param {param!r} but keeps no "
                    f"attribute of that name; a backend is called with the manifest's "
                    f"names, so this op has to store it under one"
                ) from None
        return values

    def _entries_built(self, interface: str) -> Mapping[Hashable, object]:
        """A read-only mapping of the entries built for *interface* so far, for introspection
        only: a live view for the in-tree kernels, and for an op a target serves a copy of the
        target's kernels, one per input signature, whatever the interface.
        """
        builder = self._target_builder
        if builder is not None and builder is not _UNRESOLVED:
            # Copied in one step, so a concurrent call adding a kernel cannot break the loop.
            held = tuple(self._target_kernels.items())
            return MappingProxyType(dict(held))
        return MappingProxyType(self._built_entries.get(interface, {}))

    def delegate_for(
        self, stage: str, identity: Hashable, given: "Op | None" = None, /, **params: object
    ) -> "Op":
        """Return the sub-op held for *stage* under *identity*, building it on a miss.

        The one way an op holds a sub-op. A miss builds ``delegate_types[stage](**params)``
        with this op's ``target``; *given*, an implementation the caller injected for the
        stage, is held instead. A sub-op first held while this op is in tuned mode, built or
        given, is put in tuned mode too. Eager only, like :meth:`kernel_for`: a traced
        ``forward`` reaches no miss.

        Args:
            stage: A key of ``delegate_types``.
            identity: Everything that can change what gets built, as an implementation's
                ``entry_for`` returns it, or ``None`` to hold the sub-op for this op's
                specialization (its params). Under ``None`` a sub-op does not see a param
                edited in place (assign a new value).
            given: The caller's implementation for this stage, or ``None`` to build one.
                One given under identity ``None`` is held for every specialization.
            params: The sub-op's constructor arguments other than the execution policy.

        Raises:
            KeyError: *stage* is not declared in ``delegate_types``.
            ValueError: *given* is already held under another stage or identity.
        """
        cls = self.delegate_types[stage]
        entries = self._delegates.setdefault(stage, {})
        if identity is None and given is None and None not in entries:
            # Held by this op's specialization, which the plan of the call in progress fixes.
            calls = _OPEN_CALLS.stack
            frame = calls[-1] if calls else None
            plan = frame.plan if frame is not None and frame.op is self else None
            if plan is None:
                return self._settled_delegate(stage, params)
            # By request position: one plan's forward makes the same requests in order.
            held, index = plan.delegates, frame.delegate_index
            frame.delegate_index = index + 1
            if index < len(held):
                entry = held[index]
                if entry[0] == stage:
                    return entry[1]
            with plan.filling:
                delegate = self._settled_delegate(stage, params)
                del held[index:]
                held.append((stage, delegate))
            return delegate
        if identity not in entries:
            # Concurrent misses, from any plan, build one sub-op.
            with self._building:
                if identity not in entries:
                    delegate = given if given is not None else cls(**params, target=self.target)
                    # A sub-op's completed calls are filed under the one stage that holds it.
                    if id(delegate) in self._delegate_stages:
                        raise ValueError(
                            f"{type(self).__name__} already holds this {type(delegate).__name__} for "
                            f"stage {self._delegate_stages[id(delegate)]!r}; one sub-op is held under "
                            f"one (stage, identity), so it cannot also be held for {stage!r} under "
                            f"{identity!r}"
                        )
                    entries[identity] = delegate
                    # Replaced sub-ops stay filed until they are collected.
                    self._delegate_stages[id(delegate)] = stage
                    weakref.finalize(
                        delegate, self._delegate_stages.pop, id(delegate), None
                    ).atexit = False
                    if self._tune_requested:
                        delegate.request_tune()
        return entries[identity]

    def _settled_delegate(self, stage: str, params: dict) -> "Op":
        """The sub-op of *stage* for this op's params, built from *params* on a miss."""
        signature = type(self)._signature
        identity = (stage, None if signature is None else param_state(self, signature.sig))
        return self.delegate_for(stage, identity, **params)

    def _held_delegates(self) -> Sequence["Op"]:
        """Return the sub-ops this op holds, in stage order, then in the order they were built."""
        held = self._delegates
        return tuple(op for stage in self.delegate_types for op in held.get(stage, {}).values())

    @property
    def serving_target(self) -> Target:
        """The target that serves this instance: ``None`` until a call selects it, and again
        if that call fails; the name of the kernel package asked first, where one is named;
        ``BUILTIN`` for the in-tree implementation however it was chosen; otherwise the
        target's name.
        """
        if self._target_builder is _UNRESOLVED:
            return None
        if self._target_builder is None:
            return BUILTIN if self._kernel_package is None else self._kernel_package
        return self._serving_target

    def kernel_config(self) -> dict[str, Any] | None:
        """The op's own ``config``, else the first ``config`` an in-tree or target kernel
        published, or ``None``."""
        own = getattr(self, "config", None)
        if own:
            return own
        kernels = (
            *self.iter_kernels(),
            *(kernel for _, _, kernel in self._target_kernels_by_device()),
        )
        for kernel in kernels:
            config = getattr(kernel, "config", None)
            if config:
                return config
        return None

    def iter_kernels(self) -> Iterator[Kernel]:
        """Yield every in-tree ``Kernel`` the entries of this op and its held sub-ops hold,
        each one once. A target's kernels are not yielded.
        """
        seen: set[int] = set()
        for op in self._walk_ops():
            # Copied in one step each: calls may add entries while this walks.
            held = [
                entry
                for entries in tuple(op._built_entries.values())
                for entry in tuple(entries.values())
            ]
            for entry in held:
                for kernel in self._entry_kernels(entry):
                    if id(kernel) not in seen:
                        seen.add(id(kernel))
                        yield kernel

    def _target_kernels_by_device(self) -> Iterator[tuple["Op", "torch.device", object]]:
        """Yield each kernel a target built for this op or the ops it runs, with the op that
        holds it and the device it was built for.

        One kernel a target returned for several input signatures on one device is yielded
        once, and once per device it was built for: tuning acts per device.
        """
        seen: set[tuple] = set()
        for op in self._walk_ops():
            # Copied in one step: tuning runs between yields while calls may add kernels.
            for signature, kernel in tuple(op._target_kernels.items()):
                device = signature[0]
                if (device, id(kernel)) not in seen:
                    seen.add((device, id(kernel)))
                    yield op, device, kernel

    @staticmethod
    def _entry_kernels(entry: object) -> "list[Kernel]":
        """Return the kernels one entry holds.

        An entry is a kernel, a sequence of kernels built together, or a dataclass
        carrying them alongside what else the specialization implies. An entry that
        hides its kernels from this walk is invisible to ``request_tune``.
        """
        if isinstance(entry, Kernel):
            return [entry]
        if isinstance(entry, (tuple, list)):
            return [k for item in entry for k in Op._entry_kernels(item)]
        if dataclasses.is_dataclass(entry) and not isinstance(entry, type):
            return [
                k
                for f in dataclasses.fields(entry)
                for k in Op._entry_kernels(getattr(entry, f.name))
            ]
        return []

    def _walk_ops(self) -> Iterator["Op"]:
        """Yield this op and the ops it runs kernels through, each one once."""
        seen: set[int] = set()
        stack: list[Op] = [self]
        while stack:
            op = stack.pop()
            if id(op) in seen:
                continue
            seen.add(id(op))
            yield op
            stack.extend(reversed(op._held_delegates()))

    def request_tune(self) -> None:
        """Put the op and its sub-ops in tuned mode: the kernels built so far, and every kernel
        built later, specializations not seen yet included.

        A target's kernel is tuned once per device it was built for, with that device current;
        the op warns once for a target kernel that defines no ``request_tune()``. Tuning a
        kernel is idempotent. A kernel whose tuning raises leaves the op in tuned mode, so
        calling this again tunes what was not reached.
        """
        for op in self._walk_ops():
            op._tune_requested = True
        for kernel in self.iter_kernels():
            kernel.request_tune()
        for op, device, kernel in self._target_kernels_by_device():
            op._tune_target_kernel(device, kernel)

    @abstractmethod
    def forward(self, *args: object, **kwargs: object) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run the op.

        Returns:
            The op's output tensor, or a tuple of them in the order its manifest entry
            declares.
        """
        raise NotImplementedError("forward method is not implemented")

    def __call__(self, *args: object, **kwargs: object) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run one call through :meth:`_execute`, via the compile boundary when the op has one.

        Traced, an op without a compile boundary runs no check: it calls its target's kernel,
        or ``forward``.

        Raises:
            TypeError: The op has no manifest entry.
        """
        if self.compile_op_names:
            return self._call_boundary(*args, **kwargs)
        if type(self)._signature is None:
            raise self._no_entry()
        if torch.compiler.is_compiling():
            # Every traced call is placed, so a call no tensor places fails at trace time
            # whether or not the instance is bound.
            device = self._traced_device(args, kwargs)
            builder = self._target_builder
            if builder is _UNRESOLVED:
                builder = self._bind_target(device)
            if builder is not None:
                inputs, writes, execution = self._split_forward_args(args, kwargs)
                return self._run_on_target(builder, inputs, writes, device, execution=execution)
            return self.forward(*args, **kwargs)
        inputs, writes, execution = self._split_forward_args(args, kwargs)
        return self._execute(inputs, writes, None, execution)

    @staticmethod
    def _writes_no_elements(call: object) -> bool:
        """Whether every tensor *call* writes, its outputs and written inputs, holds no elements.

        Such a call has nothing to compute, so no implementation runs it. The written tensors
        decide, not the inputs: an empty input whose output still holds elements, such as a
        sum over an empty axis, runs as any other call does.
        """
        written = False
        for t, _, writes in call.traffic:
            if writes:
                if math.prod(call.tensors[t][0]):
                    return False
                written = True
        return written

    def _reset_binding(self) -> None:
        """Reset the binding group to what ``__init__`` built, when the call that bound the
        target did not finish; every kernel built under that target is dropped.

        The sub-ops are reset with it, so none keeps what the failed call bound.
        """
        for delegate in self._held_delegates():
            delegate._reset_binding()
        self._target_builder = _UNRESOLVED
        self._serving_target = None
        self._entries_by_call = {}
        self._built_entries = {}
        self._target_kernels = {}

    def _bind_target(self, device: torch.device) -> object:
        """Decide which target serves this instance on the call *device*, remember its
        builder, and return it: ``None`` for the in-tree kernels.

        The decision is final. A composite without a builder lets each sub-op select its own.

        Raises:
            OpNotServedError: The selected target registers no builder for this op,
                and the op builds kernels of its own.
        """
        target = select_target(self.target, device)
        package = kernel_package_of(target)
        if in_tree(type(self)) and package != self._kernel_package:
            # The process default changed since construction.
            self._install_kernel_types(package)
        if package is not None:
            self._serving_target = package
            self._target_builder = None
            return None
        if target is None:
            self._serving_target = None
            self._target_builder = None
            return None
        if target is BUILTIN:
            self._serving_target = BUILTIN
            self._target_builder = None
            return None
        # A target serves only the ops of tileops, which it knows by their manifest keys.
        builder = (
            registered_kernel_builder(type(self).__name__, target) if in_tree(type(self)) else None
        )
        if builder is None and not self.interfaces:
            self._serving_target = target
            self._target_builder = None
            return None
        if builder is None:
            raise OpNotServedError(
                f"target {target!r} registers no kernel builder for "
                f"{type(self).__name__}; targets that do: "
                f"{registered_targets(type(self).__name__)}. There is no fall back to the "
                f"in-tree implementation: those kernels do not run on this target's "
                f"devices.",
                target=target,
            )
        self._serving_target = target
        self._target_builder = builder
        return builder
