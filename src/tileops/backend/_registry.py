"""The tables, and how they get filled.

Module-level state, because registration happens as mutually unaware distributions get
imported: one process-wide place is the only place they can meet.
"""

from __future__ import annotations

import importlib
import threading
import traceback
import warnings
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from types import MappingProxyType
from typing import NamedTuple

from tileops.backend._errors import BackendError
from tileops.backend._protocol import BuildKernel, DetectFn, LoadKernels, ReadDeviceFacts, Target

DETECTORS: dict[str, DetectFn] = {}
BUILDERS: dict[tuple[str, str], BuildKernel] = {}

# The kernel package that serves the ops of tileops, and the module whose ``loaders()`` lists
# its kernels.
DEFAULT_KERNEL_PACKAGE = "nvidia-h200"
_DEFAULT_PACKAGE_MODULE = "tileops_nvidia_h200.package"
# How each kernel package provides its kernels for an op, ``{(op, package): load}``, and what
# the loads that ran returned.
KERNEL_LOADERS: dict[tuple[str, str], LoadKernels] = {}
LOADED_KERNELS: dict[tuple[str, str], Mapping[str, type]] = {}
# One lock per load, and the loads running now. A load runs without ``_LOCK``: it imports
# modules, and another thread may hold an import lock while it registers.
_LOAD_LOCKS: dict[tuple[str, str], threading.RLock] = {}
_RUNNING_LOADS: set[tuple[str, str]] = set()

# How each device type other than CUDA reports its facts, ``{device_type: read}``.
DEVICE_FACTS: dict[str, ReadDeviceFacts] = {}

# One line per backend that failed to import. Strings, not records: they are read to be
# printed.
LOAD_FAILURES: list[str] = []

# Which target ops use when they name none. ``None`` replaces nothing.
default_target: Target = None

# Set only once every entry point has been tried, so no thread sees a half-built registry.
_loaded = False

# Reentrant: discovery holds it while importing backends, whose top level registers.
_LOCK = threading.RLock()

# Set on the discovery thread, which reads the partial registry it is building while the
# others wait for the finished one.
_LOADING = threading.local()


def register_detector(target: str, detect: DetectFn) -> None:
    """Record *detect* as how *target* recognizes its devices.

    Args:
        target: The name this backend gives its set of kernels.
        detect: Answers "is this the kind of device my kernels are written for", ``False``
            rather than raising. Per-call support belongs in ``build_kernel``.

    Raises:
        BackendError: *target* already has a detector, or is the name of a kernel package.
    """
    with _LOCK:
        _check_target(target, detect)
        existing = DETECTORS.get(target)
        if existing is not None:
            raise BackendError(
                f"target {target!r} already has detector {describe(existing)}; "
                f"{describe(detect)} cannot replace it."
            )
        DETECTORS[target] = detect


def register_kernel_builder(op: str, target: str, build_kernel: BuildKernel) -> None:
    """Record *build_kernel* as how *target* builds a kernel for *op*.

    Args:
        op: The op's manifest key, e.g. ``"RMSNormFwdOp"``.
        target: The name this backend gives its set of kernels.
        build_kernel: Called with a description per input — a `.protocol.TensorSpec`, a
            tuple of them for a tensor sequence, a call-time scalar's type, or ``None`` — and
            the op's params by keyword. Must be lazy: importing this module must not compile
            anything. An exception it raises reaches the op's caller unchanged.

    Raises:
        BackendError: *op* is not a key of this TileOPs' manifest, so no op would ever ask
            for the builder; ``(op, target)`` is already claimed — two installed packages
            both say they are this target, which is a misinstall, not a race to arbitrate; or
            *target* is the name of a kernel package.
    """
    _check_op(op, build_kernel)
    with _LOCK:
        _check_target(target, build_kernel)
        existing = BUILDERS.get((op, target))
        if existing is not None:
            raise BackendError(
                f"{(op, target)} is already registered to {describe(existing)}; "
                f"{describe(build_kernel)} cannot take it. A target belongs to one "
                f"distribution; two packages claiming it is a misinstall."
            )
        BUILDERS[(op, target)] = build_kernel


def register_kernels(op: str, package: str, load: LoadKernels) -> None:
    """Record *load* as how kernel package *package* provides its kernels for *op*.

    A kernel package implements kernel interfaces of an op; a target replaces the whole op.
    An op asks the package its ``target=`` names first, then the default one: a call a package
    does not serve, by its kernels' ``devices``, ``supported_archs`` and ``refusal``, goes to
    the next. ``general`` and ``preferred_over`` order the kernels of one package.

    Args:
        op: The op's manifest key, e.g. ``"LayerNormFwdOp"``.
        package: The package's name, which ``target=`` and ``set_default_target`` take.
        load: Called with no argument when an instance of *op* first asks *package*: at its
            construction, or at its first call where ``set_default_target`` named *package* in
            between. Returns the kernels by key: each a ``tileops.authoring.Kernel`` inheriting
            one of the op's kernel interfaces. An exception it raises reaches the caller of that
            construction or call, and the next one calls it again.

    Raises:
        BackendError: *op* is not a key of this TileOPs' manifest, *package* already
            registered kernels for it, or *package* is the name of a target or of the default
            kernel package.
    """
    _check_op(op, load)
    if package == DEFAULT_KERNEL_PACKAGE:
        raise BackendError(
            f"{describe(load)} registers kernels as {package!r}, which is the default kernel "
            f"package of tileops; register them under a name of their own."
        )
    with _LOCK:
        if package in known_targets():
            raise BackendError(
                f"{describe(load)} registers kernel package {package!r}, which is the name of "
                f"a target; a target serves whole ops and a kernel package kernel interfaces."
            )
        existing = KERNEL_LOADERS.get((op, package))
        if existing is not None:
            raise BackendError(
                f"kernel package {package!r} already registers its kernels for {op} with "
                f"{describe(existing)}; {describe(load)} cannot replace it."
            )
        KERNEL_LOADERS[(op, package)] = load


def kernel_packages() -> set[str]:
    """The name of every kernel package, the default one included before it is imported."""
    with _LOCK:
        return {DEFAULT_KERNEL_PACKAGE} | {package for _, package in KERNEL_LOADERS}


def kernels_of(
    op: str, package: str, check: Callable[[Mapping[str, type]], object]
) -> Mapping[str, type]:
    """The kernels *package* provides for *op*, by key; empty when it registers none.

    Loaded and passed to *check* once, while other threads asking for the same kernels wait;
    an exception either raises leaves nothing behind.

    Raises:
        BackendError: The default package cannot be imported, or its load for *op* asks for
            the kernels it is loading.
    """
    cell = (op, package)
    kernels = LOADED_KERNELS.get(cell)
    if kernels is not None:
        return kernels
    if package == DEFAULT_KERNEL_PACKAGE:
        _register_default_package()
    load = KERNEL_LOADERS.get(cell)
    if load is None:
        return MappingProxyType({})
    with _LOAD_LOCKS.setdefault(cell, threading.RLock()):
        kernels = LOADED_KERNELS.get(cell)
        if kernels is not None:
            return kernels
        if cell in _RUNNING_LOADS:  # by this thread, which holds the lock
            raise BackendError(f"{describe(load)} asks for {op}'s kernels while it loads them")
        _RUNNING_LOADS.add(cell)
        try:
            kernels = MappingProxyType(dict(load()))
            check(kernels)
        finally:
            _RUNNING_LOADS.discard(cell)
        LOADED_KERNELS[cell] = kernels
        return kernels


def kernel_modules() -> set[str]:
    """The top-level modules of the default package and of the kernels loaded so far."""
    loaded = [kernel for kernels in tuple(LOADED_KERNELS.values()) for kernel in kernels.values()]
    names = [_DEFAULT_PACKAGE_MODULE, *(kernel.__module__ for kernel in loaded)]
    return {name.partition(".")[0] for name in names}


def _register_default_package() -> None:
    """Import the default kernel package and register the kernels of every op, once."""
    with _LOCK:
        if any(package == DEFAULT_KERNEL_PACKAGE for _, package in KERNEL_LOADERS):
            return
    try:
        loaders = importlib.import_module(_DEFAULT_PACKAGE_MODULE).loaders()
    except Exception as exc:
        raise BackendError(
            f"the default kernel package {DEFAULT_KERNEL_PACKAGE!r} cannot be imported "
            f"({type(exc).__name__}: {exc}); install "
            f"tileops-{DEFAULT_KERNEL_PACKAGE} at the version of tileops, in a checkout with "
            f"`pip install -e ./targets/nvidia/h200`"
        ) from exc
    with _LOCK:
        KERNEL_LOADERS.update({(op, DEFAULT_KERNEL_PACKAGE): load for op, load in loaders.items()})


def _check_op(op: str, registers: Callable) -> None:
    """Raise `BackendError` when the manifest has no *op*, so nothing would ask for it."""
    from tileops.manifest import load_manifest

    if op not in load_manifest():
        raise BackendError(
            f"{describe(registers)} registers kernels for op {op!r}, which this TileOPs does "
            f"not have; an op is named by its manifest key, e.g. 'RMSNormFwdOp'."
        )


def _check_target(target: str, registers: Callable) -> None:
    """Raise `BackendError` when *target* is the name of a kernel package."""
    if target in kernel_packages():
        raise BackendError(
            f"{describe(registers)} registers target {target!r}, which is the name of a "
            f"kernel package"
        )


def register_device_facts(device_type: str, read: ReadDeviceFacts) -> None:
    """Record *read* as how devices of *device_type* report what kernel selection reads.

    The facts describe the hardware, not a set of kernels, so they are registered per
    device type rather than per target: every implementation on that device type reads the
    same ones, through ``supported_archs`` and the call spec's ``arch``, ``sm_count`` and
    ``smem_budget``. A device type nobody registers reports none.

    Args:
        device_type: A torch device type other than ``cuda``.
        read: Called with a device of *device_type*, returns its `.protocol.DeviceFacts`.

    Raises:
        BackendError: *device_type* is ``"cuda"``, whose facts TileOPs reads itself, or
            already has a reader.
    """
    if device_type == "cuda":
        raise BackendError(
            f"{describe(read)} cannot register device facts for cuda; TileOPs reads them itself"
        )
    with _LOCK:
        existing = DEVICE_FACTS.get(device_type)
        if existing is not None:
            raise BackendError(
                f"device type {device_type!r} already reports its facts through "
                f"{describe(existing)}; {describe(read)} cannot replace it."
            )
        DEVICE_FACTS[device_type] = read


def describe(fn: Callable) -> str:
    """Name *fn* well enough to act on, module included."""
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', fn)}"


def known_targets() -> set[str]:
    """Every target that registered anything.

    A target with no detector never wins by detection but stays reachable by ``target=``.
    """
    with _LOCK:
        return set(DETECTORS) | {target for _, target in BUILDERS}


def ensure_loaded() -> None:
    """Import every declared backend module, once.

    Called when the first op is constructed, which is before any traced region.
    """
    global _loaded
    if _loaded:  # fast path: one bool read, no lock
        return
    if getattr(_LOADING, "active", False):
        return  # this thread is mid-discovery and may read what it has registered
    with _LOCK:
        if _loaded:
            return
        _LOADING.active = True
        try:
            failed = _load_all()
            _loaded = True
        finally:
            _LOADING.active = False
    # Warned only after discovery is published, so that ``-W error`` cannot truncate it.
    for failure in failed:
        warnings.warn(
            f"TileOPs backend failed to load and was skipped: {failure} "
            f"See tileops.backend.load_failures().",
            RuntimeWarning,
            stacklevel=3,
        )


def _load_all() -> list[str]:
    """Load every entry point, returning the failures. Caller holds the lock.

    Fixed order, so the failure records and warnings come out the same way every run.
    """
    failed = []
    # The group names modules whose import performs backend registration.
    for ep in sorted(entry_points(group="tileops.backends"), key=lambda e: (e.name, e.value)):
        # All-or-nothing: a partial registration advertises ops the backend never finished.
        checkpoint = snapshot()
        try:
            ep.load()
        except Exception as exc:  # one bad plugin must not win
            restore(checkpoint)
            reason = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            failure = f"{ep.name} ({ep.value}): {reason}"
            LOAD_FAILURES.append(failure)
            failed.append(failure)
        except BaseException:
            restore(checkpoint)  # an interrupt is not a backend being broken
            raise
    return failed


def load_failure_suffix() -> str:
    """Append to any error, so a broken wheel is never invisible."""
    if not LOAD_FAILURES:
        return ""
    return f" ({len(LOAD_FAILURES)} backend(s) failed to load; see tileops.backend.load_failures())"


class RegistryState(NamedTuple):
    """What `snapshot` captures, named so `restore` cannot mis-order it."""

    detectors: dict[str, DetectFn]
    builders: dict[tuple[str, str], BuildKernel]
    kernel_loaders: dict[tuple[str, str], LoadKernels]
    loaded_kernels: dict[tuple[str, str], Mapping[str, type]]
    device_facts: dict[str, ReadDeviceFacts]
    load_failures: list[str]
    default_target: Target
    loaded: bool


def snapshot() -> RegistryState:
    """Capture the registry. Backs both the load transaction and test isolation.

    Not exported: a public save/restore invites swapping registries at runtime.
    """
    with _LOCK:
        return RegistryState(
            detectors=dict(DETECTORS),
            builders=dict(BUILDERS),
            kernel_loaders=dict(KERNEL_LOADERS),
            loaded_kernels=dict(LOADED_KERNELS),
            device_facts=dict(DEVICE_FACTS),
            load_failures=list(LOAD_FAILURES),
            default_target=default_target,
            loaded=_loaded,
        )


def restore(state: RegistryState) -> None:
    """Undo everything since the matching `snapshot`."""
    global default_target, _loaded
    with _LOCK:
        DETECTORS.clear()
        DETECTORS.update(state.detectors)
        BUILDERS.clear()
        BUILDERS.update(state.builders)
        KERNEL_LOADERS.clear()
        KERNEL_LOADERS.update(state.kernel_loaders)
        LOADED_KERNELS.clear()
        LOADED_KERNELS.update(state.loaded_kernels)
        DEVICE_FACTS.clear()
        DEVICE_FACTS.update(state.device_facts)
        LOAD_FAILURES[:] = state.load_failures
        default_target = state.default_target
        _loaded = state.loaded
