"""The tables, and how they get filled.

Module-level state, because registration happens as mutually unaware distributions get
imported: one process-wide place is the only place they can meet.
"""

from __future__ import annotations

import threading
import traceback
import warnings
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import NamedTuple

from tileops.backend._errors import BackendError
from tileops.backend._protocol import BuildKernel, DetectFn, ReadDeviceFacts, Target

DETECTORS: dict[str, DetectFn] = {}
BUILDERS: dict[tuple[str, str], BuildKernel] = {}
# Kernel implementations a backend added to an op, ``{op: {key: implementation}}``.
REGISTERED_KERNEL_TYPES: dict[str, dict[str, type]] = {}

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
        BackendError: *target* already has a detector.
    """
    _claim(
        DETECTORS,
        target,
        detect,
        lambda existing: (
            f"target {target!r} already has detector {describe(existing)}; "
            f"{describe(detect)} cannot replace it."
        ),
    )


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
            for the builder; or ``(op, target)`` is already claimed — two installed packages
            both say they are this target, which is a misinstall, not a race to arbitrate.
    """
    from tileops.manifest import load_manifest

    if op not in load_manifest():
        raise BackendError(
            f"{describe(build_kernel)} registers a kernel builder for op {op!r}, which this "
            f"TileOPs does not have; an op is named by its manifest key, e.g. 'RMSNormFwdOp'."
        )
    _claim(
        BUILDERS,
        (op, target),
        build_kernel,
        lambda existing: (
            f"{(op, target)} is already registered to {describe(existing)}; "
            f"{describe(build_kernel)} cannot take it. A target belongs to one "
            f"distribution; two packages claiming it is a misinstall."
        ),
    )


def register_kernel_type(op: str, key: str, kernel_type: type) -> None:
    """Add *kernel_type* to *op* under *key*, beside the in-tree implementations.

    It joins every instance of the op constructed afterwards, under each kernel interface it
    inherits, and is selected by the same rule as the in-tree ones: its ``refusal``,
    ``general`` and ``preferred_over``. A call it does not serve stays with the
    in-tree implementations. The op checks it against the interface when an instance is
    constructed.

    Args:
        op: The op's manifest key, e.g. ``"LayerNormFwdOp"``.
        key: The implementation's dispatch key, which ``preferred_over`` names it by. It
            must not be a key the op already has.
        kernel_type: A ``Kernel`` subclass inheriting one of the op's kernel interfaces.

    Raises:
        BackendError: *key* is already registered for *op*.
    """
    with _LOCK:
        _claim(
            REGISTERED_KERNEL_TYPES.setdefault(op, {}),
            key,
            kernel_type,
            lambda existing: (
                f"{op} already has implementation {key!r} ({describe(existing)}); "
                f"{describe(kernel_type)} cannot take it."
            ),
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
    _claim(
        DEVICE_FACTS,
        device_type,
        read,
        lambda existing: (
            f"device type {device_type!r} already reports its facts through "
            f"{describe(existing)}; {describe(read)} cannot replace it."
        ),
    )


def _claim(table: dict, key: object, value: object, conflict: Callable[[object], str]) -> None:
    """Set *table*[*key*] to *value*, or raise `BackendError` with *conflict* of the holder."""
    with _LOCK:
        existing = table.get(key)
        if existing is not None:
            raise BackendError(conflict(existing))
        table[key] = value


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
    registered_kernel_types: dict[str, dict[str, type]]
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
            registered_kernel_types={
                op: dict(added) for op, added in REGISTERED_KERNEL_TYPES.items()
            },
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
        REGISTERED_KERNEL_TYPES.clear()
        REGISTERED_KERNEL_TYPES.update(state.registered_kernel_types)
        DEVICE_FACTS.clear()
        DEVICE_FACTS.update(state.device_facts)
        LOAD_FAILURES[:] = state.load_failures
        default_target = state.default_target
        _loaded = state.loaded
