"""Reading the tables: which target serves a call, and which builder to hand it to."""

from __future__ import annotations

from typing import NamedTuple

import torch

from tileops.backend import _registry as registry
from tileops.backend._errors import AmbiguousTargetError, BackendError, UnknownTargetError
from tileops.backend._protocol import BUILTIN, BuildKernel, DetectFn, DeviceFacts, Target


class TuningFacts(NamedTuple):
    """What CUDA kernels tune by, beside `DeviceFacts`; a device other than CUDA has the defaults."""

    # The key of the calibrated board (``tileops._utils.calibration_key``), or ``None``.
    calibration: str | None = None
    threads_per_sm: int = 0
    regs_per_sm: int = 0
    # Shared memory of one SM, in bytes.
    smem_per_sm: int = 0
    l2_bytes: int = 0
    # The GPU profile's calibrated rates and launch latency (``tileops._utils.CudaFacts``).
    tensor_core_rates: tuple[tuple[str, float], ...] = ()
    hbm_rate: float = 0.0
    launch_latency: float = 0.0
    hbm_latency: float = 0.0
    cta_interval: float = 0.0


def detect_target(device: torch.device) -> str | None:
    """Return the target whose kernels are written for *device*, or None if there is none.

    *device* reaches each detector untouched. Not memoized, so a backend registered later
    serves the op instances no call has bound yet.

    Raises:
        AmbiguousTargetError: More than one target claimed it. Pass ``target=`` to choose.
        BackendError: A detector raised instead of answering.
    """
    registry.ensure_loaded()
    claimed = [t for t, d in list(registry.DETECTORS.items()) if _claims(t, d, device)]
    if not claimed:
        return None
    if len(claimed) > 1:
        raise AmbiguousTargetError(
            f"device {device} is claimed by {sorted(claimed)}; pass target= to "
            f"choose{registry.load_failure_suffix()}"
        )
    return claimed[0]


def _claims(target: str, detect: DetectFn, device: torch.device) -> bool:
    """Ask one detector; an exception it raises is re-raised naming its target."""
    try:
        return detect(device)
    except Exception as exc:
        raise BackendError(
            f"detector for target {target!r} ({registry.describe(detect)}) raised on "
            f"device {device}: {exc!r}. A detector must return False for devices it does "
            f"not serve.{registry.load_failure_suffix()}"
        ) from exc


def select_target(requested: Target, device: torch.device) -> Target:
    """Decide which target serves this call: *requested*, the default, then detection.

    Args:
        requested: The op's ``target=``, honoured as named and not checked against *device*.
            ``BUILTIN`` forces the in-tree implementation.
        device: The call device, where detection starts.

    Returns:
        The name of a target or of a kernel package, or ``BUILTIN`` or ``None``, which both run
        the in-tree implementation: as requested, or because no target claimed the device.

    Raises:
        UnknownTargetError: A named target registered nothing.
    """
    registry.ensure_loaded()  # a named target is checked against what the backends registered
    if requested is not None:
        _check_registered(requested)
        return requested
    if registry.default_target is not None:
        return registry.default_target
    return detect_target(device)


def _check_registered(target: Target) -> None:
    """Raise `UnknownTargetError` when *target* names no target and no kernel package."""
    if target is BUILTIN:
        return
    targets, packages = registry.known_targets(), registry.kernel_packages()
    if target not in targets | packages:
        raise UnknownTargetError(
            f"no backend registered target {target!r}; known targets: {sorted(targets)}, "
            f"kernel packages: {sorted(packages)}{registry.load_failure_suffix()}"
        )


def kernel_package_of(target: Target) -> str | None:
    """*target* where it names a kernel package, else None."""
    return target if isinstance(target, str) and target in registry.kernel_packages() else None


def device_facts_of(device: torch.device | None) -> DeviceFacts:
    """Return the facts kernel selection reads about *device*.

    CUDA's are read by TileOPs; another device type's by the reader its backend registered.
    ``None`` names the current device of this process's accelerator. A device of a type
    nobody registered, CPU included, reports none.

    The reader receives *device* with its index filled in where it is the accelerator's
    type; a device that numbers none, such as ``cpu``, reaches it as it is.

    Raises:
        BackendError: The reader raised or returned something other than valid
            `DeviceFacts`.
    """
    return device_facts_and_tuning(device)[0]


def device_facts_and_tuning(device: torch.device | None) -> tuple[DeviceFacts, TuningFacts]:
    """Return `device_facts_of` *device*, and its `TuningFacts`.

    Raises:
        BackendError: What `device_facts_of` raises.
    """
    from tileops._utils import device_facts
    from tileops._utils.device import current_device, on_current_index

    # A device type nobody registered reports no architecture, compute units or memory.
    no_facts = DeviceFacts(arch=-1, sm_count=0, smem_budget=0)
    device = current_device() if device is None else on_current_index(device)
    if device is None:
        return no_facts, TuningFacts()
    if device.type == "cuda":
        facts = device_facts(device.index)
        return (
            DeviceFacts(arch=facts.arch, sm_count=facts.sm_count, smem_budget=facts.smem_budget),
            TuningFacts(*(getattr(facts, f) for f in TuningFacts._fields)),
        )
    registry.ensure_loaded()
    read = registry.DEVICE_FACTS.get(device.type)
    if read is None:
        return no_facts, TuningFacts()
    try:
        facts = read(device)
    except Exception as exc:
        raise BackendError(
            f"device facts reader {registry.describe(read)} raised on {device}: "
            f"{exc!r}{registry.load_failure_suffix()}"
        ) from exc
    problem = _invalid_facts(facts)
    if problem is not None:
        raise BackendError(
            f"device facts reader {registry.describe(read)} returned {facts!r} for "
            f"{device}: {problem}"
        )
    return facts, TuningFacts()


def _invalid_facts(facts: object) -> str | None:
    """Why *facts* is not a `DeviceFacts` selection can read, or None."""
    if not isinstance(facts, DeviceFacts):
        return "a reader returns DeviceFacts"
    for name in ("arch", "sm_count", "smem_budget"):
        value = getattr(facts, name)
        if not isinstance(value, int) or isinstance(value, bool):
            return f"{name} is an int"
    if facts.sm_count < 0 or facts.smem_budget < 0:
        return "sm_count and smem_budget are not negative"
    return None


def registered_kernel_builder(op: str, target: str) -> BuildKernel | None:
    """Return *target*'s ``build_kernel`` for *op*, or None when it registered none."""
    registry.ensure_loaded()
    return registry.BUILDERS.get((op, target))


def registered_targets(op: str | None = None) -> list[str]:
    """The whole-op targets registered for *op*, or all of them when *op* is None."""
    registry.ensure_loaded()
    if op is None:
        return sorted(registry.known_targets())
    with registry._LOCK:
        cells = list(registry.BUILDERS)
    return sorted(target for name, target in cells if name == op)


def set_default_target(target: Target) -> None:
    """Route ops with no explicit ``target=`` to *target*.

    ``None`` restores detection; ``BUILTIN`` turns replacement off.

    The default is process-global. It affects only op instances not yet bound to a target:
    an instance binds on its first call and keeps that target. A backend must not call this
    while it is being imported; the choice belongs to the program.

    Raises:
        UnknownTargetError: *target* is a name no backend registered.
    """
    registry.ensure_loaded()
    if target is not None:
        _check_registered(target)
    registry.default_target = target


def default_target() -> Target:
    """The process-wide default, or None when the device decides."""
    return registry.default_target


def load_failures() -> tuple[str, ...]:
    """Backends that failed to import and were skipped, one line each."""
    registry.ensure_loaded()
    return tuple(registry.LOAD_FAILURES)
