"""Shared device facts for call records."""

import dataclasses
import enum

import torch

from tileops._utils.device import on_current_index

__all__ = ["CallSpec"]

# The facts a call spec derives from its device.
_DEVICE_FACTS = (
    "arch",
    "calibration",
    "sm_count",
    "smem_budget",
    "threads_per_sm",
    "regs_per_sm",
    "smem_per_sm",
    "l2_bytes",
)

# Device facts read one by one, on first read, because reading them costs more than a cache hit.
_LAZY_DEVICE_FACTS = ("spread_clusters",)


class _DeviceFact:
    """A device fact of a call record: the value the caller stated, else the device's own.

    A fact the caller did not state is read from ``device`` the first time it is read.
    Hashing and comparing a record read none, so a record that is only looked up never
    queries the device.
    """

    def __init__(self, name: str) -> None:
        self.stored = f"_{name}"

    def __get__(self, record: "CallSpec | None", owner: type) -> object:
        if record is None:
            return self
        facts = record.__dict__
        if self.stored not in facts:
            record._read_device_facts()
        return facts[self.stored]

    def __set__(self, record: "CallSpec", value: object) -> None:
        if value is not self:
            record.__dict__[self.stored] = value


class _LazyDeviceFact(_DeviceFact):
    """A device fact read alone the first time it is read, through ``CallSpec._read_<name>``,
    so reading the other facts never pays for it."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.reader = f"_read_{name}"

    def __get__(self, record: "CallSpec | None", owner: type) -> object:
        if record is None:
            return self
        facts = record.__dict__
        if self.stored not in facts:
            facts[self.stored] = getattr(record, self.reader)()
        return facts[self.stored]


def _at_default(record: object, field: dataclasses.Field) -> bool:
    """Whether *record* holds *field*'s default; a field without one is always stated."""
    if field.default is not dataclasses.MISSING:
        default = field.default
    elif field.default_factory is not dataclasses.MISSING:
        default = field.default_factory()
    else:
        return False
    return getattr(record, field.name) == default


@dataclasses.dataclass(frozen=True)
class CallSpec:
    """A call spec: the immutable facts of one call and the device it runs on.

    A family subclasses this and adds every fact its implementations read in ``refusal`` /
    ``entry_for``, and nothing a tensor's contents decide. Equality and the
    hash cover those facts and ``device``, normalized to an explicit type and index.

    The device facts (``arch``, ``sm_count``, ``smem_budget``, and the CUDA tuning facts
    ``calibration``, ``threads_per_sm``, ``regs_per_sm``, ``smem_per_sm``, ``l2_bytes``)
    are derived from ``device`` and take no part in equality: one left unstated is read from
    ``device`` when selection or a builder first reads it, which the dispatcher does only on
    a miss. A caller may state them to ask ``key_for`` about a device it is not on;
    ``kernel_for`` refuses such a call spec, since it keys what it builds by ``device``.

    ``spread_clusters`` is read alone, on its first read, because the read compiles a kernel.
    """

    arch: int = dataclasses.field(default=_DeviceFact("arch"), compare=False)
    # The key of the calibrated board the device belongs to (``tileops._utils.calibration_key``),
    # or ``None``. A family's fitted tuning data is keyed by it.
    calibration: "str | None" = dataclasses.field(default=_DeviceFact("calibration"), compare=False)
    sm_count: int = dataclasses.field(default=_DeviceFact("sm_count"), compare=False)
    # Shared memory one block may take after opting in, in bytes.
    smem_budget: int = dataclasses.field(default=_DeviceFact("smem_budget"), compare=False)
    # The device whose facts decide selection. ``None`` reads the current device.
    device: "torch.device | None" = None
    # CUDA tuning facts, keyword-only because the positional fields are public API.
    threads_per_sm: int = dataclasses.field(
        default=_DeviceFact("threads_per_sm"), compare=False, kw_only=True
    )
    regs_per_sm: int = dataclasses.field(
        default=_DeviceFact("regs_per_sm"), compare=False, kw_only=True
    )
    # Shared memory of one SM, in bytes.
    smem_per_sm: int = dataclasses.field(
        default=_DeviceFact("smem_per_sm"), compare=False, kw_only=True
    )
    l2_bytes: int = dataclasses.field(default=_DeviceFact("l2_bytes"), compare=False, kw_only=True)
    # Clusters of the architecture's largest size (``MAX_CLUSTER_BLOCKS``) the device runs at
    # once with one block per SM; 0 without clusters (``tileops._utils.cluster_spread``).
    spread_clusters: int = dataclasses.field(
        default=_LazyDeviceFact("spread_clusters"), compare=False, repr=False, kw_only=True
    )

    def __post_init__(self) -> None:
        stated = frozenset(
            f for f in (*_DEVICE_FACTS, *_LAZY_DEVICE_FACTS) if f"_{f}" in vars(self)
        )
        object.__setattr__(self, "stated_device_facts", stated)
        device = self.device
        if device is None:
            return
        if not isinstance(device, torch.device):
            device = torch.device(device)
        object.__setattr__(self, "device", on_current_index(device))

    @property
    def device_index(self) -> "int | None":
        """The index of ``device``, or ``None`` for a record that names no device."""
        return self.device.index if self.device is not None else None

    def _read_device_facts(self) -> None:
        """Fill the device facts the caller left unstated from ``device``, the current one
        when it is ``None``, through ``tileops.backend._dispatch.device_facts_and_tuning``."""
        from tileops.backend._dispatch import device_facts_and_tuning

        read, tuning = device_facts_and_tuning(self.device)
        facts = self.__dict__
        facts.setdefault("_arch", read.arch)
        facts.setdefault("_sm_count", read.sm_count)
        facts.setdefault("_smem_budget", read.smem_budget)
        for name, value in tuning._asdict().items():
            facts.setdefault(f"_{name}", value)

    def _read_spread_clusters(self) -> int:
        """``spread_clusters`` of ``device``, the current one when it is ``None``."""
        from tileops._kernels.constants import MAX_CLUSTER_BLOCKS
        from tileops._utils import cluster_spread
        from tileops._utils.device import current_device

        device = current_device() if self.device is None else self.device
        blocks = MAX_CLUSTER_BLOCKS.get(self.arch)
        if device is None or device.type != "cuda" or blocks is None:
            return 0
        return cluster_spread(device.index, blocks, self.smem_budget)

    def _on_device(self, device: torch.device) -> "CallSpec":
        """The same call on *device*; the device facts it did not state come from *device*."""
        fields = {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.init and f.name not in (*_DEVICE_FACTS, *_LAZY_DEVICE_FACTS, "device")
        }
        stated = {name: getattr(self, name) for name in self.stated_device_facts}
        return type(self)(**fields, **stated, device=device)

    def _refuse_unkeyable(self) -> None:
        """Raise unless every compared field is an immutable value.

        A tensor, a mutable container or a policy object compares by identity or not at
        all, so a record holding one would miss the cache or return another call's entry.

        Raises:
            TypeError: A compared field holds something other than a scalar, a dtype, a
                device, an enum, a frozen dataclass, or a tuple or frozenset of those.
        """
        keyable = (type(None), bool, int, float, str, torch.dtype, torch.device, enum.Enum)
        pending = [(f.name, getattr(self, f.name)) for f in dataclasses.fields(self) if f.compare]
        while pending:
            name, value = pending.pop()
            if isinstance(value, (tuple, frozenset)):
                pending.extend((name, item) for item in value)
            elif dataclasses.is_dataclass(value) and type(value).__dataclass_params__.frozen:
                pending.extend(
                    (name, getattr(value, f.name)) for f in dataclasses.fields(value) if f.compare
                )
            elif not isinstance(value, keyable):
                raise TypeError(
                    f"{type(self).__name__}.{name} holds a {type(value).__name__}, which "
                    f"cannot key a dispatch cache; a call spec holds immutable values only"
                )

    def __str__(self) -> str:
        """The device facts of the call, then the fields that differ from their defaults."""
        facts = {name: getattr(self, name) for name in _DEVICE_FACTS}
        stated = [
            f"{f.name}={getattr(self, f.name)!r}"
            for f in dataclasses.fields(self)
            if f.name not in (*_DEVICE_FACTS, *_LAZY_DEVICE_FACTS, "device")
            and not _at_default(self, f)
        ]
        return ", ".join([*(f"{name}={value}" for name, value in facts.items()), *stated])
