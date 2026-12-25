import contextlib
import contextvars
import copy
import functools
import threading
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterator, Sequence
from typing import Any, ClassVar

import torch

from tileops._kernels.build_target import BuildTarget, building_on, target_of
from tileops._utils.device import current_device

__all__ = ["CompiledProgram", "Entry", "Kernel", "KernelInterface", "dynamic_extent_supply"]

# What ``Op.kernel_for`` stores for one specialization: the identity two
# builds share to be the same entry, and the thunk that produces it.
Entry = tuple[Hashable, Callable[[], object]]


def _symbols(adapter: Any) -> dict:
    """What binds each of the program's dynamic symbols, keyed by symbol name."""
    symbols = getattr(adapter, "dynamic_symbolic_map", None)
    if symbols is None:
        symbols = adapter._process_dynamic_symbolic()
    return {str(symbol): bound for symbol, bound in symbols.items()}


def _extent(dim: object, inputs: tuple) -> int:
    """An output extent: *dim* itself, or the input extent, stride or scalar it is bound to."""
    if type(dim) is int:
        return dim
    kind, position, axis, scale = dim
    if kind == 0:
        return inputs[position].shape[axis]
    if kind == 1:
        return inputs[position].stride(axis) * scale
    return inputs[position]


def dynamic_extent_supply(extent: int) -> Callable:
    """An ``autotune_supply_prog`` for a program with one dynamic extent: every scalar and every
    symbolic dimension is *extent*, every tensor TileLang's default random data."""
    import tilelang
    from tilelang.utils.tensor import get_tensor_supply

    default_supply = get_tensor_supply(tilelang.TensorSupplyType.Auto)

    def supply(params):
        inputs = []
        for param in params:
            if param.is_scalar():
                inputs.append(extent)
                continue
            static = copy.copy(param)
            static.shape = [d if isinstance(d, int) else extent for d in param.shape]
            inputs.append(default_supply(static))
        return inputs

    return supply


class CompiledProgram:
    """A compiled TileLang program whose output descriptors are read once, when it is built.

    A launch allocates the outputs on the first tensor input's device, else the current one,
    and calls TileLang's executable. A dynamic output extent is read, per launch, from the
    input extent, stride or scalar argument the program binds it to. An executable that
    allocates its own outputs takes the first tensor input as the allocator's anchor. Any
    launch this class does not cover goes through TileLang, and every other attribute is the
    TileLang program's.
    """

    __slots__ = ("jit", "adapter", "inputs", "outputs", "single", "order", "returned")

    def __init__(self, jit: Any) -> None:
        """Read *jit*'s output descriptors, or leave its launches to TileLang."""
        self.jit, self.adapter, self.outputs, self.single, self.order = jit, None, (), None, None
        # How many outputs an executable that allocates them returns; None for any other.
        self.returned = None
        adapter = getattr(jit, "adapter", None)
        from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter

        if type(adapter) is not TVMFFIKernelAdapter:
            return
        # This ABI takes an allocator anchor and returns outputs instead of accepting them.
        if getattr(adapter, "_ffi_callee_allocated_output_abi", False):
            from tilelang.engine.host_mapped import get_host_mapped_params

            # TileLang runs a host-mapped program on the current device, and refuses a launch
            # without Torch's DLPack allocator exchange; both stay its own.
            exchange = hasattr(torch.Tensor, "__dlpack_c_exchange_api__") or hasattr(
                torch.Tensor, "__c_dlpack_exchange_api__"
            )
            if exchange and not get_host_mapped_params(adapter.prim_func):
                self.adapter = adapter
                self.inputs = len(adapter.params) - len(adapter.result_idx)
                self.returned = len(adapter.result_idx)
            return
        count = len(adapter.params)
        results = {r % count for r in adapter.result_idx}
        symbols = None
        outputs = []
        for i, param in enumerate(adapter.params):
            if i not in results:
                continue
            shape = []
            for dim in param.shape:
                if isinstance(dim, int):
                    shape.append(dim)
                    continue
                if symbols is None:
                    symbols = _symbols(adapter)
                # A symbol is bound by an input's extent (0), stride (1) or a scalar (2).
                kind, index, axis, scale = symbols.get(str(dim), (None, None, None, None))
                if kind is None or index in results:
                    return
                position = index - sum(1 for r in results if r < index)
                shape.append((kind, position, axis, scale))
            if not shape or param.dtype.bits < 8:
                return
            static = all(isinstance(d, int) for d in shape)
            outputs.append((i, tuple(shape), param.torch_dtype(), static))
        self.adapter = adapter
        self.inputs = len(adapter.params) - len(outputs)
        self.outputs = tuple(outputs)
        # The outputs are allocated in parameter order and returned in `result_idx` order.
        positions = [entry[0] for entry in outputs]
        order = tuple(positions.index(r % count) for r in adapter.result_idx)
        if order != tuple(range(len(order))):
            self.order = order
        if len(outputs) == 1 and outputs[0][0] == count - 1 and outputs[0][3]:
            self.single = outputs[0][1:3]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.jit, name)

    def __call__(self, *inputs: Any) -> Any:
        adapter = self.adapter
        if adapter is None:
            return self.jit(*inputs)
        executable = adapter.executable
        if executable is None:
            # TileLang builds the executable on this launch and keeps it on the adapter.
            return self.jit(*inputs)
        if len(inputs) != self.inputs:
            raise ValueError(
                f"Kernel expected {self.inputs} inputs, but {len(inputs)} are provided."
            )
        for anchor in inputs:
            if isinstance(anchor, torch.Tensor):
                device = anchor.device
                break
        else:
            if self.returned is not None:
                # TileLang anchors the outputs of a launch without a tensor itself.
                return self.jit(*inputs)
            device = current_device()
        returned = self.returned
        if returned is not None:
            # TileLang switches to the anchor's device for a launch off the current one.
            if device.type != "cuda" or (
                device.index != torch._C._cuda_getDevice()  # lint: device-api allow: CUDA anchor
            ):
                return self.jit(*inputs)
            result = executable(*inputs, anchor)
            return result if returned == 1 else list(result)
        single = self.single
        if single is not None:
            out = torch.empty(single[0], dtype=single[1], device=device)
            executable(*inputs, out)
            return out
        args = list(inputs)
        outputs = []
        for i, shape, dtype, static in self.outputs:
            if not static:
                shape = tuple(_extent(d, inputs) for d in shape)
            out = torch.empty(shape, dtype=dtype, device=device)
            args.insert(i, out)
            outputs.append(out)
        executable(*args)
        if len(outputs) == 1:
            return outputs[0]
        order = self.order
        return outputs if order is None else [outputs[j] for j in order]


class _Config(dict):
    """A published configuration: a dict that refuses to change in place.

    A generation's programs were compiled from it, so a different configuration is published
    as a new one. Its values are frozen copies: a nested dict as another `_Config`, a list or
    tuple as a tuple, a set as a frozenset, anything else deep-copied. A copy is an ordinary
    dict.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__((k, _frozen(v)) for k, v in config.items())

    def _refuse(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError(
            "a published kernel config does not change in place; assign a new dict to "
            "`config` to publish it"
        )

    __setitem__ = __delitem__ = update = pop = popitem = setdefault = clear = _refuse
    __ior__ = _refuse

    def __reduce__(self) -> tuple:
        return dict, (dict(self),)


def _frozen(value: Any) -> Any:
    """*value* as a `_Config` value: a copy that refuses to change."""
    if isinstance(value, dict):
        return _Config(value)
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_frozen(v) for v in value)
    return copy.deepcopy(value)


_KEEPING = contextvars.ContextVar("keeping", default=False)


@contextlib.contextmanager
def keeping_programs() -> Iterator[None]:
    """Keep every program a kernel builds on this thread inside the block: none is evicted."""
    token = _KEEPING.set(True)
    try:
        yield
    finally:
        _KEEPING.reset(token)


class _Generation:
    """One published configuration of a kernel, and the programs compiled from it.

    A program is compiled on its first launch under this generation; a later generation never
    launches it.
    """

    __slots__ = ("config", "programs", "building", "previous")

    def __init__(self, config: dict[str, Any]) -> None:
        """Start a generation of a copy of *config*, with no program compiled yet."""
        self.config = None if config is None else _Config(config)
        # What a tuning replaced, restored if a build fails before a launch completes.
        self.previous: _Generation | None = None
        # Each program by the code that builds it and the launch facts.
        self.programs: dict = {}
        # Concurrent misses build a program once. Reentrant: a build may ask for another
        # program of the same generation.
        self.building = threading.RLock()


class Kernel(ABC):
    """A TileLang kernel: its build device, its published ``config`` and its autotuning."""

    dtype: torch.dtype | None = None
    autotune_configs: list[dict[str, Any]] | None = None
    supported_archs: list[int] | None = None
    kernel: Callable[[dict], Callable]
    # CUDA architectures where autotuning may compile and time candidates concurrently.
    _AUTOTUNE_PIPELINE_ARCHS: tuple[int, ...] = ()
    # Sentinel for ``tune_jit_kernel(supply_prog=...)``: inherit the whole-kernel
    # supplier. Distinct from ``None``, which means "no supplier".
    _INHERIT_SUPPLY_PROG = object()

    def __init__(self, *args: object, device_index: int | None = None, **kwargs: object) -> None:
        self.device_index = device_index
        # The op constructs a kernel with the call's device current and passes its index, if
        # any; a kernel constructed with another index builds for that one.
        device = current_device()
        if device is not None and device_index is not None:
            device = torch.device(device.type, device_index)
        self._build_device = device
        self._check_arch()
        self.config = {}

    @functools.cached_property
    def build_target(self) -> BuildTarget:
        """The device facts this kernel builds for: those of its build device.

        Where no call is at hand, a build or configuration decision reads its device facts
        here, so it reads what the build is keyed and compiled for.

        Raises:
            AttributeError: Read before ``Kernel.__init__`` captured the build device.
        """
        if "_build_device" not in vars(self):
            raise AttributeError(f"{type(self).__name__}.build_target read before Kernel.__init__")
        return target_of(self._build_device)

    # The generation each thread's launch runs under, by thread id, so a launch reads one
    # generation throughout. Each instance holds its own once it launches.
    _pinned: "dict[int, _Generation]" = {}

    def _current(self) -> _Generation:
        """The generation this thread's launch runs under: its pinned one, else the published."""
        pinned = self._pinned
        if pinned:
            generation = pinned.get(threading.get_ident())
            if generation is not None:
                return generation
        return self._generation

    @property
    def config(self) -> dict[str, Any]:
        """The configuration of the generation this launch runs, or the published one outside
        a launch. It refuses to change in place.

        Assigning one publishes a new generation; a launch already running keeps its own.
        """
        return self._current().config

    @config.setter
    def config(self, config: dict[str, Any]) -> None:
        if self._sealed:
            raise RuntimeError(f"{type(self).__name__} is prepared and takes no new config")
        self._generation = _Generation(config)

    def _own_pins(self) -> "dict[int, _Generation]":
        """This instance's table of pinned generations, created on first use."""
        pinned = self.__dict__.get("_pinned")
        if pinned is None:
            # Threads pinning for the first time together keep one table.
            pinned = self.__dict__.setdefault("_pinned", {})
        return pinned

    @contextlib.contextmanager
    def _pinning(self, generation: _Generation) -> Iterator[None]:
        """Run this thread's launches inside the block under *generation*."""
        pinned = self._own_pins()
        ident = threading.get_ident()
        outer = pinned.get(ident)
        pinned[ident] = generation
        try:
            yield
        finally:
            if outer is None:
                del pinned[ident]
            else:
                pinned[ident] = outer

    def _publish(self, config: dict[str, Any], build: Callable[..., Any], *facts: Hashable) -> None:
        """Publish *config* with the program *build* compiles for *facts* already in it.

        A build that raises publishes nothing.
        """
        generation = _Generation(config)
        with self._pinning(generation):
            self.program(build, *facts)
        self._generation = generation

    def _trying(self, config: dict[str, Any]) -> contextlib.AbstractContextManager:
        """Run this thread's launches inside the block under *config*, unpublished.

        For timing a tuning candidate; every other thread keeps launching the published
        generation.
        """
        return self._pinning(_Generation(config))

    def _workspace(self, key: Hashable, make: Callable[[], torch.Tensor]) -> torch.Tensor:
        """The tensor *make* builds for *key*, held as long as the kernel is.

        For device state a program keeps across launches. The kernel holds it, not a
        generation, because a graph captured from an earlier generation's launch still
        addresses it; one *key* serves every generation.
        """
        held = self.__dict__.setdefault("_workspaces", {})
        tensor = held.get(key)
        if tensor is None:
            tensor = held[key] = make()
        return tensor

    @staticmethod
    def _program_key(build: Callable[..., Any], *facts: Hashable) -> tuple:
        """The key of the program *build* compiles for *facts* in a generation."""
        # Why id: hashing a code object hashes its whole body, and a code object lives as
        # long as the function or module defining it.
        return (id(build.__code__), *facts)

    def _compile(self, config: dict[str, Any]) -> Any:
        """The program ``self.kernel`` compiles for *config*."""
        return self.kernel(**config)

    def program(self, build: Callable[..., Any], *facts: Hashable) -> Any:
        """The program *build* compiles for *facts* under the generation this launch runs.

        ``build(config, *facts)`` runs on the generation's first launch with these *facts*,
        which are what a launch decides beyond the configuration, such as a row count; a
        call-time value the program binds is one of them, so each value has its own program.
        *build* may read only its arguments and what the kernel was constructed with: programs are
        keyed by the code of *build* and *facts*, so a function defined per launch shares its
        holder's programs. A build that raises leaves the generation as it was.

        Returns:
            What *build* returned: the compiled program, or the programs of one launch.
        """
        generation = self._current()
        programs = generation.programs
        key = self._program_key(build, *facts)
        program = programs.get(key)
        if program is None:
            if self._sealed:
                raise RuntimeError(
                    f"{type(self).__name__} is prepared and holds no program for the facts "
                    f"{facts}: the call is outside the domain it was prepared for"
                )
            with generation.building:
                program = programs.get(key)
                if program is None:
                    # A build may point ``self.kernel`` at what it builds; one that raises puts
                    # back the handle it found, so tuning never reads a failed build.
                    absent = object()
                    before = self.__dict__.get("kernel", absent)
                    try:
                        with building_on(self._build_device):
                            program = build(generation.config, *facts)
                    except BaseException:
                        if before is absent:
                            self.__dict__.pop("kernel", None)
                        else:
                            self.__dict__["kernel"] = before
                        previous = generation.previous
                        if previous is not None and self.__dict__.get("_generation") is generation:
                            self._generation = previous
                        raise
                    from tilelang.jit.kernel import JITKernel

                    if isinstance(program, JITKernel):
                        program = CompiledProgram(program)
                    # Facts that keep changing, such as a growing batch's row count, compile a
                    # program each; the oldest goes once this many are held.
                    held = 64
                    if len(programs) >= held and not _KEEPING.get():
                        programs.pop(next(iter(programs)))
                    programs[key] = program
        return program

    # Set True when this kernel's integer tensor inputs are data or masks, so
    # autotuning may generate them from ``randint(-2, 3)``. A kernel whose
    # integer values decide how much work runs overrides
    # ``autotune_supply_prog`` instead; left False, autotuning refuses.
    autotune_accepts_random_int_inputs: bool = False

    # The device types this implementation runs on. With ``supported_archs`` it states where
    # the implementation is available; selection filters on it before asking ``refusal``.
    # An implementation declaring ``supported_archs`` names one type: an architecture number
    # compares only within one device type.
    devices: ClassVar[frozenset[str]] = frozenset({"cuda"})

    # Whether this implementation is below every other implementation of its interface.
    # An interface has at most one; it runs where no other implementation serves the call.
    general: bool = False

    # The keys of implementations of the same interface this one wins over where both are
    # available and apply. Transitive.
    preferred_over: ClassVar[frozenset[str]] = frozenset()

    # Preserve the build device across lazy compilation and tuning; None uses the current one.
    _build_device: torch.device | None = None

    # Set when tuning was requested before the program existed; the next launch tunes it.
    _tune_pending: bool = False
    # Whether this kernel has been put in tuned mode, so a second request changes nothing.
    _tune_requested: bool = False
    # Whether an op's preparation sealed this kernel: it compiles and tunes nothing more.
    _sealed: bool = False
    # The program and seed config tuning measures, for a kernel that names them.
    _tune_target: tuple[Callable, dict[str, Any]] | None = None

    @classmethod
    def refusal(cls, call: Any) -> str | None:
        """Why this implementation does not serve *call*, or ``None`` when it does.

        A refusal names the limit it hits and states only this implementation's calls; device
        availability is ``devices`` and ``supported_archs``, not this. The default serves every
        call; an override ends with ``super().refusal(call)`` so a base class's limits apply.
        """
        return None

    @classmethod
    def unavailable(cls, call: Any) -> str | None:
        """Why this class cannot run on *call*'s device, or ``None`` when it can.

        From ``devices`` and ``supported_archs``. Selection asks this before ``refusal``.
        A call that names no device runs on the accelerator's current one; without an
        accelerator its device is unknown, and no implementation serves it.
        """
        device = getattr(call, "device", None) or current_device()
        if device is None:
            return "the call names no device, and this process has no accelerator"
        if device.type not in cls.devices:
            return f"runs on {sorted(cls.devices)}, not {device.type}"
        archs = cls.supported_archs
        if archs is not None and call.arch not in archs:
            return f"built for architectures {sorted(archs)}, device reports {call.arch}"
        return None

    @classmethod
    def entry_for(cls, call: Any) -> Entry:
        """How to build this class for *call*, and what makes two builds one entry.

        The identity is the construction arguments; the thunk runs only on a cache miss. The
        default constructs the class from the call record itself; a class with a narrower
        constructor overrides it. The device index belongs in the identity wherever the class
        holds state of one device; the build target does not, as the op keys every entry by it.
        """
        return call, lambda: cls(call)

    def _check_arch(self) -> None:
        """Reject construction on a device this kernel is not built for.

        Reads the device of ``device_index``, the current one when it is ``None``; the op layer
        performs no architecture check of its own.

        Raises:
            OpNotAvailableError: The device's architecture is not among ``supported_archs``.
        """
        cls = type(self)
        if cls.supported_archs is None:
            return
        from tileops.backend import OpNotAvailableError
        from tileops.backend._dispatch import device_facts_of

        (kind,) = cls.devices
        arch = device_facts_of(torch.device(kind, self.device_index)).arch
        if arch not in cls.supported_archs:
            where = (
                "the current device" if self.device_index is None else f"{kind}:{self.device_index}"
            )
            raise OpNotAvailableError(
                f"{cls.__name__} is built for architectures "
                f"{sorted(cls.supported_archs)}, but {where} reports {arch}"
            )

    def _require_devices(self, **tensors: torch.Tensor | None) -> None:
        """Raise unless every named tensor is on a device type this class's ``devices`` names.

        Selection already keeps an op's calls on those devices; this guards a kernel called
        directly. An input holding None is skipped.
        """
        devices = type(self).devices
        for name, tensor in tensors.items():
            if tensor is not None and tensor.device.type not in devices:
                raise ValueError(
                    f"{type(self).__name__} runs on {sorted(devices)}; got {name} on "
                    f"{tensor.device}. Another target's backend serves other devices."
                )

    def init_config(self, config: dict[str, Any] | None = None) -> None:
        """Set ``self.config``: *config*'s value for each key it states, the default for the rest.

        Tuning is not a construction step: ``request_tune()`` puts the kernel in tuned mode
        once it exists.
        """
        if config is not None:
            self.config = {
                k: config[k] if config.get(k) is not None else v
                for k, v in self.default_config.items()
            }
        else:
            self.config = self.default_config

    @property
    def dtype_str(self) -> str:
        """Convert dtype to str for tl kernels"""
        return self.dtype_to_str(self.dtype)

    @staticmethod
    def dtype_to_str(dtype: torch.dtype) -> str:
        """Convert a torch dtype to the TileLang dtype string."""
        return str(dtype).split(".")[-1]

    @property
    def default_config(self) -> dict[str, Any]:
        """Return the default config for the kernel"""
        return {}

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the kernel"""
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        pinned = self._own_pins()
        ident = threading.get_ident()
        if ident in pinned:
            result = self.forward(*args, **kwargs)
        else:
            # A kernel that never set a configuration launches with no generation.
            generation = pinned[ident] = self.__dict__.get("_generation")
            try:
                result = self.forward(*args, **kwargs)
            finally:
                del pinned[ident]
            if generation is not None and generation.previous is not None:
                # A launch completed under the tuned config: no rollback from here.
                generation.previous = None
        if self._tune_pending:
            self._tune_pending = False
            if getattr(self, "kernel", None) is None:
                warnings.warn(
                    f"{type(self).__name__} exposes no program as `self.kernel`, so the "
                    "tuning requested of it cannot run.",
                    stacklevel=2,
                )
            else:
                self._tune()
        return result

    @property
    def autotune_supply_prog(self) -> Callable | None:
        """The ``supply_prog`` autotuning builds candidate inputs with, or ``None`` for TileLang's.

        A kernel whose parameters TileLang cannot generate, such as scalars, overrides it with
        a callback ``(params: list[KernelParam]) -> list[Tensor | int | ...]``.
        """
        return None

    def _autotune_initial_kwargs(
        self,
        kernel: Callable | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The JIT kwargs TileLang's autotuner binds before it applies each candidate.

        *config* (``default_config`` when omitted), cut to *kernel*'s parameters.
        """
        source = self.default_config if config is None else config
        if not source:
            return {}

        jit_kernel = getattr(self, "kernel", None) if kernel is None else kernel
        signature = getattr(jit_kernel, "signature", None)
        parameters = getattr(signature, "parameters", None)
        if parameters is None:
            return dict(source)

        return {name: source[name] for name in parameters if name in source}

    def _call_autotuned_kernel(
        self,
        autotuned_kernel_fn: Callable,
        kernel: Callable | None = None,
        config: dict[str, Any] | None = None,
    ) -> Any:
        return autotuned_kernel_fn(**self._autotune_initial_kwargs(kernel=kernel, config=config))

    def _refuse_random_int_inputs(self, jit_kernel: Callable, seeds: dict[str, Any]) -> None:
        """Refuse to tune *jit_kernel* on integer inputs TileLang would randomise.

        Raises:
            ValueError: When the kernel takes integer tensor inputs, supplies
                none of them, and has not declared random values safe; or when its
                parameters cannot be read, which counts as unproven rather than safe.
        """
        if self.autotune_accepts_random_int_inputs:
            return
        get_tir = getattr(jit_kernel, "get_tir", None)
        if not callable(get_tir):
            raise ValueError(
                f"{jit_kernel!r} does not expose get_tir, so its parameters cannot be read"
            )
        try:
            prim_func = get_tir(**seeds)
        except Exception as exc:
            raise ValueError(f"the parameters of {jit_kernel!r} cannot be read: {exc}") from exc
        out_idx = getattr(jit_kernel, "out_idx", None) or []
        if isinstance(out_idx, int):
            out_idx = [out_idx]
        count = len(prim_func.params)
        outputs = {i + count if i < 0 else i for i in out_idx}
        names = []
        for i, param in enumerate(prim_func.params):
            if i in outputs:
                continue
            buffer = prim_func.buffer_map.get(param)
            if buffer is not None and "int" in str(buffer.dtype):
                names.append(str(param.name))
        if not names:
            return
        raise ValueError(
            f"{type(self).__name__} autotunes with integer tensor inputs "
            f"{', '.join(names)} and no supply_prog, so TileLang would generate them "
            f"from randint(-2, 3). Override autotune_supply_prog to build them, or set "
            f"autotune_accepts_random_int_inputs = True where random values cannot "
            f"change what the candidates measure."
        )

    def tuning_candidates(
        self, configs: Sequence[dict[str, Any]], untuned: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Return *configs* with the untuned config added when none of them is it.

        Tuning keeps the fastest config it times, so a search space that leaves out the
        config a kernel runs untuned can make the tuned kernel slower than the untuned
        one. Every tuning loop times what this returns.

        Args:
            configs: The candidates. Each names the same keys.
            untuned: The config the kernel runs untuned, cut to the candidates' keys;
                ``default_config`` when omitted.

        Returns:
            A new list: *configs*, then the untuned config if it is not among them.

        Raises:
            ValueError: The candidates name different keys, or *untuned* lacks one.
        """
        candidates = [dict(config) for config in configs]
        if not candidates:
            return candidates
        keys = list(candidates[0])
        if any(set(config) != set(keys) for config in candidates):
            raise ValueError(
                f"{type(self).__name__} tunes candidates naming different keys: "
                f"{sorted({tuple(sorted(config)) for config in candidates})}"
            )
        untuned = self.default_config if untuned is None else untuned
        missing = [key for key in keys if key not in untuned]
        if missing:
            raise ValueError(
                f"{type(self).__name__}'s untuned config {untuned} lacks the tuned keys {missing}"
            )
        default = {key: untuned[key] for key in keys}
        if default not in candidates:
            candidates.append(default)
        return candidates

    def tune_jit_kernel(
        self,
        jit_kernel: Callable,
        configs: list[dict[str, Any]],
        warmup: int = 25,
        rep: int = 50,
        seed_config: dict[str, Any] | None = None,
        supply_prog: Callable | None | object = _INHERIT_SUPPLY_PROG,
    ) -> Any:
        """Benchmark *configs* against one JIT kernel and return the winner.

        Args:
            jit_kernel: The ``@tilelang.jit``-decorated builder to tune.
            configs: Candidate configs handed to TileLang's autotuner. The seed
                config joins them when none of them is it.
            warmup: Warmup iterations per candidate.
            rep: Timed iterations per candidate.
            seed_config: The config *jit_kernel* runs untuned, which supplies the
                seeded JIT parameter values; ``default_config`` when omitted.
            supply_prog: Input supplier for the candidates. Defaults to
                ``autotune_supply_prog``, which is written against
                ``self.kernel``; a sub-kernel taking different inputs must pass
                its own, since the whole-kernel supplier would feed it the
                wrong ones. Pass ``None`` for no supplier. Its fingerprint
                (``tileops._kernels.autotune.supply_fingerprint``) is part of the
                key of the stored result, so a changed supplier is tuned again.

        Returns:
            The tuned kernel, carrying the winning ``config`` and its measured
            ``latency``.
        """
        # do_not_specialize keeps the seeded parameters out of TileLang's cache key; in it, the
        # seeds read as already tuned and the sweep is skipped.
        seeds = self._autotune_initial_kwargs(jit_kernel, seed_config)
        configs = self.tuning_candidates(configs, seed_config)
        autotune_kwargs: dict[str, Any] = dict(configs=configs, warmup=warmup, rep=rep)
        if (
            self._AUTOTUNE_PIPELINE_ARCHS
            and self.build_target.arch in self._AUTOTUNE_PIPELINE_ARCHS
        ):
            autotune_kwargs["use_pipeline"] = True
        if seeds:
            autotune_kwargs["do_not_specialize"] = list(seeds)
        if supply_prog is self._INHERIT_SUPPLY_PROG:
            supply_prog = self.autotune_supply_prog
        if supply_prog is not None:
            autotune_kwargs["supply_prog"] = supply_prog
        else:
            self._refuse_random_int_inputs(jit_kernel, seeds)
        from tileops._kernels.autotune import autotune

        autotuned_kernel_fn = autotune(**autotune_kwargs)(jit_kernel)

        return self._call_autotuned_kernel(autotuned_kernel_fn, jit_kernel, seed_config)

    def request_tune(self) -> None:
        """Put this kernel in tuned mode, once.

        What :meth:`autotune` does with it: tune now, or at the launch that builds the program.
        """
        if self._tune_requested:
            return
        if self._sealed:
            raise RuntimeError(f"{type(self).__name__} is prepared and takes no tuning")
        self._tune_requested = True
        self._tune()

    def _tune(self) -> None:
        """Run :meth:`autotune` for the request; one that raises leaves tuned mode, so a later
        request tunes again."""
        try:
            # A tuner compiles and times its candidates, for the device the kernel is built for.
            with building_on(self._build_device):
                self.autotune()
        except BaseException:
            self._tune_requested = False
            raise

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Time ``autotune_configs`` and publish the fastest; do nothing without candidates.

        A kernel whose program is built at launch tunes at its next launch instead.
        """
        if self.autotune_configs is None:
            return
        if getattr(self, "kernel", None) is None:
            self._tune_pending = True
            return

        jit_kernel, seed_config = self._tune_target or (self.kernel, None)
        tuned_kernel = self.tune_jit_kernel(
            jit_kernel, self.autotune_configs, warmup=warmup, rep=rep, seed_config=seed_config
        )
        config = self._tuned_config(dict(tuned_kernel.config))
        self._publish_tuned(config, program=self._tuned_program(tuned_kernel))

    def _tuned_program(self, kernel: Any) -> tuple[Callable[..., Any], CompiledProgram] | None:
        """Return a launch builder and its compiled program when tuning built that exact program."""
        return None

    def _publish_tuned(
        self,
        config: dict[str, Any],
        *,
        program: tuple[Callable[..., Any], CompiledProgram] | None = None,
    ) -> None:
        """Publish a tuned configuration, restoring the replaced one if a build fails before a
        launch under it completes. An already compiled program takes no launch facts."""
        if self._sealed:
            raise RuntimeError(f"{type(self).__name__} is prepared and takes no new config")
        generation = _Generation(config)
        if program is not None:
            build, compiled = program
            generation.programs[self._program_key(build)] = compiled
        generation.previous = self.__dict__.get("_generation")
        self._generation = generation

    def _tuned_config(self, tuned: dict[str, Any]) -> dict[str, Any]:
        """The configuration tuning publishes, from *tuned*, the values of the axes it swept.

        *tuned* itself by default; a kernel whose program reads more than the swept axes
        completes it here, so tuning publishes one whole configuration.
        """
        return tuned


class KernelInterface(ABC):
    """The call contract of one kernel interface, which each of its implementations inherits.

    ``request`` names the ``CallSpec`` subclass the op passes as the call spec. ``forward``
    states the call the op makes on the built entry: each tensor's shape, dtype, layout and
    device, which ones it writes in place or may alias, and what it returns. An
    implementation is a ``Kernel`` that inherits the interface, with a classmethod
    ``entry_for`` and a constructor of its own.
    """

    request: ClassVar[type]

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """The call the op makes on an implementation's entry."""
        raise NotImplementedError
