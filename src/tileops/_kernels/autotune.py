"""Autotuning keyed by supplier state and timing policy; CUDA uses median device-busy time."""

import csv
import dataclasses
import enum
import functools
import hashlib
import inspect
import sys
import threading
import types
import warnings
from collections.abc import Callable
from os.path import normpath
from pathlib import Path
from typing import Any

import torch
from tilelang import env as tilelang_env
from tilelang.autotuner import autotune as tilelang_autotune
from tilelang.autotuner import tuner as _tilelang_tuner
from tilelang.autotuner.tuner import AutoTuneImpl, AutoTuner
from tilelang.backend.target import determine_target

from tileops._utils.cupti import (
    AttributionError,
    CUPTIError,
    collect_attributed,
    l2_flush_buffer,
    median_busy_ms,
    reset_persisting_l2_cache,
)

__all__ = [
    "TUNING_FATAL",
    "autotune",
    "candidate_busy_ms",
    "supply_fingerprint",
    "tune_launch",
]

# What a tuning loop re-raises instead of skipping the candidate: exhausted device memory, which
# every later candidate meets too, an error in the code driving the candidate, and a reading
# the CUPTI collector failed to take, which leaves the ranking incomplete.
TUNING_FATAL = (
    torch.OutOfMemoryError,
    TypeError,
    AttributeError,
    NameError,
    AssertionError,
    CUPTIError,
    AttributionError,
)

# TileLang's first tuning would add a handler writing `autotuner.log` into the working directory
# and another printing to stdout. Unless TileLang already installed them, its records go to the
# `logging` hierarchy instead, for the application to route. A TileLang without this flag is
# left alone.
if getattr(_tilelang_tuner, "_logger_handlers_initialized", True) is False:
    _tilelang_tuner._logger_handlers_initialized = True
    _tilelang_tuner.logger.propagate = True


@functools.cache  # lint: target-cache allow: installed files are device-independent
def _installed_files(root: Path) -> frozenset[Path]:
    """Files claimed by installed wheels in a Python import directory."""
    files = set()
    for record in root.glob("*.dist-info/RECORD"):
        with record.open(encoding="utf-8", newline="") as manifest:
            for row in csv.reader(manifest):
                if row:
                    path = Path(normpath(root / row[0]))
                    files.add(path if path.is_relative_to(root) else path.resolve())
    return frozenset(files)


@functools.cache  # lint: target-cache allow: source classification is device-independent
def _first_party(module_name: str | None) -> bool:
    """Whether the module named *module_name* is TileOPs' or the caller's own code.

    TileOPs is first-party wherever it is installed. Any other module is first-party unless it
    is built in, lives under the standard library or an installed-packages directory, or
    appears in an installed wheel's file list for an import directory. Code without a module
    name is first-party: nothing places it in a third-party package.
    """
    if module_name is None:
        return True
    if module_name == "__main__" or module_name.partition(".")[0] == "tileops":
        return True
    module = sys.modules.get(module_name)
    path = getattr(module, "__file__", None)
    if path is None:
        return False
    resolved = Path(path).resolve()
    if {"site-packages", "dist-packages"} & set(resolved.parts):
        return False
    stdlib = Path(inspect.getfile(inspect)).resolve().parent
    if resolved.is_relative_to(stdlib):
        return False
    # An explicit installation target need not be named site-packages. Match individual
    # files so a source module beside installed wheels still counts as first-party.
    for entry in sys.path:
        if isinstance(entry, str):
            root = Path(entry).resolve()
            if resolved.is_relative_to(root) and resolved in _installed_files(root):
                return False
    return True


def _code_names(code: types.CodeType) -> set[str]:
    """The global and attribute names *code* and the functions nested in it read."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _code_names(const)
    return names


class _Fingerprint:
    """A digest of the code and data a walk from one supplier reaches.

    The walk visits values in a fixed order and records names and values, never an ``id()``
    or a ``hash()``, so the same supplier gives the same digest in every process.
    """

    # Attributes ``Kernel`` sets for its device, its published generation (config and
    # programs) and each launch's generation; none decides the inputs, and the config is what
    # tuning writes.
    _UNKEYED_ATTRIBUTES = frozenset(
        {"device_index", "_generation", "_pinned", "_tune_pending", "_tune_requested"}
    )

    def __init__(self) -> None:
        self._digest = hashlib.sha256()
        self._modules: set[str] = set()
        self._module_attributes: set[tuple[str, str]] = set()
        # Retain visited objects so temporary containers cannot reuse their identities.
        self._walked: dict[int, object] = {}

    def hexdigest(self) -> str:
        return self._digest.hexdigest()

    def _add(self, *tokens: object) -> None:
        for token in tokens:
            self._digest.update(str(token).encode())
            self._digest.update(b"\0")

    def _first_visit(self, obj: object) -> bool:
        if id(obj) in self._walked:
            return False
        self._walked[id(obj)] = obj
        return True

    def _digest_of(self, value: Any) -> str:
        """*value*'s own digest, for ordering it among the items of a set or dict."""
        child = _Fingerprint()
        child._modules = set(self._modules)
        child._module_attributes = set(self._module_attributes)
        child._walked = dict(self._walked)
        child.value(value)
        return child.hexdigest()

    def value(self, value: Any) -> None:
        """Record *value*: its contents for data, its code for a function or class."""
        if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
            self._add(type(value).__name__, repr(value))
        elif isinstance(value, enum.Enum):
            self._add("enum", type(value).__module__, type(value).__qualname__, value.name)
        elif isinstance(value, torch.dtype):
            self._add("dtype", value)
        elif isinstance(value, torch.device):
            # Which device of a type the inputs land on does not change what is timed.
            self._add("device", value.type)
        elif isinstance(value, torch.Tensor):
            self._add("tensor", value.dtype, tuple(value.shape), value.stride(), value.device.type)
            self._add(_tensor_contents(value))
        elif isinstance(value, (tuple, list, set, frozenset, dict)):
            self._add(type(value).__name__, len(value))
            if not self._first_visit(value):
                self._add("walked")  # contents recorded where it was first reached
            elif isinstance(value, (tuple, list)):
                for item in value:
                    self.value(item)
            elif isinstance(value, dict):
                # By key digest: insertion order can follow a set's per-process order.
                keys = sorted(((self._digest_of(k), k) for k in value), key=lambda pair: pair[0])
                for _, key in keys:
                    self.value(key)
                    self.value(value[key])
            else:
                # By digest: a set iterates in the per-process string-hash order.
                for digest in sorted(self._digest_of(item) for item in value):
                    self._add(digest)
        elif isinstance(value, functools.partial):
            self._add("partial")
            if self._first_visit(value):
                self.value(value.func)
                self.value(value.args)
                self.value(value.keywords)
        elif isinstance(value, types.MethodType):
            self._add("method")
            self.value(value.__func__)
            self.value(value.__self__)
        elif isinstance(value, types.FunctionType):
            self.function(value)
        elif isinstance(value, types.CodeType):
            self._add(
                "code",
                value.co_code,
                value.co_argcount,
                value.co_posonlyargcount,
                value.co_kwonlyargcount,
                value.co_flags,
            )
            self.value(
                (
                    value.co_consts,
                    value.co_names,
                    value.co_varnames,
                    value.co_freevars,
                    value.co_cellvars,
                )
            )
        elif isinstance(value, type):
            self.cls(value)
        elif isinstance(value, types.ModuleType):
            self._add("module", value.__name__)
            if _first_party(value.__name__):
                self.module(value.__name__)
        elif callable(value) and not hasattr(value, "__dict__"):
            # A builtin or C function: its name is all there is to read.
            qualname = getattr(value, "__qualname__", None) or type(value).__qualname__
            self._add("callable", getattr(value, "__module__", None), qualname)
        else:
            self.instance(value)

    def module(self, name: str | None) -> None:
        """Record the source of a named first-party module once."""
        if name is None or name in self._modules:
            return
        self._modules.add(name)
        try:
            source = inspect.getsource(sys.modules[name])
        except (KeyError, OSError, TypeError):
            source = ""
        self._add("source", name, hashlib.sha256(source.encode()).hexdigest())

    def function(self, fn: types.FunctionType) -> None:
        """Record *fn*'s name; for first-party code, its module, defaults, closure and globals."""
        # ``functools.wraps`` copies the wrapped callable's ``__module__``, so a wrapper is
        # first-party when either the module it is defined in or that name is.
        module = fn.__globals__.get("__name__")
        self._add("function", module, fn.__qualname__)
        modules = dict.fromkeys((module, fn.__module__))
        first_party = [name for name in modules if _first_party(name)]
        if not self._first_visit(fn) or not first_party:
            return
        for name in first_party:
            self.module(name)
        self.value(fn.__code__)
        self.value(fn.__defaults__)
        self.value(fn.__kwdefaults__)
        names = _code_names(fn.__code__)
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
            self._add("free", name)
            try:
                self.dependency(cell.cell_contents, names)
            except ValueError:  # a cell not yet bound
                self._add("unbound")
        # What the function calls and reads: each global it names. A helper reached as a
        # module attribute is covered by that module's source.
        for name in sorted(names):
            if name in fn.__globals__:
                self._add("global", name)
                self.dependency(fn.__globals__[name], names)

    def dependency(self, value: Any, names: set[str]) -> None:
        """Include runtime attributes accessed through first-party module imports."""
        self.value(value)
        if isinstance(value, types.ModuleType) and _first_party(value.__name__):
            for name in sorted(names & vars(value).keys()):
                key = (value.__name__, name)
                if key in self._module_attributes:
                    continue
                self._module_attributes.add(key)
                self._add("module attribute", name)
                self.dependency(vars(value)[name], names)

    def cls(self, cls: type) -> None:
        """Record *cls*'s name; for first-party code, its module, bases, methods and other
        attributes."""
        self._add("class", cls.__module__, cls.__qualname__)
        if not self._first_visit(cls) or not _first_party(cls.__module__):
            return
        self.module(cls.__module__)
        for base in cls.__mro__[1:]:
            self.cls(base)
        for name in sorted(vars(cls)):
            attr = vars(cls)[name]
            if isinstance(attr, (staticmethod, classmethod)):
                attr = attr.__func__
            elif isinstance(attr, property):
                attr = attr.fget
            elif isinstance(attr, functools.cached_property):
                attr = attr.func
            if isinstance(attr, types.FunctionType):
                self.function(attr)
            else:
                self._add("class attribute", name)
                self.value(attr)

    def instance(self, obj: object) -> None:
        """Record *obj*'s class; for a first-party class, its attributes too."""
        from tileops._kernels.kernel_base import Kernel

        cls = type(obj)
        self.cls(cls)
        if not self._first_visit(obj) or not _first_party(cls.__module__):
            return
        if dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                self._add("field", field.name)
                self.value(getattr(obj, field.name))
            return
        attributes = dict(getattr(obj, "__dict__", {}))
        for klass in cls.__mro__:
            slots = vars(klass).get("__slots__", ())
            for name in (slots,) if isinstance(slots, str) else slots:
                if hasattr(obj, name):
                    attributes.setdefault(name, getattr(obj, name))
        for name in sorted(attributes):
            if isinstance(obj, Kernel) and name in self._UNKEYED_ATTRIBUTES:
                continue
            self._add("attribute", name)
            self.value(attributes[name])


def _tensor_contents(tensor: torch.Tensor) -> str:
    """A digest of an integer or boolean *tensor*'s values, or a marker in their place.

    Integer values (lengths, offsets, page tables) decide how much work a candidate runs;
    floating values do not change what is timed, and a kernel's float placeholders are often
    ``torch.empty``, whose values differ in each process.
    """
    if tensor.is_floating_point() or tensor.is_complex():
        return "floating values"
    try:
        data = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
    except (RuntimeError, NotImplementedError):  # a meta tensor, or one without storage
        return "no contents"
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def supply_fingerprint(supply_prog: Callable | None) -> str:
    """A digest of *supply_prog*'s code and captured state, the same in every process.

    First-party code enters by bytecode, module source and the attributes it reads;
    third-party objects by name; tensors by metadata and integer or boolean contents. A
    kernel's device index, config and tuning flags do not enter.
    """
    fingerprint = _Fingerprint()
    fingerprint.value(supply_prog)
    return fingerprint.hexdigest()


# The stored result key identifies the timing method and the compilation schedule.
_DEVICE_BUSY = "median-device-busy-after-l2-read"
_TILELANG_EVENTS = "tilelang-cuda-events"


# CUPTI collects one session at a time and records every thread's launches, so readings
# and TileLang's concurrent benchmark steps queue here. Reentrant: a step takes a reading.
_READING = threading.RLock()


def _flush_l2(buffer: torch.Tensor) -> None:
    """Reset persisting L2 lines, then evict L2 by reading *buffer*, an
    :func:`~tileops._utils.cupti.l2_flush_buffer`; a read leaves no dirty lines to write back
    during the timed call."""
    # Imported on first use: Triton is needed only where a CUDA device is timed.
    from tileops._utils._l2_sweep import read_sweep

    reset_persisting_l2_cache()
    read_sweep(buffer)


def candidate_busy_ms(fn: Callable[[], Any], n_warmup: int, n_repeat: int) -> float:
    """The median device-busy time of *fn*, in ms, on the current CUDA device, each call
    prepared by :func:`_flush_l2`.

    Raises:
        CUPTIError, AttributionError: The collector failed to take the reading.
    """
    with _READING:
        device = torch.cuda.current_device()  # lint: device-api allow: CUPTI runs on CUDA only
        flush = l2_flush_buffer(torch.device("cuda", device))

        def prepare(_iteration: int) -> None:
            # Drained on both sides of the flush, so each candidate call starts on an idle
            # device after the previous one has finished.
            torch.cuda.synchronize()  # lint: device-api allow: CUPTI runs on CUDA only
            _flush_l2(flush)
            torch.cuda.synchronize()  # lint: device-api allow: CUPTI runs on CUDA only

        for _ in range(n_warmup):
            prepare(0)
            fn()
        torch.cuda.synchronize()  # lint: device-api allow: CUPTI runs on CUDA only
        # Every record, as a call that lost one of its kernels to a full buffer reads short and wins.
        samples = collect_attributed(lambda _iteration: fn(), n_repeat, prepare, every_record=True)
        return median_busy_ms(samples)


def _warn_skipped(config: dict, reason: object, stacklevel: int) -> None:
    """Warn that the tuning candidate *config* failed for *reason*, an exception or its text,
    and is skipped; *stacklevel* counts from the caller."""
    warnings.warn(
        f"Autotune config {config} failed: {reason}", RuntimeWarning, stacklevel=stacklevel + 1
    )


def tune_launch(
    kernel: Any,
    launch: Callable[[], Any],
    warmup: int,
    rep: int,
    read: Callable[[Callable[[], Any], int, int], float],
    publish: Callable[[dict], None],
) -> None:
    """Time *launch* by *read* under each of *kernel*'s tuning candidates and *publish* the
    fastest.

    A candidate that fails to build or launch is skipped with a warning; when every one
    fails, the published config stays.

    Why *read*: each caller passes its own module's ``candidate_busy_ms``, the name a test
    replaces to stub that module's readings.
    """
    best_config, best_ms = None, float("inf")
    for config in kernel.tuning_candidates(kernel.autotune_configs or []):
        try:
            with kernel._trying(config):
                launch()
                ms = read(launch, warmup, rep)
        except TUNING_FATAL:
            raise
        except Exception as exc:
            _warn_skipped(config, exc, stacklevel=3)
            continue
        if ms < best_ms:
            best_config, best_ms = config, ms
    if best_config is None:
        warnings.warn(
            f"Autotune of {type(kernel).__name__} ran no candidate; the published config stays",
            RuntimeWarning,
            stacklevel=3,
        )
        return
    publish(best_config)


class _BusyTimedKernel:
    """Override candidate profiling and retain collector failures for the tuner."""

    def __init__(self, kernel: Any, failures: list[BaseException]) -> None:
        self._kernel = kernel
        self._failures = failures

    def get_profiler(self, **kwargs: Any) -> Any:
        profiler = self._kernel.get_profiler(**kwargs)

        def do_bench(
            func: Callable | None = None,
            *,
            n_warmup: int,
            n_repeat: int,
            input_tensors: list,
            backend: str,
            device: Any = None,
            # Ignored: the busy median takes every repeat, so no candidate stops early.
            early_stop_baseline: float | None = None,
        ) -> float:
            fn = functools.partial(func or profiler.func, *input_tensors)
            with torch.cuda.device(device):  # lint: device-api allow: CUPTI runs on CUDA only
                fn()
                torch.cuda.synchronize()  # lint: device-api allow: CUPTI runs on CUDA only
                try:
                    return candidate_busy_ms(fn, n_warmup, n_repeat)
                except Exception as exc:
                    self._failures.append(exc)
                    raise

        profiler.do_bench = do_bench
        return profiler


def _candidate_key(config: dict) -> str:
    """*config* as TileLang's candidate list and its compile step both spell it."""
    return repr(sorted((k, v) for k, v in config.items() if k != "pass_configs" or v is not None))


@dataclasses.dataclass
class _TuningRun:
    """What one tuning run records beside TileLang."""

    # TileLang's outcome record of each candidate, and the exception of each failed one by
    # ``_candidate_key``; a compiled kernel's key, by ``id``, names the candidate it benchmarks.
    outcomes: list[dict] = dataclasses.field(default_factory=list)
    errors: dict[str, Exception] = dataclasses.field(default_factory=dict)
    built: dict[int, str] = dataclasses.field(default_factory=dict)
    # Collector failures, which void the ranking.
    failures: list[BaseException] = dataclasses.field(default_factory=list)


# The outcomes of a candidate TileLang skips.
_SKIPPED = frozenset({"compile_error", "benchmark_error", "timeout"})


def _warn_outcomes(configs: list[dict], record: _TuningRun) -> None:
    """Warn, from the tuning thread, for each candidate *record*'s outcomes mark skipped."""
    skipped = [outcome for outcome in record.outcomes if outcome["status"] in _SKIPPED]
    for outcome in sorted(skipped, key=lambda outcome: outcome["index"]):
        config = configs[outcome["index"]]
        reason = record.errors.get(_candidate_key(config))
        if reason is None:
            reason = (
                "the benchmark timed out" if outcome["status"] == "timeout" else outcome["error"]
            )
        # Past ``tune`` and TileLang's ``__call__``: the frame that asked for the tuning.
        _warn_skipped(config, reason, stacklevel=4)


@dataclasses.dataclass
class _SupplyKeyedAutoTune(AutoTuneImpl):
    """Include supplier and timing policy in cache keys and use CUPTI on CUDA."""

    supply_key: str = ""
    use_pipeline: bool = False

    def _make_jit_compile_func(self, mode: str, args: tuple, kwargs: dict) -> Callable:
        """Compile candidates concurrently, each on a JIT object no other candidate writes.

        TileLang writes per-config pass options onto the shared ``jit_impl`` under one lock
        held across every compile; a candidate with options compiles on a copy instead.
        """

        def jit_compile(**config_arg: Any) -> Any:
            # The tuner states the key on every candidate, None where it has no options.
            options = config_arg.pop(_tilelang_tuner._PASS_CONFIGS_KEY, None)
            if options is not None:
                merged = {**(self.jit_impl.pass_configs or {}), **options}
                jit_impl = dataclasses.replace(self.jit_impl, pass_configs=merged)
                return jit_impl.compile(*args, **{**kwargs, **config_arg})
            if mode == "lazy":
                return self.jit_impl(*args, **kwargs, __tune_params=config_arg)
            return self.jit_impl.compile(*args, **{**kwargs, **config_arg})

        return jit_compile

    def get_tunner(self) -> AutoTuner:
        tuner = super().get_tunner()
        tilelang_key = tuner.generate_cache_key
        on_cuda = tuner.compile_args.target.kind.name == "cuda"
        timing = _DEVICE_BUSY if on_cuda else _TILELANG_EVENTS
        if on_cuda and self.use_pipeline:
            # Keep results measured while other candidates compile separate.
            timing += ":compile-pipeline"

        def generate_cache_key(parameters: dict, extra_parameters: dict) -> str:
            key = tilelang_key(parameters, extra_parameters)
            return hashlib.sha256(f"{key}:{self.supply_key}:{timing}".encode()).hexdigest()

        # Instance attributes, as TileLang's own ``get_tunner`` overrides ``run``.
        tuner.generate_cache_key = generate_cache_key

        # FIXME(staged-rollout): TileOPs reads skipped candidates' exceptions off TileLang's
        # private compile and benchmark steps.
        #
        # Broken invariant: every candidate a tuning skips reaches the caller as the warning
        # ``tune_launch`` gives, with its exception.
        # Why: TileLang logs a failed compile at DEBUG only, and its ``on_trial`` outcome
        #      records carry a benchmark failure as a traceback cut to 2048 characters, which
        #      can drop the error line.
        # Cleanup: warn from the ``on_trial`` records alone once they carry the exception.
        #
        # Each run warns, on the tuning thread where the caller's filters apply, for every
        # candidate its outcome records mark skipped. A reading the instrument failed to take
        # leaves the ranking incomplete: the run raises it instead, before TileLang stores a
        # result chosen without that candidate.
        current = _TuningRun()
        ensure, benchmark, save, run = (
            tuner._ensure_jit_functions,
            tuner._benchmark_target,
            tuner._save_result_to_disk,
            tuner.run,
        )

        def ensure_jit_functions() -> tuple[Callable, Callable]:
            compile_candidate, elaborate = ensure()
            # TileLang keeps the returned compiler as ``jit_compile``, so a later run gets it.
            compile_candidate = getattr(compile_candidate, "__wrapped__", compile_candidate)
            record = current

            def compile_recording(**config_arg: Any) -> Any:
                config = dict(config_arg)
                options = config.pop(_tilelang_tuner._PASS_CONFIGS_KEY, None)
                key = _candidate_key({**config, "pass_configs": options})
                try:
                    kernel = compile_candidate(**config_arg)
                except Exception as exc:
                    record.errors[key] = exc
                    raise
                record.built[id(kernel)] = key
                return kernel

            compile_recording.__wrapped__ = compile_candidate
            return compile_recording, elaborate

        def benchmark_target(jit_kernel: Any, **kwargs: Any) -> Any:
            record = current
            try:
                if not on_cuda:
                    return benchmark(jit_kernel=jit_kernel, **kwargs)
                with _READING:
                    timed = _BusyTimedKernel(jit_kernel, record.failures)
                    return benchmark(jit_kernel=timed, **kwargs)
            except Exception as exc:
                key = record.built.get(id(jit_kernel))
                if key is not None:
                    record.errors[key] = exc
                raise

        def save_result_to_disk(key: str, result: Any) -> None:
            if current.failures:
                raise current.failures[0]
            save(key, result)

        def tune(*args: Any, **kwargs: Any) -> Any:
            nonlocal current
            if on_cuda and self.use_pipeline:
                kwargs["use_pipeline"] = True
            if "on_trial" in kwargs:
                raise ValueError("on_trial is not supported: the tuner observes every candidate")
            current = record = _TuningRun()
            try:
                result = run(*args, on_trial=record.outcomes.append, **kwargs)
            except Exception as exc:
                if record.failures and exc is not record.failures[0]:
                    raise record.failures[0] from exc
                raise
            finally:
                if not record.failures:
                    _warn_outcomes(tuner.configs, record)
            if record.failures:
                raise record.failures[0]
            return result

        tuner._ensure_jit_functions = ensure_jit_functions
        tuner._benchmark_target = benchmark_target
        tuner._save_result_to_disk = save_result_to_disk
        tuner.run = tune
        return tuner


def autotune(
    *, supply_prog: Callable | None = None, use_pipeline: bool = False, **kwargs: Any
) -> Callable:
    """``tilelang.autotuner.autotune``, keying each result by the fingerprint of *supply_prog*.

    Takes the arguments TileLang's ``autotune`` takes. The key is TileLang's key hashed with
    :func:`supply_fingerprint`, so the in-process and the on-disk cache both miss once the
    supplier changes, and both hit while it does not.

    On CUDA, *use_pipeline* overlaps candidate compilation with timing and uses a
    separate result key for that timing schedule.
    """
    if kwargs.get("early_stop"):
        # TileLang reports no candidate outcomes under early stopping.
        raise ValueError("early_stop is not supported: every skipped candidate must be reported")
    supply_key = supply_fingerprint(supply_prog)
    tilelang_tune = tilelang_autotune(supply_prog=supply_prog, **kwargs)

    def decorator(jit_kernel: Callable) -> _SupplyKeyedAutoTune:
        # Workers inherit no target scope. Pin the target on a copy to isolate tuning caches.
        target = jit_kernel.target or tilelang_env.get_default_target()
        jit_kernel = dataclasses.replace(
            jit_kernel, target=determine_target(target, return_object=True)
        )
        impl = tilelang_tune(jit_kernel)
        fields = {f.name: getattr(impl, f.name) for f in dataclasses.fields(AutoTuneImpl)}
        return _SupplyKeyedAutoTune(**fields, supply_key=supply_key, use_pipeline=use_pipeline)

    return decorator
