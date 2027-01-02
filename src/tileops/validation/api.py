"""The benchmark a bench file writes: ``bench.Runner(op, case).compare(implementations)``.

``cases(Op)`` turns the op's manifest workload rows into :class:`Case` objects; a
:class:`Runner` verifies the TileOps op and every implementation against the case's
reference, times them, and records one report row each.
"""

import dataclasses
import functools
import gc
import statistics
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import torch

from tileops._utils.cupti import Sample, median_busy_ms
from tileops.backend import OpNotAvailableError
from tileops.manifest import Call, entry_plan, instantiate, load_adts, load_manifest, load_workloads
from tileops.manifest._values import ADTValue
from tileops.manifest._workload import Elements, bench_calls
from tileops.validation.report import BenchmarkReport
from tileops.validation.timing import (
    _MAX_ITERS,
    _MIN_ITERS,
    DRY_RUN_MS,
    REPEAT_MS,
    _capture_bench_meta,
    _sample_spread_ms,
    bench_device,
    bench_kernel,
    release_cached_blocks,
)
from tileops.validation.workloads.calls import call_workload
from tileops.validation.workloads.device import torch_compile_unavailable
from tileops.validation.workloads.numerics import (
    CheckResult,
    Partial,
    Request,
    check_inputs_preserved,
    verify,
)

__all__ = [
    "Case",
    "Implementation",
    "Runner",
    "Sample",
    "bench_kernel",
    "cases",
    "private_inputs",
    "private_written",
]

# The report name of the TileOps op; reserved.
TILEOPS = "tileops"
# The report name of a single implementation passed to compare().
BASELINE = "baseline"
# The report name of the case's reference compiled by Inductor.
TORCH_COMPILE_TAG = "torch-compile"

# Set by the run: --tileops-verify runs the correctness check only, omitting
# timing; --tileops-nightly runs the nightly sweep's cases.
verify_only = False  # lint: module-constant allow: the run sets it
nightly_sweep = False  # lint: module-constant allow: the run sets it


@dataclasses.dataclass(frozen=True)
class Implementation:
    """One complete call taking part in a comparison.

    Every round runs ``reset``, flushes L2, then times ``run(*args)``. ``args=None`` calls
    ``run`` with ``case.inputs``, which it must leave unchanged; ``args=()`` calls a closure
    that takes none. An implementation that overwrites an argument takes a private copy of
    it in ``args`` and restores it in ``reset``. ``noncomparable_reason`` records an external
    implementation whose semantics differ from the case: it is timed, not verified, and
    gets no ratio. ``evidence`` replaces a checked case's verification for an
    implementation that returns only a prefix of the op's outputs.
    """

    run: Callable
    args: tuple | None = None
    reset: Callable[[], None] | None = None
    noncomparable_reason: str | None = None
    evidence: Partial | None = None


def private_inputs(run: Callable, inputs: tuple, *positions: int, **kwargs: Any) -> Implementation:
    """*run* on *inputs*, with the ones at *positions* replaced by copies it may overwrite.

    The copies are restored from *inputs* before every round, outside the timed call.
    *kwargs* go to the :class:`Implementation`.
    """
    args = list(inputs)
    owned = [i for i in positions if inputs[i] is not None]
    for i in owned:
        # clone() would pack a padded state pool before the timed call.
        src = inputs[i]
        args[i] = src.new_empty_strided(src.shape, src.stride()).copy_(src)

    def reset() -> None:
        for i in owned:
            args[i].copy_(inputs[i])

    return Implementation(run=run, args=tuple(args), reset=reset, **kwargs)


def private_written(run: Callable, case: Any) -> Implementation:
    """*run* on the case's inputs, with private copies of the ones its call writes."""
    names = list(case._call.signature.inputs)
    written = sorted(names.index(name) for name in case._call.written)
    return private_inputs(run, case.inputs, *written)


def _raise_if_unavailable(impl: Implementation, inputs: tuple, cause: Exception) -> None:
    """Raise the op's ``OpNotAvailableError`` from *cause* where *impl* raises one."""
    if impl.reset is not None:
        impl.reset()
    try:
        impl.run(*(inputs if impl.args is None else impl.args))
    except OpNotAvailableError as exc:
        raise exc from cause
    except Exception:
        return


def _report_value(value: Any) -> Any:
    """A manifest parameter as the report records it; an ADT as its manifest literal."""
    if isinstance(value, ADTValue):
        return {value.kind: dict(value.fields)}
    return value


@dataclasses.dataclass(frozen=True, eq=False)
class Case:
    """One manifest call of an op, with its inputs, reference, verification and copy policy.

    Data is created on first access and kept until the test ends, so collecting cases needs
    no GPU and the verification and timing of one case read the same tensors.
    """

    id: str
    _call: Call = dataclasses.field(repr=False)
    _workload: Callable[[Call], Any] = dataclasses.field(repr=False)
    _entry: Any = dataclasses.field(repr=False)

    @property
    def op(self) -> str:
        """The manifest key of the op this is a call of."""
        return self._call.signature.name

    @property
    def count_copies(self) -> bool:
        """Whether device-to-device copies inside ``run`` count, for every implementation alike."""
        return self._entry.count_copies

    @functools.cached_property
    def workload(self) -> Any:
        """The workload the inputs come from, and the data it derives."""
        return self._workload(self._call)

    @functools.cached_property
    def inputs(self) -> tuple:
        """The call-time inputs, in the order the op takes them."""
        if self._entry.inputs is not None:
            return tuple(self._entry.inputs(self.workload))
        return tuple(self.workload.gen_inputs())

    @functools.cached_property
    def arguments(self) -> dict:
        """The op's constructor arguments."""
        arguments = getattr(self.workload, "arguments", None)
        return arguments() if arguments is not None else self._call.arguments()

    @functools.cached_property
    def reference(self) -> Callable | None:
        """The callable whose result every implementation is checked against."""
        return getattr(self.workload, "ref_program", None)

    @functools.cached_property
    def torch(self) -> Callable | None:
        """The op as torch runs it at the input dtype; the reference where none is declared."""
        return getattr(self.workload, "torch_program", None) or self.reference

    @functools.cached_property
    def verification(self) -> Any:
        """The workload's numerical declaration for these inputs."""
        return self.workload.verification(*self.inputs)

    @functools.cached_property
    def params(self) -> dict:
        """The report parameters: each tensor's shape and dtype, and the manifest parameters."""
        tensors = {
            name: tuple((tuple(shape), dtype) for shape, dtype in value.items)
            if isinstance(value, Elements)
            else (tuple(value[0]), value[1])
            for name, value in self._call.tensors.items()
        }
        return tensors | {name: _report_value(v) for name, v in self._call.params.items()}

    def _release(self) -> None:
        """Drop the data this case created; the next access creates it again."""
        for name in ("workload", "inputs", "arguments", "reference", "torch", "verification"):
            self.__dict__.pop(name, None)


def cases(op: "str | type") -> list[Case]:
    """One :class:`Case` per manifest call of *op*, an Op class or its manifest key.

    Each workload row is instantiated once per dtype case; in nightly mode, only the calls
    ``bench_calls`` selects for the nightly sweep. An op with no call workload in
    ``tileops.validation.workloads.calls`` fails here, at collection.
    """
    from tileops.validation._cases import entry

    name = op if isinstance(op, str) else op.__name__
    workload = call_workload(name)
    calling = entry(name)
    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    return [
        Case(call.case_id, call, workload, calling)
        for call in (
            instantiate(plan, row, dtype_case)
            for row, dtype_case in bench_calls(plan, load_workloads(name), nightly_sweep)
        )
    ]


class Runner:
    """Verifies, times and records the TileOps op and the implementations it is compared with.

    The op is the TileOps implementation, recorded as ``tileops``; the case's reference is
    the correctness baseline. A row of the report is this op's measurement, so the op must
    be a manifest entry.
    """

    def __init__(self, op: Any, case: Case):
        name = type(op).__name__
        if name not in load_manifest():
            raise KeyError(
                f"{name} is not a manifest op; a benchmark reports under the name the "
                "manifest declares, so a wrapper or a subclass cannot stand in for one"
            )
        if case._call.signature.name != name:
            raise ValueError(f"{name} cannot run case {case.id!r} of {case._call.signature.name}")
        self.op = op
        self.case = case
        # What the last comparison verified of the op; None before one.
        self.check: CheckResult | None = None
        self._roofline: tuple[float, float] | None = None

    def compare(self, implementations: Any) -> dict[str, dict]:
        """Verify every implementation, then time all of them in both orders and record them.

        *implementations* is one implementation, recorded as ``baseline``, or a mapping of
        report name to implementation. A value is an :class:`Implementation` or a callable
        on ``case.inputs``. Every implementation is checked before any is timed; a failure
        stops the comparison. ``--tileops-verify`` returns after the check.

        ``torch-compile`` is left out, with a warning, on a device Inductor cannot compile
        for; the rest of the comparison is recorded.
        """
        named = (
            dict(implementations)
            if isinstance(implementations, Mapping)
            else {BASELINE: implementations}
        )
        if TORCH_COMPILE_TAG in named:
            reason = torch_compile_unavailable(bench_device())
            if reason is not None:
                warnings.warn(f"{TORCH_COMPILE_TAG} left out: {reason}", stacklevel=2)
                del named[TORCH_COMPILE_TAG]
        if TILEOPS in named:
            raise ValueError(
                f"{TILEOPS!r} names the TileOps op; give the implementation another name"
            )
        plan = {TILEOPS: self.case._entry.binder(self.op, self.case)}
        plan |= {
            name: value if isinstance(value, Implementation) else Implementation(run=value)
            for name, value in named.items()
        }
        for name, impl in plan.items():
            reason = impl.noncomparable_reason
            if reason is not None and (name == TILEOPS or not reason.strip()):
                raise ValueError(
                    f"{name}: noncomparable_reason needs a reason, and the TileOps op cannot carry one"
                )
        try:
            checks = self._verify(plan)
        except OpNotAvailableError:
            raise
        except Exception as exc:
            # The reference and the baselines run first; where one fails on a row no
            # implementation serves yet, the row is unavailable, which the op states when called.
            _raise_if_unavailable(plan[TILEOPS], self.case.inputs, exc)
            raise
        self.check = checks[TILEOPS]
        if verify_only:
            return {}
        torch.accelerator.synchronize()
        gc.collect()
        release_cached_blocks(bench_device())
        results = self._time(plan)
        for name, result in results.items():
            BenchmarkReport.record(
                self.op,
                self.case.params,
                result,
                tag=name,
                unverified=checks[name].unchecked_reason or "",
                ratio=bool(checks[name].checked_outputs),
            )
        return results

    def _verify(self, plan: dict[str, Implementation]) -> dict[str, CheckResult]:
        case = self.case
        evidence = case.verification
        checks: dict[str, CheckResult] = {}
        requests = {}
        itself = []
        for name, impl in plan.items():
            if impl.noncomparable_reason is not None:
                try:
                    check_inputs_preserved(
                        Request(
                            impl.run,
                            case.inputs if impl.args is None else impl.args,
                            impl.reset,
                        ),
                        case.inputs,
                    )
                except AssertionError as exc:
                    raise AssertionError(f"{name}: {exc}") from exc
                checks[name] = CheckResult(
                    0, None, None, f"noncomparable: {impl.noncomparable_reason}"
                )
            elif (
                impl.run is case.reference
                and impl.args is None
                and impl.reset is None
                and impl.evidence is None
            ):
                itself.append(name)
            else:
                requests[name] = Request(
                    impl.run,
                    case.inputs if impl.args is None else impl.args,
                    impl.reset,
                    preserve_inputs=True,
                    evidence=impl.evidence,
                )
        checks |= verify(
            case.reference,
            case.inputs,
            evidence=evidence,
            requests=requests,
            preserve_reference_inputs=bool(itself),
        )
        # The timed reference takes the op's check status: unverified where the op's is.
        op_check = checks[TILEOPS]
        for name in itself:
            checks[name] = CheckResult(
                min(op_check.checked_outputs, 1), None, None, op_check.unchecked_reason
            )
        return {name: checks[name] for name in plan}

    def _time(self, plan: dict[str, Implementation]) -> dict[str, dict]:
        names = list(plan)
        # Every implementation is timed on the run's device, so a row compares one device.
        device = bench_device()
        # Split the budget across the two passes rather than spending it twice:
        # the point is symmetry, not more samples.
        passes = 2
        samples: dict[str, list[Sample]] = {name: [] for name in names}
        meta: dict[str, dict] = {}
        first_pass: dict[str, tuple[float, str]] = {}
        for name in names + names[::-1]:
            impl = plan[name]
            if nightly_sweep and name in meta and self._slow_reference(name, impl, first_pass):
                continue
            previous = meta.get(name)
            with torch.no_grad():
                samples[name].extend(
                    bench_kernel(
                        impl.run,
                        args=self.case.inputs if impl.args is None else impl.args,
                        dry_run_ms=DRY_RUN_MS / passes,
                        repeat_ms=REPEAT_MS / passes,
                        max_iters=_MAX_ITERS // passes,
                        min_iters=max(1, _MIN_ITERS // passes),
                        count_copies=self.case.count_copies,
                        reset=impl.reset,
                        device=device,
                        # The second pass starts from the block size the first settled on:
                        # the same call on the same inputs fills the launch queue at the same
                        # sample, so probing again only costs a block that times out.
                        start_block=previous.get("block_samples") if previous else None,
                    )
                )
            pass_meta = _capture_bench_meta()
            # The cache preparation is part of the method: samples drained without the
            # blocker are another measurement than held ones.
            methods = [
                " ".join(m[key] for key in ("timing", "l2_flush") if key in m)
                for m in (previous, pass_meta)
                if m is not None
            ]
            if previous is None:
                first_pass[name] = (median_busy_ms(samples[name]), methods[0])
            if len(set(methods)) > 1:
                raise RuntimeError(
                    f"{name}: the two passes timed with different methods "
                    f"({methods[0]} then {methods[1]}); pooling "
                    "them would report one median over two kinds of measurement."
                )
            # The pooled row keeps the smallest block either pass fell back to, and the
            # retries of both passes.
            held = [m["block_samples"] for m in (previous or {}, pass_meta) if "block_samples" in m]
            if held:
                pass_meta["block_samples"] = min(held)
            retries = sum(m.get("attribution_retries", 0) for m in (previous or {}, pass_meta))
            if retries:
                pass_meta["attribution_retries"] = retries
            meta[name] = pass_meta
        return {name: self._result(samples[name], meta[name]) for name in names}

    def _slow_reference(
        self, name: str, impl: Implementation, first_pass: dict[str, tuple[float, str]]
    ) -> bool:
        """Whether *impl* is the case's reference and its first-pass device time is ten times
        that of a baseline timed by the same method."""
        # Both passes time the same call on the same inputs and agree to a few percent, so a
        # second pass would have to cut the reading tenfold to make the reference the row's
        # fastest comparator.
        ratio = 10.0
        if impl.run is not self.case.reference or impl.args is not None or impl.reset is not None:
            return False
        busy, method = first_pass[name]
        baselines = [
            other_busy
            for other, (other_busy, other_method) in first_pass.items()
            if other not in (TILEOPS, name) and other_method == method
        ]
        return bool(baselines) and busy >= ratio * min(baselines)

    def _roofline_counts(self) -> tuple[float, float]:
        """The op's own count of the work, read once.

        Read after timing, because an op whose shapes are dynamic binds its roofline
        variables during ``forward()``.
        """
        if self._roofline is None:
            flops, mem_bytes = self.op.eval_roofline()
            self._roofline = (float(flops), float(mem_bytes))
        return self._roofline

    def _roofline_data_terms(self) -> dict:
        """The op's diagnostic mapping, or an empty one when it declares none or fails."""
        reader = getattr(self.op, "roofline_data_terms", None)
        if reader is None:
            return {}
        try:
            return dict(reader())
        except Exception:
            # A diagnostic never fails a measurement.
            return {}

    def _result(self, samples: list[Sample], meta: dict) -> dict:
        """Turn per-iteration samples into the row a report records.

        ``device_busy_ms`` carries the conclusions; the rest are diagnostics. See
        :class:`~tileops._utils.cupti.Sample` for what each one counts.
        """
        if not samples:
            raise ValueError("bench_kernel returned no samples")
        busy = median_busy_ms(samples)
        latency = statistics.median(s.latency_ms for s in samples)
        result = {
            "device_busy_ms": busy,
            "latency_ms": latency,
            "gap_ms": latency - busy,
            "n_samples": len(samples),
        }
        copy_ms = statistics.median(s.uncounted_copy_ms for s in samples)
        if copy_ms > 0:
            # A row whose reading omits work says so in the row, next to the number.
            result["uncounted_copy_ms"] = copy_ms
        counts = [s.n_kernels for s in samples]
        if all(c is not None for c in counts):
            # The largest count observed: a median would round a call that varies
            # between one and two kernels to a number it never launched.
            result["n_kernels"] = max(counts)
        clocks = [s.sm_clock_hz for s in samples if s.sm_clock_hz is not None]
        if clocks:
            # The mean, as nvbench summarizes a cold measurement's clock.
            result["sm_clock_mhz"] = statistics.fmean(clocks) * 1e-6
        p10, p90 = _sample_spread_ms([s.device_busy_ms for s in samples])
        if p10 is not None:
            result["device_busy_p10_ms"], result["device_busy_p90_ms"] = p10, p90
        # How the number was measured must travel with it: a run that fell back
        # to CUDA events is not comparable with a CUPTI-timed one.
        result.update(meta)
        # Roofline describes throughput reached while the device was executing, so the
        # denominator excludes the gaps.
        flops, memory = self._roofline_counts()
        result["flops"] = flops
        result["tflops"] = flops / busy * 1e-9
        result["bytes"] = memory
        result["bandwidth_tbs"] = memory / busy * 1e-9
        roof = self.op.roof_key()
        if roof is not None:
            result["roof_key"] = roof
        # What decided this call's bytes where the input values did; a diagnostic only.
        decided_by = self._roofline_data_terms()
        if decided_by:
            result["roofline_data_terms"] = decided_by
        return result
