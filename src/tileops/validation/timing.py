"""How a call is timed: the loop around CUPTI activity collection (``tileops._utils.cupti``).

Every iteration restores the mutable inputs, reads a private eviction buffer, then calls;
only the call is read. Three prepared calls calibrate the warm-up and repeat counts.

A CUDA device is timed with the pieces of NVIDIA nvbench's cold measurement
(``nvbench/detail/measure_cold.cuh``): every sample flushes L2 before the call, runs behind
nvbench's blocking kernel, and records SM 0's clock around the call; persisting L2 priority
is reset before each block of samples. The flush itself evicts the lines an earlier call
read with L2 evict-last priority (``tileops._utils._l2_sweep``), so no sample starts with
lines the one before it left. nvbench holds each sample alone and drains the device after
it; here one blocking kernel holds a block of samples queued with no host
synchronization between them, so host launch cost never becomes device idle time. Warm-up
loads the blocking kernel, then runs each call unheld and drained, as nvbench's does. No
sample is discarded for its clock (nvbench's ``--throttle-threshold 0``): a compute-bound
call at the power cap runs throttled in steady state, and the protocol asks only that every
implementation run in the same power state. A block whose queue filled
before the host released it is measured again in smaller blocks; where the queue holds no
sample, every sample is measured again unheld and drained, as nvbench runs a launcher that
cannot be held (``exec_tag::sync``). ``block_samples`` records the most samples a block
then held, 0 for none, and ``l2_flush`` whether the samples were held or drained.

The readings come from CUPTI on CUDA and CANN FFTS/STARS hardware traces (``tileops.validation.msprof``)
on Ascend NPU. Another accelerator is timed with torch's device events, which bracket each call:
its ``timing`` reads ``events``, and the busy time equals the latency.

On CUDA, a kernel belongs to the iteration whose external correlation id it carries, so
nothing is inferred from timestamps and a kernel shorter than the host overhead around it
is attributed as reliably as a long one. CUPTI's id stack is per-thread, which is that
protocol's one demand on a timed callable: it must launch its own work rather than hand
it to another thread (``Tensor.backward`` hands it to autograd's engine thread;
``grad_fn.apply`` does not). On Ascend NPU, tasks are attributed by marker-bracketed
task-id windows (validated against hardware timestamps) in a single session, or by
isolated per-iteration profiler captures when the topology requires them.
"""

import contextlib
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import torch

from tileops._utils.cupti import (
    AttributionError,
    CUPTIError,
    Sample,
    collect_attributed,
    l2_flush_buffer,
    reset_persisting_l2_cache,
)
from tileops._utils.device import current_accelerator_type, device_context, on_current_index
from tileops.validation.workloads.device import run_device

_logger = logging.getLogger("tileops.bench")

# Per-phase wall-time budgets in ms, divided by the cost of one iteration: reset, L2
# flush and call. That cost includes the flush, which the reading excludes and which on
# its own outweighs a microsecond kernel, so most ops take their count from _MAX_ITERS.
DRY_RUN_MS = 25.0
REPEAT_MS = 100.0
# Counts are clamped: attribution requires every repeat to reach the GPU, so an
# unbounded count turns one hiccup into a failed case.
_MIN_ITERS = 10
_MAX_ITERS = 200

# How long the blocking kernel holds the stream before releasing it on its own. A queue too
# full to take the next launch stalls the host until then, so this is the cost of finding
# that a block holds too many samples; nvbench's 30 s treats the same event as a failure.
_BLOCK_TIMEOUT_S = 1.0

# Latest bench_kernel measurement metadata; deviations from the default protocol are
# surfaced in every recorded result.
_bench_meta = threading.local()


# Cache preparation identifiers, recorded with each result, keep results taken under
# different preparations apart. On CUDA a sample is either queued behind the blocking
# kernel or, where none can be held, drained before and after its call; elsewhere samples
# are queued with no drain between them.
_L2_FLUSH_CUDA = "triton-read-evict-last-2x-l2-held"
_L2_FLUSH_CUDA_DRAINED = "triton-read-evict-last-2x-l2-drained"
_L2_FLUSH_OTHER = "torch-max-2x-l2-undrained"


def _clamp_iters(raw: float, max_iters: int, min_iters: int) -> int:
    return max(min_iters, min(max_iters, int(raw)))


def _calibrate_iters(
    call_raw: Callable[[int], Any],
    prepare: Callable[[], None],
    dry_run_ms: float,
    repeat_ms: float,
    max_iters: int,
    min_iters: int,
) -> tuple[int, int]:
    """Calibrate warm-up and repeat counts from three event-timed prepared iterations."""
    prepare()
    call_raw(0)
    torch.accelerator.synchronize()
    calibration_iters = 3
    start, end = torch.Event(enable_timing=True), torch.Event(enable_timing=True)
    start.record()
    for _ in range(calibration_iters):
        prepare()
        call_raw(0)
    end.record()
    torch.accelerator.synchronize()
    per_iter_ms = max(start.elapsed_time(end) / calibration_iters, 1e-6)
    return (
        _clamp_iters(dry_run_ms / per_iter_ms, max_iters, min_iters),
        _clamp_iters(repeat_ms / per_iter_ms, max_iters, min_iters),
    )


# Whether this run may time with device events where CUPTI or Ascend msprof cannot attribute
# a phase; ``--tileops-allow-events-fallback`` sets it.
events_fallback_allowed = False  # lint: module-constant allow: the run sets it


def _sample_spread_ms(samples: list[float]) -> tuple[float, float] | tuple[None, None]:
    """Return the 10th and 90th percentile of one op's timed samples.

    The reported latency is a median. Without the spread around it, a stable
    measurement and one dominated by launch jitter read the same downstream.
    """
    if len(samples) < 2:
        return None, None
    ordered = sorted(samples)
    last = len(ordered) - 1
    # Nearest rank, rounded rather than truncated: truncating collapses both
    # percentiles onto the minimum for small sample counts.
    return ordered[round(0.1 * last)], ordered[round(0.9 * last)]


def bench_device() -> torch.device:
    """The device this run times on: ``--tileops-device``, with its index filled in."""
    return on_current_index(torch.device(run_device()))


def refuse_untimed(device: torch.device) -> None:
    """Raise ``ValueError`` unless calls on *device* can be timed: a CUDA device through CUPTI,
    this process's accelerator with its device events.

    CUDA is accepted on a host without one, where a timed suite still collects.
    """
    if device.type not in ("cuda", current_accelerator_type()):
        raise ValueError(
            f"{device} cannot be timed: benchmarks time on CUDA or on this process's "
            f"accelerator, which is {current_accelerator_type()}"
        )


def release_cached_blocks(device: torch.device) -> None:
    """Return the cached device blocks to the driver and wait until *device* has settled.

    After memory goes back to the driver a CUDA device runs memory-bound kernels slower for a
    time that grows with the bytes released. The wait a GiB is twice the measured slow time a
    GiB, so that the release falls on no implementation's samples.
    """
    # A CUDA device named on a host whose accelerator is another has no memory to read.
    on_cuda = device.type == "cuda" == current_accelerator_type()
    held = torch.accelerator.memory_reserved(device) if on_cuda else 0
    torch.accelerator.empty_cache()
    if on_cuda:
        time.sleep((held - torch.accelerator.memory_reserved(device)) / 2**30 * 0.005)


def _instrument_for(device: torch.device) -> str:
    """How a call on *device* is timed: ``cupti`` on CUDA, ``msprof`` on NPU, ``events`` elsewhere."""
    if device.type == "cuda":
        return "cupti"
    if device.type == "npu":
        return "msprof"
    return "events"


def _native_output_suppressor():
    """Return an fd-level output suppressor, or a no-op unless stdout/stderr are fds 1/2.

    tilelang's ``suppress_stdout_stderr`` dup2's ``/dev/null`` over ``sys.stdout.fileno()``,
    which under pytest fd capture is the capture tmpfile; the redirect corrupts it.
    """
    try:
        native = sys.stdout.fileno() == 1 and sys.stderr.fileno() == 2
    except (AttributeError, OSError, ValueError):
        native = False
    if not native:
        return contextlib.nullcontext()
    from tilelang.profiler.bench import suppress_stdout_stderr

    return suppress_stdout_stderr()


def _capture_bench_meta() -> dict:
    """Snapshot how the last measurement was taken."""
    return {
        key: value
        for key in (
            "timing",
            "fallback_reason",
            "attribution_retries",
            "l2_flush",
            "block_samples",
        )
        if (value := getattr(_bench_meta, key, None)) is not None
    }


def bench_kernel(
    fn: Callable,
    args: tuple[Any, ...] = (),
    dry_run_ms: float = DRY_RUN_MS,
    repeat_ms: float = REPEAT_MS,
    max_iters: int = _MAX_ITERS,
    min_iters: int = _MIN_ITERS,
    count_copies: bool = False,
    allow_events_fallback: bool | None = None,
    reset: Callable[[], None] | None = None,
    device: torch.device | None = None,
    start_block: int | None = None,
) -> list[Sample]:
    """Time *fn* on *device*, one :class:`Sample` per iteration, by the protocol in this
    module's docstring.

    The warm-up and repeat counts are *dry_run_ms* and *repeat_ms* divided by the calibrated
    cost of one iteration, clamped to ``[min_iters, max_iters]``. A phase whose
    records CUPTI discarded is measured again; attribution otherwise fails closed unless
    ``allow_events_fallback`` is true. ``None`` takes the run's setting,
    ``--tileops-allow-events-fallback``.

    ``count_copies`` adds device-to-device copies to what is attributed, for a row whose
    implementations compute part of the result with one. It is off by default because a
    staging copy is not the arithmetic being timed; turn it on for every tag in a row or
    for none, since the two sides are otherwise read off different instruments.

    ``reset`` restores the state *fn* overwrites, before the L2 flush, which evicts what it
    wrote. It enqueues its work on the current stream, the flush's, which orders the two.

    Everything runs on *device*, by default :func:`bench_device`. A CUDA device is timed
    through CUPTI and an Ascend NPU through CANN FFTS/STARS hardware traces
    (``tileops.validation.msprof``); both fail closed unless ``allow_events_fallback`` is true.
    Any other accelerator is timed with device events, which neither attribute kernels
    nor fall back.

    ``start_block`` is the ``block_samples`` an earlier reading of the same call on the same
    inputs recorded: the reading starts in blocks of that size, or unheld for 0, rather than
    finding the size again through a block that times out. A block that still times out is
    retaken smaller as without it. ``None`` starts with one block of every sample.

    Raises:
        TypeError: *args* is not a tuple.
        ValueError: A tensor in *args* is on another device than *device*, CPU aside.
    """
    if not isinstance(args, tuple):
        raise TypeError(
            f"bench_kernel expects a tuple of args, got {type(args).__name__}. "
            "Check that gen_inputs() returns a tuple."
        )
    device = bench_device() if device is None else on_current_index(device)
    elsewhere = {
        a.device for a in args if isinstance(a, torch.Tensor) and a.device.type != "cpu"
    } - {device}
    if elsewhere:
        raise ValueError(
            f"bench_kernel times on {device}, but its args hold tensors on "
            f"{sorted(map(str, elsewhere))}"
        )
    with device_context(device):
        return _bench_kernel(
            device,
            fn,
            args,
            dry_run_ms,
            repeat_ms,
            max_iters,
            min_iters,
            count_copies,
            allow_events_fallback,
            reset,
            start_block,
        )


# One blocker per CUDA device: its flags are pinned host memory, allocated once.
_BLOCKERS: dict[torch.device, Any] = {}


def _bench_kernel(
    device: torch.device,
    fn: Callable,
    args: tuple[Any, ...],
    dry_run_ms: float,
    repeat_ms: float,
    max_iters: int,
    min_iters: int,
    count_copies: bool,
    allow_events_fallback: bool | None,
    reset: Callable[[], None] | None,
    start_block: int | None,
) -> list[Sample]:
    allow_fallback = (
        events_fallback_allowed if allow_events_fallback is None else allow_events_fallback
    )
    _bench_meta.timing = None
    _bench_meta.fallback_reason = None
    _bench_meta.attribution_retries = None
    _bench_meta.block_samples = None
    _bench_meta.l2_flush = None
    instrument = _instrument_for(device)
    on_cuda = instrument == "cupti"

    def _call_raw(_iteration: int = 0):
        return fn(*args)

    if instrument == "msprof":
        from tileops.validation.msprof import MsprofAttributionError, MsprofError

        try:
            return _bench_npu(
                device, _call_raw, dry_run_ms, repeat_ms, max_iters, min_iters, count_copies, reset
            )
        except (MsprofAttributionError, MsprofError) as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"Ascend msprof profiling failed: {exc}. NPU-events fallback is disabled "
                    "(pass --tileops-allow-events-fallback to allow it), which keeps the run "
                    "from silently mixing two timing methods."
                ) from exc
            _bench_meta.fallback_reason = str(exc)
            _logger.warning("Ascend msprof timing failed (%s); falling back to NPU events.", exc)

    cache = l2_flush_buffer(device)

    def _reset_and_flush():
        if reset is not None:
            reset()
        if on_cuda:
            read_sweep(cache)
        else:
            cache.max()

    if on_cuda:
        # Imported on first use: Triton is needed only where a CUDA device is timed.
        from tileops._utils._l2_sweep import read_sweep

        reset_persisting_l2_cache()
    n_warmup, n_repeat = _calibrate_iters(
        _call_raw, _reset_and_flush, dry_run_ms, repeat_ms, max_iters, min_iters
    )

    if not on_cuda:
        for _ in range(n_warmup):
            _reset_and_flush()
            _call_raw()
        torch.accelerator.synchronize()
        _bench_meta.timing = "npu-events" if instrument == "msprof" else "events"
        _bench_meta.l2_flush = _L2_FLUSH_OTHER
        samples = _event_samples(_call_raw, n_repeat, lambda i: _reset_and_flush())
        release_cached_blocks(device)
        return samples

    from tileops.validation.cold import SmClocks, StreamBlocker

    blocker = _BLOCKERS.get(device)
    if blocker is None:
        blocker = _BLOCKERS[device] = StreamBlocker(_BLOCK_TIMEOUT_S)
    clocks = SmClocks(n_repeat, device)
    # The samples the current block holds; whether the blocker holds them; how many were
    # fully queued before the blocker released on its own, None while it held; and the
    # attempts the current block's reading lost records on.
    size, blocking, fitted, retried = 0, False, None, 0

    def _prepare(i):
        nonlocal fitted
        if i == 0:
            fitted = None
            clocks.clear()
            # Before the blocker, not per sample: the reset takes effect when the host calls
            # it, so queued samples share one either way, and under CUPTI a reset issued
            # while the stream is held stalls a later launch until the blocker times out.
            # Between queued samples the flush evicts evict-last lines on the device.
            reset_persisting_l2_cache()
            if blocking:
                blocker.block()
        _reset_and_flush()
        # A sample the blocker does not hold is nvbench's cold sample as its timer takes it
        # (measure_cold_launch_timer_core): drained after the flush and after the call.
        if not blocking:
            torch.accelerator.synchronize()
        clocks.start(i)

    def _finish(i):
        nonlocal fitted
        clocks.stop(i)
        if not blocking:
            torch.accelerator.synchronize()
            return
        if fitted is None and blocker.timed_out():
            fitted = i
        if i == size - 1:
            blocker.unblock()

    def _count_retries(attempts: int) -> None:
        nonlocal retried
        retried = attempts

    def _read(reading: Callable[[int], list[Sample]]) -> list[Sample]:
        """Take *n_repeat* samples in blocks held by the blocking kernel, or all of them
        unheld where the queue holds no sample; start from *start_block* where given."""
        nonlocal size, blocking, retried
        per_block = n_repeat

        def _block_in(samples: int) -> None:
            """Hold blocks of *samples* from here on, or none for 0."""
            nonlocal blocking, per_block
            blocking = samples > 0
            per_block = samples if blocking else n_repeat
            _bench_meta.block_samples = samples
            _bench_meta.l2_flush = _L2_FLUSH_CUDA if blocking else _L2_FLUSH_CUDA_DRAINED

        blocking = True
        _bench_meta.block_samples = None
        _bench_meta.l2_flush = _L2_FLUSH_CUDA
        if start_block is not None and start_block < n_repeat:
            _block_in(start_block)
        # The row's retries are those of the blocks it keeps.
        _bench_meta.attribution_retries = None
        kept: list[Sample] = []
        while len(kept) < n_repeat:
            size = min(per_block, n_repeat - len(kept))
            retried = 0
            readings = reading(size)
            if blocking and blocker.timed_out():
                # The queue took fewer samples than the block held. A queue that took none
                # drops what was kept, so no reading mixes held and drained samples.
                fits = fitted if fitted is not None else size - 1
                if fits == 0:
                    kept.clear()
                    _bench_meta.attribution_retries = None
                _block_in(fits)
                continue
            kept.extend(
                sample._replace(sm_clock_hz=hz)
                for sample, hz in zip(readings, clocks.read_hz(size), strict=True)
            )
            if retried:
                _bench_meta.attribution_retries = (_bench_meta.attribution_retries or 0) + retried
        return kept

    try:
        # nvbench loads the blocking kernel before warm-up (NVIDIA/nvbench#339), then warms
        # up without it (NVIDIA/nvbench#240): a kernel loaded lazily while the stream is
        # blocked stalls the host until the blocker times out.
        blocker.block()
        blocker.unblock()
        for i in range(n_warmup):
            _prepare(i % n_repeat)
            _call_raw()
            _finish(i % n_repeat)
        try:
            with _native_output_suppressor():
                samples = _read(
                    lambda n: collect_attributed(
                        _call_raw,
                        n,
                        _prepare,
                        count_copies,
                        on_retry=_count_retries,
                        # A call that lost one of its kernels to a full buffer reads short.
                        every_record=True,
                        finish_one=_finish,
                    )
                )
            _bench_meta.timing = "cupti"
        except (AttributionError, CUPTIError) as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"CUPTI profiling failed: {exc}. CUDA-events fallback is disabled "
                    "(pass --tileops-allow-events-fallback to allow it), which keeps the run "
                    "from silently mixing two timing methods."
                ) from exc
            _bench_meta.timing = "cuda-events"
            _bench_meta.fallback_reason = str(exc)
            _logger.warning("CUPTI timing failed (%s); falling back to CUDA events.", exc)
            samples = _read(lambda n: _event_samples(_call_raw, n, _prepare, _finish))
    finally:
        # A call that raised while queued behind the blocker must not leave the stream held.
        blocker.unblock()

    release_cached_blocks(device)
    return samples


def _bench_npu(
    device: torch.device,
    call_raw: Callable[[int], Any],
    dry_run_ms: float,
    repeat_ms: float,
    max_iters: int,
    min_iters: int,
    count_copies: bool,
    reset: Callable[[], None] | None,
) -> list[Sample]:
    """Time *call_raw* on an Ascend NPU through CANN FFTS/STARS hardware traces.

    Raises ``MsprofError`` or ``MsprofAttributionError`` where the traces cannot time it.
    """
    from tileops.validation.msprof import collect_msprof, flush_cache

    def _prepare_npu() -> None:
        if reset is not None:
            reset()
        flush_cache(device)

    n_warmup, n_repeat = _calibrate_iters(
        call_raw, _prepare_npu, dry_run_ms, repeat_ms, max_iters, min_iters
    )
    for _ in range(n_warmup):
        _prepare_npu()
        call_raw(0)
    torch.accelerator.synchronize()
    samples, _bench_meta.timing, _bench_meta.l2_flush = collect_msprof(
        call_raw, n_repeat, reset, device, count_copies=count_copies
    )
    release_cached_blocks(device)
    return samples


def _event_samples(
    run: Callable[[int], Any],
    n_repeat: int,
    prepare: Callable[[int], None],
    finish: Callable[[int], None] | None = None,
) -> list[Sample]:
    """Time *n_repeat* iterations of *run* with device events on the current device.

    Events bracket the call, so they cannot separate execution from the gaps between
    kernels, nor a device-to-device copy from the arithmetic. Both fields carry the same
    number and ``timing`` says why.
    """
    starts = [torch.Event(enable_timing=True) for _ in range(n_repeat)]
    ends = [torch.Event(enable_timing=True) for _ in range(n_repeat)]
    for i in range(n_repeat):
        prepare(i)
        starts[i].record()
        run(i)
        ends[i].record()
        if finish is not None:
            finish(i)
    torch.accelerator.synchronize()
    return [
        Sample(device_busy_ms=elapsed, latency_ms=elapsed, n_kernels=None)
        for elapsed in (s.elapsed_time(e) for s, e in zip(starts, ends, strict=True))
    ]
