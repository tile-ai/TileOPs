"""CUDA autotune timing, cache invalidation, collector failures and concurrency."""

import contextlib
import inspect
import itertools
import shutil
import tempfile
import threading
import time
from pathlib import Path

import pytest
import tilelang
import tilelang.language as T
import torch
from tilelang.autotuner.tuner import AutoTuner

from tileops._kernels import autotune as tileops_autotune
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.reduction._primitives import tune_by_forward
from tileops._utils import cupti
from workloads.device import run_device

_EXTENT = 1 << 20
_BLOCK = 256
# Above any candidate's real kernel time; a candidate's inverted reading is this less it.
_CEILING_NS = 10_000_000


# A CUDA compile target with its arch pinned: TileLang 0.1.16 detects no arch without a GPU,
# and these programs are compiled off CUDA too.
_CUDA_TARGET = {"kind": "cuda", "arch": "sm_90"}  # lint: device-literal allow: a compile target


def _accumulating_builder(target: "str | dict" = "auto"):
    """A program whose kernel takes longer the more ``loops`` it runs."""
    extent, block = _EXTENT, _BLOCK

    @tilelang.jit(out_idx=[1], target=target)
    def program(loops: int = 1):
        @T.prim_func
        def main(x: T.Tensor((extent,), "float32"), y: T.Tensor((extent,), "float32")):
            with T.Kernel(T.ceildiv(extent, block), threads=block) as bx:
                for i in T.Parallel(block):
                    y[bx * block + i] = 0.0
                for _ in T.serial(loops):
                    for i in T.Parallel(block):
                        y[bx * block + i] = y[bx * block + i] + x[bx * block + i] * 2.0

        return main

    return program


class _AccumulatingKernel(Kernel):
    autotune_configs = [{"loops": 1}, {"loops": 256}]

    def __init__(self, target: str = "auto") -> None:
        super().__init__()
        self.kernel = _accumulating_builder(target)
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"loops": 1}

    @property
    def autotune_supply_prog(self):
        def supply_prog(params):
            return [torch.ones(_EXTENT, dtype=torch.float32, device=run_device())]

        return supply_prog

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kernel(**self.config)(x)

    def tune(self) -> object:
        return self.tune_jit_kernel(self.kernel, self.autotune_configs, warmup=2, rep=5)


@pytest.fixture
def cache_dir(monkeypatch):
    """An empty TileLang cache, the only one tuning reads and writes, on the file system of
    TileLang's cache."""
    Path(tilelang.env.TILELANG_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=tilelang.env.TILELANG_CACHE_DIR))
    monkeypatch.setattr(tilelang.env, "TILELANG_CACHE_DIR", str(path))
    monkeypatch.setattr(AutoTuner, "_memory_cache", {})
    monkeypatch.setattr(tilelang.env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(tilelang.env, "is_autotune_cache_disabled", lambda: False)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def no_device(monkeypatch) -> list:
    """A reading's preparation and device syncs, stubbed so a fabricated trace needs no
    device; returns the buffers the preparation flushed, in order."""
    flushed = []
    monkeypatch.setattr(tileops_autotune, "l2_flush_buffer", lambda device: device)
    monkeypatch.setattr(tileops_autotune, "_flush_l2", flushed.append)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    return flushed


def _kernel_record(start_ns: int, end_ns: int, correlation_id: int) -> dict:
    return {"name": "k", "start_ns": start_ns, "end_ns": end_ns, "correlation_id": correlation_id}


@pytest.mark.smoke
def test_a_reading_is_the_median_of_each_calls_kernel_union(monkeypatch, no_device):
    """Count overlapping intervals once, exclude preparation, and use the median. Every
    warm-up and timed call is prepared by the benchmarks' L2 flush, on the current device."""
    n_warmup, n_repeat = 2, 5
    prepared = []

    def fake_collect(run_one, n_repeat_, prepare_one, buffer_bytes=0, finish_one=None):
        kernels, iteration_of = [], {}
        for i in range(n_repeat_):
            prepare_one(i)
            prepared.append(len(no_device))
            run_one(i)
            base = i * 1_000_000
            iteration_of[i] = i
            iteration_of[100 + i] = cupti._PREPARE_ID
            kernels += [
                _kernel_record(base - 500_000, base - 1_000, 100 + i),  # the L2 flush
                _kernel_record(base, base + 4_000, i),
                _kernel_record(base + 2_000, base + 9_000, i),
                _kernel_record(base + 20_000, base + 21_000, i),
            ]
        # The first call is slow, which a mean would carry and the median does not.
        kernels.append(_kernel_record(0, 500_000, 0))
        return cupti.Trace(kernels, iteration_of, 0)

    monkeypatch.setattr(cupti, "collect_repeats", fake_collect)

    reading = tileops_autotune.candidate_busy_ms(lambda: None, n_warmup, n_repeat)

    assert reading == pytest.approx(0.010)
    assert prepared == list(range(n_warmup + 1, n_warmup + n_repeat + 1))
    # The device the stubbed current-device query names, not one anything is placed on.
    stubbed = torch.device("cuda", 0)  # lint: device-literal allow: the stubbed device
    assert no_device == [stubbed] * (n_warmup + n_repeat)


@pytest.mark.smoke
def test_each_candidate_call_starts_on_a_drained_device_after_its_flush(monkeypatch, no_device):
    """Between two timed candidate calls the previous one finishes, then the flush runs and
    finishes: tuning keeps the drained preparation the benchmarks' cold samples do without."""
    n_repeat = 4
    order = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: order.append("sync"))
    monkeypatch.setattr(tileops_autotune, "_flush_l2", lambda buffer: order.append("flush"))
    ids = type(
        "Ids",
        (),
        {
            "ExternalCorrelationKind": type("Kind", (), {"CUSTOM0": 0}),
            "activity_push_external_correlation_id": staticmethod(lambda kind, i: None),
            "activity_pop_external_correlation_id": staticmethod(lambda kind: None),
        },
    )
    monkeypatch.setattr(cupti, "_load_cupti", lambda: ids)
    monkeypatch.setattr(cupti, "_drop_counter_is_live", lambda: True)
    monkeypatch.setattr(cupti, "_read_dropped", lambda: 0)
    monkeypatch.setattr(cupti, "_phase_session", lambda buffer_bytes: contextlib.nullcontext())
    kernels = [_kernel_record(i * 10_000, i * 10_000 + 1_000, i) for i in range(n_repeat)]
    monkeypatch.setattr(cupti, "_flush", lambda: (kernels, {i: i for i in range(n_repeat)}))

    tileops_autotune.candidate_busy_ms(lambda: order.append("run"), 1, n_repeat)

    runs = [i for i, step in enumerate(order) if step == "run"][-n_repeat:]
    for previous, call in itertools.pairwise(runs):
        assert order[previous + 1 : call] == ["sync", "flush", "sync"]


@pytest.mark.smoke
def test_a_flush_resets_persistence_then_reads_the_buffer(monkeypatch):
    """Persisting lines return to normal priority before the read evicts them."""
    from tileops._utils import _l2_sweep

    order = []
    monkeypatch.setattr(
        tileops_autotune, "reset_persisting_l2_cache", lambda: order.append("persist")
    )
    monkeypatch.setattr(_l2_sweep, "read_sweep", lambda buffer: order.append(buffer))

    tileops_autotune._flush_l2("buffer")

    assert order == ["persist", "buffer"]


def _short_reading_collect(lossy_attempts: int, attempts: list, dropped):
    """Simulate incomplete traces followed by a complete 100-us reading."""

    def collect(run_one, n_repeat, prepare_one, buffer_bytes=0, finish_one=None):
        attempts.append(buffer_bytes)
        lossy = len(attempts) <= lossy_attempts
        length = 1_000 if lossy else 100_000
        kernels = [
            _kernel_record(i * 1_000_000, i * 1_000_000 + length, i) for i in range(n_repeat)
        ]
        return cupti.Trace(kernels, {i: i for i in range(n_repeat)}, dropped if lossy else 0)

    return collect


# A known loss, and a live counter's count that failed to read.
_LOSSES = pytest.mark.parametrize("dropped", [1, None], ids=["counted", "unread"])


@pytest.mark.smoke
@pytest.mark.parametrize("dropped", [1], ids=["counted"])
def test_a_reading_that_lost_any_record_is_taken_again(monkeypatch, no_device, dropped):
    """Retry incomplete traces with a larger buffer."""
    monkeypatch.setattr(cupti, "_DROP_COUNTER_LIVE", True)
    attempts = []
    monkeypatch.setattr(cupti, "collect_repeats", _short_reading_collect(1, attempts, dropped))

    reading = tileops_autotune.candidate_busy_ms(lambda: None, 1, 3)

    assert reading == pytest.approx(0.1)
    assert attempts[1] == attempts[0] * 4


@pytest.mark.smoke
@_LOSSES
def test_a_reading_that_keeps_losing_records_fails(monkeypatch, no_device, dropped):
    """Records lost on every attempt fail the reading instead of ranking a short one."""
    monkeypatch.setattr(cupti, "_DROP_COUNTER_LIVE", True)
    attempts = []
    monkeypatch.setattr(cupti, "collect_repeats", _short_reading_collect(99, attempts, dropped))

    with pytest.raises(cupti.RecordsLostError, match="read short"):
        tileops_autotune.candidate_busy_ms(lambda: None, 1, 3)
    assert len(attempts) == 3


@pytest.mark.smoke
def test_a_reading_under_a_dead_drop_counter_fails_at_once(monkeypatch, no_device):
    """A counter the process proved dead counts nothing at any buffer size: no retry."""
    monkeypatch.setattr(cupti, "_DROP_COUNTER_LIVE", False)
    attempts = []
    monkeypatch.setattr(cupti, "collect_repeats", _short_reading_collect(99, attempts, None))

    with pytest.raises(cupti.AttributionError, match="counter is dead") as raised:
        tileops_autotune.candidate_busy_ms(lambda: None, 1, 3)
    assert not isinstance(raised.value, cupti.RecordsLostError)
    assert len(attempts) == 1


@pytest.mark.smoke
@pytest.mark.cuda_only("cuda-kernel")
def test_the_tuner_keeps_the_candidate_with_the_lowest_busy_reading(monkeypatch, uncached_tuning):
    """With every busy reading inverted, the candidate that runs longest wins, which an
    event timing would never choose."""
    real_collect = cupti.collect_repeats

    def inverted_collect(run_one, n_repeat, prepare_one, buffer_bytes=0, finish_one=None):
        trace = real_collect(run_one, n_repeat, prepare_one, buffer_bytes, finish_one)
        kernels = [
            kernel
            if trace.iteration_of.get(kernel["correlation_id"]) == cupti._PREPARE_ID
            else {
                **kernel,
                "end_ns": kernel["start_ns"]
                + _CEILING_NS
                - (kernel["end_ns"] - kernel["start_ns"]),
            }
            for kernel in trace.kernels
        ]
        return trace._replace(kernels=kernels)

    monkeypatch.setattr(cupti, "collect_repeats", inverted_collect)

    tuned = _AccumulatingKernel().tune()

    assert tuned.config == {"loops": 256}
    assert tuned.latency > 0.9 * _CEILING_NS * 1e-6


@pytest.mark.smoke
@pytest.mark.cuda_only("cuda-kernel")
@pytest.mark.parametrize("fail_at, caching", [(1, "uncached_tuning"), (2, "cache_dir")])
def test_a_reading_lost_for_one_candidate_stores_no_result(monkeypatch, request, fail_at, caching):
    """A ranking missing a candidate is neither returned nor stored, so the next tuning
    measures every candidate again."""
    stored = request.getfixturevalue(caching)
    real_collect = cupti.collect_repeats
    calls = []

    def collector_fails(*args, **kwargs):
        calls.append(None)
        if len(calls) >= fail_at:
            raise cupti.CUPTIError("collector failed to start")
        return real_collect(*args, **kwargs)

    monkeypatch.setattr(cupti, "collect_repeats", collector_fails)

    with pytest.raises(cupti.CUPTIError, match="failed to start"):
        _AccumulatingKernel().tune()

    assert len(calls) == 2
    if caching == "cache_dir":
        assert not any(stored.rglob(_stored_key(_CUDA_TARGET)))
        assert not AutoTuner._memory_cache


class _Unlaunchable:
    def get_profiler(self, **kwargs):
        raise RuntimeError("cannot launch")


def _cannot_build():
    raise ValueError("cannot build")


@pytest.mark.smoke
@pytest.mark.cuda_only("cuda-kernel")
@pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")
@pytest.mark.parametrize("refuse, reason", [(_cannot_build, "build"), (_Unlaunchable, "launch")])
def test_a_skipped_candidate_warns_the_tuning_caller(monkeypatch, uncached_tuning, refuse, reason):
    """TileLang skips a candidate that fails to build or launch with a log record only; the
    tuning caller gets ``tune_launch``'s warning, on its own thread, where its filters apply."""
    make_compile = tileops_autotune._SupplyKeyedAutoTune._make_jit_compile_func

    def refusing_compile(self, mode, args, kwargs):
        compile_one = make_compile(self, mode, args, kwargs)
        return lambda **config: refuse() if config["loops"] == 256 else compile_one(**config)

    monkeypatch.setattr(
        tileops_autotune._SupplyKeyedAutoTune, "_make_jit_compile_func", refusing_compile
    )

    with pytest.raises(RuntimeWarning, match=rf"config {{'loops': 256}} failed: cannot {reason}"):
        _AccumulatingKernel().tune()


class _Candidate:
    """A stand-in compiled candidate, for a tuner whose steps are stubbed."""

    prim_func = None

    def __init__(self, loops: int) -> None:
        self.loops = loops

    def get_kernel_source(self) -> str:
        return ""

    def update_tuner_result(self, **kwargs) -> "_Candidate":
        return self


def _stub_tuner(monkeypatch, benchmark, refuse=(), **autotune_kwargs) -> AutoTuner:
    """A tuner off CUDA whose candidates compile to stand-ins, except the ``loops`` in
    *refuse*, which fail to build, and whose benchmark step is *benchmark*."""
    monkeypatch.setattr(
        AutoTuner, "_benchmark_target", lambda self, jit_kernel, **kwargs: benchmark(jit_kernel)
    )
    impl = tileops_autotune.autotune(
        configs=_AccumulatingKernel.autotune_configs, **autotune_kwargs
    )(_accumulating_builder("hip"))
    tuner = impl.get_tunner()

    def compile_one(loops, **options):
        if loops in refuse:
            raise ValueError("cannot build")
        return _Candidate(loops)

    tuner.jit_compile = compile_one
    tuner.jit_elaborate = lambda loops, **options: impl.jit_impl.get_tir(loops=loops)
    return tuner


def _autotune_messages(caught) -> list[str]:
    return [str(w.message) for w in caught if str(w.message).startswith("Autotune")]


@pytest.mark.smoke
def test_each_tuning_run_warns_only_its_own_skipped_candidates(monkeypatch, uncached_tuning):
    """A tuner run again warns once per skipped candidate, not again for earlier runs."""
    tuner = _stub_tuner(monkeypatch, lambda kernel: (1.0, None), refuse={256})

    for _ in range(2):
        with pytest.warns(RuntimeWarning) as caught:
            assert tuner.run().config == {"loops": 1}
        assert _autotune_messages(caught) == ["Autotune config {'loops': 256} failed: cannot build"]


@pytest.mark.smoke
def test_a_timed_out_candidate_warns_the_tuning_caller(monkeypatch, uncached_tuning):
    """A candidate whose benchmark outlives the timeout raises nothing, yet is skipped."""
    release = threading.Event()

    def benchmark(kernel):
        if kernel.loops == 256:
            release.wait()
        return 1.0, None

    tuner = _stub_tuner(monkeypatch, benchmark, timeout=1)

    try:
        with pytest.warns(RuntimeWarning) as caught:
            assert tuner.run().config == {"loops": 1}
    finally:
        release.set()
    assert _autotune_messages(caught) == [
        "Autotune config {'loops': 256} failed: the benchmark timed out"
    ]


def _stored_key(target: str, *, use_pipeline: bool = False) -> str:
    """The key under which a tuning of the accumulating kernel for *target* is stored."""
    tuner = tileops_autotune.autotune(
        configs=_AccumulatingKernel.autotune_configs, use_pipeline=use_pipeline
    )(_accumulating_builder(target)).get_tunner()
    return tuner.generate_cache_key(inspect.signature(tuner.fn).parameters, {})


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("target", "policy"),
    # A compile target the key reads, not a device anything is placed on.
    [
        (_CUDA_TARGET, "_DEVICE_BUSY"),
        ("hip", "_TILELANG_EVENTS"),
    ],  # lint: device-literal allow: target
)
def test_a_result_ranked_by_another_reading_is_not_reused(monkeypatch, target, policy):
    """The policy that read a target's candidates is in the key of the stored result."""
    before = _stored_key(target)
    monkeypatch.setattr(tileops_autotune, policy, "another reading")
    assert _stored_key(target) != before


@pytest.mark.smoke
def test_overlapping_compilation_has_its_own_tuning_key():
    """A CUDA result stores the schedule used to time its candidates."""
    assert _stored_key(_CUDA_TARGET, use_pipeline=True) != _stored_key(_CUDA_TARGET)


@pytest.mark.smoke
def test_a_candidate_for_another_target_keeps_tilelangs_reading(monkeypatch):
    """Off CUDA there is no CUPTI, and the tuner reads candidates as TileLang does."""
    read = []
    monkeypatch.setattr(
        AutoTuner, "_benchmark_target", lambda self, jit_kernel, **kwargs: read.append(jit_kernel)
    )
    tuner = tileops_autotune.autotune(configs=_AccumulatingKernel.autotune_configs)(
        _accumulating_builder("hip")
    ).get_tunner()

    tuner._benchmark_target(jit_kernel="candidate", warmup=1, rep=1)

    assert read == ["candidate"]


class _LoopingKernel(Kernel):
    """A kernel ``tune_by_forward`` sweeps, whose call takes longer the more ``loops``."""

    autotune_configs = [{"loops": 1}, {"loops": 64}]

    def __init__(self) -> None:
        super().__init__()
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"loops": 1}

    def forward(self, x: torch.Tensor) -> None:
        for _ in range(self.config["loops"]):
            x.mul_(1.0)


@pytest.mark.smoke
@pytest.mark.cuda_only("cuda-kernel")
def test_a_sweep_through_calls_keeps_the_lowest_busy_reading(monkeypatch):
    """``tune_by_forward`` ranks by the tuner's reading: inverted, the longest call wins."""
    real_collect = cupti.collect_repeats

    def inverted_collect(run_one, n_repeat, prepare_one, buffer_bytes=0, finish_one=None):
        trace = real_collect(run_one, n_repeat, prepare_one, buffer_bytes, finish_one)
        claimed = {}
        for kernel in trace.kernels:
            iteration = trace.iteration_of.get(kernel["correlation_id"])
            if iteration != cupti._PREPARE_ID:
                claimed.setdefault(iteration, []).append(kernel)
        # Each call becomes one kernel lasting the ceiling less its real busy time.
        kernels = [k for k in trace.kernels if k not in sum(claimed.values(), [])]
        for group in claimed.values():
            busy = sum(k["end_ns"] - k["start_ns"] for k in group)
            start = group[0]["start_ns"]
            kernels.append({**group[0], "end_ns": start + _CEILING_NS - busy})
        return trace._replace(kernels=kernels)

    monkeypatch.setattr(cupti, "collect_repeats", inverted_collect)
    kernel = _LoopingKernel()

    tune_by_forward(kernel, torch.ones(1 << 16, device=run_device()), warmup=2, rep=5)

    assert kernel.config == {"loops": 64}


class _Overlap:
    """How many callers are inside at once, at most."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._inside = 0
        self.most = 0

    def enter(self) -> None:
        with self._guard:
            self._inside += 1
            self.most = max(self.most, self._inside)
        time.sleep(0.05)
        with self._guard:
            self._inside -= 1


def _from_threads(call, count: int = 4) -> None:
    threads = [threading.Thread(target=call) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


@pytest.mark.smoke
def test_concurrent_benchmark_workers_take_their_readings_in_turn(monkeypatch):
    """TileLang's benchmark workers are threads; a candidate's benchmark step runs alone,
    as CUPTI records every thread's launches and collects one session at a time."""
    overlap = _Overlap()

    def benchmark_target(self, jit_kernel, **kwargs):
        overlap.enter()

    monkeypatch.setattr(AutoTuner, "_benchmark_target", benchmark_target)
    tuner = tileops_autotune.autotune(configs=_AccumulatingKernel.autotune_configs)(
        _accumulating_builder(_CUDA_TARGET)
    ).get_tunner()

    _from_threads(lambda: tuner._benchmark_target(jit_kernel=None, warmup=1, rep=1))

    assert overlap.most == 1


@pytest.mark.smoke
def test_concurrent_readings_are_taken_in_turn(monkeypatch, no_device):
    """Two threads reading candidates at once queue for the one collector."""
    overlap = _Overlap()

    def collect_attributed(run_one, n_repeat, prepare_one, **kwargs):
        overlap.enter()
        return [cupti.Sample(device_busy_ms=1.0, latency_ms=1.0, n_kernels=1)]

    monkeypatch.setattr(tileops_autotune, "collect_attributed", collect_attributed)

    _from_threads(lambda: tileops_autotune.candidate_busy_ms(lambda: None, 0, 1))

    assert overlap.most == 1


def _tuned_impl():
    return tileops_autotune.autotune(configs=_AccumulatingKernel.autotune_configs)(
        _accumulating_builder(_CUDA_TARGET)
    )


@pytest.mark.smoke
@pytest.mark.parametrize(("mode", "entry"), [("lazy", "__call__"), ("eager", "compile")])
def test_candidates_compile_at_once(monkeypatch, mode, entry):
    """The tuner's compile pool builds its candidates together; TileLang 0.1.15 holds one
    lock across every candidate's compile."""
    overlap = _Overlap()
    impl = _tuned_impl()
    monkeypatch.setattr(type(impl.jit_impl), entry, lambda self, *args, **kwargs: overlap.enter())
    compile_one = impl._make_jit_compile_func(mode, (), {})

    _from_threads(lambda: compile_one(loops=1, __pass_configs__=None))

    assert overlap.most > 1


@pytest.mark.smoke
def test_a_candidates_pass_options_stay_off_the_shared_jit(monkeypatch):
    """A candidate with its own pass options compiles on a copy carrying them, so a candidate
    compiling at the same time on the shared JIT object never reads them."""
    impl = _tuned_impl()
    seen = []
    monkeypatch.setattr(
        type(impl.jit_impl),
        "compile",
        lambda self, *args, **kwargs: seen.append((self is impl.jit_impl, self.pass_configs)),
    )
    shared = impl.jit_impl.pass_configs
    options = {"tl.disable_warp_specialized": True}

    impl._make_jit_compile_func("lazy", (), {})(loops=1, __pass_configs__=options)

    assert seen == [(False, {**(shared or {}), **options})]
    assert impl.jit_impl.pass_configs == shared
